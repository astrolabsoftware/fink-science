# Copyright 2019-2026 AstroLab Software
# Author: Julien Peloton
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from pyspark.sql.types import StringType, FloatType

from line_profiler import profile

import pandas as pd
import numpy as np

from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u


import io
import csv
import time
import logging
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fink_science.tester import regular_unit_tests


_LOG = logging.getLogger(__name__)

# (connect, read) timeouts in seconds of the requests to the CDS xmatch service
CDSXMATCH_TIMEOUT = (10, 120)


# Longest wait, in seconds, granted to a Retry-After header of the CDS xmatch service
CDSXMATCH_RETRY_AFTER_MAX = 120

MANGROVE_COLS = ["HyperLEDA_name", "2MASS_name", "lum_dist", "ang_dist"]
MANGROVE_TYPES = ["string", "string", "float", "float"]

MILLIQUAS_COLS = ["type", "redshift"]
MILLIQUAS_TYPES = ["string", "float"]

TNS_SPARK_SCHEMA = {
    "fullname": StringType(),
    "type": StringType(),
    "redshift": FloatType(),
}
TNS_COLS = list(TNS_SPARK_SCHEMA)
TNS_TYPES = [v.simpleString() for v in TNS_SPARK_SCHEMA.values()]


class CappedRetry(Retry):
    """Retry honouring the Retry-After header of the server, up to a ceiling

    A server under maintenance may ask for a wait of an hour, during which the
    Spark task would hold its batch. The wait is logged as a warning, and
    capped to CDSXMATCH_RETRY_AFTER_MAX seconds.

    Examples
    --------
    >>> from unittest import mock
    >>> from urllib3 import HTTPResponse
    >>> retry = CappedRetry(total=2)

    A long wait asked by the server is capped, and reported

    >>> busy = HTTPResponse(status=503, headers={"Retry-After": "3600"})
    >>> with mock.patch("time.sleep") as sleep, mock.patch.object(_LOG, "warning") as warn:
    ...     retry.sleep_for_retry(busy)
    True
    >>> sleep.call_args.args, warn.called
    ((120,), True)

    A short wait is honoured as is, and reported

    >>> soon = HTTPResponse(status=503, headers={"Retry-After": "5"})
    >>> with mock.patch("time.sleep") as sleep, mock.patch.object(_LOG, "warning") as warn:
    ...     retry.sleep_for_retry(soon)
    True
    >>> sleep.call_args.args, warn.called
    ((5,), True)

    Without the header, nothing is reported: the usual backoff applies

    >>> plain = HTTPResponse(status=503)
    >>> with mock.patch("time.sleep") as sleep, mock.patch.object(_LOG, "warning") as warn:
    ...     retry.sleep_for_retry(plain)
    False
    >>> sleep.called, warn.called
    (False, False)
    """

    def sleep_for_retry(self, response):
        """Wait as the server asked, at most CDSXMATCH_RETRY_AFTER_MAX seconds"""
        retry_after = self.get_retry_after(response)
        if not retry_after:
            return False
        wait = min(retry_after, CDSXMATCH_RETRY_AFTER_MAX)
        _LOG.warning(
            "CDS xmatch asked to retry after %s s (HTTP %s), waiting %s s",
            retry_after,
            response.status,
            wait,
        )
        time.sleep(wait)
        return True


def cdsxmatch_session():
    """Session to the CDS xmatch service, resilient to short network outages

    Connection errors and gateway errors (502, 503, 504) are retried twice,
    at once then after 2 s. A read timeout is not retried: the request may already
    have taken CDSXMATCH_TIMEOUT[1] seconds.
    A Retry-After header is honoured up to CDSXMATCH_RETRY_AFTER_MAX seconds.

    Returns
    -------
    requests.Session
        Session retrying the requests to the service

    Examples
    --------
    >>> retry = cdsxmatch_session().get_adapter("http://cdsxmatch").max_retries
    >>> retry.total, retry.read, retry.status_forcelist
    (2, 0, [502, 503, 504])

    The cap on Retry-After survives the copies made at each attempt

    >>> type(retry.new()).__name__
    'CappedRetry'
    """
    retry = CappedRetry(
        total=2,
        read=0,
        backoff_factor=1,
        status_forcelist=[502, 503, 504],
        allowed_methods=["POST"],
        raise_on_status=False,
    )
    session = requests.Session()
    session.mount("http://", HTTPAdapter(max_retries=retry))
    return session


def _xmatch(session, extcatalog, table, distmaxarcsec, cols, kind="rust"):
    """Wrapper around various X-Match endpoints

    Notes
    -----
    The new API is kind=rust. kind=java is legacy, and should not be used in production.

    Parameters
    ----------
    session: ...
        requests session
    extcatalog: str
        Name of the external catalog to xmatch against
    table: str
        CSV formatted string containing Fink data. See generate_csv.
    distmaxarcsec: float
        xmatch radius in arcsecond
    cols: str
        comma-separated list of columns
    kind: str
        rust (recommended) or java (deprecated)

    Returns
    -------
    out: Response
    """
    if kind == "java":
        r = session.post(
            "http://cdsxmatch.u-strasbg.fr/xmatch/api/v1/sync",
            data={
                "request": "xmatch",
                "distMaxArcsec": distmaxarcsec,
                "selection": "all",
                "RESPONSEFORMAT": "csv",
                "cat2": extcatalog,
                "cols2": cols,
                "colRA1": "ra_in",
                "colDec1": "dec_in",
            },
            files={"cat1": table},
            timeout=CDSXMATCH_TIMEOUT,
        )
    elif kind == "rust":
        url = "https://vizcat.cds.unistra.fr/xmatch"

        params = {
            "left": "upload",
            "right": extcatalog,
            "dmax": distmaxarcsec,
            "out.right.cols": cols,
            "out.right.mode": "custom",
            "mode": "best",
            "out.fmt": "csv",
        }

        r = session.post(
            url,
            params=params,
            data=table,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=CDSXMATCH_TIMEOUT,
        )

    return r


@profile
def generate_csv(s: str, lists: list) -> str:
    """Make a string (CSV formatted) given lists of data and header.

    Parameters
    ----------
    s: str
        String which will contain the data.
        Should initially contain the CSV header.
        If None, does not put the header.
    lists: list of lists
        List containing data.
        Length of `lists` must correspond to the header if provided.

    Returns
    -------
    s: str
        Updated string with one row per line.

    Examples
    --------
    >>> header = "toto,tata\\n"
    >>> lists = [[1, 2], ["cat", "dog"]]
    >>> table = generate_csv(header, lists)
    >>> print(table)
    toto,tata
    1,"cat"
    2,"dog"
    <BLANKLINE>
    """
    output = io.StringIO()
    writer = csv.writer(output, quoting=csv.QUOTE_NONNUMERIC)
    _ = [writer.writerow(row) for row in zip(*lists)]
    if s is not None:
        return s + output.getvalue().replace("\r", "")
    else:
        return output.getvalue().replace("\r", "")


@profile
def cross_match_astropy(pdf, catalog_in, catalog_other, radius_arcsec=None):
    """Crossmatch two catalogs

    Parameters
    ----------
    pdf: pd.DataFrame
        Input alert dataframe
    catalog_in: SkyCoord
        Catalog of ZTF or LSST objects
    catalog_other: SkyCoord
        Catalog of other objects
    radius_arcsec: pd.Series or None
        If None, default is 1.5 arcsec
    """
    # define internal ID
    pdf["id"] = range(len(pdf))

    # cross-match
    idx, d2d, _ = catalog_other.match_to_catalog_sky(catalog_in)

    # set separation length
    if radius_arcsec is None:
        radius_arcsec = 1.5
    elif isinstance(radius_arcsec, float):
        pass
    elif isinstance(radius_arcsec, pd.Series) and len(radius_arcsec) == len(d2d):
        # Nothing to do as radius_arcsec is already an array of variable radiuses
        pass
    else:
        # Assuming Series of equal value radii
        radius_arcsec = float(radius_arcsec.to_numpy()[0])

    sep_constraint = d2d.degree < radius_arcsec / 3600.0

    catalog_matches = np.unique(pdf["id"].to_numpy()[idx[sep_constraint]])

    # identify position of matches in the input dataframe
    pdf_matches = pd.DataFrame(
        {
            "id": np.array(catalog_matches, dtype=np.int64),
            "match": True,
        }
    )
    pdf_merge = pdf.merge(pdf_matches, how="left", on="id")

    mask = pdf_merge["match"].apply(lambda x: x is True)

    # Now get types for these
    catalog_in_merge = SkyCoord(
        ra=np.array(pdf_merge.loc[mask, "ra"].to_numpy(), dtype=float) * u.degree,
        dec=np.array(pdf_merge.loc[mask, "dec"].to_numpy(), dtype=float) * u.degree,
    )

    # cross-match
    idx2, _, _ = catalog_in_merge.match_to_catalog_sky(catalog_other)

    return pdf_merge, mask, idx2


def extract_mangrove(filename):
    """Read the Mangrove catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the Mangrove catalog (parquet file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        (ra, dec, payload) from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> filename = curdir + '/../../data/catalogs/mangrove_filtered.parquet'
    >>> ra, dec, payload = extract_mangrove(filename)
    """
    pdf = pd.read_parquet(filename)

    for col_ in MANGROVE_COLS:
        # stringify
        pdf[col_] = pdf[col_].astype(str)

    payload = pdf[MANGROVE_COLS].to_dict(orient="records")

    return pdf["ra"], pdf["dec"], np.array(payload)


def extract_tns(pdf):
    """Extract useful columns from the TNS catalog

    Parameters
    ----------
    pdf: pd.DataFrame
        Full TNS catalog

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        (ra, dec, payload) from the catalog
    """
    if "fullname" not in pdf.columns:
        pdf["fullname"] = pdf["name_prefix"] + " " + pdf["name"]
    payload = pdf[TNS_COLS].to_numpy()

    return pdf["ra"], pdf["declination"], payload


def extract_milliquas(filename):
    """Read the Milliquas catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the Milliquas catalog (parquet file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        (ra, dec, payload) from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> filename = curdir + '/../../data/catalogs/milliquas.parquet'
    >>> ra, dec, payload = extract_milliquas(filename)
    """
    pdf = pd.read_parquet(filename)

    for col_ in MILLIQUAS_COLS:
        # stringify
        pdf[col_] = pdf[col_].astype(str)

    payload = pdf[MILLIQUAS_COLS].to_dict(orient="records")

    return pdf["ra"], pdf["dec"], np.array(payload)


def extract_4lac(filename_h, filename_l):
    """Read the 4LAC DR3 catalogs and extract useful columns

    Parameters
    ----------
    filename{i}: str
        Path to the high and low latitudes catalogs (fits file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        (ra, dec, Source Name )from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> catalog_h = curdir + '/../../data/catalogs/table-4LAC-DR3-h.fits'
    >>> catalog_l = curdir + '/../../data/catalogs/table-4LAC-DR3-l.fits'
    >>> ra, dec, sourcename = extract_4lac(catalog_h, catalog_l)
    """
    dat = Table.read(filename_h, format="fits")
    pdf_4lac_h = dat.to_pandas()

    dat = Table.read(filename_l, format="fits")
    pdf_4lac_l = dat.to_pandas()

    pdf_4lac = pd.concat([pdf_4lac_h, pdf_4lac_l])

    # decode as str
    pdf_4lac["Source_Name"] = pdf_4lac["Source_Name"].apply(lambda x: x.decode())

    return pdf_4lac["RAJ2000"], pdf_4lac["DEJ2000"], pdf_4lac["Source_Name"]


def extract_3hsp(filename):
    """Read the 3HSP catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the catalog (csv file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        (ra, dec, Source Name )from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> catalog = curdir + '/../../data/catalogs/3hsp.csv'
    >>> ra, dec, sourcename = extract_3hsp(catalog)
    """
    pdf_3hsp = pd.read_csv(filename, header=0)

    # remove white spaces around column names
    pdf_3hsp = pdf_3hsp.rename(columns={i: i.strip() for i in pdf_3hsp.columns})

    # convert RA/Dec into degrees
    pdf_3hsp["R.A."] = pdf_3hsp["R.A."].apply(lambda x: x.strip().replace('"', ""))
    pdf_3hsp["Dec"] = pdf_3hsp["Dec"].apply(lambda x: x.strip().replace('"', ""))

    coord = SkyCoord(
        pdf_3hsp[["R.A.", "Dec"]]
        .apply(lambda x: "{} {}".format(*x), axis=1)
        .to_numpy(),
        unit=(u.hourangle, u.deg),
    )

    pdf_3hsp["ra"] = coord.ra.deg
    pdf_3hsp["dec"] = coord.dec.deg

    # format correctly names!
    pdf_3hsp["3HSP Source name"] = pdf_3hsp["3HSP Source name"].apply(
        lambda x: x.strip().replace('"', "")
    )

    return pdf_3hsp["ra"], pdf_3hsp["dec"], pdf_3hsp["3HSP Source name"]


def extract_gcvs(filename):
    """Read the gcvs catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the catalog (parquet file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        ra, dec, VarType from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> catalog = curdir + '/../../data/catalogs/gcvs.parquet'
    >>> ra, dec, vartype = extract_gcvs(catalog)
    """
    pdf = pd.read_parquet(filename)
    return pdf["ra"], pdf["dec"], pdf["VarType"]


def extract_vsx(filename):
    """Read the vsx catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the catalog (parquet file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        ra, dec, VarType from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> catalog = curdir + "/../../data/catalogs/vsx"
    >>> ra, dec, vtype = extract_vsx(catalog)
    """
    pdf_vsx = pd.read_parquet(filename)
    return pdf_vsx["RAdeg"], pdf_vsx["DEdeg"], pdf_vsx["Type"]


def extract_spicy(filename):
    """Read the SPICY catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the catalog (parquet file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        ra, dec, class from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> catalog = curdir + '/../../data/catalogs/spicy.parquet'
    >>> ra, dec, vtype = extract_spicy(catalog)
    """
    pdf_spicy = pd.read_parquet(filename)
    return pdf_spicy["RAdeg"], pdf_spicy["DEdeg"], pdf_spicy["class"]


if __name__ == "__main__":
    """ Execute the test suite """

    # Run the test suite
    regular_unit_tests(globals())
