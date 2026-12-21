# Copyright 2019-2024 AstroLab Software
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

import pandas as pd

from astropy.coordinates import SkyCoord
from astropy.table import Table
import astropy.units as u

from fink_science.tester import regular_unit_tests

MANGROVE_COLS = ["HyperLEDA_name", "2MASS_name", "lum_dist", "ang_dist"]


def extract_mangrove(filename):
    """Read the Mangrove catalog and extract useful columns

    Parameters
    ----------
    filename: str
        Path to the Mangrove catalog (parquet file)

    Returns
    -------
    out: pd.Series, pd.Series, pd.Series
        (ra, dec, Source Name )from the catalog

    Examples
    --------
    >>> import os
    >>> curdir = os.path.dirname(os.path.abspath(__file__))
    >>> filename = curdir + '/../../data/catalogs/mangrove_filtered.parquet'
    >>> ra, dec, payload = extract_mangrove(filename)
    """
    pdf = pd.read_parquet(filename)

    cols = ["HyperLEDA_name", "2MASS_name", "lum_dist", "ang_dist"]

    for col_ in cols:
        # stringify
        pdf[col_] = pdf[col_].astype(str)

    payload = pdf[cols].to_dict(orient="records")

    return pdf["ra"], pdf["dec"], payload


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


if __name__ == "__main__":
    """ Execute the test suite """

    # Run the test suite
    regular_unit_tests(globals())
