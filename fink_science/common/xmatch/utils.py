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

from line_profiler import profile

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


if __name__ == "__main__":
    """ Execute the test suite """

    # Run the test suite
    regular_unit_tests(globals())
