"""
Fetcher implementation using the ``requests`` library for backwards
compatibility. This fetcher backend doesn't take advantage of asyncio, but
has the advantage of not requiring any resource management on the caller's part.
"""

from typing import List

from ..api import FetcherBackend, Fetchers
from .cert_fetch_client import RequestsCertificateFetcher
from .crl_client import RequestsCRLFetcher
from .ocsp_client import RequestsOCSPFetcher

__all__ = ['RequestsFetcherBackend']


class RequestsFetcherBackend(FetcherBackend):
    def __init__(self, per_request_timeout=10):
        self.per_request_timeout = per_request_timeout
        self._fetchers: List[Fetchers] = []
        self._closed = False

    def get_fetchers(self) -> Fetchers:
        if self._closed:
            raise RuntimeError(
                "This fetcher backend has been closed; no new fetchers can "
                "be created."
            )
        to = self.per_request_timeout
        fetchers = Fetchers(
            ocsp_fetcher=RequestsOCSPFetcher(per_request_timeout=to),
            crl_fetcher=RequestsCRLFetcher(per_request_timeout=to),
            cert_fetcher=RequestsCertificateFetcher(per_request_timeout=to),
        )
        self._fetchers.append(fetchers)
        return fetchers

    async def close(self):
        # Idempotent: closing twice is harmless.
        self._closed = True
        # Release callers still waiting on shared jobs handed out by any
        # fetcher this backend created.  Worker threads that already started
        # are allowed to finish; their results are discarded.
        for fetchers in self._fetchers:
            for fetcher in (
                fetchers.ocsp_fetcher,
                fetchers.crl_fetcher,
                fetchers.cert_fetcher,
            ):
                aclose = getattr(fetcher, 'aclose', None)
                if aclose is not None:
                    await aclose()
        self._fetchers.clear()
