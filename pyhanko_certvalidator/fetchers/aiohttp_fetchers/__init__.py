from typing import List, Optional

import aiohttp

from ..api import FetcherBackend, Fetchers
from .cert_fetch_client import AIOHttpCertificateFetcher
from .crl_client import AIOHttpCRLFetcher
from .ocsp_client import AIOHttpOCSPFetcher
from .util import LazySession

__all__ = ['AIOHttpFetcherBackend']


class AIOHttpFetcherBackend(FetcherBackend):
    def __init__(
        self,
        session: Optional[aiohttp.ClientSession] = None,
        per_request_timeout=10,
    ):
        self.session = session or LazySession()
        self.per_request_timeout = per_request_timeout
        self._fetchers: List[Fetchers] = []
        self._closed = False

    def get_fetchers(self) -> Fetchers:
        if self._closed:
            raise RuntimeError(
                "This fetcher backend has been closed; no new fetchers can "
                "be created."
            )
        session = self.session
        to = self.per_request_timeout
        fetchers = Fetchers(
            ocsp_fetcher=AIOHttpOCSPFetcher(session, per_request_timeout=to),
            crl_fetcher=AIOHttpCRLFetcher(session, per_request_timeout=to),
            cert_fetcher=AIOHttpCertificateFetcher(
                session, per_request_timeout=to
            ),
        )
        self._fetchers.append(fetchers)
        return fetchers

    async def close(self):
        # Idempotent: closing twice is harmless.
        self._closed = True
        # Terminate pending fetches on every fetcher this backend handed out,
        # not just the most recent one.  This releases callers that are still
        # waiting on shared jobs, and makes subsequent fetches fail loudly.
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

        session = self.session
        # only close the session if it's a lazy session;
        # a session passed in by the caller is their own responsibility
        if isinstance(session, LazySession):
            await session.close()
