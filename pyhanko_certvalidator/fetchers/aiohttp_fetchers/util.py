from typing import Union

import aiohttp

from ..api import DEFAULT_USER_AGENT
from ..common_utils import FetchTaskManager

__all__ = ['LazySession', 'AIOHttpMixin']


class LazySession:
    def __init__(self):
        self._session = None

    async def get_session(self):
        session = self._session
        if session is None:
            self._session = session = aiohttp.ClientSession()
        return session

    async def close(self):
        session = self._session
        if session is not None:
            await session.close()


class AIOHttpMixin:
    """
    Shared machinery for aiohttp-based fetchers.

    The fetcher owns a :class:`FetchTaskManager` that runs shared fetches in
    their own tasks, so cancelling one caller cannot cancel the network I/O
    that other callers are still waiting on.
    """

    def __init__(
        self,
        session: Union[aiohttp.ClientSession, LazySession],
        user_agent=None,
        per_request_timeout=10,
    ):
        self._session = session
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self.per_request_timeout = per_request_timeout
        self._fetch_manager = FetchTaskManager()
        super().__init__()

    async def get_session(self) -> aiohttp.ClientSession:
        session = self._session
        if isinstance(session, LazySession):
            return await session.get_session()
        else:
            return session

    def get_results(self):
        return self._fetch_manager.get_results()

    def get_results_for_tag(self, tag):
        return self._fetch_manager.get_result_for_tag(tag)

    def _iter_results(self):
        return self._fetch_manager.iter_results()

    async def _post_fetch_task(self, tag, async_fun):
        return await self._fetch_manager.fetch(tag, async_fun)

    async def aclose(self):
        """
        Terminate all pending fetches owned by this fetcher.

        After this returns, the fetcher refuses to start new fetches and any
        callers still waiting are released with a :class:`RuntimeError`.
        Idempotent.
        """
        await self._fetch_manager.aclose()
