from typing import Awaitable

import requests

from pyhanko_certvalidator._asyncio_compat import to_thread_detachable

from ..api import DEFAULT_USER_AGENT
from ..common_utils import FetchTaskManager

__all__ = ['RequestsFetcherMixin']


class RequestsFetcherMixin:
    """
    Shared machinery for requests-based fetchers.

    Requests I/O runs in worker threads.  Cancelling a caller does not stop a
    thread that has already started, but the fetch itself runs in a dedicated
    asyncio task: if every caller goes away the job is abandoned, and any late
    result from the worker thread is discarded rather than written to the
    cache (:class:`FetchTaskManager` enforces this).
    """

    def __init__(self, user_agent=None, per_request_timeout=10):
        self.user_agent = user_agent or DEFAULT_USER_AGENT
        self.per_request_timeout = per_request_timeout
        self._fetch_manager = FetchTaskManager()

    def get_results(self):
        return self._fetch_manager.get_results()

    def get_results_for_tag(self, tag):
        return self._fetch_manager.get_result_for_tag(tag)

    def _iter_results(self):
        return self._fetch_manager.iter_results()

    async def _perform_fetch(self, tag, fetch_fun):
        return await self._fetch_manager.fetch(tag, fetch_fun)

    async def aclose(self):
        """
        Terminate all pending fetches owned by this fetcher.

        Worker threads that are already running cannot be interrupted, but
        their results are discarded and no new fetch may be started.  Any
        callers still waiting are released with a :class:`RuntimeError`.
        Idempotent.
        """
        await self._fetch_manager.aclose()

    def _get(
        self, url, *, acceptable_content_types
    ) -> Awaitable[requests.Response]:
        def task():
            headers = {
                'Accept': ','.join(acceptable_content_types),
                'User-Agent': self.user_agent,
            }
            response = requests.get(
                url=url, timeout=self.per_request_timeout, headers=headers
            )
            if response.status_code != 200:
                raise requests.RequestException(
                    f"status code {response.status_code}"
                )
            return response

        return to_thread_detachable(task)

    def _post(
        self, url, data, *, content_type, acceptable_content_types
    ) -> Awaitable[requests.Response]:
        def task():
            headers = {
                'Accept': ','.join(acceptable_content_types),
                'User-Agent': self.user_agent,
                'Content-Type': content_type,
            }
            response = requests.post(
                url=url,
                timeout=self.per_request_timeout,
                headers=headers,
                data=data,
            )
            if response.status_code != 200:
                raise requests.RequestException(
                    f"status code {response.status_code}"
                )
            return response

        return to_thread_detachable(task)
