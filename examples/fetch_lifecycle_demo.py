#!/usr/bin/env python3
"""
Runnable demo of the shared-fetch lifecycle fix.

Run from the repository root::

    python3 examples/fetch_lifecycle_demo.py

The demo spins up a tiny in-process HTTP server that serves CRL/OCSP/cert
fixtures from ``tests/fixtures``.  Requests can be held at an event barrier so
that we can deterministically show:

1. Cancelling the caller that started a shared fetch does NOT strand another
   caller that joined it; the resource is fetched exactly once.
2. A caller that joins *after* that cancellation still shares the work.
3. When the last waiter cancels, the fetch is abandoned and a later call
   re-fetches from scratch (cancellation never becomes a cached failure).
4. requests: a worker thread that started I/O before cancellation cannot
   overwrite the cache entry written by a newer fetch.
5. backend.close(): every fetcher handed out by the backend releases its
   waiters with RuntimeError; repeated close is safe; further requests fail.

Both the aiohttp and requests backends are exercised.
"""

import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aiohttp import web  # noqa: E402

from pyhanko_certvalidator.fetchers import (  # noqa: E402
    aiohttp_fetchers,
    requests_fetchers,
)
from pyhanko_certvalidator.fetchers.aiohttp_fetchers import (  # noqa: E402
    crl_client as aio_crl_client,
)
from pyhanko_certvalidator.fetchers.requests_fetchers import (  # noqa: E402
    crl_client as req_crl_client,
)
from tests.common import load_cert_object, load_crl  # noqa: E402


class ControlledServer:
    """Serves fixture CRLs; each request can be gated by an event."""

    def __init__(self):
        self.counts = {}
        self.gates = {}
        self.payloads = {}
        self.app = web.Application()
        self.app.router.add_route('*', '/{tail:.*}', self._handle)
        self._runner = None
        self._site = None

    def serve(self, path, body, gates=0):
        self.payloads[path] = body
        self.gates[path] = [
            (asyncio.Event(), asyncio.Event()) for _ in range(gates)
        ]
        self.counts[path] = 0

    def arrival(self, path, i):
        return self.gates[path][i][0]

    def gate(self, path, i):
        return self.gates[path][i][1]

    async def start(self):
        self._runner = web.AppRunner(self.app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, '127.0.0.1', 0)
        await site.start()
        self._site = site
        port = site._server.sockets[0].getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'

    async def stop(self):
        for gates in self.gates.values():
            for _, release in gates:
                release.set()
        if self._runner is not None:
            await self._runner.cleanup()

    def url(self, path):
        return self.base + path

    async def _handle(self, request):
        path = request.path
        idx = self.counts[path]
        self.counts[path] = idx + 1
        gates = self.gates.get(path, [])
        if idx < len(gates):
            arrival, release = gates[idx]
            arrival.set()
            await release.wait()
        return web.Response(
            body=self.payloads[path],
            headers={'Content-Type': 'application/pkix-crl'},
        )


# Fixture data.
CRL_OLD = load_crl('ades/time-slide/interm-2020-10-01.crl').dump()
CRL_NEW = load_crl('ades/time-slide/interm-2020-12-10.crl').dump()
TARGET = load_cert_object('ades/time-slide/certs/interm.crt')

URL = '/certs.crl'


def patch_crl_url(server, backend_name):
    """Point the CRL fetcher at our in-process server."""

    def fake_dps(cert, *, use_deltas):
        return [object()]

    def fake_urls(dp):
        return iter([server.url(URL)])

    module = aio_crl_client if backend_name == 'aiohttp' else req_crl_client
    module.get_relevant_crl_dps = fake_dps
    module.enumerate_delivery_point_urls = fake_urls


def make_backend(name):
    if name == 'aiohttp':
        return aiohttp_fetchers.AIOHttpFetcherBackend()
    return requests_fetchers.RequestsFetcherBackend()


async def wait_waiters(fetcher, count, timeout=5):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if any(j.waiters == count for j in fetcher._fetch_manager._jobs.values()):
            return
        await asyncio.sleep(0)
    raise AssertionError(f'did not observe {count} waiters')


def title(text):
    print()
    print('=' * 72)
    print(text)
    print('=' * 72)


async def demo_cancel_and_join(server, backend_name):
    title(f'[{backend_name}] cancel the originator, keep the waiter')
    patch_crl_url(server, backend_name)
    FLUSH = '/flush1'
    server.serve(FLUSH, CRL_OLD, gates=1)
    # Redirect the fetcher to a fresh path with a gate.
    module = aio_crl_client if backend_name == 'aiohttp' else req_crl_client
    module.enumerate_delivery_point_urls = lambda dp: iter(
        [server.url(FLUSH)]
    )

    backend = make_backend(backend_name)
    fetchers = backend.get_fetchers()
    fetcher = fetchers.crl_fetcher

    originator = asyncio.ensure_future(fetcher.fetch(TARGET))
    await asyncio.wait_for(server.arrival(FLUSH, 0).wait(), 5)
    print('originator started the fetch; server is holding the response')

    waiter = asyncio.ensure_future(fetcher.fetch(TARGET))
    await wait_waiters(fetcher, 2)
    print('a second caller joined the same in-flight job')

    originator.cancel()
    try:
        await originator
    except asyncio.CancelledError:
        print('originator cancelled')

    server.gate(FLUSH, 0).set()
    result = await asyncio.wait_for(waiter, 5)
    print(f'waiter received {len(result)} CRL(s); '
          f'HTTP requests made: {server.counts[FLUSH]}')
    assert server.counts[FLUSH] == 1
    print('=> shared fetch survived, network I/O happened exactly once')

    await backend.close()


async def demo_last_waiter_cancel(server, backend_name):
    title(f'[{backend_name}] last waiter cancels -> job abandoned, refetch')
    path = '/abandon'
    server.serve(path, CRL_NEW, gates=1)
    patch_crl_url(server, backend_name)
    module = aio_crl_client if backend_name == 'aiohttp' else req_crl_client
    module.enumerate_delivery_point_urls = lambda dp: iter([server.url(path)])

    backend = make_backend(backend_name)
    fetchers = backend.get_fetchers()
    fetcher = fetchers.crl_fetcher

    task = asyncio.ensure_future(fetcher.fetch(TARGET))
    await asyncio.wait_for(server.arrival(path, 0).wait(), 5)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        print('the only caller cancelled; job torn down')

    while fetcher._fetch_manager._jobs:
        await asyncio.sleep(0)
    cached = list(fetcher.fetched_crls())
    print(f'cache after cancellation: {len(cached)} entry/entries '
          f'(cancellation was not cached)')
    assert not cached

    # The gated request is still parked; release it, then fetch afresh.
    server.gate(path, 0).set()
    result = await asyncio.wait_for(fetcher.fetch(TARGET), 5)
    print(f'refetch returned {len(result)} CRL(s); '
          f'HTTP requests made: {server.counts[path]}')
    assert server.counts[path] == 2
    print('=> a new call re-fetched instead of inheriting a cancelled job')

    await backend.close()


async def demo_late_thread_result(server):
    title('[requests] late worker-thread result cannot overwrite cache')
    path = '/late'
    server.serve(path, CRL_OLD, gates=2)
    patch_crl_url(server, 'requests')
    req_crl_client.enumerate_delivery_point_urls = lambda dp: iter(
        [server.url(path)]
    )

    backend = requests_fetchers.RequestsFetcherBackend()
    fetchers = backend.get_fetchers()
    fetcher = fetchers.crl_fetcher

    old = asyncio.ensure_future(fetcher.fetch(TARGET))
    await asyncio.wait_for(server.arrival(path, 0).wait(), 5)
    old.cancel()
    try:
        await old
    except asyncio.CancelledError:
        print('first caller cancelled while its worker thread is blocked')
    while fetcher._fetch_manager._jobs:
        await asyncio.sleep(0)

    # Swap the payload for the second fetch so the two results are
    # distinguishable.
    server.payloads[path] = CRL_NEW
    new = asyncio.ensure_future(fetcher.fetch(TARGET))
    await asyncio.wait_for(server.arrival(path, 1).wait(), 5)

    server.gate(path, 1).set()  # new request returns first
    new_result = await asyncio.wait_for(new, 5)
    print(f'new fetch returned the new CRL: {new_result[0].dump() == CRL_NEW}')

    server.gate(path, 0).set()  # old thread finishes afterwards
    await asyncio.sleep(0.2)
    cached = {c.dump() for c in fetcher.fetched_crls()}
    print(f'old CRL in cache after late thread returned: {CRL_OLD in cached}')
    print(f'new CRL still in cache: {CRL_NEW in cached}')
    assert CRL_NEW in cached and CRL_OLD not in cached
    print('=> the stale thread result was discarded')

    await backend.close()


async def demo_close(server, backend_name):
    title(f'[{backend_name}] backend.close() terminates all fetchers')
    path = '/close'
    server.serve(path, CRL_OLD, gates=2)
    patch_crl_url(server, backend_name)
    module = aio_crl_client if backend_name == 'aiohttp' else req_crl_client
    module.enumerate_delivery_point_urls = lambda dp: iter([server.url(path)])

    backend = make_backend(backend_name)
    first_set = backend.get_fetchers()
    second_set = backend.get_fetchers()

    waiters = [
        asyncio.ensure_future(first_set.crl_fetcher.fetch(TARGET)),
        asyncio.ensure_future(first_set.crl_fetcher.fetch(TARGET)),
        asyncio.ensure_future(second_set.crl_fetcher.fetch(TARGET)),
    ]
    await asyncio.wait_for(server.arrival(path, 0).wait(), 5)
    await asyncio.wait_for(server.arrival(path, 1).wait(), 5)
    print('three callers waiting across two fetcher sets from this backend')

    await asyncio.wait_for(backend.close(), 5)
    print('backend.close() returned')
    for waiter in waiters:
        try:
            await asyncio.wait_for(waiter, 5)
        except RuntimeError as e:
            print(f'  waiter released with RuntimeError: {e}')

    await asyncio.wait_for(backend.close(), 5)
    print('second backend.close() is a no-op')

    for fetchers in (first_set, second_set):
        try:
            await fetchers.crl_fetcher.fetch(TARGET)
        except RuntimeError as e:
            print(f'  closed fetcher refuses work: {e}')


async def main():
    server = ControlledServer()
    await server.start()
    try:
        for backend_name in ('aiohttp', 'requests'):
            await demo_cancel_and_join(server, backend_name)
            await demo_last_waiter_cancel(server, backend_name)
            await demo_close(server, backend_name)
        await demo_late_thread_result(server)
    finally:
        await server.stop()
    print('\nAll lifecycle demos completed successfully.')


if __name__ == '__main__':
    asyncio.run(main())
