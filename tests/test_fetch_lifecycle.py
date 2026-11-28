"""
Tests for the lifecycle of shared fetch jobs in the fetcher backends.

We exercise the public ``cert_fetcher``/``crl_fetcher``/``ocsp_fetcher``
interfaces against an in-process, controllable HTTP server serving data taken
from ``tests/fixtures``.  This lets us hold responses at explicit event
barriers, so the interleavings (join while running, cancel the originator,
join after cancellation, late thread results, ...) are deterministic.
"""

import asyncio
from collections import defaultdict

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from asn1crypto import ocsp, x509

from pyhanko_certvalidator.authority import CertTrustAnchor
from pyhanko_certvalidator.fetchers import (
    aiohttp_fetchers,
    requests_fetchers,
)
from pyhanko_certvalidator.fetchers.aiohttp_fetchers import (
    cert_fetch_client as aio_cert_client,
    crl_client as aio_crl_client,
    ocsp_client as aio_ocsp_client,
)
from pyhanko_certvalidator.fetchers.requests_fetchers import (
    cert_fetch_client as req_cert_client,
    crl_client as req_crl_client,
    ocsp_client as req_ocsp_client,
)

from .common import load_cert_object, load_crl, load_ocsp_response

# Fixture data used across the three fetch APIs.
_CERT = load_cert_object('digicert-root-g5.crt')
_CERT_TARGET = load_cert_object('digicert-g5-ecc-sha384-2021-ca1.crt')
_CRL_A = load_crl('ades/time-slide/interm-2020-10-01.crl')
_CRL_B = load_crl('ades/time-slide/interm-2020-12-10.crl')
_CRL_TARGET = load_cert_object('ades/time-slide/certs/interm.crt')
_OCSP_TARGET = load_cert_object('ades/time-slide/certs/alice.crt')
_OCSP_AUTHORITY = CertTrustAnchor(
    load_cert_object('ades/time-slide/certs/interm.crt')
).authority
_OCSP_RESPONSE = load_ocsp_response(
    'multitasking-ocsp/ocsp-resp-alice.der'
)

CERTS = 'aiohttp', 'requests'
KINDS = 'cert', 'crl', 'ocsp'


def _response_spec(kind, variant=0):
    if kind == 'cert':
        return 200, {'Content-Type': 'application/pkix-cert'}, _CERT.dump()
    elif kind == 'crl':
        crl_obj = _CRL_B if variant else _CRL_A
        return 200, {'Content-Type': 'application/pkix-crl'}, crl_obj.dump()
    else:
        return (
            200,
            {'Content-Type': 'application/ocsp-response'},
            _OCSP_RESPONSE.dump(),
        )


class GatePlan:
    """
    Per-path control over the in-process server.

    ``expect`` arms a number of arrivals.  The handler signals
    ``arrivals[i]`` when the i-th request comes in, then blocks on
    ``releases[i]`` before writing a response.  This is the event barrier
    used to order cancellations and late responses.
    """

    def __init__(self):
        self.arrivals = []
        self.releases = []
        self.payloads = []

    def expect(self, n=1):
        for _ in range(n):
            self.arrivals.append(asyncio.Event())
            self.releases.append(asyncio.Event())
        return self

    def release(self, i):
        self.releases[i].set()

    def set_payloads(self, *specs):
        self.payloads = list(specs)
        return self

    async def wait_arrival(self, i, timeout=5):
        await asyncio.wait_for(self.arrivals[i].wait(), timeout)


class ControlledServer:
    def __init__(self):
        self.counts = defaultdict(int)
        self.plans = {}
        self.defaults = {}
        self.app = web.Application()
        self.app.router.add_route('*', '/{tail:.*}', self._handle)
        self._runner = None
        self._site = None

    def plan(self, path):
        plan = GatePlan()
        self.plans[path] = plan
        return plan

    def serve(self, path, spec):
        self.defaults[path] = spec

    async def start(self):
        self._runner = web.AppRunner(self.app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, '127.0.0.1', 0)
        await self._site.start()
        port = self._site._server.sockets[0].getsockname()[1]
        self.base = f'http://127.0.0.1:{port}'

    async def stop(self):
        # Release any gates still held by a handler so that cleanup can't
        # block on a request nobody is going to gate anymore.
        for plan in self.plans.values():
            for release in plan.releases:
                release.set()
        if self._runner is not None:
            await self._runner.cleanup()

    def url(self, path):
        return self.base + path

    async def _handle(self, request):
        path = request.path
        idx = self.counts[path]
        self.counts[path] += 1
        plan = self.plans.get(path)
        if plan is not None and idx < len(plan.arrivals):
            plan.arrivals[idx].set()
        if plan is not None and idx < len(plan.releases):
            await plan.releases[idx].wait()
        if plan is not None and plan.payloads:
            spec = plan.payloads[min(idx, len(plan.payloads) - 1)]
        elif path in self.defaults:
            spec = self.defaults[path]
        else:  # pragma: nocover
            return web.Response(status=404)
        status, headers, body = spec
        if status != 200:
            return web.Response(status=status)
        return web.Response(body=body, headers=headers)


@pytest_asyncio.fixture
async def server():
    srv = ControlledServer()
    await srv.start()
    try:
        yield srv
    finally:
        await srv.stop()


def _make_backend(backend_name, **kwargs):
    if backend_name == 'aiohttp':
        return aiohttp_fetchers.AIOHttpFetcherBackend(**kwargs)
    else:
        return requests_fetchers.RequestsFetcherBackend(**kwargs)


def _fetcher_for(fetchers, kind):
    return {
        'cert': fetchers.cert_fetcher,
        'crl': fetchers.crl_fetcher,
        'ocsp': fetchers.ocsp_fetcher,
    }[kind]


def _patch_urls(monkeypatch, backend_name, kind, url):
    prefix = 'aio' if backend_name == 'aiohttp' else 'req'
    modules = {
        ('cert', 'aio'): aio_cert_client,
        ('cert', 'req'): req_cert_client,
        ('crl', 'aio'): aio_crl_client,
        ('crl', 'req'): req_crl_client,
        ('ocsp', 'aio'): aio_ocsp_client,
        ('ocsp', 'req'): req_ocsp_client,
    }
    module = modules[(kind, prefix)]
    if kind == 'cert':
        monkeypatch.setattr(
            module, 'gather_aia_issuer_urls', lambda cert: iter([url])
        )
    elif kind == 'crl':
        monkeypatch.setattr(
            module,
            'get_relevant_crl_dps',
            lambda cert, *, use_deltas: [object()],
        )
        monkeypatch.setattr(
            module, 'enumerate_delivery_point_urls', lambda dp: iter([url])
        )
    else:
        monkeypatch.setattr(module, 'get_ocsp_urls', lambda cert: [url])


_CERT_PATH = '/issuer.der'
_CRL_PATH = '/certs.crl'
_OCSP_PATH = '/ocsp'


def _path_for(kind):
    return {'cert': _CERT_PATH, 'crl': _CRL_PATH, 'ocsp': _OCSP_PATH}[kind]


async def _do_fetch(fetchers, kind):
    if kind == 'cert':
        return [
            cert
            async for cert in fetchers.cert_fetcher.fetch_cert_issuers(
                _CERT_TARGET
            )
        ]
    elif kind == 'crl':
        return await fetchers.crl_fetcher.fetch(_CRL_TARGET)
    else:
        # The fixture OCSP response carries a nonce from a different request;
        # nonce checking is irrelevant to the lifecycle behaviour under test.
        fetcher = fetchers.ocsp_fetcher
        if hasattr(fetcher, 'request_nonces'):
            fetcher.request_nonces = False
        return await fetcher.fetch(_OCSP_TARGET, _OCSP_AUTHORITY)


def _dump_result(kind, result):
    if kind == 'cert':
        return [c.dump() for c in result]
    elif kind == 'crl':
        return [c.dump() for c in result]
    else:
        return result.dump()


def _expected_dump(kind, variant=0):
    if kind == 'cert':
        return [_CERT.dump()]
    elif kind == 'crl':
        return [_response_spec(kind, variant)[2]]
    else:
        return _OCSP_RESPONSE.dump()


def _expected_cached_dump(kind, variant=0):
    if kind == 'ocsp':
        return _OCSP_RESPONSE.dump()
    return _response_spec(kind, variant)[2]


def _cached_results(fetcher, kind):
    if kind == 'cert':
        return {c.dump() for c in fetcher.fetched_certs()}
    elif kind == 'crl':
        return {c.dump() for c in fetcher.fetched_crls()}
    else:
        return {r.dump() for r in fetcher.fetched_responses()}


async def _wait_for_waiters(fetcher, count, timeout=5):
    """
    Wait until the fetcher's shared job has exactly ``count`` waiters.

    This is a barrier on the manager's bookkeeping, used to make sure a late
    caller has actually joined the in-flight job before we cancel the
    originator.
    """
    manager = fetcher._fetch_manager
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if any(job.waiters == count for job in manager._jobs.values()):
            return
        await asyncio.sleep(0)
    raise AssertionError(f"never observed {count} waiters on the fetch job")


async def _wait_no_jobs(fetcher, timeout=5):
    manager = fetcher._fetch_manager
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if not manager._jobs:
            return
        await asyncio.sleep(0)
    raise AssertionError("fetch job bookkeeping was not cleared")


@pytest.mark.asyncio
@pytest.mark.parametrize('backend_name', CERTS)
@pytest.mark.parametrize('kind', KINDS)
async def test_cancel_originator_does_not_strand_waiter(
    server, monkeypatch, backend_name, kind
):
    path = _path_for(kind)
    plan = server.plan(path).expect(1)
    plan.set_payloads(_response_spec(kind))
    _patch_urls(monkeypatch, backend_name, kind, server.url(path))

    backend = _make_backend(backend_name)
    try:
        fetchers = backend.get_fetchers()
        fetcher = _fetcher_for(fetchers, kind)

        originator = asyncio.ensure_future(_do_fetch(fetchers, kind))
        await plan.wait_arrival(0)

        waiter = asyncio.ensure_future(_do_fetch(fetchers, kind))
        await _wait_for_waiters(fetcher, 2)

        originator.cancel()
        with pytest.raises(asyncio.CancelledError):
            await originator

        # The waiter keeps the job alive; exactly one request was made.
        plan.release(0)
        result = await asyncio.wait_for(waiter, 5)
        assert _dump_result(kind, result) == _expected_dump(kind)
        assert server.counts[path] == 1

        # The result of the shared job is published to the cache.
        assert _expected_cached_dump(kind) in _cached_results(fetcher, kind)
    finally:
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('backend_name', CERTS)
@pytest.mark.parametrize('kind', KINDS)
async def test_late_joiner_shares_running_job(
    server, monkeypatch, backend_name, kind
):
    path = _path_for(kind)
    plan = server.plan(path).expect(1)
    plan.set_payloads(_response_spec(kind))
    _patch_urls(monkeypatch, backend_name, kind, server.url(path))

    backend = _make_backend(backend_name)
    try:
        fetchers = backend.get_fetchers()
        fetcher = _fetcher_for(fetchers, kind)

        originator = asyncio.ensure_future(_do_fetch(fetchers, kind))
        await plan.wait_arrival(0)

        # Someone is already waiting when the originator is cancelled...
        survivor = asyncio.ensure_future(_do_fetch(fetchers, kind))
        await _wait_for_waiters(fetcher, 2)
        originator.cancel()
        with pytest.raises(asyncio.CancelledError):
            await originator

        # ...and a caller joining *after* the cancellation must also share
        # the still-running job.
        late = asyncio.ensure_future(_do_fetch(fetchers, kind))
        await _wait_for_waiters(fetcher, 2)

        plan.release(0)
        survivor_result = await asyncio.wait_for(survivor, 5)
        late_result = await asyncio.wait_for(late, 5)
        assert _dump_result(kind, survivor_result) == _expected_dump(kind)
        assert _dump_result(kind, late_result) == _expected_dump(kind)
        assert server.counts[path] == 1
    finally:
        for pending in ('originator', 'survivor', 'late'):
            task = locals().get(pending)
            if task is not None and not task.done():
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('backend_name', CERTS)
@pytest.mark.parametrize('kind', KINDS)
async def test_last_waiter_cancel_refetches(
    server, monkeypatch, backend_name, kind
):
    path = _path_for(kind)
    # Only the first request is gated; any later request responds at once.
    plan = server.plan(path).expect(1)
    plan.set_payloads(_response_spec(kind))
    _patch_urls(monkeypatch, backend_name, kind, server.url(path))

    backend = _make_backend(backend_name)
    old_task = None
    try:
        fetchers = backend.get_fetchers()
        fetcher = _fetcher_for(fetchers, kind)

        old_task = asyncio.ensure_future(_do_fetch(fetchers, kind))
        await plan.wait_arrival(0)

        old_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old_task
        old_task = None

        # Last waiter gone: the job is torn down and its bookkeeping cleared.
        await _wait_no_jobs(fetcher)

        # Cancellation must not be published as an ordinary cached failure.
        assert _cached_results(fetcher, kind) == set()

        result = await asyncio.wait_for(_do_fetch(fetchers, kind), 5)
        assert _dump_result(kind, result) == _expected_dump(kind)
        assert server.counts[path] == 2
        assert _expected_cached_dump(kind) in _cached_results(fetcher, kind)
    finally:
        if old_task is not None and not old_task.done():
            old_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await old_task
        await backend.close()


@pytest.mark.asyncio
async def test_requests_late_thread_result_isolated(
    server, monkeypatch
):
    """
    A requests worker that has already started cannot be interrupted.  Once
    all its waiters cancelled, its eventual result must not overwrite the
    cache entry produced by a newer fetch of the same resource.
    """
    path = _CRL_PATH
    plan = server.plan(path).expect(2)
    plan.set_payloads(_response_spec('crl', variant=0), _response_spec('crl', 1))
    _patch_urls(monkeypatch, 'requests', 'crl', server.url(path))

    backend = requests_fetchers.RequestsFetcherBackend()
    old_task = None
    try:
        fetchers = backend.get_fetchers()
        fetcher = fetchers.crl_fetcher

        old_task = asyncio.ensure_future(_do_fetch(fetchers, 'crl'))
        await plan.wait_arrival(0)

        # Cancel the only waiter: the job is abandoned, but the worker thread
        # is still blocked in the server.
        old_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await old_task
        old_task = None
        await _wait_no_jobs(fetcher)

        # A new fetch starts a fresh job and waits on the second gate.
        new_task = asyncio.ensure_future(_do_fetch(fetchers, 'crl'))
        await plan.wait_arrival(1)

        # New request returns first...
        plan.release(1)
        new_result = await asyncio.wait_for(new_task, 5)
        assert _dump_result('crl', new_result) == [_CRL_B.dump()]

        # ...then the stale worker thread finally returns.  Let it complete
        # and make sure it cannot clobber the newer cache entry.
        plan.release(0)
        await asyncio.sleep(0.1)

        again = await asyncio.wait_for(fetchers.crl_fetcher.fetch(_CRL_TARGET), 5)
        assert [c.dump() for c in again] == [_CRL_B.dump()]
        assert _CRL_B.dump() in _cached_results(fetcher, 'crl')
        assert _CRL_A.dump() not in _cached_results(fetcher, 'crl')
        assert server.counts[path] == 2
    finally:
        if old_task is not None and not old_task.done():
            old_task.cancel()
        await backend.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('backend_name', CERTS)
async def test_backend_close_releases_all_fetchers(
    server, monkeypatch, backend_name
):
    path = _CRL_PATH
    # Two separate fetcher sets -> two independent jobs/requests.
    plan = server.plan(path).expect(2)
    plan.set_payloads(_response_spec('crl'))
    _patch_urls(monkeypatch, backend_name, 'crl', server.url(path))

    backend = _make_backend(backend_name)
    fixtures = backend.get_fetchers()
    other_fixtures = backend.get_fetchers()

    first_waiter = asyncio.ensure_future(_do_fetch(fixtures, 'crl'))
    second_waiter = asyncio.ensure_future(_do_fetch(fixtures, 'crl'))
    other_waiter = asyncio.ensure_future(_do_fetch(other_fixtures, 'crl'))

    await plan.wait_arrival(0)
    await plan.wait_arrival(1)
    await _wait_for_waiters(fixtures.crl_fetcher, 2)

    try:
        # Closing must not wait for the (blocked) requests worker threads,
        # and it must release every pending waiter on every fetcher.
        await asyncio.wait_for(backend.close(), 5)

        for waiter in (first_waiter, second_waiter, other_waiter):
            with pytest.raises(RuntimeError, match='closed'):
                await asyncio.wait_for(waiter, 5)

        # Closing again is harmless.
        await asyncio.wait_for(backend.close(), 5)

        # Closed fetchers refuse to issue requests, including ones that were
        # handed out earlier.
        for fixtures_obj in (fixtures, other_fixtures):
            with pytest.raises(RuntimeError, match='closed'):
                await _do_fetch(fixtures_obj, 'crl')
        assert server.counts[path] == 2

        # No async fetch work remains from this backend.
        for fixtures_obj in (fixtures, other_fixtures):
            manager = fixtures_obj.crl_fetcher._fetch_manager
            assert not manager._jobs
            assert all(t.done() for t in manager._all_tasks)
    finally:
        plan.release(0)
        plan.release(1)
        for waiter in (first_waiter, second_waiter, other_waiter):
            if not waiter.done():
                waiter.cancel()
        await asyncio.sleep(0.1)


@pytest.mark.asyncio
async def test_aiohttp_close_leaves_external_session_usable(
    server, monkeypatch
):
    path = _CRL_PATH
    plan = server.plan(path)
    plan.set_payloads(_response_spec('crl'))
    _patch_urls(monkeypatch, 'aiohttp', 'crl', server.url(path))

    external_session = aiohttp.ClientSession()
    backend = aiohttp_fetchers.AIOHttpFetcherBackend(
        session=external_session
    )
    try:
        fetchers = backend.get_fetchers()
        result = await _do_fetch(fetchers, 'crl')
        assert [c.dump() for c in result] == [_CRL_A.dump()]

        await backend.close()
        assert not external_session.closed

        # The caller-owned session still works after the backend is closed.
        async with external_session.get(server.url(path)) as resp:
            assert resp.status == 200
    finally:
        await backend.close()
        await external_session.close()


@pytest.mark.asyncio
async def test_aiohttp_close_uses_lazy_session_and_leaves_no_tasks(
    server, monkeypatch
):
    path = _CRL_PATH
    # Request 0 is gated so that close has something in flight to terminate;
    # request 1 (the post-close control fetch) responds immediately.
    plan = server.plan(path).expect(1)
    plan.set_payloads(_response_spec('crl'))
    _patch_urls(monkeypatch, 'aiohttp', 'crl', server.url(path))

    backend = aiohttp_fetchers.AIOHttpFetcherBackend()
    fetchers = backend.get_fetchers()
    waiter = asyncio.ensure_future(_do_fetch(fetchers, 'crl'))
    await plan.wait_arrival(0)

    before = {t for t in asyncio.all_tasks() if not t.done()}
    await asyncio.wait_for(backend.close(), 5)

    with pytest.raises(RuntimeError, match='closed'):
        await waiter

    # The backend created a session lazily and closed it on the way out.
    lazy_session = backend.session
    assert isinstance(lazy_session, type(aiohttp_fetchers.LazySession()))
    assert lazy_session._session is not None
    assert lazy_session._session.closed

    # No task created by this backend's shared fetch machinery survives.
    leftovers = [
        t
        for t in asyncio.all_tasks()
        if not t.done()
        and t not in before
        and '_run_job' in getattr(t.get_coro(), '__qualname__', '')
    ]
    assert not leftovers
    manager = fetchers.crl_fetcher._fetch_manager
    assert not manager._jobs
    assert all(t.done() for t in manager._all_tasks)


@pytest.mark.asyncio
@pytest.mark.parametrize('backend_name', CERTS)
@pytest.mark.parametrize('kind', KINDS)
async def test_uncancelled_success_and_error_are_cached(
    server, monkeypatch, backend_name, kind
):
    path = _path_for(kind)
    plan = server.plan(path)
    plan.set_payloads(_response_spec(kind))
    _patch_urls(monkeypatch, backend_name, kind, server.url(path))

    backend = _make_backend(backend_name)
    try:
        fetchers = backend.get_fetchers()
        fetcher = _fetcher_for(fetchers, kind)

        first = await _do_fetch(fetchers, kind)
        second = await _do_fetch(fetchers, kind)
        assert _dump_result(kind, first) == _expected_dump(kind)
        assert _dump_result(kind, second) == _expected_dump(kind)
        assert server.counts[path] == 1
        assert _expected_cached_dump(kind) in _cached_results(fetcher, kind)

        # Now make the server fail.  Use a fresh fetcher set so that the
        # per-certificate caches above don't short-circuit the fetch.
        fail_fetchers = backend.get_fetchers()
        fail_path = path + '.fail'
        fail_plan = server.plan(fail_path)
        fail_plan.set_payloads((500, {}, b''))
        _patch_urls(monkeypatch, backend_name, kind, server.url(fail_path))

        async def run_failing_fetch():
            return await _do_fetch(fail_fetchers, kind)

        if kind == 'cert':
            # Certificate fetching swallows per-URL failures and yields
            # nothing; the error is still cached per underlying job.
            assert await run_failing_fetch() == []
            assert await run_failing_fetch() == []
        else:
            with pytest.raises(Exception):
                await run_failing_fetch()
            with pytest.raises(Exception):
                await run_failing_fetch()
        assert server.counts[fail_path] == 1
    finally:
        await backend.close()
