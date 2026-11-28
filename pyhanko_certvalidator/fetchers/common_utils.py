"""
Internal backend-agnostic utilities to help process fetched certificates, CRLs
and OCSP responses.
"""

import asyncio
import logging
import os
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    Optional,
    TypeVar,
    Union,
)

from asn1crypto import algos, cms, core, ocsp, pem, x509
from asn1crypto.x509 import DistributionPoint

from .. import errors
from ..authority import Authority
from ..util import get_ac_extension_value

__all__ = [
    'unpack_cert_content',
    'format_ocsp_request',
    'process_ocsp_response_data',
    'FetchTaskManager',
    'crl_job_results_as_completed',
    'ocsp_job_get_earliest',
    'complete_certificate_fetch_jobs',
    'gather_aia_issuer_urls',
    'ACCEPTABLE_STRICT_CERT_CONTENT_TYPES',
    'ACCEPTABLE_CERT_PEM_ALIASES',
    'ACCEPTABLE_PKCS7_DER_ALIASES',
    'ACCEPTABLE_CERT_DER_ALIASES',
]

logger = logging.getLogger(__name__)


ACCEPTABLE_STRICT_CERT_CONTENT_TYPES = frozenset(
    [
        'application/pkix-cert',
        'application/pkcs7-mime',
        'application/x-x509-ca-cert',
        'application/x-pkcs7-certificates',
    ]
)

ACCEPTABLE_CERT_PEM_ALIASES = frozenset(
    [
        'application/x-pem-file',
        'text/plain',
        'application/octet-stream',
        'binary/octet-stream',
    ]
)

ACCEPTABLE_CERT_DER_ALIASES = frozenset(
    [
        'application/pkix-cert',
        'application/x-x509-ca-cert',
        'application/octet-stream',
        'binary/octet-stream',
    ]
)


ACCEPTABLE_PKCS7_DER_ALIASES = frozenset(
    [
        'application/pkcs7-mime',
        'application/x-pkcs7-certificates',
        'binary/octet-stream',
    ]
)


def unpack_cert_content(
    response_data: bytes,
    content_type: Optional[str],
    url: str,
    permit_pem: bool,
):
    is_pem = pem.detect(response_data)
    if (
        content_type is None or content_type in ACCEPTABLE_CERT_DER_ALIASES
    ) and not is_pem:
        # sometimes we get DER over octet-stream
        if content_type is None:
            logger.warning(
                f"Response to certificate fetch request to {url} did not "
                f"include a content type, verifying it's sequence length to "
                f"check if it is a certificate or pkcs7."
            )
        der_sequence_length = len(core.Sequence.load(response_data))
        if der_sequence_length == 2:
            yield from _unpack_der_pkcs7(response_data, url)
        elif der_sequence_length == 3:
            yield x509.Certificate.load(response_data)
    elif (content_type in ACCEPTABLE_PKCS7_DER_ALIASES) and not is_pem:
        yield from _unpack_der_pkcs7(response_data, url)
    elif permit_pem and is_pem:
        # technically, PEM is not allowed here, but of course some people don't
        # bother following the rules
        for type_name, _, data in pem.unarmor(response_data, multiple=True):
            if type_name == 'PKCS7':
                yield from _unpack_der_pkcs7(data, url)
            else:
                yield x509.Certificate.load(data)
    else:  # pragma: nocover
        raise ValueError(
            f"Failed to extract certs from {content_type} payload. "
            f"Source URL: {url}."
        )


def _unpack_der_pkcs7(pkcs7_data: bytes, pkcs7_url: str):
    content_info: cms.ContentInfo = cms.ContentInfo.load(pkcs7_data)
    cms_ct = content_info['content_type'].native
    if cms_ct != 'signed_data':
        raise ValueError(
            "Expected CMS SignedData when extracting certs from "
            "application/pkcs7-mime payload, but content type was "
            f"'{cms_ct}'. Source URL: {pkcs7_url}."
        )
    signed_data = content_info['content']
    if isinstance(signed_data['certificates'], cms.CertificateSet):
        for cert_choice in signed_data['certificates']:
            if cert_choice.name == 'certificate':
                yield cert_choice.chosen


def get_certid(
    cert: Union[x509.Certificate, cms.AttributeCertificateV2],
    authority: Authority,
    *,
    certid_hash_algo,
) -> ocsp.CertId:
    if isinstance(cert, x509.Certificate):
        serial_number = cert.serial_number
    else:
        serial_number = cert['ac_info']['serial_number'].native

    iss_name_hash = getattr(authority.name, certid_hash_algo)
    cert_id = ocsp.CertId(
        {
            'hash_algorithm': algos.DigestAlgorithm(
                {'algorithm': certid_hash_algo}
            ),
            'issuer_name_hash': iss_name_hash,
            'issuer_key_hash': getattr(authority.public_key, certid_hash_algo),
            'serial_number': serial_number,
        }
    )
    return cert_id


def format_ocsp_request(
    cert: x509.Certificate,
    authority: Authority,
    *,
    certid_hash_algo: str,
    request_nonces: bool,
):
    cert_id = get_certid(cert, authority, certid_hash_algo=certid_hash_algo)

    request = ocsp.Request(
        {
            'req_cert': cert_id,
        }
    )
    tbs_request = ocsp.TBSRequest(
        {
            'request_list': ocsp.Requests([request]),
        }
    )

    if request_nonces:
        nonce_extension = ocsp.TBSRequestExtension(
            {
                'extn_id': 'nonce',
                'critical': False,
                'extn_value': core.OctetString(os.urandom(16)),
            }
        )
        tbs_request['request_extensions'] = ocsp.TBSRequestExtensions(
            [nonce_extension]
        )

    return ocsp.OCSPRequest({'tbs_request': tbs_request})


def process_ocsp_response_data(
    response_data: bytes, *, ocsp_request: ocsp.OCSPRequest, ocsp_url: str
):
    try:
        ocsp_response = ocsp.OCSPResponse.load(response_data)
    except ValueError:
        raise errors.OCSPFetchError('Failed to parse response from OCSP server')
    status = ocsp_response['response_status'].native
    if status != 'successful':
        raise errors.OCSPValidationError(
            'OCSP server at %s returned an error. Status was \'%s\'.'
            % (ocsp_url, status)
        )

    request_nonce = ocsp_request.nonce_value
    if request_nonce:
        response_nonce = ocsp_response.nonce_value
        # if the response did not contain the nonce extension, there's no
        # point in trying to enforce it, that's the CA's problem.
        #  (I suppose we could give callers the option to mark the nonce
        #  extension as critical in the request, but that's discouraged by the
        #  specification)
        if response_nonce and (request_nonce.native != response_nonce.native):
            raise errors.OCSPValidationError(
                'Unable to verify OCSP response since the request and '
                'response nonces do not match'
            )
    return ocsp_response


T = TypeVar('T')
R = TypeVar('R')


class _FetchJob:
    """
    Internal bookkeeping for a single in-flight shared fetch operation.

    A job is created by the first caller that wants to fetch a given tag, and
    is owned by the :class:`FetchTaskManager`, *not* by that caller.  This is
    essential: the actual fetch runs in a separate task, so cancelling one
    waiter cannot cancel work that other waiters are still interested in.
    """

    __slots__ = (
        'tag',
        'task',
        'event',
        'waiters',
        'active',
        'finished',
        'result',
        'error',
    )

    def __init__(self, tag):
        self.tag = tag
        self.task: Optional[asyncio.Task] = None
        self.event = asyncio.Event()
        # Number of callers currently waiting for this job.  The job is
        # abandoned as soon as this drops to zero before completion.
        self.waiters = 0
        self.active = True
        # True iff the fetch coroutine ran to completion (successfully or with
        # a regular exception).  Cancelled/abandoned jobs stay False.
        self.finished = False
        self.result: Any = None
        # Set only when the job is terminated by a manager close.
        self.error: Optional[BaseException] = None


class FetchTaskManager:
    """
    Coordinates shared fetch jobs and the result cache for a fetcher.

    Each fetcher instance owns one manager.  The manager enforces the
    following lifecycle invariants:

    * The actual fetcher coroutine is run in its own :class:`asyncio.Task`.
      Callers only subscribe to that task, so cancelling one caller does not
      cancel the underlying I/O while other callers are still waiting.
    * A caller that arrives after another caller was cancelled can join the
      still-running job, as long as at least one waiter remains.
    * When the last waiter disappears before the job finished, the job is
      abandoned: its task is cancelled and its bookkeeping is removed.  A
      later call for the same tag starts a fresh fetch.
    * Results (including ordinary fetch exceptions) are cached only when the
      job completes normally.  Cancellation and abandonment never publish
      anything to the cache, so cancelled work can't show up in cache
      enumeration, and a late result from an abandoned job can never overwrite
      the result of a newer job for the same tag.
    * After :meth:`aclose`, all jobs are terminated, all waiters are released
      with :class:`RuntimeError`, and any new fetch raises
      :class:`RuntimeError` as well.
    """

    def __init__(self):
        self._results: Dict[Any, Any] = {}
        self._jobs: Dict[Any, _FetchJob] = {}
        # All producer tasks ever started by this manager.  Normally a task is
        # dropped once it is done; the set lets ``aclose`` also wait for
        # abandoned tasks that are still unwinding.
        self._all_tasks: set = set()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    def ensure_open(self):
        if self._closed:
            raise RuntimeError(
                "This fetcher has been closed; no further requests can be "
                "issued."
            )

    # -- cache accessors ---------------------------------------------------

    def get_results(self):
        # Note: a flat list rather than a set, since some fetched results
        # (e.g. the list of certificates returned for one URL) are not
        # hashable.
        return [
            v for v in self._results.values() if not isinstance(v, Exception)
        ]

    def get_result_for_tag(self, tag):
        result = self._results[tag]
        if isinstance(result, Exception):
            raise KeyError
        return result

    def iter_results(self):
        for k, v in self._results.items():
            if not isinstance(v, Exception):
                yield k, v

    # -- task lifecycle ----------------------------------------------------

    async def fetch(
        self,
        tag: T,
        async_fun: Callable[[], Awaitable[R]],
    ) -> R:
        self.ensure_open()

        try:
            logger.debug(
                f"Result for fetch job with tag {repr(tag)} was available "
                f"in cache."
            )
            return _return_or_raise(self._results[tag])
        except KeyError:
            pass

        job = self._jobs.get(tag)
        if job is None:
            logger.debug(f"Starting new fetch job with tag {repr(tag)}...")
            job = _FetchJob(tag)
            self._jobs[tag] = job
            job.task = asyncio.ensure_future(self._run_job(job, async_fun))
            self._all_tasks.add(job.task)
            job.task.add_done_callback(self._all_tasks.discard)
        else:
            logger.debug(
                f"Waiting for fetch job with tag {repr(tag)} to return..."
            )

        job.waiters += 1
        try:
            await job.event.wait()
        finally:
            job.waiters -= 1
            if job.waiters == 0 and not job.finished:
                # Nobody is interested in this job anymore.  Cancel it and
                # forget about it so that the next call gets a fresh fetch.
                self._discard_job(job)

        # A job that was terminated by ``aclose`` reports that explicitly.
        # Note that a job that had already completed before the close is
        # reported normally: there was nothing pending to terminate.
        if job.error is not None:
            raise job.error
        if not job.finished:
            # The job was cancelled while this waiter was still subscribed
            # (or the producer died unexpectedly).  Cancellation is never a
            # result and never enters the cache.
            raise RuntimeError(
                f"Fetch job with tag {repr(tag)} was cancelled."
            )
        return _return_or_raise(job.result)

    async def _run_job(
        self,
        job: _FetchJob,
        async_fun: Callable[[], Awaitable[R]],
    ):
        try:
            try:
                result = await async_fun()
            except asyncio.CancelledError:
                raise
            except Exception as e:
                logger.debug(
                    f"Fetch job with tag {repr(job.tag)} threw an "
                    f"exception: {e}"
                )
                result = e
            job.result = result
            job.finished = True
            # Only publish if this job is still the owner of the tag.  A job
            # that was abandoned (all waiters gone) or superseded must not
            # write to the cache: in particular, a requests worker thread
            # that finishes after cancellation must not clobber the result of
            # a newer fetch for the same tag.
            if job.active and self._jobs.get(job.tag) is job:
                self._results[job.tag] = result
                logger.debug(
                    f"New fetch job with tag {repr(job.tag)} returned."
                )
        except asyncio.CancelledError:
            # Cancellation is not a fetch failure and must never be cached.
            logger.debug(f"Fetch job with tag {repr(job.tag)} was cancelled.")
            raise
        finally:
            job.event.set()
            if self._jobs.get(job.tag) is job:
                if job.finished:
                    # Completed jobs are no longer needed for coordination;
                    # the result (if any) lives in the cache.
                    del self._jobs[job.tag]
                else:
                    # Producer cancelled from the outside (or died with the
                    # event loop).  Drop the bookkeeping so a later call can
                    # start a fresh fetch; nothing was cached.
                    job.active = False
                    del self._jobs[job.tag]

    def _discard_job(self, job: _FetchJob):
        job.active = False
        if self._jobs.get(job.tag) is job:
            del self._jobs[job.tag]
        # No result can have been published for an unfinished job; dropping
        # the job from ``_jobs`` is enough to prevent late publication.
        if job.task is not None and not job.task.done():
            job.task.cancel()

    async def aclose(self):
        """
        Terminate all pending jobs, release all waiters with a
        :class:`RuntimeError`, and prevent any new fetch from being started.

        This method is idempotent.
        """
        self._closed = True
        jobs = list(self._jobs.values())
        self._jobs.clear()

        close_error = RuntimeError(
            "This fetcher has been closed; pending fetches were cancelled."
        )
        for job in jobs:
            job.active = False
            if job.error is None:
                job.error = close_error
            if not job.event.is_set():
                job.event.set()
            if job.task is not None and not job.task.done():
                job.task.cancel()

        # Wait for the producers (and, transitively, their child fetch tasks)
        # to unwind.  We deliberately do not re-cancel abandoned tasks: an
        # abandoned requests job may already be processing a cancellation,
        # and re-cancelling could interrupt its cleanup.
        pending = [t for t in self._all_tasks if not t.done()]
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


def _return_or_raise(result):
    if isinstance(result, Exception):
        raise result
    return result


async def _cancel_tasks(tasks):
    tasks = list(tasks)
    for t in tasks:
        if not t.done():
            t.cancel()
    if tasks:
        # Gathering *all* tasks (not just the pending ones) also marks any
        # exceptions on already-finished tasks as retrieved, so abandoned
        # fetch jobs can't produce "exception was never retrieved" noise.
        await asyncio.gather(*tasks, return_exceptions=True)


async def crl_job_results_as_completed(jobs):
    tasks = [asyncio.ensure_future(coro) for coro in jobs]
    last_e = None
    at_least_one_success = False
    try:
        for crl_job in asyncio.as_completed(tasks):
            try:
                fetched_crl = await crl_job
                at_least_one_success = True
                yield fetched_crl
            except errors.CRLFetchError as e:
                last_e = e

        if last_e is not None and not at_least_one_success:
            raise last_e
    finally:
        # If the consumer is cancelled (or breaks out early), make sure we
        # don't leave orphaned fetch tasks behind.
        await _cancel_tasks(tasks)


async def cancel_all(pending_tasks):
    pending = asyncio.gather(*pending_tasks)
    pending.cancel()
    try:
        await pending
    except asyncio.CancelledError:
        pass


async def ocsp_job_get_earliest(jobs):
    all_tasks = [asyncio.ensure_future(coro) for coro in jobs]
    tasks = list(all_tasks)
    last_e = None
    try:
        while tasks:
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            tasks = list(pending)
            for ocsp_job in done:
                try:
                    ocsp_resp = ocsp_job.result()
                except errors.OCSPFetchError as e:
                    last_e = e
                    continue
                # Cancel the other in-flight attempts; the finally block
                # retrieves/cleans them up.
                return ocsp_resp
        raise last_e or errors.OCSPFetchError("No OCSP results")
    finally:
        # Cancel remaining fetch tasks, both on success and on cancellation
        # of the caller.  Gathering all tasks also marks already-finished
        # ones as retrieved.
        for t in all_tasks:
            if not t.done():
                t.cancel()
        await asyncio.gather(*all_tasks, return_exceptions=True)


def gather_aia_issuer_urls(
    cert: Union[x509.Certificate, cms.AttributeCertificateV2],
):
    if isinstance(cert, x509.Certificate):
        aia_value = cert.authority_information_access_value
    else:
        aia_value = get_ac_extension_value(cert, 'authority_information_access')
    if aia_value is None:
        return
    for entry in aia_value:
        if entry['access_method'].native == 'ca_issuers':
            location = entry['access_location']
            if location.name != 'uniform_resource_identifier':
                continue
            url = location.native
            if url.startswith('http'):
                yield url


async def complete_certificate_fetch_jobs(fetch_jobs):
    tasks = [asyncio.ensure_future(job) for job in fetch_jobs]
    try:
        for fetch_job in asyncio.as_completed(tasks):
            try:
                certs_fetched = await fetch_job
            except errors.CertificateFetchError as e:
                logger.warning(
                    f'Error during certificate fetch job, skipping... '
                    f'(Error: {e})',
                )
                continue
            for cert in certs_fetched:
                yield cert
    finally:
        # Cancel any jobs the consumer did not wait for, e.g. when the
        # surrounding validation was cancelled.
        await _cancel_tasks(tasks)


def enumerate_delivery_point_urls(distribution_point: DistributionPoint):
    name = distribution_point['distribution_point']
    if name.name != 'full_name':
        # We don't support relative DPs
        #  (esp. since we don't support directory-based lookups at all)
        return

    for general_name in name.chosen:
        if general_name.name == 'uniform_resource_identifier':
            url = general_name.native
            # Only fetch CRLs over http
            #  (or https, but that doesn't really happen all that often)
            # In particular, don't attempt to grab CRLs over LDAP
            if url.lower().startswith(('http://', 'https://')):
                yield url
