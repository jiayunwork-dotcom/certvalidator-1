"""
Bounded, offline path search support.

This module defines the two central value types used to put a work budget on a
certification path search:

* :class:`.PathSearchBudget` is the (immutable) user-facing configuration. It
  is supplied to a :class:`.ValidationContext` via the
  ``path_search_budget`` option.
* :class:`.PathSearchState` is the mutable ledger that is created for a single
  :meth:`.CertificateValidator.async_validate_path` call. The path builder and
  the PKIX validation algorithm both draw from this ledger, which is what makes
  the budget shared between "building" and "validating".

The distinction between the two matters: a :class:`.ValidationContext` can be
reused for many searches, but every search must get a fresh ledger.

Example::

    from pyhanko_certvalidator import (
        CertificateValidator, ValidationContext, PathSearchBudget,
    )
    from pyhanko_certvalidator.errors import PathSearchLimitError

    context = ValidationContext(
        trust_roots=[root_cert],
        path_search_budget=PathSearchBudget(
            max_issuer_steps=50, max_signature_checks=200,
        ),
    )
    validator = CertificateValidator(ee_cert, validation_context=context)
    try:
        path = await validator.async_validate_path()
    except PathSearchLimitError as e:
        # Inconclusive: not "invalid", just "could not finish within budget".
        print(f"ran out of {e.exhausted}: "
              f"{e.issuer_steps}/{e.max_issuer_steps} issuer steps, "
              f"{e.signature_checks}/{e.max_signature_checks} sig checks")
    else:
        # The ledger for the search is available for introspection.
        print(context.last_path_search_state.signature_checks)
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Set, Tuple

from .errors import (
    PATH_SEARCH_ISSUER_STEPS,
    PATH_SEARCH_SIGNATURE_CHECKS,
    PathSearchLimitError,
)

__all__ = [
    'PathSearchBudget',
    'PathSearchState',
    'pkix_params_token',
]


@dataclass(frozen=True)
class PathSearchBudget:
    """
    Work budget for a single (offline) certification path search.

    Both counters are positive integers. They are tracked independently, and a
    search fails with :class:`.PathSearchLimitError` as soon as either of them
    would have to be exceeded while candidate paths remain unexamined.

    .. note::
        The budget limits *search* work, not correctness. Running out of budget
        is an inconclusive outcome: it does not mean that the certificate is
        invalid.
    """

    max_issuer_steps: int
    """
    Maximum number of candidate issuer relationships that the
    :class:`.PathBuilder` may examine. Every potential issuer (including trust
    anchors) that is pulled out of the registry and fed to the path builder
    counts as one step.
    """

    max_signature_checks: int
    """
    Maximum number of certificate signature verifications that may actually be
    executed with the underlying crypto library. Reusing the result of an
    earlier verification (for the same certificate and issuer key) does not
    count against this budget.
    """

    def __post_init__(self):
        for field_name in ('max_issuer_steps', 'max_signature_checks'):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{field_name} must be an integer")
            if value <= 0:
                raise ValueError(f"{field_name} must be a positive integer")


# The signature verification cache maps a (certificate, issuer key) pair to the
# outcome of the cryptographic check. ``None`` means the signature verified; a
# string sentinel describes the failure kind (see ``validate.py``). This is all
# the information needed to replay the exact same error the validation
# algorithm would have produced had it performed the check again.
SignatureCheckOutcome = Optional[str]


def _freeze(value):
    """
    Convert a possibly-mutable PKIX parameter value into something hashable.
    """

    if value is None or isinstance(value, (str, bytes, int, bool)):
        return value
    if isinstance(value, dict):
        return frozenset(
            (_freeze(k), _freeze(v)) for k, v in value.items()
        )
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze(v) for v in value)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    # Anything else is assumed to be an immutable value object that is either
    # hashable already, or that does not participate meaningfully in the
    # validation algorithm's behaviour. The name-subtree types used by
    # PKIXValidationParams fall into the former category.
    try:
        hash(value)
    except TypeError:
        return id(value)
    return value


def pkix_params_token(parameters=None) -> Tuple[Any, ...]:
    """
    Compute a hashable identity token for a set of PKIX validation parameters.

    Two parameter objects that compare equal (in the field-by-field sense used
    by :class:`.PKIXValidationParams`) yield the same token. Results of earlier
    validations may only be reused within a single token, which is what makes
    it safe for a single :class:`.ValidationContext` to switch between
    different PKIX parameters without carrying over an earlier success.

    :param parameters:
        A :class:`.PKIXValidationParams` instance, or ``None`` for the default
        parameters.
    """

    if parameters is None:
        return ()
    return (
        _freeze(parameters.user_initial_policy_set),
        parameters.initial_policy_mapping_inhibit,
        parameters.initial_explicit_policy,
        parameters.initial_any_policy_inhibit,
        _freeze(parameters.initial_permitted_subtrees),
        _freeze(parameters.initial_excluded_subtrees),
    )


class PathSearchState:
    """
    Mutable bookkeeping for a single bounded path search.

    Instances of this class are created by
    :meth:`.CertificateValidator.async_validate_path` whenever the validation
    context carries a :class:`.PathSearchBudget`, and are shared by the path
    builder and the PKIX validator for the duration of that call.
    """

    def __init__(self, budget: PathSearchBudget):
        self.budget = budget
        self.issuer_steps = 0
        self.signature_checks = 0
        # key -> outcome (``None`` for success, or a failure sentinel string)
        self._signature_cache: Dict[Tuple[Any, ...], SignatureCheckOutcome] = {}
        # (child cert id, issuer key id) pairs whose signature check is known
        # to fail, because the signature on the child could not be verified
        # with the issuer's key. Such an edge leads nowhere, regardless of the
        # rest of the path, so it can be pruned for the rest of the search.
        self.failed_edges: Set[Tuple[bytes, bytes]] = set()
        # ValidationPath records accumulated during the current candidate path
        # attempt, keyed by certificate signature and PKIX parameter token.
        # These mirror what the ValidationContext's legacy ``_validate_map``
        # would hold, but they are kept local to this search so that they can
        # be rolled back when a candidate path fails, and so that a result
        # established under one set of PKIX parameters is never reused under
        # another.
        self.validation_records: Dict[
            Tuple[bytes, Tuple[Any, ...]], Any
        ] = {}
        # Token identifying the PKIX parameter set of the validation call
        # currently on the stack. Maintained as a save/restore stack by
        # ``intl_validate_path``.
        self.current_params_token: Tuple[Any, ...] = ()

    @property
    def issuer_steps_exhausted(self) -> bool:
        return self.issuer_steps >= self.budget.max_issuer_steps

    @property
    def signature_checks_exhausted(self) -> bool:
        return self.signature_checks >= self.budget.max_signature_checks

    def consume_issuer_step(self) -> None:
        """
        Account for one candidate issuer relationship that is about to be
        examined, raising :class:`.PathSearchLimitError` if the issuer-step
        budget has been used up.
        """
        if self.issuer_steps_exhausted:
            self._raise(PATH_SEARCH_ISSUER_STEPS)
        self.issuer_steps += 1

    def consume_signature_check(self) -> None:
        """
        Account for one certificate signature verification that is about to be
        executed, raising :class:`.PathSearchLimitError` if the signature-check
        budget has been used up.
        """
        if self.signature_checks_exhausted:
            self._raise(PATH_SEARCH_SIGNATURE_CHECKS)
        self.signature_checks += 1

    def _raise(self, exhausted: str):
        raise PathSearchLimitError(
            exhausted=exhausted,
            issuer_steps=self.issuer_steps,
            max_issuer_steps=self.budget.max_issuer_steps,
            signature_checks=self.signature_checks,
            max_signature_checks=self.budget.max_signature_checks,
        )

    def lookup_signature_check(
        self, key: Tuple[Any, ...]
    ) -> Tuple[bool, SignatureCheckOutcome]:
        """
        Look up a previously performed signature check.

        :return:
            A pair ``(hit, outcome)``. If ``hit`` is ``False``, the caller must
            perform the check itself (and account for it).
        """
        try:
            return True, self._signature_cache[key]
        except KeyError:
            return False, None

    def record_signature_check(
        self, key: Tuple[Any, ...], outcome: SignatureCheckOutcome
    ) -> None:
        self._signature_cache[key] = outcome

    def mark_edge_failed(self, child_id: bytes, issuer_id: bytes) -> None:
        self.failed_edges.add((child_id, issuer_id))

    def edge_failed(self, child_id: bytes, issuer_id: bytes) -> bool:
        return (child_id, issuer_id) in self.failed_edges

    # -- validation-record bookkeeping -------------------------------------
    #
    # Records are keyed by (certificate signature, PKIX params token). The
    # params token ensures a certificate validated as part of one candidate
    # path under a particular parameter set is not treated as validated under
    # a different one.

    def _record_key(self, cert) -> Tuple[bytes, Tuple[Any, ...]]:
        return cert.signature, self.current_params_token

    def get_validation_record(self, cert):
        return self.validation_records.get(self._record_key(cert))

    def set_validation_record(self, cert, path) -> None:
        self.validation_records[self._record_key(cert)] = path

    def drop_validation_record(self, cert) -> None:
        self.validation_records.pop(self._record_key(cert), None)
