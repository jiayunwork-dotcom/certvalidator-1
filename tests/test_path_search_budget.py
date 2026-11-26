"""
Tests for bounded, offline path search.

The scenarios are built entirely in-process (see ``path_search_certs``); no
network access or external trust anchors are involved.

The cryptographic-work assertions patch ``validate_sig`` and count invocations,
so the budget accounting is cross-checked against the number of signature
verifications that *actually* run, rather than against exception text alone.
"""

import pytest

import pyhanko_certvalidator.validate as validate_module
from pyhanko_certvalidator import CertificateValidator, ValidationContext
from pyhanko_certvalidator.errors import (
    PathSearchLimitError,
    PathValidationError,
)
from pyhanko_certvalidator.path_search import PathSearchBudget
from pyhanko_certvalidator.policy_decl import PKIXValidationParams
from pyhanko_certvalidator.registry import CertificateRegistry, PathBuilder
from pyhanko_certvalidator.registry import SimpleTrustManager

from .path_search_certs import VALIDATION_MOMENT, CertFactory


@pytest.fixture
def crypto_counter(monkeypatch):
    """
    Count *actual* certificate signature verifications by wrapping
    ``validate_sig``. Yields a mutable counter dict.
    """

    real_validate_sig = validate_module.validate_sig
    counter = {"count": 0}

    def counting_validate_sig(*args, **kwargs):
        counter["count"] += 1
        return real_validate_sig(*args, **kwargs)

    monkeypatch.setattr(validate_module, "validate_sig", counting_validate_sig)
    return counter


class Scenario:
    """
    Bundle of certificates describing a cross-signing / name-collision setup.
    """

    def __init__(self, factory: CertFactory):
        self.factory = factory
        self.root = factory.make("Root", "Root", "root", ca=True)

    def good_intermediate(self, cn="Inter"):
        return self.factory.make(
            cn, "Root", "root", ca=True, public_key_label="interK"
        )

    def bad_signature_intermediate(self, cn="Inter"):
        # Same subject name, different key, but *advertises* the good key's SKI,
        # so the path builder cannot tell them apart up front. The signature
        # check on the EE will fail for this candidate.
        return self.factory.make(
            cn,
            "Root",
            "root",
            ca=True,
            public_key_label="interBadK",
            spoofed_ski_from_label="interK",
        )

    def name_constrained_bad_intermediate(self, cn="Inter"):
        # Same key as the good intermediate, but with a name constraint that
        # excludes the EE's SAN. Signature checks pass; name constraints fail.
        return self.factory.make(
            cn,
            "Root",
            "root",
            ca=True,
            public_key_label="interK",
            excluded_dns=["example.com"],
        )

    def end_entity(self, cn="EE"):
        return self.factory.make(
            cn, "Inter", "interK", ca=False, san=["ee.example.com"]
        )


def _context(scenario, extra_certs, budget=None, **kwargs):
    return ValidationContext(
        trust_roots=[scenario.root],
        other_certs=list(extra_certs),
        moment=VALIDATION_MOMENT,
        allow_fetching=False,
        path_search_budget=budget,
        **kwargs,
    )


def _validator(scenario, extra_certs, budget=None, pkix_params=None, **kwargs):
    context = _context(scenario, extra_certs, budget=budget, **kwargs)
    return CertificateValidator(
        scenario.end_entity(), validation_context=context, pkix_params=pkix_params
    ), context


# ---------------------------------------------------------------------------
# 1. Budget plumbing and bounded search behaviour
# ---------------------------------------------------------------------------


def test_budget_requires_positive_integers():
    with pytest.raises(ValueError):
        PathSearchBudget(max_issuer_steps=0, max_signature_checks=10)
    with pytest.raises(ValueError):
        PathSearchBudget(max_issuer_steps=10, max_signature_checks=-1)
    with pytest.raises(TypeError):
        PathSearchBudget(max_issuer_steps=True, max_signature_checks=10)


def test_context_rejects_non_budget():
    scenario = Scenario(CertFactory())
    with pytest.raises(TypeError):
        ValidationContext(
            trust_roots=[scenario.root],
            moment=VALIDATION_MOMENT,
            path_search_budget=(10, 10),
        )


def test_unbounded_search_still_works(crypto_counter):
    """No budget configured -> historical behaviour, counter untouched."""
    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    validator, context = _validator(scenario, [good])
    assert context.path_search_budget is None
    assert context.path_search_state is None

    import asyncio

    path = asyncio.run(validator.async_validate_path())
    assert path.last.subject == scenario.end_entity().subject
    # Unbounded mode does not track a ledger.
    assert context.last_path_search_state is None


def test_budgeted_search_succeeds_within_budget(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    validator, context = _validator(
        scenario, [good], budget=PathSearchBudget(100, 100)
    )
    path = asyncio.run(validator.async_validate_path())

    state = context.last_path_search_state
    assert state is not None
    assert state.issuer_steps <= 100
    assert state.signature_checks <= 100
    # The counts must line up with real crypto work performed.
    assert state.signature_checks == crypto_counter["count"]
    assert path.last.subject == scenario.end_entity().subject


# ---------------------------------------------------------------------------
# 2. Bad path first, good path second
# ---------------------------------------------------------------------------


def test_finds_valid_path_after_signature_failure(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    bad = scenario.bad_signature_intermediate()
    good = scenario.good_intermediate()
    # Ensure the bad candidate is examined first.
    validator, context = _validator(
        scenario, [bad, good], budget=PathSearchBudget(100, 100)
    )
    path = asyncio.run(validator.async_validate_path())

    # The successful path must contain the *good* intermediate (identified by
    # its key), not just any certificate named "Inter".
    interm_keys = {c.public_key.dump() for c in path.iter_certs(True)}
    assert bad.public_key.dump() not in interm_keys
    assert good.public_key.dump() in interm_keys

    state = context.last_path_search_state
    assert state.signature_checks == crypto_counter["count"]

    # The bad candidate's signature failure must have been recorded as a pruned
    # edge.
    assert state.failed_edges  # non-empty


def test_bad_signature_candidate_does_not_poison_good_path(crypto_counter):
    """
    A signature failure on one candidate must not be treated as a general
    "signature failure" for the end-entity certificate (which is what the
    legacy error-selection logic keys on). The good path must still validate.
    """
    import asyncio

    scenario = Scenario(CertFactory())
    bad = scenario.bad_signature_intermediate()
    good = scenario.good_intermediate()
    validator, context = _validator(
        scenario, [bad, good], budget=PathSearchBudget(100, 100)
    )
    path = asyncio.run(validator.async_validate_path())
    assert path.last.subject == scenario.end_entity().subject


# ---------------------------------------------------------------------------
# 3. Two paths with different constraints
# ---------------------------------------------------------------------------


def test_finds_valid_path_after_name_constraint_failure(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    constrained = scenario.name_constrained_bad_intermediate()
    good = scenario.good_intermediate()
    validator, context = _validator(
        scenario, [constrained, good], budget=PathSearchBudget(100, 100)
    )
    path = asyncio.run(validator.async_validate_path())

    # Must have selected the unconstrained path.
    certs = list(path.iter_certs(True))
    assert constrained.issuer_serial not in {c.issuer_serial for c in certs}

    state = context.last_path_search_state
    assert state.signature_checks == crypto_counter["count"]


# ---------------------------------------------------------------------------
# 4. Budget exhaustion: issuer steps and signature checks
# ---------------------------------------------------------------------------


def test_issuer_step_budget_exhausted(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    bad = scenario.bad_signature_intermediate()
    good = scenario.good_intermediate()
    # Only one issuer step allowed: the builder cannot even reach the second
    # candidate, let alone complete a path.
    validator, context = _validator(
        scenario, [bad, good], budget=PathSearchBudget(1, 100)
    )
    with pytest.raises(PathSearchLimitError) as exc_info:
        asyncio.run(validator.async_validate_path())

    err = exc_info.value
    assert err.exhausted == 'issuer_steps'
    assert err.issuer_steps == 1
    assert err.max_issuer_steps == 1
    assert err.signature_checks == 0
    assert err.max_signature_checks == 100
    assert crypto_counter["count"] == 0


def test_signature_check_budget_exhausted(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    # One candidate whose signature check fails, and a second, good candidate
    # that we never get to check because the crypto budget runs out first.
    bad = scenario.bad_signature_intermediate()
    good = scenario.good_intermediate()
    validator, context = _validator(
        scenario, [bad, good], budget=PathSearchBudget(100, 1)
    )
    with pytest.raises(PathSearchLimitError) as exc_info:
        asyncio.run(validator.async_validate_path())

    err = exc_info.value
    assert err.exhausted == 'signature_checks'
    assert err.signature_checks == 1
    assert err.max_signature_checks == 1
    # Exactly one real crypto verification happened.
    assert crypto_counter["count"] == 1


def test_signature_check_budget_below_full_path(crypto_counter):
    """
    A budget that is large enough to examine the candidates but not large
    enough to fully verify a *complete* path must report a signature-check
    exhaustion, not a spurious validation failure.
    """
    import asyncio

    scenario = Scenario(CertFactory())
    good_a = scenario.good_intermediate()
    # A second candidate with the same key but a constraint failure, so its
    # signature checks pass while the path still fails.
    constrained = scenario.name_constrained_bad_intermediate()
    validator, context = _validator(
        scenario, [constrained, good_a], budget=PathSearchBudget(100, 2)
    )
    with pytest.raises(PathSearchLimitError) as exc_info:
        asyncio.run(validator.async_validate_path())

    err = exc_info.value
    # Two verifications: EE and the intermediate signature on the first path,
    # at which point the budget is gone.
    assert err.exhausted == 'signature_checks'
    assert err.signature_checks == 2
    assert err.max_signature_checks == 2
    assert crypto_counter["count"] == 2


def test_budget_exhaustion_is_not_a_validation_result(crypto_counter):
    """
    ``PathSearchLimitError`` must not be a ``ValidationError`` -- a caller that
    only catches validation errors must not mistake an inconclusive search for
    an invalid certificate.
    """
    assert not issubclass(PathSearchLimitError, PathValidationError)
    from pyhanko_certvalidator.errors import ValidationError

    assert not issubclass(PathSearchLimitError, ValidationError)

    import asyncio

    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    validator, _ = _validator(scenario, [good], budget=PathSearchBudget(1, 1))
    # Even a search that would have succeeded is reported as inconclusive when
    # the budget cannot cover it.
    with pytest.raises(PathSearchLimitError):
        asyncio.run(validator.async_validate_path())


def test_budget_error_reports_counters():
    import asyncio

    scenario = Scenario(CertFactory())
    bad = scenario.bad_signature_intermediate()
    good = scenario.good_intermediate()
    validator, _ = _validator(
        scenario, [bad, good], budget=PathSearchBudget(1, 100)
    )
    with pytest.raises(PathSearchLimitError) as exc_info:
        asyncio.run(validator.async_validate_path())
    msg = str(exc_info.value)
    # The message must mention both counters and which one ran out.
    assert 'issuer' in msg.lower()
    assert 'signature' in msg.lower()


# ---------------------------------------------------------------------------
# 5. All paths fail -> original failure semantics
# ---------------------------------------------------------------------------


def test_all_paths_fail_uses_validation_error(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    bad = scenario.bad_signature_intermediate()
    validator, context = _validator(
        scenario, [bad], budget=PathSearchBudget(100, 100)
    )
    with pytest.raises(PathValidationError):
        asyncio.run(validator.async_validate_path())
    # Exhausting the search space is a normal failure, not a limit error.
    assert crypto_counter["count"] > 0


def test_all_paths_fail_name_constraint(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    constrained = scenario.name_constrained_bad_intermediate()
    validator, context = _validator(
        scenario, [constrained], budget=PathSearchBudget(100, 100)
    )
    with pytest.raises(PathValidationError):
        asyncio.run(validator.async_validate_path())


# ---------------------------------------------------------------------------
# 6. Failure isolation & reuse semantics
# ---------------------------------------------------------------------------


def test_failed_branch_records_do_not_leak(crypto_counter):
    """
    A certificate "validated" on a failing branch must not be treated as
    validated when a later candidate is checked.
    """
    import asyncio

    scenario = Scenario(CertFactory())
    constrained = scenario.name_constrained_bad_intermediate()
    good = scenario.good_intermediate()
    validator, context = _validator(
        scenario, [constrained, good], budget=PathSearchBudget(100, 100)
    )
    path = asyncio.run(validator.async_validate_path())
    # The path built must be the good one.
    certs = list(path.iter_certs(True))
    assert all(c.issuer_serial != constrained.issuer_serial for c in certs)


def test_pkix_params_change_invalidates_reuse(crypto_counter):
    """
    A validation recorded under one set of PKIX parameters must not be reused
    as a "already validated" shortcut under a different set.
    """
    import asyncio

    from pyhanko_certvalidator.path_search import (
        PathSearchState,
        pkix_params_token,
    )

    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    ee = scenario.end_entity()

    context = ValidationContext(
        trust_roots=[scenario.root],
        other_certs=[good, ee],
        moment=VALIDATION_MOMENT,
        allow_fetching=False,
        path_search_budget=PathSearchBudget(100, 100),
    )

    from pyhanko_certvalidator.authority import CertTrustAnchor
    from pyhanko_certvalidator.path import ValidationPath

    record_path = ValidationPath(CertTrustAnchor(scenario.root), [], None)
    params_a = PKIXValidationParams()
    params_b = PKIXValidationParams(
        user_initial_policy_set=frozenset(['2.16.840.1.101.3.2.1.48.1']),
        initial_explicit_policy=True,
    )
    token_a = pkix_params_token(params_a)
    token_b = pkix_params_token(params_b)
    assert token_a != token_b

    state = PathSearchState(PathSearchBudget(100, 100))
    context._active_path_search = state
    try:
        state.current_params_token = token_a
        context.record_validation(ee, record_path)
        # Visible under the same parameter set ...
        assert context.check_validation(ee) is record_path
        # ... but not under a different one.
        state.current_params_token = token_b
        assert context.check_validation(ee) is None
    finally:
        context._active_path_search = None

    # End-to-end: a successful bounded search under default params, followed by
    # a search under stricter params on the same context, must not leak the
    # earlier success. (Each search also gets a fresh ledger.)
    v1 = CertificateValidator(ee, validation_context=context)
    asyncio.run(v1.async_validate_path())

    strict_params = PKIXValidationParams(
        user_initial_policy_set=frozenset(['2.16.840.1.101.3.2.1.48.1']),
        initial_explicit_policy=True,
    )
    v2 = CertificateValidator(
        ee, validation_context=context, pkix_params=strict_params
    )
    with pytest.raises(PathValidationError):
        asyncio.run(v2.async_validate_path())


def test_validation_records_are_search_scoped(crypto_counter):
    """
    A successful search leaves no residual "validated" state on the context
    that a later search could exploit.
    """
    import asyncio

    from pyhanko_certvalidator.path_search import (
        PathSearchState,
        pkix_params_token,
    )

    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    ee = scenario.end_entity()
    context = ValidationContext(
        trust_roots=[scenario.root],
        other_certs=[good, ee],
        moment=VALIDATION_MOMENT,
        allow_fetching=False,
        path_search_budget=PathSearchBudget(100, 100),
    )
    validator = CertificateValidator(ee, validation_context=context)
    asyncio.run(validator.async_validate_path())

    # No active search, and a fresh ledger would report nothing as validated.
    assert context.path_search_state is None
    fresh = PathSearchState(PathSearchBudget(100, 100))
    fresh.current_params_token = pkix_params_token(None)
    assert fresh.get_validation_record(ee) is None


def test_signature_result_reused_across_candidates(crypto_counter):
    """
    Two candidate paths to the same end-entity certificate share the
    end-entity's signature check against the same intermediate key. The second
    candidate must reuse the recorded result rather than redo the crypto, so
    the ledger (and the real crypto counter) stays below the naive per-path
    total.
    """
    import asyncio

    factory = CertFactory()
    scenario = Scenario(factory)
    root2 = factory.make("Root2", "Root2", "root2", ca=True)
    # Path 1: an intermediate with the right key but a name constraint that
    #         rejects the EE (fails *after* all signatures check out).
    constrained = factory.make(
        "Inter",
        "Root",
        "root",
        ca=True,
        public_key_label="interK",
        excluded_dns=["example.com"],
    )
    # Path 2: an intermediate with the same key under the second root, no
    #         constraints (succeeds).
    good = factory.make(
        "Inter", "Root2", "root2", ca=True, public_key_label="interK"
    )
    ee = scenario.end_entity()

    context = ValidationContext(
        trust_roots=[scenario.root, root2],
        other_certs=[constrained, good, ee],
        moment=VALIDATION_MOMENT,
        allow_fetching=False,
        path_search_budget=PathSearchBudget(100, 100),
    )
    validator = CertificateValidator(ee, validation_context=context)
    path = asyncio.run(validator.async_validate_path())
    state = context.last_path_search_state

    # Path 2 must have been selected.
    assert any(
        c.subject.human_friendly == "Common Name: Root2"
        for c in path.iter_certs(include_root=True)
    )
    # EE signature (1) + constrained intermediate sig (1) + good intermediate
    # sig (1) = 3. A naive implementation would verify the EE signature once
    # per candidate path and do 4 crypto operations.
    assert state.signature_checks == 3
    assert crypto_counter["count"] == 3
    assert state.signature_checks == crypto_counter["count"]


# ---------------------------------------------------------------------------
# 7. Direct PathBuilder budget plumbing
# ---------------------------------------------------------------------------


def test_path_builder_accepts_search_state(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    ee = scenario.end_entity()
    from pyhanko_certvalidator.path_search import PathSearchState

    builder = PathBuilder(
        trust_manager=SimpleTrustManager.build(trust_roots=[scenario.root]),
        registry=CertificateRegistry.build(certs=[good, ee]),
    )
    budget = PathSearchBudget(100, 100)
    state = PathSearchState(budget)
    paths = asyncio.run(
        builder.async_build_paths(ee, search_state=state)
    )
    assert paths
    assert state.issuer_steps > 0
    assert state.issuer_steps <= budget.max_issuer_steps


def test_path_builder_respects_issuer_step_budget(crypto_counter):
    import asyncio

    scenario = Scenario(CertFactory())
    good = scenario.good_intermediate()
    ee = scenario.end_entity()
    from pyhanko_certvalidator.path_search import PathSearchState

    builder = PathBuilder(
        trust_manager=SimpleTrustManager.build(trust_roots=[scenario.root]),
        registry=CertificateRegistry.build(certs=[good, ee]),
    )
    state = PathSearchState(PathSearchBudget(1, 100))
    with pytest.raises(PathSearchLimitError) as exc_info:
        asyncio.run(builder.async_build_paths(ee, search_state=state))
    assert exc_info.value.exhausted == 'issuer_steps'


# ---------------------------------------------------------------------------
# 8. Cross-signing reduced verification cost
# ---------------------------------------------------------------------------


def test_cross_signed_candidates_share_signature_work(crypto_counter):
    """
    In a cross-signing setup, the end-entity certificate is checked against the
    same intermediate key on multiple candidate paths. The verification cache
    must ensure that key-level check happens once, so the number of real
    signature verifications stays below a naive per-path sum.
    """
    import asyncio

    factory = CertFactory()
    scenario = Scenario(factory)
    # Two cross-signed certificates for the same intermediate identity/key:
    # one issued by the root, one issued by a second root.
    good = scenario.good_intermediate()
    root2 = factory.make("Root2", "Root2", "root2", ca=True)
    cross = factory.make(
        "Inter", "Root2", "root2", ca=True, public_key_label="interK"
    )
    ee = scenario.end_entity()

    context = ValidationContext(
        trust_roots=[scenario.root, root2],
        other_certs=[good, cross, ee],
        moment=VALIDATION_MOMENT,
        allow_fetching=False,
        path_search_budget=PathSearchBudget(100, 100),
    )
    validator = CertificateValidator(ee, validation_context=context)
    asyncio.run(validator.async_validate_path())
    state = context.last_path_search_state
    # Regardless of how many candidate paths were enumerated, the number of
    # ledgered signature checks equals the number of real crypto operations.
    assert state.signature_checks == crypto_counter["count"]
    # And that number is small relative to a naive doubling.
    assert state.signature_checks <= 4


# ---------------------------------------------------------------------------
# 9. Offline guarantee
# ---------------------------------------------------------------------------


def test_bounded_search_is_offline(monkeypatch):
    """
    A bounded search on an in-process fixture must not open any sockets. We
    blow up on any attempt to create a connection.
    """
    import asyncio
    import socket

    def _no_network(*args, **kwargs):
        raise AssertionError("bounded path search attempted network access")

    monkeypatch.setattr(socket.socket, 'connect', _no_network)
    monkeypatch.setattr(socket, 'create_connection', _no_network)

    scenario = Scenario(CertFactory())
    bad = scenario.bad_signature_intermediate()
    good = scenario.good_intermediate()
    validator, context = _validator(
        scenario, [bad, good], budget=PathSearchBudget(100, 100)
    )
    path = asyncio.run(validator.async_validate_path())
    assert path.last.subject == scenario.end_entity().subject
