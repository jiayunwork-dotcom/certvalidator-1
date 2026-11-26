#!/usr/bin/env python3
"""
Runnable demo of bounded (budgeted) offline certification path search.

Run from the repository root::

    python3 examples/path_search_budget_demo.py

Everything is generated in-process with ``cryptography`` -- no network access,
no fixture files, and trust anchors are supplied explicitly. Signature
verifications are counted by patching ``validate_sig`` so the reported numbers
reflect work that *actually* happened, not just what the bookkeeping claims.

Scenarios demonstrated:

1. A bad path is examined first, then a good path is found.
2. Two paths with different constraints (name constraints vs. none).
3. The issuer-step budget is exhausted.
4. The signature-check budget is exhausted.
5. Every candidate path fails (normal validation failure, not a limit error).
6. Unbounded behaviour is unchanged.
"""

import asyncio
import os
import sys

# Allow running straight from a checkout without installing.
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Reuse the shared in-process certificate factory used by the test suite.
from tests.path_search_certs import (  # noqa: E402
    VALIDATION_MOMENT,
    CertFactory,
)

import pyhanko_certvalidator.validate as validate_module  # noqa: E402
from pyhanko_certvalidator import (  # noqa: E402
    CertificateValidator,
    ValidationContext,
)
from pyhanko_certvalidator.errors import (  # noqa: E402
    PathSearchLimitError,
    PathValidationError,
)
from pyhanko_certvalidator.path_search import PathSearchBudget  # noqa: E402


class CryptoCounter:
    """Context manager that counts real certificate signature verifications."""

    def __init__(self):
        self.count = 0
        self._real = None

    def __enter__(self):
        self._real = validate_module.validate_sig
        real = self._real
        counter = self

        def counting(*args, **kwargs):
            counter.count += 1
            return real(*args, **kwargs)

        validate_module.validate_sig = counting
        return self

    def __exit__(self, *exc):
        validate_module.validate_sig = self._real


def _describe(path):
    return ' -> '.join(
        cert.subject.native.get('common_name', '?')
        for cert in path.iter_certs(include_root=True)
    )


async def _run(label, ee, certs, roots, budget):
    context = ValidationContext(
        trust_roots=roots,
        other_certs=list(certs),
        moment=VALIDATION_MOMENT,
        allow_fetching=False,
        path_search_budget=budget,
    )
    validator = CertificateValidator(ee, validation_context=context)
    print(f'\n=== {label} ===')
    print(
        f"budget: max_issuer_steps={getattr(budget, 'max_issuer_steps', None)}, "
        f"max_signature_checks={getattr(budget, 'max_signature_checks', None)}"
    )
    with CryptoCounter() as counter:
        try:
            path = await validator.async_validate_path()
        except PathSearchLimitError as e:
            state = context.last_path_search_state
            print('  RESULT: INCONCLUSIVE (budget exhausted)')
            print(f"  exhausted : {e.exhausted}")
            print(
                f"  issuer steps      : {e.issuer_steps} / "
                f"{e.max_issuer_steps}"
            )
            print(
                f"  signature checks  : {e.signature_checks} / "
                f"{e.max_signature_checks}"
            )
            print(
                f"  ledger issuer steps={state.issuer_steps}, "
                f"ledger signature checks={state.signature_checks}"
            )
            print(f'  real crypto verify calls: {counter.count}')
            return
        except PathValidationError as e:
            print(f'  RESULT: INVALID ({type(e).__name__})')
            print(f'  reason: {str(e).splitlines()[0][:100]}')
            print(f'  real crypto verify calls: {counter.count}')
            return

    print('  RESULT: VALID')
    print(f'  path: {_describe(path)}')
    print(f'  real crypto verify calls: {counter.count}')


def _build_bad_signature_setup():
    f = CertFactory()
    root = f.make('Demo Root', 'Demo Root', 'root', ca=True)
    good = f.make(
        'Demo Inter', 'Demo Root', 'root', ca=True, public_key_label='interK'
    )
    # Same name, different key, but advertises the good key's SKI so the
    # builder cannot tell the two candidates apart up front.
    bad = f.make(
        'Demo Inter',
        'Demo Root',
        'root',
        ca=True,
        public_key_label='interBadK',
        spoofed_ski_from_label='interK',
    )
    ee = f.make(
        'Demo EE', 'Demo Inter', 'interK', ca=False, san=['ee.example.com']
    )
    return f, root, bad, good, ee


def _build_name_constraint_setup():
    f = CertFactory()
    root = f.make('NC Root', 'NC Root', 'root', ca=True)
    constrained = f.make(
        'NC Inter',
        'NC Root',
        'root',
        ca=True,
        public_key_label='interK',
        excluded_dns=['example.com'],
    )
    good = f.make(
        'NC Inter', 'NC Root', 'root', ca=True, public_key_label='interK'
    )
    ee = f.make(
        'NC EE', 'NC Inter', 'interK', ca=False, san=['ee.example.com']
    )
    return root, constrained, good, ee


async def main():
    # --- 1. bad path first, good path found -------------------------------
    _, root, bad, good, ee = _build_bad_signature_setup()
    await _run(
        'bad signature candidate first, good path found',
        ee,
        [bad, good],
        [root],
        PathSearchBudget(max_issuer_steps=100, max_signature_checks=100),
    )

    # --- 2. two paths, different constraints ------------------------------
    root, constrained, good, ee = _build_name_constraint_setup()
    await _run(
        'name-constrained candidate first, unconstrained path found',
        ee,
        [constrained, good],
        [root],
        PathSearchBudget(max_issuer_steps=100, max_signature_checks=100),
    )

    # --- 3. issuer-step budget exhausted ----------------------------------
    _, root, bad, good, ee = _build_bad_signature_setup()
    await _run(
        'issuer-step budget exhausted',
        ee,
        [bad, good],
        [root],
        PathSearchBudget(max_issuer_steps=1, max_signature_checks=100),
    )

    # --- 4. signature-check budget exhausted ------------------------------
    await _run(
        'signature-check budget exhausted',
        ee,
        [bad, good],
        [root],
        PathSearchBudget(max_issuer_steps=100, max_signature_checks=1),
    )

    # --- 5. all paths fail ------------------------------------------------
    _, root, bad, _good, ee = _build_bad_signature_setup()
    await _run(
        'all candidate paths fail',
        ee,
        [bad],
        [root],
        PathSearchBudget(max_issuer_steps=100, max_signature_checks=100),
    )

    # --- 6. unbounded behaviour unchanged ---------------------------------
    root, _constrained, good, ee = _build_name_constraint_setup()
    await _run(
        'unbounded search (no budget configured)',
        ee,
        [good],
        [root],
        None,
    )


if __name__ == '__main__':
    asyncio.run(main())
