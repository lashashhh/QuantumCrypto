"""End-to-end Shor factoring driver with classical pre-checks and a full attempt log.

Algorithm (Shor 1997; the five steps as listed by Beauregard 2003, §1):

1. ``N`` even → factor 2.
2. ``N = b^k`` for some ``k ≥ 2`` → factor ``b`` (:func:`perfect_power`).
3. Pick ``a`` uniformly in ``[2, N−1]``; if ``gcd(a, N) > 1`` it is a factor.
4. Run quantum order finding **once** for ``a``: one shot of the gate-level
   circuit gives ``y``; continued fractions give a candidate ``r``, accepted
   only if ``a^r ≡ 1 (mod N)`` (:mod:`qcrypto.quantum.postprocess`).
5. If ``r`` is even and ``a^{r/2} ≢ −1``, return ``gcd(a^{r/2} ± 1, N)``;
   otherwise go back to step 3.

Each pass through steps 3–5 is one :class:`ShorAttempt`, recorded whatever
its outcome, and logged at INFO level on the ``qcrypto.quantum.shor`` logger.

Primes are rejected up front: order finding cannot split a prime, so the loop
would only end at ``max_attempts``.

The quantum step is a real circuit simulation: ``method="semiclassical"``
(Griffiths–Niu, ``2n + 3`` qubits; the default) or ``"full"`` (``4n + 2``
qubits, practical up to ``N = 21``). Nothing in this module uses the order of
``a``, the factors of ``N``, or a precomputed unitary (PLAN.md rule 4).

References
----------
P. W. Shor, "Polynomial-time algorithms for prime factorization and discrete
logarithms on a quantum computer", SIAM J. Comput. 26 (1997), 1484 ff.,
doi:10.1137/S0097539795293172, arXiv:quant-ph/9508027.
S. Beauregard, Quantum Inf. Comput. 3(2) (2003), 175–185, §1 (steps 1–5).
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 5.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from qcrypto.classical.numtheory import perfect_power
from qcrypto.classical.primes import is_probable_prime
from qcrypto.common.rng import randrange
from qcrypto.quantum.order_finding import (
    default_num_bits,
    order_finding_circuit,
    semiclassical_order_finding_circuit,
)
from qcrypto.quantum.postprocess import factor_from_order, find_order
from qcrypto.quantum.simulate import sample_counts

__all__ = [
    "Method",
    "OrderRunner",
    "ShorAttempt",
    "ShorResult",
    "run_order_finding",
    "sample_order_finding",
    "shor",
]

logger = logging.getLogger(__name__)

Method = Literal["semiclassical", "full"]
OrderRunner = Callable[[int, int, int, np.random.Generator], int]
"""``(a, N, t, rng) -> y``: one measurement of a ``t``-bit order-finding circuit."""

Outcome = Literal[
    "even",
    "perfect_power",
    "gcd",
    "gcd_skipped",
    "order_not_found",
    "odd_order",
    "trivial_root",
    "factor",
]


@dataclass(frozen=True)
class ShorAttempt:
    """One logged step of :func:`shor`.

    Attributes
    ----------
    index
        Attempt number, from 1.
    outcome
        ``"even"``, ``"perfect_power"``, ``"gcd"`` (classical shortcuts);
        ``"gcd_skipped"`` (non-unit ``a`` discarded because
        ``skip_non_units=True``); ``"order_not_found"`` (no convergent gave
        ``a^q ≡ 1``); ``"odd_order"``; ``"trivial_root"`` (``a^{r/2} ≡ ±1``, so
        both gcds are trivial); or ``"factor"``.
    a
        Base, or ``None`` for the even / perfect-power checks.
    measurement
        Measured ``y``, if the quantum step ran.
    order
        Recovered order, if any.
    factor
        Factor found in this attempt, if any.
    """

    index: int
    outcome: Outcome
    a: int | None = None
    measurement: int | None = None
    order: int | None = None
    factor: int | None = None

    def describe(self) -> str:
        """Return a one-line human-readable description."""
        parts = [f"#{self.index} {self.outcome}"]
        for name in ("a", "measurement", "order", "factor"):
            value = getattr(self, name)
            if value is not None:
                parts.append(f"{name}={value}")
        return " ".join(parts)


@dataclass
class ShorResult:
    """Outcome of :func:`shor`: the factor (if found) and every attempt.

    Attributes
    ----------
    N
        The number to factor.
    method
        ``"semiclassical"`` or ``"full"``.
    num_bits
        Counting bits ``t`` per order-finding run.
    attempts
        All attempts in order.
    factor
        Non-trivial factor, or ``None`` if ``max_attempts`` was exhausted.
    """

    N: int
    method: str
    num_bits: int
    attempts: list[ShorAttempt] = field(default_factory=list)
    factor: int | None = None

    @property
    def success(self) -> bool:
        """``True`` if a non-trivial factor was found."""
        return self.factor is not None

    @property
    def factors(self) -> tuple[int, int] | None:
        """``(f, N // f)`` sorted, or ``None``."""
        if self.factor is None:
            return None
        return tuple(sorted((self.factor, self.N // self.factor)))  # type: ignore[return-value]

    @property
    def quantum_runs(self) -> int:
        """Number of order-finding circuit executions."""
        return sum(1 for a in self.attempts if a.measurement is not None)

    def log_lines(self) -> list[str]:
        """Return one description line per attempt."""
        return [attempt.describe() for attempt in self.attempts]


def sample_order_finding(
    a: int,
    N: int,
    shots: int,
    rng: np.random.Generator,
    *,
    method: Method = "semiclassical",
    num_bits: int | None = None,
) -> dict[int, int]:
    """Sample the gate-level order-finding circuit; return ``{y: count}``.

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    shots
        Number of independent runs.
    rng
        Seeded generator (simulator seed).
    method
        ``"semiclassical"`` (``2n + 3`` qubits) or ``"full"`` (``4n + 2``).
    num_bits
        Counting bits ``t`` (default ``2n``).

    Returns
    -------
    dict
        Measured integer → count.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5; Griffiths & Niu (1996).
    """
    if method == "semiclassical":
        circuit = semiclassical_order_finding_circuit(a, N, num_bits=num_bits)
    elif method == "full":
        circuit = order_finding_circuit(a, N, num_bits=num_bits)
    else:
        msg = f"unknown method {method!r}"
        raise ValueError(msg)
    return sample_counts(circuit, shots, rng)


def run_order_finding(
    a: int,
    N: int,
    num_bits: int,
    rng: np.random.Generator,
    *,
    method: Method = "semiclassical",
) -> int:
    """Simulate one shot of the gate-level order-finding circuit and return ``y``.

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    num_bits
        Counting bits ``t``.
    rng
        Seeded generator (simulator seed).
    method
        ``"semiclassical"`` or ``"full"``.

    Returns
    -------
    int
        The measured integer ``0 ≤ y < 2^t``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5; Griffiths & Niu (1996).
    """
    (y,) = sample_order_finding(a, N, 1, rng, method=method, num_bits=num_bits)
    return y


def shor(
    N: int,
    rng: np.random.Generator,
    *,
    method: Method = "semiclassical",
    num_bits: int | None = None,
    max_attempts: int = 20,
    max_multiple: int = 1,
    order_runner: OrderRunner | None = None,
    skip_non_units: bool = False,
) -> ShorResult:
    """Factor ``N`` with Shor's algorithm, logging every attempt.

    Parameters
    ----------
    N
        Odd or even composite ``N ≥ 4``.
    rng
        Seeded generator (choice of ``a`` and simulator seeds).
    method
        Circuit used for order finding (ignored if ``order_runner`` is given).
    num_bits
        Counting bits ``t`` (default ``2n``).
    max_attempts
        Maximum number of random bases ``a``.
    max_multiple
        Passed to :func:`qcrypto.quantum.postprocess.find_order`.
    order_runner
        Replacement for the quantum step, ``(a, N, t, rng) -> y`` (tests only).
    skip_non_units
        Discard bases with ``gcd(a, N) > 1`` instead of returning the lucky
        factor, so that the factor must come from the quantum step. For
        ``N = 15``, 6 of the 13 bases are non-units. Default ``False`` (Shor).

    Returns
    -------
    ShorResult
        Factor (or ``None``) and the attempt log.

    Raises
    ------
    ValueError
        If ``N < 4`` or ``N`` is prime.

    References
    ----------
    Shor (1997); Beauregard (2003), §1.
    """
    if N < 4:
        msg = f"N must be a composite >= 4, got {N}"
        raise ValueError(msg)
    if is_probable_prime(N, rng):
        msg = f"N={N} is prime; there is nothing to factor"
        raise ValueError(msg)
    if max_attempts < 1:
        msg = f"max_attempts must be >= 1, got {max_attempts}"
        raise ValueError(msg)
    t = default_num_bits(N) if num_bits is None else num_bits
    result = ShorResult(N=N, method="custom" if order_runner else method, num_bits=t)

    def record(attempt: ShorAttempt) -> None:
        result.attempts.append(attempt)
        logger.info("shor(%d): %s", N, attempt.describe())

    if N % 2 == 0:
        record(ShorAttempt(1, "even", factor=2))
        result.factor = 2
        return result
    power = perfect_power(N)
    if power is not None:
        record(ShorAttempt(1, "perfect_power", factor=power[0]))
        result.factor = power[0]
        return result

    def default_runner(a: int, n_mod: int, bits: int, gen: np.random.Generator) -> int:
        return run_order_finding(a, n_mod, bits, gen, method=method)

    runner = order_runner or default_runner
    for index in range(1, max_attempts + 1):
        a = randrange(rng, 2, N)
        g = math.gcd(a, N)
        if g > 1 and skip_non_units:
            record(ShorAttempt(index, "gcd_skipped", a=a))
            continue
        if g > 1:
            record(ShorAttempt(index, "gcd", a=a, factor=g))
            result.factor = g
            return result
        y = runner(a, N, t, rng)
        r = find_order(a, N, y, t, max_multiple=max_multiple)
        if r is None:
            record(ShorAttempt(index, "order_not_found", a=a, measurement=y))
            continue
        f = factor_from_order(a, N, r)
        if f is None:
            outcome: Outcome = "odd_order" if r % 2 else "trivial_root"
            record(ShorAttempt(index, outcome, a=a, measurement=y, order=r))
            continue
        record(ShorAttempt(index, "factor", a=a, measurement=y, order=r, factor=f))
        result.factor = f
        return result
    return result
