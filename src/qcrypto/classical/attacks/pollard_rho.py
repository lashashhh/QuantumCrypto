"""Pollard's rho method, with Floyd's and Brent's cycle detection.

Iterate the pseudo-random map ``f(x) = x² + c (mod n)``. Reduced modulo an
unknown prime factor ``p`` of ``n``, the sequence ``x_{i+1} = f(x_i) mod p``
lives in a set of size ``p``. By the birthday paradox it repeats after about
``√(πp/2)`` steps and then cycles (the shape of the letter ρ). When
``x_i ≡ x_j (mod p)`` but ``x_i ≢ x_j (mod n)``, ``gcd(x_i − x_j, n)`` is a
non-trivial factor. Expected cost: ``O(√p)`` evaluations of ``f``, i.e.
``O(N^{1/4})`` for a balanced RSA modulus. This is still exponential in the
bit length, but with half the exponent of trial division.

* **Floyd** ("tortoise and hare"): compare ``x_i`` with ``x_{2i}``. Three
  ``f``-evaluations and one gcd per step.
* **Brent**: compare ``x`` with the values after it in blocks of doubling
  length ``r = 1, 2, 4, …``, and multiply the differences together so that
  only one gcd is needed per ``m`` steps. If that product happens to contain
  all factors of ``n`` (gcd = ``n``), back up and redo the last block one gcd
  at a time. Brent's abstract reports the resulting factoring method to be
  about 24 % faster than Pollard's original (Floyd-based) version.

Operation count: the number of evaluations of ``f`` (one modular squaring
each). This is the dominant cost and the natural unit for comparison with
Shor's modular multiplications.

References
----------
J. M. Pollard, "A Monte Carlo method for factorization", BIT 15 (1975), 331–334.
R. P. Brent, "An improved Monte Carlo factorization algorithm", BIT 20 (1980), 176–184.
Crandall & Pomerance (2005) (Pollard rho method).
P. Flajolet & A. M. Odlyzko, "Random mapping statistics", EUROCRYPT '89,
LNCS 434 (1990), 329–354 (rho length of a random mapping).
"""

from __future__ import annotations

import math

import numpy as np

from qcrypto.classical.attacks.base import FactorResult
from qcrypto.common.rng import randrange

__all__ = ["pollard_rho_brent", "pollard_rho_floyd", "rho_expected_steps"]

OPERATION = "f-evaluation"


def rho_expected_steps(p: int) -> float:
    """Heuristic expected number of steps before ``x_i mod p`` repeats: ``√(πp/2)``.

    This is the expected rho length ``μ + λ`` of a random mapping on ``p``
    points (birthday paradox; Flajolet & Odlyzko 1990). For ``x² + c mod p`` we
    measured a mean ratio of 0.99 to this value (seeded, 300 trials at each of
    16, 20 and 24 bits; see PROGRESS_REPORT.md).
    """
    return math.sqrt(math.pi * p / 2.0)


def _random_parameters(n: int, rng: np.random.Generator) -> tuple[int, int]:
    """Draw ``(c, x0)``, avoiding ``c ∈ {0, −2}``, for which ``x² + c`` is degenerate."""
    while True:
        c = randrange(rng, 1, n - 1)
        if c != n - 2:
            return c, randrange(rng, 0, n)


def _trivial(n: int, method: str) -> FactorResult | None:
    """Handle tiny and even inputs; return ``None`` if the main loop should run."""
    if n < 4:
        if n < 2:
            raise ValueError("n must be at least 2")
        return FactorResult(n, None, method, 0, OPERATION)
    if n % 2 == 0:
        return FactorResult(n, 2, method, 0, OPERATION)
    return None


def pollard_rho_floyd(
    n: int,
    rng: np.random.Generator,
    max_steps: int | None = None,
    max_restarts: int = 20,
) -> FactorResult:
    """Pollard's rho with Floyd cycle detection.

    For each random ``(c, x_0)``: set ``x = y = x_0`` and repeat
    ``x ← f(x)``, ``y ← f(f(y))``, ``g = gcd(|x − y|, n)`` until ``g > 1``.
    If ``g = n`` the cycle was found modulo every prime factor at once (or
    ``n`` is prime); restart with new parameters.

    Parameters
    ----------
    n
        Integer ``>= 2`` to factor (normally an odd composite).
    rng
        Source of the random parameters ``c`` and ``x_0``.
    max_steps
        Cap on the total number of ``f``-evaluations over all restarts.
    max_restarts
        Number of parameter changes allowed after a failed run.

    Returns
    -------
    FactorResult
    """
    if (res := _trivial(n, "pollard_rho_floyd")) is not None:
        return res
    evals = 0
    for attempt in range(max_restarts + 1):
        c, x = _random_parameters(n, rng)
        y = x
        g = 1
        while g == 1:
            if max_steps is not None and evals >= max_steps:
                return FactorResult(n, None, "pollard_rho_floyd", evals, OPERATION, attempt)
            x = (x * x + c) % n  # tortoise: one step
            y = (y * y + c) % n  # hare: two steps
            y = (y * y + c) % n
            evals += 3
            g = math.gcd(x - y, n)
        if g != n:
            return FactorResult(n, g, "pollard_rho_floyd", evals, OPERATION, attempt)
    return FactorResult(n, None, "pollard_rho_floyd", evals, OPERATION, max_restarts)


def pollard_rho_brent(
    n: int,
    rng: np.random.Generator,
    max_steps: int | None = None,
    max_restarts: int = 20,
    batch: int = 128,
) -> FactorResult:
    """Pollard's rho with Brent's cycle detection and batched gcds.

    Brent (1980): keep ``x`` fixed while ``y`` walks the
    next ``r`` steps; then set ``x ← y`` and double ``r``. A cycle of length λ
    is found once ``r ≥ λ``. The differences ``|x − y|`` are multiplied
    together modulo ``n`` and one gcd is taken per ``batch`` steps. Since
    ``gcd(∏ d_i, n) > 1`` iff some ``gcd(d_i, n) > 1``, no factor is missed,
    but the product can contain *every* factor (gcd = ``n``). Then the last
    batch is replayed one gcd at a time from the saved point ``ys``.

    Parameters
    ----------
    n
        Integer ``>= 2`` to factor (normally an odd composite).
    rng
        Source of the random parameters ``c`` and ``x_0``.
    max_steps
        Cap on the total number of ``f``-evaluations over all restarts. It is
        checked before each batch, so it can be exceeded by up to one block of
        ``r`` steps.
    max_restarts
        Number of parameter changes allowed after a failed run.
    batch
        Number of differences multiplied together before each gcd (Brent's ``m``).

    Returns
    -------
    FactorResult
    """
    if (res := _trivial(n, "pollard_rho_brent")) is not None:
        return res
    if batch < 1:
        raise ValueError("batch must be at least 1")
    evals = 0
    for attempt in range(max_restarts + 1):
        c, y = _random_parameters(n, rng)
        r, q, g = 1, 1, 1
        x = ys = y
        while g == 1:
            x = y  # fix the comparison point
            for _ in range(r):  # advance y by r steps (no comparisons yet)
                y = (y * y + c) % n
            evals += r
            k = 0
            while k < r and g == 1:
                if max_steps is not None and evals >= max_steps:
                    return FactorResult(n, None, "pollard_rho_brent", evals, OPERATION, attempt)
                ys = y  # save the start of this batch for backtracking
                for _ in range(min(batch, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                    evals += 1
                g = math.gcd(q, n)
                k += batch
            r *= 2
        if g == n:  # the batch product swallowed all factors: replay it one gcd at a time
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                evals += 1
                g = math.gcd(x - ys, n)
        if g != n:
            return FactorResult(n, g, "pollard_rho_brent", evals, OPERATION, attempt)
    return FactorResult(n, None, "pollard_rho_brent", evals, OPERATION, max_restarts)
