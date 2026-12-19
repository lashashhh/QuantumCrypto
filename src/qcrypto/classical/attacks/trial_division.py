"""Trial division: the baseline factoring algorithm.

Try ``d = 2, 3, 5, 7, 9, …`` (2, then odd numbers) until ``d | n`` or
``d > √n``. If ``n`` is composite its smallest prime factor ``p`` satisfies
``p ≤ √n``, so the search is complete. It costs about ``p/2`` divisions. For an
RSA modulus with balanced factors ``p ≈ √N`` that is ``Θ(√N) = Θ(2^{n/2})``
for an ``n``-bit modulus: exponential in the input size.

References
----------
R. Crandall & C. Pomerance, *Prime Numbers: A Computational Perspective*,
2nd ed., Springer (2005) (trial division).
"""

from __future__ import annotations

import math

from qcrypto.classical.attacks.base import FactorResult

__all__ = ["trial_division"]

OPERATION = "trial division"


def trial_division(n: int, limit: int | None = None) -> FactorResult:
    """Find the smallest prime factor of ``n`` by trial division.

    Parameters
    ----------
    n
        Integer ``>= 2`` to factor.
    limit
        Largest divisor to try (default ``⌊√n⌋``, which makes the search
        complete). A smaller limit turns this into a partial search for small
        factors.

    Returns
    -------
    FactorResult
        ``factor`` is the smallest prime factor of ``n`` if it is at most the
        limit and smaller than ``n``. It is ``None`` when ``n`` is prime or
        when no factor up to ``limit`` exists. ``operations`` counts the
        candidate divisors tried.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    root = math.isqrt(n)
    bound = root if limit is None else min(limit, root)
    ops = 1
    if n % 2 == 0:
        return FactorResult(n, 2 if n > 2 else None, "trial_division", ops, OPERATION)
    for d in range(3, bound + 1, 2):
        ops += 1
        if n % d == 0:
            return FactorResult(n, d, "trial_division", ops, OPERATION)
    return FactorResult(n, None, "trial_division", ops, OPERATION)
