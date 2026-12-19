"""Fermat's factoring method: fast when the two factors are close.

An odd ``n = pq`` with ``q ≤ p`` is a difference of squares:
``n = a² − b²`` with ``a = (p + q)/2`` and ``b = (p − q)/2``. Fermat tries
``a = ⌈√n⌉, ⌈√n⌉ + 1, …`` until ``a² − n`` is a perfect square ``b²``, then
returns ``a − b = q``.

**Cost.** The number of steps is ``(p + q)/2 − ⌈√n⌉ + 1``. Since
``(p + q)/2 − √(pq) = (√p − √q)²/2 ≈ (p − q)² / (8√n)``, the method is
instantaneous for primes closer than about ``n^{1/4}``. This is the reason
key generators must not pick ``q`` near ``p``. For random balanced primes it is
exponential (``Θ(√n)`` in the worst case).

References
----------
Crandall & Pomerance (2005) (Fermat's method); D. Boneh, "Twenty years of attacks on the
RSA cryptosystem" (1999); H. Böck, "Fermat factorization in the wild",
IACR ePrint 2023/026 (real keys broken this way).
"""

from __future__ import annotations

import math

from qcrypto.classical.attacks.base import FactorResult

__all__ = ["fermat", "fermat_expected_steps"]

OPERATION = "square test"


def fermat_expected_steps(p: int, q: int) -> int:
    """Exact number of square tests Fermat's method needs for ``n = pq`` (``p, q`` odd).

    Equals ``(p + q)/2 − ⌈√(pq)⌉ + 1``; useful to check the implementation
    and to explain why close primes are weak.
    """
    if p % 2 == 0 or q % 2 == 0:
        raise ValueError("p and q must be odd")
    n = p * q
    a0 = math.isqrt(n)
    if a0 * a0 < n:
        a0 += 1
    return (p + q) // 2 - a0 + 1


def fermat(n: int, max_steps: int | None = None) -> FactorResult:
    """Factor odd ``n`` as a difference of squares.

    Parameters
    ----------
    n
        Integer ``>= 2``. Even ``n`` returns the factor 2 immediately.
    max_steps
        Give up after this many square tests. Default: no limit other than the
        natural end ``a = (n + 1)/2``, where only the trivial ``n = 1 · n``
        remains (so a prime ``n`` without a limit takes ``Θ(n)`` steps).

    Returns
    -------
    FactorResult
        ``factor = a − b``, the factor not exceeding ``√n``. ``operations``
        counts the square tests.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if n % 2 == 0:
        return FactorResult(n, 2 if n > 2 else None, "fermat", 0, OPERATION)
    a = math.isqrt(n)
    if a * a < n:
        a += 1
    b2 = a * a - n
    last_a = (n + 1) // 2  # a = (n+1)/2, b = (n−1)/2 is the trivial representation
    steps = 0
    while a < last_a and (max_steps is None or steps < max_steps):
        steps += 1
        b = math.isqrt(b2)
        if b * b == b2:
            return FactorResult(n, a - b, "fermat", steps, OPERATION)
        b2 += 2 * a + 1  # (a+1)² − n = a² − n + 2a + 1
        a += 1
    return FactorResult(n, None, "fermat", steps, OPERATION)
