"""Pollard's ``p − 1`` method (stage 1).

Let ``M = ∏_{q prime ≤ B} q^{⌊log_q B⌋}`` be the product of all prime powers up
to ``B``. If a prime ``p | n`` has ``B``-*powersmooth* ``p − 1`` (every prime
power dividing ``p − 1`` is at most ``B``), then ``(p − 1) | M``, so by Fermat
``a^M ≡ 1 (mod p)`` and ``p | gcd(a^M − 1, n)``. Unless the same happens for
every other prime factor of ``n``, the gcd is a non-trivial factor.

The cost depends on ``B``, not on the size of ``p``: about
``B / ln B`` modular exponentiations with small exponents, i.e. ``≈ 1.44·B``
modular multiplications. The method therefore breaks RSA keys with a smooth
``p − 1`` of *any* size, and fails for safe primes ``p = 2p' + 1``, where ``B``
would have to reach ``p'``. That is why old standards recommended "strong
primes". For random primes of cryptographic size the chance that ``p − 1`` is
smooth enough is negligible.

Implementation: raise ``a`` to each prime power in turn and take
``gcd(a − 1, n)`` after every prime. If the gcd jumps from 1 straight to ``n``
(both factors' orders were completed by the same prime), retry that prime one
factor ``q`` at a time; if that still happens, change the base ``a``.

References
----------
J. M. Pollard, "Theorems on factorization and primality testing",
Proc. Cambridge Philos. Soc. 76 (1974), 521–528.
Crandall & Pomerance (2005) (Pollard's p − 1 method).
"""

from __future__ import annotations

import math

from qcrypto.classical.attacks.base import FactorResult
from qcrypto.classical.primes import small_primes

__all__ = ["pollard_pm1"]

OPERATION = "modular multiplication"
_BASES = (2, 3, 5, 7, 11, 13)


def _prime_power_at_most(q: int, bound: int) -> int:
    """Largest power ``q^e <= bound`` (``e >= 1``), computed exactly."""
    qe = q
    while qe * q <= bound:
        qe *= q
    return qe


def _mults(exponent: int) -> int:
    """Modular multiplications used by square-and-multiply for ``exponent``.

    ``(bit length − 1)`` squarings plus ``(popcount − 1)`` multiplications.
    This makes the operation count comparable with rho and with Shor.
    """
    return exponent.bit_length() - 1 + bin(exponent).count("1") - 1


def pollard_pm1(n: int, bound: int) -> FactorResult:
    """Pollard's ``p − 1`` method, stage 1, with smoothness bound ``B``.

    Parameters
    ----------
    n
        Odd integer ``>= 3`` to factor.
    bound
        Smoothness bound ``B >= 2``. Succeeds whenever exactly one "group" of
        the prime factors of ``n`` has ``B``-powersmooth ``p − 1``.

    Returns
    -------
    FactorResult
        ``operations`` counts modular multiplications (square-and-multiply).
    """
    if n < 3:
        raise ValueError("n must be at least 3")
    if bound < 2:
        raise ValueError("bound must be at least 2")
    if n % 2 == 0:
        return FactorResult(n, 2, "pollard_pm1", 0, OPERATION)
    primes = small_primes(bound)
    ops = 0
    for base in _BASES:
        if (g := math.gcd(base, n)) > 1:
            if g < n:
                return FactorResult(n, g, "pollard_pm1", ops, OPERATION)
            continue
        a = base
        for q in primes:
            qe = _prime_power_at_most(q, bound)
            a_before = a
            a = pow(a, qe, n)
            ops += _mults(qe)
            g = math.gcd(a - 1, n)
            if g == 1:
                continue
            if g < n:
                return FactorResult(n, g, "pollard_pm1", ops, OPERATION)
            # g == n: replay this prime power one factor q at a time.
            a = a_before
            while True:
                a = pow(a, q, n)
                ops += _mults(q)
                g = math.gcd(a - 1, n)
                if g > 1:
                    break
            if g < n:
                return FactorResult(n, g, "pollard_pm1", ops, OPERATION)
            break  # still n: every factor has the same order structure; try another base
        else:
            return FactorResult(n, None, "pollard_pm1", ops, OPERATION)  # no factor up to B
    return FactorResult(n, None, "pollard_pm1", ops, OPERATION)
