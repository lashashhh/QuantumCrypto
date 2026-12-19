"""Quadratic sieve (QS): factor ``N`` by finding a congruence of squares ``X² ≡ Y² (mod N)``.

**Idea.** For ``x`` near ``√N`` the number ``Q(x) = x² − N`` is small (about
``2|x − √N|·√N``), so it is relatively likely to be *B-smooth*: a product of
primes ``≤ B``. Each smooth ``Q(x)`` is a *relation* ``x² ≡ Q(x) (mod N)``.
With more relations than primes, linear algebra over GF(2) on the exponent
vectors finds a subset whose ``Q`` values multiply to a perfect square ``Y²``;
with ``X = Π x`` this gives ``X² ≡ Y² (mod N)``, and ``gcd(X − Y, N)`` is a proper
factor with probability at least 1/2 for ``N = pq``.

**Steps** (as implemented):

1. *Factor base*: ``−1``, ``2`` and the odd primes ``p ≤ B`` with Legendre symbol
   ``(N/p) = 1`` (only these can divide some ``Q(x)``), with the two square roots
   ``±t_p`` of ``N`` mod ``p`` (Tonelli–Shanks).
2. *Sieving with logarithms*: on blocks of ``x`` on both sides of ``√N``, add
   ``log p`` at every ``x ≡ ±t_p (mod p)``. Positions whose total comes within a
   slack of ``log|Q(x)|`` are candidates (prime powers are not sieved, hence
   the slack).
3. *Trial division* of each candidate over the factor base keeps the smooth ones.
4. *Gaussian elimination over GF(2)* (rows stored as Python ``int`` bit masks)
   finds dependencies among the exponent vectors mod 2.
5. *Square root*: for each dependency ``X = Π x mod N`` and
   ``Y = Π p^{e_p/2} mod N``; return ``gcd(X − Y, N)`` if it is proper.

**Cost.** With ``B ≈ L^{1/2}``, ``L = exp(√(ln N · ln ln N))``, the heuristic
running time is ``L_N[1/2, 1] = L^{1 + o(1)}`` (Pomerance). The operation count
reported here is the number of sieve positions examined.

This is the textbook single-polynomial QS (no multiple polynomials, no large-prime
variation), adequate for ``N`` up to roughly 100 bits in pure Python.

References
----------
C. Pomerance, "The quadratic sieve factoring algorithm", in T. Beth, N. Cot &
I. Ingemarsson (eds.), *Advances in Cryptology*, Lecture Notes in Computer Science,
Springer (1985), 169–182, doi:10.1007/3-540-39757-4_17 (metadata checked on Crossref;
the paper itself was not read, so no pinpoints are given).
R. Crandall & C. Pomerance, *Prime Numbers: A Computational Perspective*,
2nd ed., Springer (2005) (quadratic sieve; GF(2) linear algebra; square roots).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qcrypto.classical.attacks.base import FactorResult
from qcrypto.classical.numtheory import legendre, perfect_power, sqrt_mod_prime
from qcrypto.classical.primes import is_strong_probable_prime, small_primes

__all__ = [
    "QSParameters",
    "default_parameters",
    "factor_base",
    "find_dependencies",
    "quadratic_sieve",
]

METHOD = "quadratic_sieve"
_PRIME_TEST_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
OPERATION = "sieve position"


@dataclass(frozen=True)
class QSParameters:
    """Smoothness bound ``B``, sieve block length and extra relations wanted."""

    bound: int
    block: int
    extra: int = 10


def default_parameters(n: int) -> QSParameters:
    """Return ``B = ⌈2·L^{1/2}⌉`` (at least 200) and a block of ``max(10B, 20 000)`` positions.

    ``L^{1/2} = exp(½√(ln N · ln ln N))`` is the asymptotically optimal order of ``B``
    (Pomerance 1985); the constant 2 and the block length were tuned for 40–100 bit
    ``N`` in pure Python. The floor keeps small ``N`` from getting a factor base of a
    handful of primes, whose smooth values thin out faster than relations accumulate.
    """
    ln_n = math.log(n)
    half_l = math.exp(0.5 * math.sqrt(ln_n * math.log(ln_n)))
    bound = max(200, math.ceil(2 * half_l))
    return QSParameters(bound=bound, block=max(10 * bound, 20_000))


def factor_base(n: int, bound: int) -> tuple[list[int], list[int]]:
    """Return the primes ``p ≤ bound`` that divide some ``x² − n``, with a root of ``n`` mod each.

    ``p = 2`` is always included (root ``1`` for odd ``n``); an odd prime is included
    iff ``(n/p) = 1``.

    References
    ----------
    Pomerance (1985); Crandall & Pomerance (2005).
    """
    primes, roots = [], []
    for p in small_primes(bound):
        if p == 2:
            primes.append(2)
            roots.append(n % 2)
        elif legendre(n, p) == 1:
            primes.append(p)
            roots.append(sqrt_mod_prime(n, p))
    return primes, roots


def find_dependencies(vectors: list[int], n_columns: int) -> list[int]:
    """Return subsets (as bit masks over the rows) whose GF(2) sum of ``vectors`` is zero.

    Gaussian elimination: each row carries a mask of the original rows it is the
    sum of; for every column a pivot row is XOR-ed into all other rows with that
    bit set. Rows that end at zero are dependencies.

    References
    ----------
    Crandall & Pomerance (2005) (linear algebra over GF(2) in the QS).
    """
    rows = [[v, 1 << i] for i, v in enumerate(vectors)]
    used = [False] * len(rows)
    for col in range(n_columns):
        bit = 1 << col
        pivot = next((i for i, r in enumerate(rows) if not used[i] and r[0] & bit), None)
        if pivot is None:
            continue
        used[pivot] = True
        pv, pm = rows[pivot]
        for i, r in enumerate(rows):
            if i != pivot and r[0] & bit:
                r[0] ^= pv
                r[1] ^= pm
    return [m for v, m in rows if v == 0]


def _small_factor(n: int, primes: list[int]) -> int | None:
    for p in primes:
        if n % p == 0 and p < n:
            return p
    return None


def _sieve_block(
    n: int,
    root: int,
    start: int,
    length: int,
    primes: list[int],
    roots: list[int],
    logs: np.ndarray,
    slack: float,
) -> list[int]:
    """Return the ``x`` in ``[start, start + length)`` that pass the log-sieve threshold."""
    acc = np.zeros(length, dtype=np.float64)
    for p, t, lp in zip(primes, roots, logs, strict=True):
        for r in {t, (-t) % p}:
            acc[(r - start) % p :: p] += lp
    d = np.arange(start - root, start - root + length, dtype=np.float64)
    q = np.abs(float(root * root - n) + 2.0 * float(root) * d + d * d)
    target = np.log(np.maximum(q, 1.0)) - slack
    return (start + np.flatnonzero(acc >= target)).tolist()


def _relation(x: int, n: int, primes: list[int]) -> int | None:
    """Exponent-parity vector of ``x² − n`` over (−1, primes) if it is smooth, else ``None``.

    Bit 0 is the sign; bit ``j + 1`` is the parity of the exponent of ``primes[j]``.
    """
    q = x * x - n  # never 0: perfect squares are handled before sieving
    vec = 1 if q < 0 else 0
    q = abs(q)
    for j, p in enumerate(primes):
        if q % p == 0:
            e = 0
            while q % p == 0:
                q //= p
                e += 1
            if e & 1:
                vec |= 1 << (j + 1)
    return vec if q == 1 else None


def _square_root_step(n: int, xs: list[int], primes: list[int], dependency: int) -> tuple[int, int]:
    """Return ``(X, Y)`` with ``X² ≡ Y² (mod n)`` for one dependency."""
    big_x, total = 1, 1
    for i, x in enumerate(xs):
        if dependency >> i & 1:
            big_x = big_x * x % n
            total *= abs(x * x - n)
    big_y = 1
    for p in primes:
        e = 0
        while total % p == 0:
            total //= p
            e += 1
        big_y = big_y * pow(p, e // 2, n) % n
    return big_x, big_y


def quadratic_sieve(
    n: int, params: QSParameters | None = None, *, max_blocks: int = 10_000
) -> FactorResult:
    """Factor ``n`` with the single-polynomial quadratic sieve (module docstring).

    Parameters
    ----------
    n
        Odd composite to factor (even numbers, perfect powers and numbers with a
        factor ``≤ B`` are handled directly).
    params
        Smoothness bound and block length (default: :func:`default_parameters`).
    max_blocks
        Give up after sieving this many blocks.

    Returns
    -------
    FactorResult
        ``operations`` = sieve positions examined; ``restarts`` = how many times
        relation collection had to resume because every dependency gave a trivial
        gcd.

    References
    ----------
    Pomerance (1985); Crandall & Pomerance (2005).
    """
    if n < 4:
        return FactorResult(n, None, METHOD, 0, OPERATION)
    if n % 2 == 0:
        return FactorResult(n, 2, METHOD, 0, OPERATION)
    power = perfect_power(n)
    if power is not None:
        return FactorResult(n, power[0], METHOD, 0, OPERATION)
    # Primes cannot be factored; strong-probable-prime bases 2…41 (exact below 3.3·10²⁴).
    if all(is_strong_probable_prime(n, a) for a in _PRIME_TEST_BASES):
        return FactorResult(n, None, METHOD, 0, OPERATION)
    params = default_parameters(n) if params is None else params
    small = _small_factor(n, small_primes(params.bound))
    if small is not None:
        return FactorResult(n, small, METHOD, 0, OPERATION)

    primes, roots = factor_base(n, params.bound)
    logs = np.log(np.array(primes, dtype=np.float64))
    slack = 2.5 * math.log(params.bound)
    root = math.isqrt(n) + 1
    wanted = len(primes) + 1 + params.extra
    xs: list[int] = []
    vectors: list[int] = []
    positions = 0
    restarts = 0
    tried = 0
    for k in range(max_blocks):
        # Alternate blocks above and below √N: [r + jB, r + (j+1)B), [r − (j+1)B, r − jB).
        j, side = divmod(k, 2)
        start = root + j * params.block if side == 0 else root - (j + 1) * params.block
        length = params.block
        if start < 1:  # below √N stop at x = 1 (x and −x give the same Q(x))
            length += start - 1
            start = 1
            if length <= 0:
                continue
        positions += length
        for x in _sieve_block(n, root, start, length, primes, roots, logs, slack):
            vec = _relation(x, n, primes)
            if vec is not None:
                xs.append(x)
                vectors.append(vec)
        if len(xs) < wanted:
            continue
        for dep in find_dependencies(vectors, len(primes) + 1):
            if dep >> tried == 0:
                continue  # only dependencies that involve a new relation
            big_x, big_y = _square_root_step(n, xs, primes, dep)
            g = math.gcd(big_x - big_y, n)
            if 1 < g < n:
                return FactorResult(n, g, METHOD, positions, OPERATION, restarts)
        tried = len(xs)
        wanted = len(xs) + params.extra
        restarts += 1
    return FactorResult(n, None, METHOD, positions, OPERATION, restarts)
