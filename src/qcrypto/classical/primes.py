"""Primality testing and random prime generation.

The Miller–Rabin test rests on two facts that hold when ``n`` is an odd prime.
Write ``n − 1 = 2^s d`` with ``d`` odd. By Fermat, ``a^{n−1} ≡ 1``. Because
``Z_n`` is a field, the only square roots of 1 are ±1. So the sequence
``a^d, a^{2d}, …, a^{2^s d}`` either starts at 1 or reaches −1 before it reaches 1.
A base ``a`` for which this fails is a *witness* that ``n`` is composite. For
composite odd ``n`` at least 3/4 of the bases in ``[1, n−1]`` are witnesses
(Rabin 1980), so ``t`` random bases wrongly accept with probability ≤ ``4^{−t}``.
Unlike the plain Fermat test, Carmichael numbers (561, 1105, 1729, …) cannot fool
Miller–Rabin.

For ``n < ψ_13 = 3 317 044 064 679 887 385 961 981 ≈ 3.3·10^24`` the 13 bases
2, 3, …, 41 give a *proven* correct answer, since ``ψ_13`` is the smallest
strong pseudoprime to all of them (Sorenson & Webster 2017, Theorem 1.1).

References
----------
M. O. Rabin, "Probabilistic algorithm for testing primality", J. Number Theory
12 (1980), 128–138.
G. L. Miller, "Riemann's hypothesis and tests for primality", J. Comput. Syst.
Sci. 13 (1976), 300–317.
J. Sorenson & J. Webster, "Strong pseudoprimes to twelve prime bases",
Math. Comp. 86 (2017), 985–1003, Theorem 1.1 (gives ψ_12 and ψ_13).
I. Damgård, P. Landrock & C. Pomerance, "Average case error estimates for the
strong probable prime test", Math. Comp. 61 (1993), 177–194.
Crandall & Pomerance (2005) (probable primes and the Miller–Rabin test).
"""

from __future__ import annotations

import math

import numpy as np

from qcrypto.common.rng import randbits, randrange

__all__ = [
    "DETERMINISTIC_LIMIT",
    "is_probable_prime",
    "is_strong_probable_prime",
    "next_prime",
    "random_prime",
    "random_safe_prime",
    "random_semiprime",
    "random_smooth_prime",
    "small_primes",
]

#: Every n below this bound is classified exactly by the bases 2, 3, …, 41.
DETERMINISTIC_LIMIT = 3_317_044_064_679_887_385_961_981
_DETERMINISTIC_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
DEFAULT_ROUNDS = 40  # error ≤ 4^-40 = 2^-80 in the worst case


def small_primes(limit: int) -> list[int]:
    """Return all primes ``<= limit`` with the sieve of Eratosthenes.

    Cross out the multiples ``p², p² + p, …`` of each prime ``p <= √limit``;
    the numbers left are prime. Time ``O(limit · log log limit)``.

    Parameters
    ----------
    limit
        Upper bound (inclusive). Must be ``<= 10^8`` to keep memory reasonable.

    Returns
    -------
    list of int
    """
    if limit > 10**8:
        raise ValueError("limit too large for an in-memory sieve")
    if limit < 2:
        return []
    is_prime = np.ones(limit + 1, dtype=bool)
    is_prime[:2] = False
    for p in range(2, math.isqrt(limit) + 1):
        if is_prime[p]:
            is_prime[p * p :: p] = False
    return np.flatnonzero(is_prime).tolist()


# Trial division by all primes below _SIEVE_LIMIT, done with one gcd against
# their product, removes about 92 % of random odd candidates before the
# (much more expensive) Miller–Rabin rounds.
_SIEVE_LIMIT = 1000
_SMALL_PRIMES = small_primes(_SIEVE_LIMIT)
_SMALL_PRIME_SET = frozenset(_SMALL_PRIMES)
_SMALL_PRIMORIAL = math.prod(_SMALL_PRIMES)


def is_strong_probable_prime(n: int, a: int) -> bool:
    """Return whether odd ``n`` passes one Miller–Rabin round with base ``a``.

    With ``n − 1 = 2^s d``, ``d`` odd, ``n`` passes if ``a^d ≡ 1 (mod n)`` or
    ``a^{2^j d} ≡ −1 (mod n)`` for some ``0 <= j < s``. Every prime passes for
    every base not divisible by it. A composite that passes is a *strong
    pseudoprime* to base ``a``.

    Parameters
    ----------
    n
        Odd integer ``>= 3``.
    a
        Base with ``a mod n != 0``.

    Returns
    -------
    bool
        ``False`` means ``n`` is certainly composite.
    """
    if n < 3 or n % 2 == 0:
        raise ValueError("n must be an odd integer >= 3")
    if a % n == 0:
        raise ValueError("base must not be divisible by n")
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x in (1, n - 1):
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
        if x == 1:  # reached 1 without passing through −1: non-trivial √1 exists
            return False
    return False


def is_probable_prime(
    n: int, rng: np.random.Generator | None = None, rounds: int = DEFAULT_ROUNDS
) -> bool:
    """Miller–Rabin primality test.

    1. ``n <= 1000``: table lookup. Otherwise, reject ``n`` if it shares a factor
       with the product of the primes below 1000 (trial division).
    2. ``n < DETERMINISTIC_LIMIT`` (≈ 3.3·10^24): bases 2, …, 41. The answer is
       **exact** (Sorenson & Webster 2017); no randomness is used.
    3. Otherwise: ``rounds`` uniformly random bases from ``[2, n − 2]``. A prime
       is always accepted (no false negatives). A composite is accepted with
       probability at most ``4^{−rounds}`` (Rabin 1980); for random candidates
       during prime generation the real error is far smaller (Damgård,
       Landrock & Pomerance 1993).

    Parameters
    ----------
    n
        Integer to test.
    rng
        Source of random bases. Required only in case 3.
    rounds
        Number of random bases in case 3, ``>= 1``.

    Returns
    -------
    bool
        ``True`` if ``n`` is (probably) prime.
    """
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    if n <= _SIEVE_LIMIT:
        return n in _SMALL_PRIME_SET
    if math.gcd(n, _SMALL_PRIMORIAL) != 1:
        return False
    if n < DETERMINISTIC_LIMIT:
        return all(is_strong_probable_prime(n, a) for a in _DETERMINISTIC_BASES)
    if rng is None:
        raise ValueError("an rng is required to test n >= DETERMINISTIC_LIMIT")
    return all(is_strong_probable_prime(n, randrange(rng, 2, n - 1)) for _ in range(rounds))


def random_prime(bits: int, rng: np.random.Generator, rounds: int = DEFAULT_ROUNDS) -> int:
    """Return a uniformly chosen random prime whose two top bits are set.

    Draws fresh random odd ``bits``-bit candidates with the top two bits forced
    to 1 until one passes :func:`is_probable_prime`. By the prime number theorem
    about ``ln(2^bits) / 2`` odd candidates are needed on average. Fresh draws
    (instead of searching upwards from one random start) make every prime in
    the range equally likely. Forcing the top two bits means
    ``p ≥ 1.5 · 2^{bits−1}``, so a product of a ``b_1``-bit and a ``b_2``-bit
    prime always has exactly ``b_1 + b_2`` bits.

    Parameters
    ----------
    bits
        Bit length, ``>= 2``.
    rng
        Source of randomness.
    rounds
        Miller–Rabin rounds for large candidates.

    Returns
    -------
    int
        A prime in ``[3 · 2^{bits−2}, 2^bits)``.
    """
    if bits < 2:
        raise ValueError("bits must be at least 2")
    top = (1 << (bits - 1)) | (1 << (bits - 2))
    while True:
        candidate = randbits(rng, bits) | top | 1
        if is_probable_prime(candidate, rng, rounds):
            return candidate


def random_safe_prime(bits: int, rng: np.random.Generator, rounds: int = DEFAULT_ROUNDS) -> int:
    """Return a random *safe prime* ``p = 2q + 1`` (``q`` prime) with its two top bits set.

    For a safe prime, ``p − 1 = 2q`` has a huge prime factor, so Pollard's
    ``p − 1`` method needs a smoothness bound ``B >= q`` and fails in practice.
    Safe primes are much rarer than primes (about ``1/ln²`` density), so this
    is slow above a few hundred bits; it is meant for small demonstration keys.

    Parameters
    ----------
    bits
        Bit length of ``p``, ``>= 3``.
    rng
        Source of randomness.
    rounds
        Miller–Rabin rounds for large candidates.

    Returns
    -------
    int
    """
    if bits < 3:
        raise ValueError("bits must be at least 3")
    # q with its top two bits set gives p = 2q + 1 with its top two bits set.
    q_bits = bits - 1
    top = (1 << (q_bits - 1)) | (1 << (q_bits - 2)) if q_bits >= 2 else 1
    while True:
        q = randbits(rng, q_bits) | top | 1
        p = 2 * q + 1
        # Test the cheaper-to-reject p first: both must be prime.
        if is_probable_prime(p, rng, rounds) and is_probable_prime(q, rng, rounds):
            return p


def random_smooth_prime(
    bits: int, rng: np.random.Generator, bound: int, rounds: int = DEFAULT_ROUNDS
) -> int:
    """Return a random ``bits``-bit prime ``p`` such that ``p − 1`` is ``bound``-smooth.

    Construction: ``p − 1 = 2 · q_1 q_2 ⋯ q_r`` with *distinct* odd primes
    ``q_i <= bound``, taken in random order until the product reaches
    ``bits`` bits; retry until ``p`` has exactly ``bits`` bits and is prime.
    Since every prime power dividing ``p − 1`` is itself ``<= bound`` (the
    number is *powersmooth*), Pollard's ``p − 1`` method with smoothness bound
    ``bound`` is guaranteed to find ``p``.

    Parameters
    ----------
    bits
        Bit length of ``p``, ``>= 3``.
    rng
        Source of randomness.
    bound
        Smoothness bound ``B >= 3``. The product of all odd primes up to ``B``
        must have at least ``bits`` bits.
    rounds
        Miller–Rabin rounds for large candidates.

    Returns
    -------
    int

    References
    ----------
    J. M. Pollard, "Theorems on factorization and primality testing",
    Proc. Cambridge Philos. Soc. 76 (1974), 521–528.
    """
    if bits < 3:
        raise ValueError("bits must be at least 3")
    if bound < 3:
        raise ValueError("bound must be at least 3")
    odd_primes = small_primes(bound)[1:]
    if (2 * math.prod(odd_primes)).bit_length() < bits + 8:
        raise ValueError(f"bound {bound} is too small to build {bits}-bit smooth primes")
    lo, hi = 1 << (bits - 1), 1 << bits
    while True:
        m = 2
        for idx in rng.permutation(len(odd_primes)):
            m *= odd_primes[idx]
            if m + 1 >= lo:
                break
        p = m + 1
        if p < hi and is_probable_prime(p, rng, rounds):
            return p


def next_prime(n: int, rng: np.random.Generator | None = None) -> int:
    """Return the smallest prime strictly greater than ``n``.

    Tests ``n + 1, n + 2, …`` (odd numbers only) with :func:`is_probable_prime`.
    By the prime number theorem the gap is ``O(log n)`` on average. ``rng`` is
    needed once the candidates exceed :data:`DETERMINISTIC_LIMIT`.
    """
    if n < 2:
        return 2
    candidate = n + 1 if n % 2 == 0 else n + 2
    while not is_probable_prime(candidate, rng):
        candidate += 2
    return candidate


def random_semiprime(bits: int, rng: np.random.Generator) -> tuple[int, int, int]:
    """Return ``(n, p, q)``: a random balanced RSA-like modulus ``n = pq`` of exactly ``bits`` bits.

    ``p`` has ``⌊bits/2⌋`` bits and ``q`` the rest, both drawn with
    :func:`random_prime` (top two bits set, so the product has exactly
    ``bits`` bits), and ``p != q``. These are the inputs of the factoring
    benchmarks, where the smaller factor is ``≈ √n``, the hardest case for
    trial division and Pollard's rho.

    Parameters
    ----------
    bits
        Bit length of ``n``, ``>= 8``.
    rng
        Source of randomness.

    Returns
    -------
    tuple of int
    """
    if bits < 8:
        raise ValueError("bits must be at least 8")
    p = random_prime(bits // 2, rng)
    while (q := random_prime(bits - bits // 2, rng)) == p:
        pass
    return p * q, p, q
