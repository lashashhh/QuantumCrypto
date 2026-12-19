import math

import pytest
import sympy
from hypothesis import given
from hypothesis import strategies as st

from qcrypto.classical.primes import (
    DETERMINISTIC_LIMIT,
    is_probable_prime,
    is_strong_probable_prime,
    next_prime,
    random_prime,
    random_safe_prime,
    random_smooth_prime,
    small_primes,
)
from qcrypto.common.rng import make_rng, randbits

BASES_TO_41 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]

# Smallest strong pseudoprimes to the first 12 / 13 prime bases (Sorenson & Webster 2017).
PSI_12 = 318_665_857_834_031_151_167_461
PSI_13 = 3_317_044_064_679_887_385_961_981

# The first 16 Carmichael numbers.
CARMICHAEL = [
    561, 1105, 1729, 2465, 2821, 6601, 8911, 10585, 15841, 29341,
    41041, 46657, 52633, 62745, 63973, 75361,
]  # fmt: skip

# Chernick: if 6k+1, 12k+1, 18k+1 are all prime, their product is a Carmichael
# number. These k give 71-, 101- and 191-bit examples (found with sympy); the
# last two are above DETERMINISTIC_LIMIT, so they exercise the random-base branch.
CHERNICK_K = [1_000_051, 1_073_742_435, 1_152_921_504_606_847_306]

MERSENNE_EXPONENTS = [2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521, 607, 1279]


# ---------------------------------------------------------------- sieve


def test_small_primes():
    assert small_primes(1) == []
    assert small_primes(2) == [2]
    assert small_primes(30) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    assert small_primes(100_000) == list(sympy.primerange(2, 100_001))
    with pytest.raises(ValueError, match="too large"):
        small_primes(10**9)


# ---------------------------------------------------------------- Miller–Rabin


def test_exact_below_100k_against_sympy():
    wrong = [n for n in range(-5, 100_000) if is_probable_prime(n) != sympy.isprime(n)]
    assert wrong == []


@given(n=st.integers(0, DETERMINISTIC_LIMIT - 1))
def test_deterministic_range_against_sympy(n):
    assert is_probable_prime(n) == sympy.isprime(n)


@pytest.mark.parametrize("p", MERSENNE_EXPONENTS)
def test_no_false_negatives_mersenne(p, rng):
    assert is_probable_prime(2**p - 1, rng)


def test_no_false_negatives_random_large_primes(rng):
    for bits in (64, 90, 128, 256, 512, 1024):
        for _ in range(5):
            p = sympy.nextprime(randbits(rng, bits))
            assert is_probable_prime(p, rng), p


def test_composite_mersenne_rejected(rng):
    assert not is_probable_prime(2**11 - 1)  # 23 · 89
    assert not is_probable_prime(2**67 - 1, rng)  # Cole 1903: 193707721 · 761838257287


def _check_and_attack_carmichael(n, factors, rng):
    # Check the data: Korselt's criterion (squarefree, p − 1 | n − 1 for all p | n).
    assert math.prod(factors) == n
    assert len(set(factors)) == len(factors) >= 3
    assert all(sympy.isprime(p) and (n - 1) % (p - 1) == 0 for p in factors)
    # The Fermat test is fooled by every base coprime to n …
    assert pow(2 if n % 2 else 3, n - 1, n) == 1
    # … but Miller–Rabin is not.
    assert not is_probable_prime(n, rng)


@pytest.mark.parametrize("n", CARMICHAEL)
def test_carmichael_numbers(n, rng):
    factors = [p for p, e in sympy.factorint(n).items() for _ in range(e)]
    _check_and_attack_carmichael(n, factors, rng)


@pytest.mark.parametrize("k", CHERNICK_K)
def test_large_carmichael_numbers(k, rng):
    factors = [6 * k + 1, 12 * k + 1, 18 * k + 1]
    _check_and_attack_carmichael(math.prod(factors), factors, rng)


def test_strong_pseudoprime_boundary(rng):
    # ψ12 fools bases 2..37 but base 41 catches it.
    assert not sympy.isprime(PSI_12)
    assert all(is_strong_probable_prime(PSI_12, a) for a in BASES_TO_41[:-1])
    assert not is_probable_prime(PSI_12)
    # ψ13 fools all 13 deterministic bases: that is why the exact range stops there,
    # and random bases are used from ψ13 on.
    assert PSI_13 == DETERMINISTIC_LIMIT
    assert all(is_strong_probable_prime(PSI_13, a) for a in BASES_TO_41)
    assert not is_probable_prime(PSI_13, rng)


def test_random_composites_rejected(rng):
    for bits in (100, 256, 1024):
        for _ in range(5):
            p = sympy.nextprime(randbits(rng, bits // 2))
            q = sympy.nextprime(randbits(rng, bits // 2))
            assert not is_probable_prime(p * q, rng)


def test_large_n_requires_rng():
    with pytest.raises(ValueError, match="rng is required"):
        is_probable_prime(2**127 - 1)
    with pytest.raises(ValueError, match="rounds"):
        is_probable_prime(101, rounds=0)


def test_strong_probable_prime_validation():
    assert is_strong_probable_prime(7, 2)
    assert not is_strong_probable_prime(9, 2)
    with pytest.raises(ValueError, match="odd"):
        is_strong_probable_prime(8, 3)
    with pytest.raises(ValueError, match="divisible"):
        is_strong_probable_prime(7, 14)


def test_reproducible_random_rounds():
    n = 2**521 - 1
    assert is_probable_prime(n, make_rng(1)) == is_probable_prime(n, make_rng(1))


# ---------------------------------------------------------------- generation


@pytest.mark.parametrize("bits", [2, 3, 8, 16, 32, 64, 128, 512, 1024])
def test_random_prime(bits, rng):
    p = random_prime(bits, rng)
    assert p.bit_length() == bits
    assert p >> (bits - 2) == 0b11 if bits >= 2 else True  # top two bits set
    assert sympy.isprime(p)


def test_random_prime_reproducible():
    assert random_prime(256, make_rng(42)) == random_prime(256, make_rng(42))
    with pytest.raises(ValueError, match="at least 2"):
        random_prime(1, make_rng(0))


def test_random_prime_spread():
    # 12-bit primes with top bits 11: there are many; draws should not repeat much.
    rng = make_rng(3)
    draws = {random_prime(12, rng) for _ in range(200)}
    assert len(draws) > 50


@pytest.mark.parametrize("bits", [3, 8, 32, 64, 128])
def test_random_safe_prime(bits, rng):
    p = random_safe_prime(bits, rng)
    assert p.bit_length() == bits
    assert sympy.isprime(p)
    assert sympy.isprime((p - 1) // 2)


@pytest.mark.parametrize(("bits", "bound"), [(32, 100), (64, 1000), (256, 2000), (512, 5000)])
def test_random_smooth_prime(bits, bound, rng):
    p = random_smooth_prime(bits, rng, bound)
    assert p.bit_length() == bits
    assert sympy.isprime(p)
    factors = sympy.factorint(p - 1)
    assert max(factors) <= bound
    assert all(q**e <= bound or q == 2 for q, e in factors.items())  # powersmooth


def test_smooth_prime_validation(rng):
    with pytest.raises(ValueError, match="too small"):
        random_smooth_prime(512, rng, 50)
    with pytest.raises(ValueError, match="bound"):
        random_smooth_prime(32, rng, 2)


def test_next_prime(rng):
    assert next_prime(0) == 2
    assert next_prime(2) == 3
    assert next_prime(13) == 17
    assert next_prime(14) == 17
    big = 2**200
    assert next_prime(big, rng) == sympy.nextprime(big)


def test_prime_density_sanity(rng):
    # Fraction of random odd 64-bit numbers that are prime ≈ 2/ln(2^64) ≈ 0.045.
    n = 4000
    hits = sum(is_probable_prime(randbits(rng, 64) | 1 | (1 << 63)) for _ in range(n))
    expected = 2 / (64 * math.log(2))
    assert abs(hits / n - expected) < 0.012
