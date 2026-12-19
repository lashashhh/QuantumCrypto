"""Tests for the quadratic sieve and its number-theory helpers (Legendre, Tonelli–Shanks)."""

import functools
import math

import numpy as np
import pytest
import sympy

from qcrypto.classical.attacks import quadratic_sieve as qs
from qcrypto.classical.attacks.quadratic_sieve import (
    QSParameters,
    default_parameters,
    factor_base,
    find_dependencies,
    quadratic_sieve,
)
from qcrypto.classical.numtheory import legendre, sqrt_mod_prime
from qcrypto.classical.primes import random_semiprime
from qcrypto.common.rng import make_rng

ODD_PRIMES = [3, 5, 7, 11, 13, 17, 41, 97, 113, 7681, 65537]  # several with p ≡ 1 (mod 8)


@pytest.mark.parametrize("p", [3, 5, 7, 11, 13, 17, 41, 97, 113])
def test_legendre_matches_brute_force(p):
    squares = {x * x % p for x in range(1, p)}
    for a in range(p):
        expected = 0 if a == 0 else (1 if a in squares else -1)
        assert legendre(a, p) == expected
        assert legendre(a + 5 * p, p) == expected


@pytest.mark.parametrize("p", ODD_PRIMES)
def test_sqrt_mod_prime_all_residues(p):
    for a in range(min(p, 400)):
        if legendre(a, p) == -1:
            with pytest.raises(ValueError, match="residue"):
                sqrt_mod_prime(a, p)
            continue
        r = sqrt_mod_prime(a, p)
        assert r * r % p == a % p
        assert 0 <= r <= p // 2


def test_sqrt_mod_prime_large_prime_and_p2():
    p = 2**61 - 1
    a = 1234567891011 * 1234567891011 % p
    r = sqrt_mod_prime(a, p)
    assert r * r % p == a
    assert sqrt_mod_prime(1, 2) == 1
    assert sqrt_mod_prime(0, 7) == 0
    with pytest.raises(ValueError, match="odd prime"):
        legendre(3, 2)


def test_factor_base_roots_and_membership():
    n = 1000000016000000063  # (10^9 + 7)(10^9 + 9)
    primes, roots = factor_base(n, 500)
    assert primes[0] == 2
    for p, t in zip(primes, roots, strict=True):
        assert (t * t - n) % p == 0
    odd = [p for p in sympy.primerange(3, 501)]
    assert set(primes) - {2} == {p for p in odd if legendre(n, p) == 1}


def test_find_dependencies_returns_zero_sums():
    rng = np.random.default_rng(7)
    cols = 30
    vectors = [int(v) for v in rng.integers(0, 2**cols, size=40)]
    deps = find_dependencies(vectors, cols)
    assert len(deps) >= 40 - cols
    for mask in deps:
        chosen = [v for i, v in enumerate(vectors) if mask >> i & 1]
        assert chosen
        assert functools.reduce(lambda a, b: a ^ b, chosen) == 0


@pytest.mark.parametrize("bits", [24, 32, 40, 48, 56, 64, 72, 80])
def test_quadratic_sieve_factors_random_semiprimes(bits):
    rng = make_rng(2000 + bits)
    for _ in range(2):
        n, p, q = random_semiprime(bits, rng)
        res = quadratic_sieve(n)
        assert res.success
        assert set(res.factors) == {p, q}
        assert res.method == "quadratic_sieve"
        assert res.operations > 0


def test_known_semiprime_with_unbalanced_factors():
    p, q = 2**31 - 1, 2**61 - 1  # Mersenne primes, N has 92 bits
    res = quadratic_sieve(p * q)
    assert set(res.factors) == {p, q}


def test_trivial_inputs():
    assert quadratic_sieve(3).factor is None
    assert quadratic_sieve(2 * 1000003).factor == 2
    assert quadratic_sieve(1000003**2).factor == 1000003
    assert quadratic_sieve(1000003).factor is None  # prime
    small = quadratic_sieve(101 * 1000003)  # factor below B: trial division
    assert small.factor == 101
    assert small.operations == 0


def test_every_dependency_gives_a_congruence_of_squares():
    n, _, _ = random_semiprime(56, make_rng(31))
    params = default_parameters(n)
    primes, roots = factor_base(n, params.bound)
    logs = np.log(np.array(primes, dtype=np.float64))
    root = math.isqrt(n) + 1
    xs, vectors = [], []
    start = root - params.block
    for x in qs._sieve_block(n, root, start, 2 * params.block, primes, roots, logs, 20.0):
        vec = qs._relation(x, n, primes)
        if vec is not None:
            xs.append(x)
            vectors.append(vec)
    deps = find_dependencies(vectors, len(primes) + 1)
    assert deps
    for dep in deps:
        big_x, big_y = qs._square_root_step(n, xs, primes, dep)
        assert (big_x * big_x - big_y * big_y) % n == 0


def test_sieve_misses_only_smooth_values_rich_in_prime_powers():
    """The log sieve adds log p once (no prime powers), so it may miss a smooth Q(x) only
    when the prime-power excess exceeds the slack; it must find all the others."""
    n, _, _ = random_semiprime(40, make_rng(32))
    primes, roots = factor_base(n, 300)
    logs = np.log(np.array(primes, dtype=np.float64))
    root = math.isqrt(n) + 1
    slack = 2.5 * math.log(300)
    found = set(qs._sieve_block(n, root, root, 5000, primes, roots, logs, slack))
    smooth = {x for x in range(root, root + 5000) if qs._relation(x, n, primes) is not None}
    assert len(smooth) >= 50
    assert len(smooth & found) >= 0.9 * len(smooth)
    for x in smooth - found:
        q, excess = x * x - n, 0.0
        for p in primes:
            e = 0
            while q % p == 0:
                q //= p
                e += 1
            excess += max(e - 1, 0) * math.log(p)
        assert excess > slack - 1e-9


def test_gives_up_after_max_blocks():
    n, _, _ = random_semiprime(64, make_rng(33))
    res = quadratic_sieve(n, QSParameters(bound=300, block=1000), max_blocks=2)
    assert res.factor is None
    assert res.operations == 2000


def test_restarts_when_dependencies_are_trivial(monkeypatch):
    """If every gcd of the first round were trivial the sieve must collect more relations."""
    n, p, q = random_semiprime(48, make_rng(34))
    real = qs._square_root_step
    first_round = {}

    def first_round_trivial(n_, xs, primes, dep):
        first_round.setdefault("size", len(xs))
        x, y = real(n_, xs, primes, dep)
        return (x, x) if len(xs) == first_round["size"] else (x, y)

    monkeypatch.setattr(qs, "_square_root_step", first_round_trivial)
    res = quadratic_sieve(n)
    assert set(res.factors) == {p, q}
    assert res.restarts >= 1


def test_blocks_below_sqrt_n_stop_at_one():
    """Blocks alternate above/below √N; below, they are clipped at x = 1 and then skipped."""
    n, _, _ = random_semiprime(34, make_rng(35))
    root = math.isqrt(n) + 1
    block = 200_000
    assert root < block
    res = quadratic_sieve(n, QSParameters(bound=300, block=block, extra=10**6), max_blocks=4)
    assert res.factor is None
    # [root, root+B) + [1, root) + [root+B, root+2B); the 4th block lies entirely below 1.
    assert res.operations == 2 * block + root - 1
