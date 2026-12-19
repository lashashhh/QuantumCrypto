"""Tests for Toeplitz hashing, error verification and the secret key length."""

import itertools
import math

import numpy as np
import pytest

from qcrypto.common.entropy import binary_entropy
from qcrypto.qkd.privacy_amp import (
    random_toeplitz_seed,
    secret_key_length,
    toeplitz_hash,
    toeplitz_matrix,
    verify_keys,
)


def test_toeplitz_matrix_structure():
    seed = np.array([1, 0, 1, 1, 0, 0], dtype=np.uint8)  # n = 4, m = 3
    t = toeplitz_matrix(seed, 4, 3)
    assert t.shape == (3, 4)
    for i, j in itertools.product(range(2), range(3)):
        assert t[i, j] == t[i + 1, j + 1]  # constant diagonals
    assert t[0].tolist() == [seed[3], seed[2], seed[1], seed[0]]


@pytest.mark.parametrize(("n", "m"), [(1, 1), (7, 3), (64, 20), (1000, 400), (5000, 64)])
def test_fft_hash_equals_matrix_product(rng, n, m):
    x = rng.integers(0, 2, n, dtype=np.uint8)
    seed = random_toeplitz_seed(rng, n, m)
    expected = (toeplitz_matrix(seed, n, m).astype(np.int64) @ x) % 2
    np.testing.assert_array_equal(toeplitz_hash(x, seed, m), expected)


def test_hash_is_linear(rng):
    n, m = 300, 100
    seed = random_toeplitz_seed(rng, n, m)
    for _ in range(20):
        x = rng.integers(0, 2, n, dtype=np.uint8)
        y = rng.integers(0, 2, n, dtype=np.uint8)
        np.testing.assert_array_equal(
            toeplitz_hash(x ^ y, seed, m), toeplitz_hash(x, seed, m) ^ toeplitz_hash(y, seed, m)
        )
    np.testing.assert_array_equal(toeplitz_hash(np.zeros(n, np.uint8), seed, m), np.zeros(m))


def test_output_length(rng):
    for n, m in [(10, 1), (10, 10), (100, 37), (50_000, 20_000)]:
        out = toeplitz_hash(
            rng.integers(0, 2, n, dtype=np.uint8), random_toeplitz_seed(rng, n, m), m
        )
        assert out.shape == (m,)
        assert set(np.unique(out)) <= {0, 1}
    assert toeplitz_hash([1, 0], [], 0).size == 0


@pytest.mark.parametrize(("n", "m"), [(3, 2), (4, 2), (4, 3)])
def test_universality_exhaustive(n, m):
    """For every x != 0, exactly a 2^-m fraction of all seeds maps x to 0."""
    seeds = list(itertools.product((0, 1), repeat=n + m - 1))
    for x in itertools.product((0, 1), repeat=n):
        if not any(x):
            continue
        zeros = sum(1 for s in seeds if not toeplitz_hash(x, s, m).any())
        assert zeros * 2**m == len(seeds)


def test_verify_keys(rng):
    a = rng.integers(0, 2, 2000, dtype=np.uint8)
    assert verify_keys(a, a.copy(), rng)
    b = a.copy()
    b[1234] ^= 1
    assert not verify_keys(a, b, rng)
    # With 1-bit tags a difference escapes about half the time.
    escapes = sum(verify_keys(a, b, rng, tag_bits=1) for _ in range(400))
    assert 150 < escapes < 250
    assert verify_keys([], [], rng)
    with pytest.raises(ValueError, match="equal length"):
        verify_keys([0, 1], [0], rng)


def test_secret_key_length_formula():
    n, q, leak, t = 100_000, 0.03, 25_000, 64
    expected = math.floor(n * (1 - binary_entropy(q)) - leak - t)
    assert secret_key_length(n, q, leak, t) == expected
    assert secret_key_length(1000, 0.0, 0) == 1000
    assert secret_key_length(1000, 0.2, 600) == 0  # clipped at zero
    assert secret_key_length(1000, 0.7, 0) == 0  # h capped at 1/2 -> rate 0
    with pytest.raises(ValueError, match="non-negative"):
        secret_key_length(-1, 0.1, 0)
    with pytest.raises(ValueError, match="phase_error"):
        secret_key_length(10, 1.5, 0)


def test_validation(rng):
    with pytest.raises(ValueError, match="n and m"):
        random_toeplitz_seed(rng, 0, 1)
    with pytest.raises(ValueError, match="seed must have"):
        toeplitz_hash([0, 1, 1], [0, 1], 2)
    with pytest.raises(ValueError, match="seed must have"):
        toeplitz_matrix([0, 1], 3, 2)
    with pytest.raises(ValueError, match="non-negative"):
        toeplitz_hash([0, 1], [0], -1)
