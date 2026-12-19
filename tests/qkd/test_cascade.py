"""Tests for Cascade: exact leakage on constructed cases, correctness and efficiency."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from qcrypto.common.entropy import binary_entropy
from qcrypto.qkd.cascade import cascade, initial_block_size


def _pair(rng, n, q):
    a = rng.integers(0, 2, n, dtype=np.uint8)
    return a, a ^ (rng.random(n) < q).astype(np.uint8)


def test_initial_block_size():
    assert initial_block_size(0.1, 10_000) == 8  # ceil(7.3)
    assert initial_block_size(0.02, 10_000) == 37
    assert initial_block_size(0.0, 500) == 500
    assert initial_block_size(0.5, 1) == 1
    with pytest.raises(ValueError, match="qber"):
        initial_block_size(1.5, 10)


@pytest.mark.parametrize("pos", [0, 517, 1023])
def test_single_error_exact_leakage(rng, pos):
    """One error, n = 1024, k1 = 8: 128 + log2(8) parities in pass 1, then n/k_i - 1 per pass."""
    a = rng.integers(0, 2, 1024, dtype=np.uint8)
    b = a.copy()
    b[pos] ^= 1
    res = cascade(a, b, 0.1, rng)
    assert res.block_sizes == (8, 16, 32, 64)
    assert res.success
    assert res.flips == 1
    assert res.leak_per_pass == (128 + 3, 63, 31, 15)
    assert res.leaked_bits == 240


def test_no_errors_leaks_only_block_parities(rng):
    a = rng.integers(0, 2, 1000, dtype=np.uint8)
    res = cascade(a, a.copy(), 0.05, rng)  # k1 = 15: blocks 67, 34, 17, 9
    assert res.flips == 0
    assert res.leaked_bits == 67 + 33 + 16 + 8
    np.testing.assert_array_equal(res.corrected, a)


def test_two_errors_in_one_first_pass_block_are_found_by_backtracking(rng):
    """An even number of errors hides from pass 1 and must be caught later and cascaded back."""
    n = 4096
    a = rng.integers(0, 2, n, dtype=np.uint8)
    b = a.copy()
    b[[3, 5]] ^= 1  # both in the first k1 = 8 block
    res = cascade(a, b, 0.1, rng)
    assert res.success
    assert res.flips == 2
    assert res.leak_per_pass[0] == n // 8  # pass 1 sees nothing


@settings(max_examples=40, deadline=None)
@given(
    n=st.integers(1, 400),
    q=st.floats(0.0, 0.15),
    seed=st.integers(0, 2**32 - 1),
)
def test_cascade_invariants(n, q, seed):
    rng = np.random.default_rng(seed)
    a, b = _pair(rng, n, q)
    res = cascade(a, b, max(q, 0.01), rng)
    assert res.initial_errors == int(np.sum(a != b))
    assert res.residual_errors == int(np.sum(a != res.corrected))
    # Every flip fixes or creates exactly one disagreement.
    assert res.residual_errors % 2 == (res.initial_errors - res.flips) % 2
    assert res.leaked_bits >= 1
    assert sum(res.leak_per_pass) == res.leaked_bits


@pytest.mark.parametrize("q", [0.01, 0.05, 0.10])
def test_cascade_corrects_and_efficiency_band(q):
    rng = np.random.default_rng(int(q * 1000))
    fs = []
    for _ in range(30):
        a, b = _pair(rng, 10_000, q)
        res = cascade(a, b, q, rng)
        assert res.success
        fs.append(res.efficiency())
    # Leakage can never beat the Shannon limit, and original Cascade stays within ~25 % of it.
    assert 1.0 < np.mean(fs) < 1.25


def test_efficiency_definition(rng):
    a, b = _pair(rng, 2000, 0.05)
    res = cascade(a, b, 0.05, rng)
    q = res.initial_errors / 2000
    assert res.efficiency() == pytest.approx(res.leaked_bits / (2000 * binary_entropy(q)))
    clean = cascade(a, a.copy(), 0.05, rng)
    assert math.isinf(clean.efficiency())


def test_cascade_validation_and_edge_cases(rng):
    with pytest.raises(ValueError, match="equal length"):
        cascade([0, 1], [0], 0.1, rng)
    with pytest.raises(ValueError, match="passes"):
        cascade([0], [0], 0.1, rng, passes=0)
    with pytest.raises(ValueError, match="first_block"):
        cascade([0, 1], [0, 1], 0.1, rng, first_block=0)
    empty = cascade([], [], 0.1, rng)
    assert empty.leaked_bits == 0
    assert empty.success
    one = cascade([1], [0], 0.5, rng)
    assert one.success
