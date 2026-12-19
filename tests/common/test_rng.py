import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import chisquare

from qcrypto.common.rng import derive_seed, make_rng, randbelow, randbits, randrange, spawn_rngs


def test_same_seed_same_stream():
    assert np.array_equal(make_rng(7).random(10), make_rng(7).random(10))


def test_different_seeds_differ():
    assert not np.array_equal(make_rng(7).random(10), make_rng(8).random(10))


@pytest.mark.parametrize("bad", [-1])
def test_make_rng_rejects_negative(bad):
    with pytest.raises(ValueError, match="non-negative"):
        make_rng(bad)


@pytest.mark.parametrize("bad", [None, 1.5, True, "3"])
def test_make_rng_requires_int(bad):
    with pytest.raises(TypeError):
        make_rng(bad)


def test_spawn_reproducible_and_independent():
    a = [g.random(5) for g in spawn_rngs(make_rng(3), 4)]
    b = [g.random(5) for g in spawn_rngs(make_rng(3), 4)]
    for x, y in zip(a, b, strict=True):
        assert np.array_equal(x, y)
    # children differ from each other
    assert len({tuple(x) for x in a}) == 4


def test_spawn_rejects_negative(rng):
    with pytest.raises(ValueError, match="non-negative"):
        spawn_rngs(rng, -1)


def test_derive_seed_reproducible_and_in_range():
    s1, s2 = derive_seed(make_rng(5)), derive_seed(make_rng(5))
    assert s1 == s2
    assert 0 <= s1 < 2**63


def test_randbits_zero(rng):
    assert randbits(rng, 0) == 0


def test_randbits_rejects_negative(rng):
    with pytest.raises(ValueError, match="non-negative"):
        randbits(rng, -1)


@given(k=st.integers(1, 4096), seed=st.integers(0, 2**32))
def test_randbits_range(k, seed):
    assert 0 <= randbits(make_rng(seed), k) < 2**k


def test_randbits_uses_top_bit():
    # Over many draws of 2048 bits, the maximum should almost surely have full length.
    rng = make_rng(11)
    assert max(randbits(rng, 2048).bit_length() for _ in range(50)) == 2048


def test_randbits_reproducible():
    assert randbits(make_rng(9), 1000) == randbits(make_rng(9), 1000)


@given(n=st.integers(1, 2**2100), seed=st.integers(0, 2**32))
def test_randbelow_range(n, seed):
    assert 0 <= randbelow(make_rng(seed), n) < n


def test_randbelow_one(rng):
    assert all(randbelow(rng, 1) == 0 for _ in range(20))


def test_randbelow_rejects_zero(rng):
    with pytest.raises(ValueError, match="at least 1"):
        randbelow(rng, 0)


def test_randbelow_is_uniform(rng):
    # n = 10 is not a power of two, so rejection sampling is exercised.
    draws = [randbelow(rng, 10) for _ in range(20_000)]
    counts = np.bincount(draws, minlength=10)
    assert chisquare(counts).pvalue > 1e-3


def test_randrange(rng):
    draws = {randrange(rng, 5, 8) for _ in range(200)}
    assert draws == {5, 6, 7}
    with pytest.raises(ValueError, match="empty range"):
        randrange(rng, 3, 3)
