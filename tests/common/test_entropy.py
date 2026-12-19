import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.optimize import brentq

from qcrypto.common.entropy import (
    binary_entropy,
    binary_entropy_inverse,
    bsc_mutual_information,
    empirical_mutual_information,
    mutual_information,
    shannon_entropy,
)
from qcrypto.common.rng import make_rng

probs = st.floats(0.0, 1.0, allow_nan=False)


# ---------------------------------------------------------------- binary entropy


def test_binary_entropy_known_values():
    assert binary_entropy(0.0) == 0.0
    assert binary_entropy(1.0) == 0.0
    assert binary_entropy(0.5) == pytest.approx(1.0, abs=1e-15)
    # h(1/4) = 2 - (3/4) log2 3
    assert binary_entropy(0.25) == pytest.approx(2 - 0.75 * math.log2(3), abs=1e-14)


def test_shor_preskill_threshold():
    # 1 - 2 h(Q) = 0 at Q ≈ 11.0 % (Shor & Preskill 2000).
    q_star = brentq(lambda q: 1 - 2 * binary_entropy(q), 0.05, 0.2)
    assert q_star == pytest.approx(0.110028, abs=1e-6)


def test_binary_entropy_vectorised():
    out = binary_entropy(np.array([0.0, 0.5, 1.0]))
    assert isinstance(out, np.ndarray)
    np.testing.assert_allclose(out, [0.0, 1.0, 0.0], atol=1e-15)
    assert isinstance(binary_entropy(0.3), float)


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_binary_entropy_domain(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        binary_entropy(bad)


@given(p=probs)
def test_binary_entropy_symmetric_and_bounded(p):
    h = binary_entropy(p)
    assert 0.0 <= h <= 1.0 + 1e-15
    assert h == pytest.approx(binary_entropy(1.0 - p), abs=1e-12)


@given(p=probs, q=probs, t=probs)
def test_binary_entropy_concave(p, q, t):
    mix = t * p + (1 - t) * q
    assert binary_entropy(mix) >= t * binary_entropy(p) + (1 - t) * binary_entropy(q) - 1e-12


@given(p=st.floats(0.0, 0.5))
def test_binary_entropy_inverse_roundtrip(p):
    assert binary_entropy_inverse(binary_entropy(p)) == pytest.approx(p, abs=1e-9)


def test_binary_entropy_inverse_edges():
    assert binary_entropy_inverse(0.0) == 0.0
    assert binary_entropy_inverse(1.0) == 0.5
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        binary_entropy_inverse(1.5)


# ---------------------------------------------------------------- Shannon entropy / MI


def test_shannon_entropy_known():
    assert shannon_entropy([0.25] * 4) == pytest.approx(2.0)
    assert shannon_entropy([1.0, 0.0]) == 0.0
    assert shannon_entropy([0.3, 0.7]) == pytest.approx(binary_entropy(0.3))


@pytest.mark.parametrize(("bad", "msg"), [([0.5, 0.6], "sum to 1"), ([-0.1, 1.1], "non-neg")])
def test_shannon_entropy_validation(bad, msg):
    with pytest.raises(ValueError, match=msg):
        shannon_entropy(bad)


def test_mutual_information_known():
    # independent fair bits: 0 bits
    assert mutual_information([[0.25, 0.25], [0.25, 0.25]]) == pytest.approx(0.0, abs=1e-15)
    # identical fair bits: 1 bit
    assert mutual_information([[0.5, 0.0], [0.0, 0.5]]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="2-D"):
        mutual_information([0.5, 0.5])


@given(q=probs)
def test_bsc_mutual_information_matches_joint(q):
    joint = [[(1 - q) / 2, q / 2], [q / 2, (1 - q) / 2]]
    assert mutual_information(joint) == pytest.approx(bsc_mutual_information(q), abs=1e-12)


def test_empirical_mi_identical_and_independent():
    rng = make_rng(4)
    a = rng.integers(0, 2, 50_000)
    assert empirical_mutual_information(a, a) == pytest.approx(1.0, abs=1e-3)
    b = rng.integers(0, 2, 50_000)
    assert empirical_mutual_information(a, b) < 1e-3


def test_empirical_mi_bsc():
    # Eve guesses each bit with error 1/4 (intercept-resend): I = 1 - h(1/4) ≈ 0.189.
    rng = make_rng(5)
    a = rng.integers(0, 2, 200_000)
    flips = (rng.random(a.size) < 0.25).astype(int)
    est = empirical_mutual_information(a, a ^ flips)
    assert est == pytest.approx(bsc_mutual_information(0.25), abs=5e-3)


def test_empirical_mi_validation():
    with pytest.raises(ValueError, match="same length"):
        empirical_mutual_information([0, 1], [0])
    with pytest.raises(ValueError, match="at least one"):
        empirical_mutual_information(np.array([], int), np.array([], int))
    with pytest.raises(ValueError, match="integer"):
        empirical_mutual_information([0.5], [1.0])
    with pytest.raises(ValueError, match="non-negative"):
        empirical_mutual_information([-1], [0])
