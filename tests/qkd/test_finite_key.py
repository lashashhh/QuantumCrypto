"""Tests for the TLGR finite-key analysis (Tomamichel, Lim, Gisin & Renner 2012)."""

import itertools
import math

import numpy as np
import pytest

from qcrypto.common.entropy import binary_entropy
from qcrypto.common.rng import make_rng
from qcrypto.qkd.finite_key import (
    TLGR_TABLE_II,
    TLGR_XI,
    asymptotic_rate,
    basis_probability_x,
    expected_signals,
    key_length,
    optimize_finite_key,
    optimize_security_rate,
    robustness,
    single_photon_finite_rate,
    statistical_correction,
)
from qcrypto.qkd.keyrate import GYS_F, gys_channel, single_photon_rate


def test_statistical_correction_hand_value():
    n, k, eps = 10_000, 3_000, 1e-10
    expected = math.sqrt((n + k) / (n * k) * (k + 1) / k * math.log(4 / eps))
    assert statistical_correction(n, k, eps) == pytest.approx(expected)
    assert expected == pytest.approx(0.1029, abs=1e-4)


def test_key_length_hand_value():
    n, k, tol, es, ec = 1e5, 2e4, 0.02, 1e-10, 1e-12
    mu = statistical_correction(n, k, es)
    h = lambda p: float(binary_entropy(p))  # noqa: E731
    expected = n * (1 - h(tol + mu)) - 1.1 * n * h(tol) - math.log2(2 / (es**2 * ec))
    assert key_length(n, k, tol, es, ec, f=1.1) == pytest.approx(expected)


def test_key_length_tends_to_asymptotic_fraction():
    q = 0.02
    for f in (1.0, 1.22):
        n = 1e14
        ell = key_length(n, n, q, 1e-10, 1e-10, f=f)
        assert ell / n == pytest.approx(asymptotic_rate(q, f), abs=2e-3)
    assert asymptotic_rate(0.11, 1.0) == pytest.approx(0.0, abs=2e-3)  # Shor–Preskill ~11 %
    assert asymptotic_rate(0.6) == -1.0  # h clipped to 1 beyond 1/2


def test_basis_probability_balances_both_bases():
    n, k = 1e6, 4e4
    px = basis_probability_x(n, k)
    m = expected_signals(n, k)
    assert px == pytest.approx(1 / 1.2)
    assert m * px**2 == pytest.approx(n)
    assert m * (1 - px) ** 2 == pytest.approx(k)


def test_robustness_binomial_matches_sampling_and_hoeffding_bounds_it():
    k, q, tol = 4000, 0.02, 0.025
    exact = float(robustness(k, q, tol))
    draws = make_rng(5).binomial(k, q, size=400_000) / k
    assert np.mean(draws > tol) == pytest.approx(exact, abs=1.5e-3)
    for t in (0.021, 0.025, 0.03, 0.04):
        assert robustness(k, q, t) <= robustness(k, q, t, bound="hoeffding")
    assert robustness(k, q, 0.01, bound="hoeffding") == 1.0
    with pytest.raises(ValueError, match="unknown"):
        robustness(k, q, tol, bound="chernoff")  # type: ignore[arg-type]


@pytest.mark.parametrize(("n", "qber"), sorted(TLGR_TABLE_II))
def test_tlgr_table_ii_is_bracketed(n, qber):
    """TLGR bound ε_rob by an unspecified exponential; exact binomial robustness must give
    a rate at least theirs, Hoeffding's (looser) bound at most theirs."""
    r_paper, r_rel, p_z, q_tol, _ = TLGR_TABLE_II[(n, qber)]
    exact = optimize_security_rate(n, qber, bound="binomial")
    hoeff = optimize_security_rate(n, qber, bound="hoeffding")
    assert hoeff.rate <= r_paper + 5e-4 <= exact.rate + 1e-3
    assert exact.rate <= 1.3 * r_paper  # not far above: +22/27 % at n = 1e4, +1–2 % at 1e6
    # Hoeffding robustness also reproduces their tolerated error rate closely
    assert hoeff.q_tol == pytest.approx(q_tol, abs=1e-3)
    assert r_rel == pytest.approx(r_paper / asymptotic_rate(qber), abs=2e-3)
    assert exact.p_z == pytest.approx(p_z, abs=0.025)


def test_rate_grows_with_n_towards_asymptote():
    q = 0.02
    rates = [optimize_finite_key(n, q).rate for n in (1e4, 1e5, 1e6, 1e8, 1e10, 1e12)]
    assert all(a < b for a, b in itertools.pairwise(rates))
    asym = asymptotic_rate(q, TLGR_XI)
    assert rates[-1] < asym
    assert rates[-1] > 0.97 * asym
    res = optimize_finite_key(1e12, q)
    assert res.q_tol - q < 1e-3
    assert res.p_z < 0.01  # basis choice becomes almost deterministic


def test_no_key_when_block_is_too_small_or_noise_too_high():
    res = optimize_finite_key(100, 0.05)
    assert res.rate == 0.0
    assert optimize_finite_key(1e8, 0.12, f=1.0).rate == 0.0


def test_result_is_self_consistent():
    res = optimize_finite_key(1e6, 0.03, eps_sec=1e-9, eps_cor=1e-12)
    assert res.key_length == pytest.approx(float(key_length(res.n, res.k, res.q_tol, 1e-9, 1e-12)))
    assert res.rate == pytest.approx((1 - res.robustness) * res.key_length / res.signals)
    assert res.p_z == pytest.approx(1 - res.p_x)
    assert res.signals * res.p_x**2 == pytest.approx(res.n)


def test_tighter_security_costs_key():
    loose = optimize_finite_key(1e6, 0.02, eps_sec=1e-6, eps_cor=1e-6)
    tight = optimize_finite_key(1e6, 0.02, eps_sec=1e-15, eps_cor=1e-15)
    assert tight.rate < loose.rate


def test_single_photon_channel_rate_below_asymptote():
    for d in (0.0, 50.0, 120.0):
        ch = gys_channel(d)
        finite, res = single_photon_finite_rate(ch, 1e8, f=GYS_F)
        asym_eff = 2 * single_photon_rate(ch, f=GYS_F, q=0.5)  # q = 1: efficient BB84
        assert 0 < finite < asym_eff
        assert finite > 0.75 * asym_eff
        assert res.n == 1e8
    near, _ = single_photon_finite_rate(gys_channel(10.0), 1e6, f=GYS_F)
    far, _ = single_photon_finite_rate(gys_channel(80.0), 1e6, f=GYS_F)
    assert far < near
    assert single_photon_finite_rate(gys_channel(400.0), 1e6, f=GYS_F)[0] == 0.0
