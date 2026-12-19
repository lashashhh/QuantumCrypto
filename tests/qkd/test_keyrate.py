"""Key-rate formulas: published checkpoints (Shor–Preskill, LMC 2005, Ma et al. 2005) and
consistency between the simulation engine and the analytical model."""

import math

import numpy as np
import pytest

from qcrypto.common.entropy import binary_entropy
from qcrypto.common.rng import make_rng
from qcrypto.qkd.channel import Channel
from qcrypto.qkd.keyrate import (
    GYS_E_DET,
    GYS_F,
    GYS_Y0,
    decoy_infinite_rate,
    gllp_rate,
    gys_channel,
    max_distance,
    optimal_mu,
    optimal_mu_ma_eq12,
    shor_preskill_rate,
    shor_preskill_threshold,
    simulate_counts,
    single_photon_rate,
    theory_gain_qber,
    vacuum_weak_bounds,
    vacuum_weak_rate,
    vacuum_weak_rate_from_observed,
)
from qcrypto.qkd.source import coherent_source, decoy_source, single_photon_source

# ------------------------------------------------------------ published checkpoints


def test_shor_preskill_threshold_is_11_percent():
    """Shor & Preskill (2000): 1 − 2h(Q) "hits 0 at 11 %"; h(Q) = 1/2 at Q = 0.110028."""
    q = shor_preskill_threshold()
    assert q == pytest.approx(0.110028, abs=1e-6)
    assert binary_entropy(q) == pytest.approx(0.5, abs=1e-12)
    assert shor_preskill_threshold(GYS_F) < q  # inefficient EC lowers the threshold


def test_shor_preskill_rate_values():
    assert shor_preskill_rate(0.0) == 1.0
    assert shor_preskill_rate(0.05) == pytest.approx(1 - 2 * binary_entropy(0.05))
    assert shor_preskill_rate(0.05, 1.22) == pytest.approx(1 - 2.22 * binary_entropy(0.05))
    assert shor_preskill_rate(0.2) < 0
    with pytest.raises(ValueError, match="qber"):
        shor_preskill_rate(1.5)
    with pytest.raises(ValueError, match="non-negative"):
        shor_preskill_threshold(-1)


def test_ma_eq12_optimal_mu():
    """Ma et al. (2005) §3.1: μ_opt ≈ 0.54 for f = 1 and ≈ 0.48 for f = 1.22 (GYS)."""
    assert optimal_mu_ma_eq12(GYS_E_DET, 1.0) == pytest.approx(0.54, abs=0.005)
    assert optimal_mu_ma_eq12(GYS_E_DET, 1.22) == pytest.approx(0.48, abs=0.005)
    with pytest.raises(ValueError, match="no optimum"):
        optimal_mu_ma_eq12(0.2, 1.22)


def test_ma_fig2_maximal_distances():
    """Ma et al. (2005) Fig. 2 (GYS, f = 1.22, μ = 0.48): 142.05 km infinite decoys,
    140.55 km Vacuum+Weak with ν = 0.05."""
    inf = max_distance(lambda d: decoy_infinite_rate(0.48, gys_channel(d), GYS_F))
    vw = max_distance(lambda d: vacuum_weak_rate(0.48, 0.05, gys_channel(d), GYS_F))
    assert inf == pytest.approx(142.05, abs=0.2)
    assert vw == pytest.approx(140.55, abs=0.2)
    assert vw < inf


def test_lmc_e1_quarter_at_208_km():
    """LMC (2005) Fig. 1 caption: e1 = 1/4 at about 208 km for GYS."""

    def e1_minus_quarter(d):
        eta = gys_channel(d).transmittance
        return (0.5 * GYS_Y0 + GYS_E_DET * eta) / (GYS_Y0 + eta) - 0.25

    from scipy.optimize import brentq

    assert brentq(e1_minus_quarter, 150, 260) == pytest.approx(208, abs=1)


def test_decoy_optimal_mu_is_order_one_and_gllp_is_order_eta():
    """LMC (2005): with decoys μ_opt = O(1) (≈ 0.5); without, μ_opt = O(η)."""
    ch = gys_channel(0)
    mu_decoy, _ = optimal_mu(lambda m: decoy_infinite_rate(m, ch, GYS_F))
    mu_gllp, _ = optimal_mu(lambda m: gllp_rate(m, ch, GYS_F))
    assert 0.4 < mu_decoy < 0.6
    assert mu_gllp < ch.transmittance


def test_distance_ordering():
    """Single photons > infinite decoys > Vacuum+Weak >> GLLP without decoys."""

    def best(rate):
        return max_distance(lambda d: optimal_mu(lambda m: rate(m, gys_channel(d)))[1])

    sp = max_distance(lambda d: single_photon_rate(gys_channel(d), GYS_F))
    inf = best(lambda m, ch: decoy_infinite_rate(m, ch, GYS_F))
    gllp = best(lambda m, ch: gllp_rate(m, ch, GYS_F))
    assert sp > inf > 140 > 60 > gllp > 20


# ------------------------------------------------------------ closed forms


def test_theory_gain_qber_closed_form():
    ch = Channel(distance_km=40, alpha_db_per_km=0.2, eta_det=0.1, y0=1e-5, e_det=0.02)
    eta = ch.transmittance
    gain, e = theory_gain_qber(0.5, ch)
    assert gain == pytest.approx(1e-5 + 1 - math.exp(-0.5 * eta))
    assert e * gain == pytest.approx(0.5e-5 + 0.02 * (1 - math.exp(-0.5 * eta)))
    assert theory_gain_qber(0.0, Channel()) == (0.0, 0.0)
    with pytest.raises(ValueError, match="mu"):
        theory_gain_qber(-1, ch)


def test_single_photon_rate_ideal_channel():
    assert single_photon_rate(Channel()) == pytest.approx(0.5)  # q·Y1·1 with Y1 = 1
    assert single_photon_rate(Channel(eta_det=0.0)) == 0.0


def test_gllp_reduces_and_degenerates():
    ch = gys_channel(10)
    # Decoys can only help: the infinite-decoy bound dominates GLLP at the same μ.
    for mu in (0.01, 0.05, 0.3):
        assert decoy_infinite_rate(mu, ch, GYS_F) >= gllp_rate(mu, ch, GYS_F)
    # μ so large that every detection may be multi-photon: no privacy term, rate < 0.
    assert gllp_rate(0.9, gys_channel(150), GYS_F) < 0
    assert gllp_rate(0.0, Channel(eta_det=0.0)) == 0.0


def test_vacuum_weak_bounds_are_conservative_and_tighten_as_nu_shrinks():
    ch = gys_channel(50)
    mu = 0.48
    eta = ch.transmittance
    y1, e1 = GYS_Y0 + eta, (0.5 * GYS_Y0 + GYS_E_DET * eta) / (GYS_Y0 + eta)
    gaps = []
    for nu in (0.2, 0.1, 0.05, 0.01):
        g_mu, _ = theory_gain_qber(mu, ch)
        g_nu, e_nu = theory_gain_qber(nu, ch)
        b = vacuum_weak_bounds(mu, nu, g_mu, g_nu, e_nu, GYS_Y0)
        assert b.y1_lower <= y1 * (1 + 1e-12)
        assert b.e1_upper >= e1 * (1 - 1e-12)
        assert b.q1_lower == pytest.approx(mu * math.exp(-mu) * b.y1_lower)
        gaps.append(y1 - b.y1_lower)
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[-1] / y1 < 0.01
    assert vacuum_weak_rate(mu, 0.01, ch, GYS_F) <= decoy_infinite_rate(mu, ch, GYS_F)


def test_vacuum_weak_degenerate_and_validation():
    zero = vacuum_weak_bounds(0.5, 0.1, gain_mu=1.0, gain_nu=0.0, qber_nu=0.0, y0=0.0)
    assert (zero.y1_lower, zero.q1_lower, zero.e1_upper) == (0.0, 0.0, 0.5)
    r = vacuum_weak_rate_from_observed(0.5, 0.1, 1e-3, 0.03, 0.0, 0.0, 0.0, GYS_F)
    assert r < 0
    with pytest.raises(ValueError, match="nu < mu"):
        vacuum_weak_bounds(0.1, 0.2, 1, 1, 0, 0)


def test_optimal_mu_and_max_distance_helpers():
    mu, val = optimal_mu(lambda m: -((math.log10(m) + 0.3) ** 2))
    assert mu == pytest.approx(10**-0.3, rel=1e-4)
    assert val == pytest.approx(0.0, abs=1e-8)
    assert max_distance(lambda d: 50 - d) == pytest.approx(50)
    assert math.isnan(max_distance(lambda d: -1.0))
    assert math.isnan(max_distance(lambda d: 1.0, hi_km=10))


# ------------------------------------------------------------ simulation vs theory


def _z(k, n, p):
    return (k - n * p) / math.sqrt(n * p * (1 - p))


@pytest.mark.parametrize("distance", [0.0, 60.0])
def test_simulated_gain_and_qber_match_theory(distance):
    """Phase 8 cross-check: the NumPy engine reproduces Q_μ, E_μ and Y1, e1 of the model.

    The model drops O(Y0·η) cross terms, far below the statistical resolution here.
    """
    ch = gys_channel(distance)
    counts = simulate_counts(
        decoy_source((0.48, 0.1, 0.0), (0.6, 0.3, 0.1)),
        ch,
        4_000_000,
        make_rng(int(distance) + 81),
        batch=1_500_000,
    )
    for k, mu in enumerate((0.48, 0.1)):
        gain, qber = theory_gain_qber(mu, ch)
        assert abs(_z(counts.detected[k], counts.pulses[k], gain)) < 4
        assert abs(_z(counts.errors[k], counts.sifted[k], qber)) < 4
    # Vacuum decoy measures Y0 (at most a handful of clicks at 4·10^5 pulses).
    assert counts.gain(2) < 2e-5
    # Photon-resolved single-photon yield and error (the infinite-decoy oracle).
    eta = ch.transmittance
    y1, e1 = GYS_Y0 + eta, (0.5 * GYS_Y0 + GYS_E_DET * eta) / (GYS_Y0 + eta)
    assert abs(_z(counts.single_detected[0], counts.single_pulses[0], y1)) < 4
    assert counts.single_yield(0) == pytest.approx(y1, rel=0.1)
    assert counts.single_error(0) == pytest.approx(e1, abs=0.02)


def test_simulated_vacuum_weak_rate_close_to_theory():
    ch = gys_channel(25)
    counts = simulate_counts(
        decoy_source((0.48, 0.1, 0.0), (0.5, 0.4, 0.1)), ch, 6_000_000, make_rng(82)
    )
    est = vacuum_weak_rate_from_observed(
        0.48,
        0.1,
        counts.gain(0),
        counts.qber(0),
        counts.gain(1),
        counts.qber(1),
        counts.gain(2),
        GYS_F,
    )
    assert est == pytest.approx(vacuum_weak_rate(0.48, 0.1, ch, GYS_F), rel=0.25)


def test_single_photon_and_coherent_sources_counts():
    sp = simulate_counts(single_photon_source(), Channel(e_det=0.05), 200_000, make_rng(83))
    assert sp.gain(0) == 1.0
    assert sp.single_pulses[0] == 200_000
    assert abs(_z(sp.errors[0], sp.sifted[0], 0.05)) < 4
    wcp = simulate_counts(coherent_source(0.5), Channel(), 100_000, make_rng(84), batch=30_000)
    assert wcp.pulses[0] == 100_000
    assert wcp.gain(0) == pytest.approx(1 - math.exp(-0.5), abs=0.01)
    assert wcp.qber(0) == 0.0
    with pytest.raises(ValueError, match="pulses"):
        simulate_counts(coherent_source(0.5), Channel(), 0, make_rng(85))


def test_empty_intensity_counts_are_zero():
    c = simulate_counts(decoy_source((0.5, 0.1), (1.0, 0.0)), Channel(), 1000, make_rng(86))
    assert c.pulses[1] == 0
    assert c.gain(1) == c.qber(1) == c.single_yield(1) == c.single_error(1) == 0.0
    assert np.all(c.detected <= c.pulses)


def test_optimal_mu_keeps_grid_point_when_refinement_is_worse():
    """A spike exactly at a grid point: the bounded refinement cannot find it."""
    peak = -3.0  # log10 μ on the default grid (−6 … 0, 121 points, step 0.05)

    def spike(m):
        return 1.0 if abs(math.log10(m) - peak) < 1e-9 else 0.0

    mu, val = optimal_mu(spike)
    assert mu == pytest.approx(1e-3)
    assert val == 1.0
