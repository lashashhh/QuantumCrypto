"""Known-answer tests for the photon-number-splitting attack and its decoy-state detection."""

import itertools
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from qcrypto.common.rng import make_rng
from qcrypto.common.stats import clopper_pearson_interval
from qcrypto.qkd.attacks.information import eve_information
from qcrypto.qkd.attacks.pns import (
    PNSAttack,
    blms_margin,
    critical_distance,
    critical_fibre_transmittance,
    critical_transmittance,
    eve_known_fraction,
    naive_rate,
    pns_gain_qber,
    signal_detection_probability,
    split_forward_capacity,
)
from qcrypto.qkd.bb84 import BB84Config, run_bb84
from qcrypto.qkd.channel import Channel, detect
from qcrypto.qkd.keyrate import (
    GYS_ALPHA_DB_PER_KM,
    GYS_ETA_BOB,
    GYS_F,
    _h,
    gllp_rate,
    gys_channel,
    max_distance,
    simulate_counts,
    theory_gain_qber,
    vacuum_weak_bounds,
    vacuum_weak_rate_from_observed,
)
from qcrypto.qkd.source import (
    coherent_source,
    decoy_source,
    multi_photon_probability,
    poisson_probabilities,
)


def _gys_critical(mu: float, *, trusted: bool) -> float:
    return critical_distance(mu, GYS_ALPHA_DB_PER_KM, GYS_ETA_BOB, trusted_detector=trusted)


# --------------------------------------------------------------------------- theory


@pytest.mark.parametrize(("mu", "eta"), [(0.5, 0.045), (0.01, 0.3), (2.0, 0.9), (0.1, 1e-4)])
def test_capacity_closed_form_matches_poisson_sum(mu, eta):
    p = poisson_probabilities(mu, 120)
    brute = sum(p[n] * (1 - (1 - eta) ** (n - 1)) for n in range(2, 121))
    assert split_forward_capacity(mu, eta) == pytest.approx(brute, rel=1e-9)


def test_capacity_with_perfect_detector_is_multi_photon_probability():
    for mu in (0.01, 0.5, 3.0):
        assert split_forward_capacity(mu, 1.0) == pytest.approx(multi_photon_probability(mu))
        assert split_forward_capacity(mu, 1 - 1e-9) == pytest.approx(
            multi_photon_probability(mu), rel=1e-6
        )


def test_critical_transmittance_solves_blms_eq5():
    for mu in (1e-3, 0.1, 0.5, 2.0):
        t_c = critical_transmittance(mu)
        assert signal_detection_probability(mu, t_c) == pytest.approx(
            multi_photon_probability(mu), rel=1e-12
        )
    assert critical_transmittance(1e-4) == pytest.approx(0.5e-4, rel=1e-3)  # ≈ μ/2


def test_blms_weak_pulse_example():
    """BLMS: η_B = 0.11, d_B = 1e-5 → F > 0.041 at μ ≈ 4.5e-3 (≈ 24 km at 5 dB + 0.38 dB/km)."""

    def f_min(mu):
        return brentq(lambda f: blms_margin(mu, f, 0.11, 1e-5), 1e-6, 100.0)

    mus = np.geomspace(1e-3, 2e-2, 400)
    fs = np.array([f_min(m) for m in mus])
    best = int(np.argmin(fs))
    assert fs[best] == pytest.approx(0.041, abs=0.001)
    assert fs[best] == pytest.approx(math.sqrt(2e-5) / 0.11, rel=0.01)
    assert mus[best] == pytest.approx(4.5e-3, rel=0.05)
    distance = (-10 * math.log10(fs[best]) - 5) / 0.38
    assert 22.5 < distance < 25  # "24 km ... could differ slightly"
    # "With μ = 0.1 ... secure transmission to any distance is impossible."
    assert blms_margin(0.1, 10 ** (-0.5), 0.11, 1e-5) < 0


def test_trusted_detector_helps_and_perfect_detector_closes_the_gap():
    for mu in (0.01, 0.1, 0.5, 1.0):
        assert _gys_critical(mu, trusted=True) >= _gys_critical(mu, trusted=False)
        t = critical_fibre_transmittance(mu, 1.0, trusted_detector=True)
        u = critical_fibre_transmittance(mu, 1.0, trusted_detector=False)
        assert t == pytest.approx(u)
    # GYS, untrusted: every μ ≥ 0.1 is broken at zero distance.
    assert _gys_critical(0.1, trusted=False) == 0.0


def test_critical_distance_falls_with_mu():
    mus = np.geomspace(1e-3, 1.0, 30)
    trusted = [_gys_critical(m, trusted=True) for m in mus]
    assert all(a > b for a, b in itertools.pairwise(trusted))


def test_gllp_never_claims_key_where_pns_breaks_it():
    """GLLP assumes the worst case, so its range must not exceed the untrusted PNS distance."""
    for mu in np.geomspace(1e-3, 0.3, 12):
        limit = _gys_critical(float(mu), trusted=False)
        reach = max_distance(lambda d, m=float(mu): gllp_rate(m, gys_channel(d)))
        if math.isnan(reach):
            continue
        assert reach <= limit + 1e-6


def test_strategy_switches_at_the_trusted_critical_distance():
    l_c = _gys_critical(0.5, trusted=True)
    assert l_c == pytest.approx(32.09, abs=0.01)
    before = PNSAttack(0.5, gys_channel(l_c - 0.5))
    after = PNSAttack(0.5, gys_channel(l_c + 0.5))
    assert not before.full_information
    assert before.single_fraction > 0
    assert after.full_information
    assert after.single_fraction == 0.0
    assert after.split_fraction < 1.0
    assert not PNSAttack(0.5, gys_channel(0.0)).matched
    assert PNSAttack(0.5, gys_channel(5.0)).matched


@pytest.mark.parametrize("distance", [5.0, 20.0, 40.0, 100.0])
def test_attack_reproduces_honest_signal_statistics(distance):
    channel = gys_channel(distance)
    gain, qber = pns_gain_qber(0.5, PNSAttack(0.5, channel))
    honest_gain, honest_qber = theory_gain_qber(0.5, channel)
    assert gain == pytest.approx(honest_gain, rel=1e-12)
    assert qber == pytest.approx(honest_qber, rel=1e-12)


def test_decoys_detect_the_full_information_attack():
    for distance in (35.0, 60.0, 100.0):
        channel = gys_channel(distance)
        attack = PNSAttack(0.5, channel)
        q_mu, _ = pns_gain_qber(0.5, attack)
        q_nu, e_nu = pns_gain_qber(0.1, attack)
        honest_nu, _ = theory_gain_qber(0.1, channel)
        assert q_nu < 0.3 * honest_nu
        assert vacuum_weak_bounds(0.5, 0.1, q_mu, q_nu, e_nu, channel.y0).y1_lower == 0.0
        assert eve_known_fraction(0.5, attack) > 0.99


def test_decoy_rate_under_attack_never_exceeds_what_eve_does_not_know():
    for distance in (2.0, 5.0, 10.0, 20.0, 30.0, 50.0):
        channel = gys_channel(distance)
        attack = PNSAttack(0.5, channel)
        q_mu, e_mu = pns_gain_qber(0.5, attack)
        q_nu, e_nu = pns_gain_qber(0.1, attack)
        rate = vacuum_weak_rate_from_observed(0.5, 0.1, q_mu, e_mu, q_nu, e_nu, channel.y0, GYS_F)
        unknown = 0.5 * q_mu * (1 - eve_known_fraction(0.5, attack))
        assert rate <= unknown


def test_naive_rate_formula():
    assert naive_rate(0.01, 0.03, f=1.2) == pytest.approx(0.5 * 0.01 * (1 - 2.2 * _h(0.03)))


def test_validation():
    with pytest.raises(ValueError, match="mu"):
        critical_transmittance(0.0)
    with pytest.raises(ValueError, match="efficiency"):
        split_forward_capacity(0.5, 0.0)
    with pytest.raises(ValueError, match="alpha"):
        critical_distance(0.5, 0.0, 0.1, trusted_detector=True)
    with pytest.raises(ValueError, match="efficiency"):
        PNSAttack(0.5, Channel(eta_det=0.0))


# ----------------------------------------------------------------------- simulation


def test_bypass_skips_fibre_loss():
    rng = make_rng(1001)
    n = 200_000
    channel = Channel(distance_km=100.0, alpha_db_per_km=0.2, eta_det=0.5)
    photons = np.ones(n, dtype=np.int64)
    zeros = np.zeros(n)
    bypass = np.arange(n) < n // 2
    clicks = detect(photons, zeros, zeros.astype(np.uint8), channel, rng, bypass)
    hit = clicks.click0 | clicks.click1
    assert clopper_pearson_interval(int(hit[bypass].sum()), n // 2, 0.999).contains(0.5)
    assert clopper_pearson_interval(int(hit[~bypass].sum()), n // 2, 0.999).contains(
        channel.transmittance
    )


def test_simulated_attack_adds_no_errors_and_reveals_multi_photon_bits():
    """Phase 10 acceptance: no QBER increase while Eve knows every multi-photon bit."""
    channel = gys_channel(50.0)
    attack = PNSAttack(0.5, channel)
    run = run_bb84(
        BB84Config(4_000_000, abort_threshold=0.5),
        make_rng(1002),
        source=coherent_source(0.5),
        channel=channel,
        eve=attack,
    )
    s = run.sifted
    errors = int((run.alice_bits[s] != run.bob_bits[s]).sum())
    honest_gain, honest_qber = theory_gain_qber(0.5, channel)
    assert clopper_pearson_interval(errors, s.size, 0.999).contains(honest_qber)
    assert clopper_pearson_interval(int(run.detected.sum()), run.detected.size, 0.999).contains(
        honest_gain
    )
    rec = run.eve_record
    assert np.array_equal(rec["attacked"], run.photons >= 2)
    assert np.all(rec["eve_bits"][rec["attacked"]] == run.alice_bits[rec["attacked"]])
    known = eve_known_fraction(0.5, attack)
    assert clopper_pearson_interval(int(rec["attacked"][s].sum()), s.size, 0.999).contains(known)
    assert eve_information(run) == pytest.approx(known, abs=0.01)


def test_simulated_decoy_estimate_flags_the_attack():
    source = decoy_source((0.5, 0.1, 0.0), (0.5, 0.4, 0.1))
    channel = gys_channel(50.0)
    rng = make_rng(1003)
    bounds = {}
    for label, eve in (("honest", None), ("attack", PNSAttack(0.5, channel))):
        c = simulate_counts(source, channel, 10_000_000, rng, eve=eve)
        bounds[label] = vacuum_weak_bounds(0.5, 0.1, c.gain(0), c.gain(1), c.qber(1), c.gain(2))
    assert bounds["honest"].y1_lower > 0.5 * (channel.y0 + channel.transmittance)
    assert bounds["attack"].y1_lower == 0.0
