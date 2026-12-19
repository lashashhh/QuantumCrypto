"""Known-answer and statistical tests for BB84 encoding, sources and the channel model."""

import math

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from qcrypto.common.stats import wilson_interval
from qcrypto.qkd.channel import (
    Channel,
    Detection,
    coherent_click_probabilities,
    detect,
    fock_click_probabilities,
    resolve_clicks,
)
from qcrypto.qkd.encoding import X, Z, basis_angle, prob_zero, state_angle
from qcrypto.qkd.source import (
    Source,
    coherent_source,
    decoy_source,
    multi_photon_probability,
    poisson_probabilities,
    single_photon_source,
)

# ----------------------------------------------------------------- encoding


def _bb84_statevector(bit, basis):
    sv = Statevector.from_label(str(bit))
    if basis == X:
        sv = sv.evolve(np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    return sv


@pytest.mark.parametrize("bit", [0, 1])
@pytest.mark.parametrize("basis", [Z, X])
@pytest.mark.parametrize("meas", [Z, X])
def test_prob_zero_matches_born_rule(bit, basis, meas):
    """Closed form vs |<m|psi>|^2 with explicit state vectors."""
    psi = _bb84_statevector(bit, basis)
    m0 = _bb84_statevector(0, meas)
    born = abs(np.vdot(m0.data, psi.data)) ** 2
    assert prob_zero(state_angle(bit, basis), meas) == pytest.approx(born)


def test_state_angles_and_misalignment():
    assert np.allclose(state_angle([0, 1, 0, 1], [Z, Z, X, X]), [0, np.pi, np.pi / 2, 1.5 * np.pi])
    assert np.allclose(basis_angle([Z, X]), [0, np.pi / 2])
    # Own basis: 1 - e_det for bit 0 and e_det for bit 1; other basis: 1/2 regardless.
    assert prob_zero(0.0, Z, 0.03) == pytest.approx(0.97)
    assert prob_zero(np.pi, Z, 0.03) == pytest.approx(0.03)
    assert prob_zero(np.pi / 2, Z, 0.03) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="e_det"):
        prob_zero(0.0, Z, 0.6)


# ------------------------------------------------------------------ sources


def test_single_photon_source(rng):
    em = single_photon_source().emit(1000, rng)
    assert np.all(em.photons == 1)
    assert np.all(em.intensity_index == 0)


def test_coherent_source_statistics(rng):
    mu, n = 0.5, 200_000
    em = coherent_source(mu).emit(n, rng)
    p = poisson_probabilities(mu, 3)
    for k in range(3):
        ci = wilson_interval(int(np.sum(em.photons == k)), n, 0.999)
        assert ci.low <= p[k] <= ci.high
    multi = wilson_interval(int(np.sum(em.photons >= 2)), n, 0.999)
    assert multi.low <= multi_photon_probability(mu) <= multi.high


def test_decoy_source_labels_and_intensities(rng):
    src = decoy_source((0.6, 0.1, 0.0), (0.8, 0.15, 0.05))
    n = 100_000
    em = src.emit(n, rng)
    for k, (mu, q) in enumerate(zip(src.intensities, src.probabilities, strict=True)):
        sel = em.intensity_index == k
        ci = wilson_interval(int(sel.sum()), n, 0.999)
        assert ci.low <= q <= ci.high
        if mu == 0:
            assert np.all(em.photons[sel] == 0)
        else:
            assert em.photons[sel].mean() == pytest.approx(mu, rel=0.1)


def test_poisson_and_multiphoton_known_values():
    assert poisson_probabilities(0.0, 2).tolist() == [1.0, 0.0, 0.0]
    p = poisson_probabilities(0.5, 2)
    assert p[1] == pytest.approx(0.5 * math.exp(-0.5))
    assert multi_photon_probability(0.5) == pytest.approx(1 - p[0] - p[1])
    assert multi_photon_probability(0.1) == pytest.approx(0.0046788, abs=1e-6)
    with pytest.raises(ValueError, match="non-negative"):
        poisson_probabilities(-0.1, 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "laser"},
        {"kind": "coherent", "intensities": (0.5, 0.1), "probabilities": (1.0,)},
        {"kind": "coherent", "intensities": (-0.1,), "probabilities": (1.0,)},
        {"kind": "coherent", "intensities": (0.5, 0.1), "probabilities": (0.5, 0.6)},
    ],
)
def test_source_validation(kwargs):
    with pytest.raises(ValueError, match=r"source|probabilit|intensit"):
        Source(**kwargs)


def test_emit_validation(rng):
    with pytest.raises(ValueError, match="non-negative"):
        single_photon_source().emit(-1, rng)


# ------------------------------------------------------------------ channel


def test_channel_transmittance_and_dark_counts():
    ch = Channel(distance_km=50, alpha_db_per_km=0.2, eta_det=0.1, y0=1e-5)
    assert ch.transmittance == pytest.approx(0.1 * 0.1)
    p_d = ch.dark_count_per_detector
    assert 1 - (1 - p_d) ** 2 == pytest.approx(1e-5)
    assert Channel().transmittance == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [{"distance_km": -1}, {"eta_det": 1.5}, {"y0": 1.0}, {"e_det": 0.6}],
)
def test_channel_validation(kwargs):
    with pytest.raises(ValueError, match="must"):
        Channel(**kwargs)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_fock_yield_matches_lo_ma_chen(n):
    """Y_n = 1 - (1 - Y0)(1 - eta)^n  (Lo-Ma-Chen eqs. 6-7, exact form)."""
    ch = Channel(distance_km=20, alpha_db_per_km=0.2, eta_det=0.3, y0=1e-3, e_det=0.02)
    probs = fock_click_probabilities(n, 0.97, ch)
    assert sum(probs.values()) == pytest.approx(1.0)
    eta = ch.transmittance
    assert 1 - probs["none"] == pytest.approx(1 - (1 - ch.y0) * (1 - eta) ** n)


def test_coherent_closed_form_equals_poisson_mixture():
    ch = Channel(distance_km=10, alpha_db_per_km=0.2, eta_det=0.5, y0=1e-3)
    mu, p0 = 0.6, 0.9
    weights = poisson_probabilities(mu, 40)
    mix = dict.fromkeys(("none", "only0", "only1", "both"), 0.0)
    for k, w in enumerate(weights):
        for key, v in fock_click_probabilities(k, p0, ch).items():
            mix[key] += w * v
    closed = coherent_click_probabilities(mu, p0, ch)
    for key in mix:
        assert closed[key] == pytest.approx(mix[key], abs=1e-12)
    # Gain Q_mu = 1 - (1 - Y0) e^{-eta mu}.
    assert 1 - closed["none"] == pytest.approx(1 - (1 - ch.y0) * math.exp(-ch.transmittance * mu))


def test_detect_samples_match_exact_probabilities(rng):
    ch = Channel(distance_km=5, alpha_db_per_km=0.2, eta_det=0.6, y0=0.02, e_det=0.05)
    n = 200_000
    mu = 0.8
    photons = rng.poisson(mu, n)
    theta = np.zeros(n)  # |0>, measured in Z
    bases = np.zeros(n, dtype=np.uint8)
    det = detect(photons, theta, bases, ch, rng)
    observed = {
        "none": np.sum(~det.click0 & ~det.click1),
        "only0": np.sum(det.click0 & ~det.click1),
        "only1": np.sum(~det.click0 & det.click1),
        "both": np.sum(det.click0 & det.click1),
    }
    exact = coherent_click_probabilities(mu, float(prob_zero(0.0, Z, ch.e_det)), ch)
    for key, k in observed.items():
        ci = wilson_interval(int(k), n, 0.9999)
        assert ci.low <= exact[key] <= ci.high, key


def test_resolve_clicks_double_click_is_random(rng):
    n = 20_000
    both = Detection(np.ones(n, bool), np.ones(n, bool))
    detected, bits = resolve_clicks(both, rng)
    assert detected.all()
    ci = wilson_interval(int(bits.sum()), n, 0.999)
    assert ci.low <= 0.5 <= ci.high
    single = Detection(np.array([True, False, False]), np.array([False, True, False]))
    detected, bits = resolve_clicks(single, rng)
    assert detected.tolist() == [True, True, False]
    assert bits[:2].tolist() == [0, 1]
