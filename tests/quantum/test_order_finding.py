"""Tests for phase estimation / order finding (PLAN.md Phase 4).

Three independent routes must agree: the closed-form ideal distribution, the
reference circuit (explicit permutation matrix), and the gate-level circuits
(full register exactly via the statevector; semiclassical by sampling).
"""

import math

import numpy as np
import pytest

from qcrypto.common.stats import total_variation_distance, tvd_sampling_threshold, wilson_interval
from qcrypto.quantum.order_finding import (
    default_num_bits,
    ideal_distribution,
    order_finding_circuit,
    reference_order_finding_circuit,
    semiclassical_order_finding_circuit,
    success_probability,
)
from qcrypto.quantum.postprocess import find_order, multiplicative_order
from qcrypto.quantum.simulate import exact_probabilities, sample_counts

UNITS_15 = [a for a in range(2, 15) if math.gcd(a, 15) == 1]
UNITS_21 = [a for a in range(2, 21) if math.gcd(a, 21) == 1]


def _empirical(counts: dict[int, int], size: int) -> np.ndarray:
    p = np.zeros(size)
    for y, c in counts.items():
        p[y] = c
    return p / p.sum()


# --- the ideal distribution ---------------------------------------------------------


def _ideal_by_direct_sum(r: int, t: int) -> np.ndarray:
    """P(y) = (1/r) Σ_s |2^{-t} Σ_k e^{2πik(s/r − y/2^t)}|², summed term by term."""
    size = 2**t
    k = np.arange(size)
    out = np.zeros(size)
    for y in range(size):
        for s in range(r):
            amp = np.exp(2j * np.pi * k * (s / r - y / size)).sum() / size
            out[y] += abs(amp) ** 2 / r
    return out


@pytest.mark.parametrize(("r", "t"), [(1, 4), (2, 5), (3, 6), (5, 6), (6, 7), (12, 8)])
def test_ideal_distribution_matches_direct_sum(r: int, t: int):
    np.testing.assert_allclose(ideal_distribution(r, t), _ideal_by_direct_sum(r, t), atol=1e-12)


@pytest.mark.parametrize(("r", "t"), [(1, 8), (2, 8), (4, 8), (8, 6)])
def test_ideal_distribution_power_of_two_order_is_exact_comb(r: int, t: int):
    p = ideal_distribution(r, t)
    peaks = np.arange(0, 2**t, 2**t // r)
    np.testing.assert_allclose(p[peaks], 1 / r, atol=1e-15)
    assert p.sum() == pytest.approx(1)
    assert np.count_nonzero(p > 1e-15) == r


@pytest.mark.parametrize("r", [3, 5, 6, 7, 10, 12])
def test_ideal_distribution_normalised_and_peaked(r: int):
    t = 10
    p = ideal_distribution(r, t)
    assert p.sum() == pytest.approx(1, abs=1e-12)
    # N&C: the outcome nearest 2^t·s/r has probability >= 4/π² (per s, divided by r)
    for s in range(r):
        assert p[round(2**t * s / r) % 2**t] >= 4 / math.pi**2 / r - 1e-12


def test_success_probability_known_values():
    # r = 4, t = 8: outcomes 0, 64, 128, 192 equally likely; s = 1, 3 succeed.
    assert success_probability(7, 15) == pytest.approx(0.5)
    # r = 2: s = 1 succeeds, s = 0 fails.
    assert success_probability(14, 15) == pytest.approx(0.5)
    # trying multiples recovers s = 2 for r = 4
    assert success_probability(7, 15, max_multiple=2) == pytest.approx(0.75)


# --- reference circuit --------------------------------------------------------------


@pytest.mark.parametrize(("n_mod", "a"), [(15, a) for a in UNITS_15] + [(21, 2), (21, 5)])
def test_reference_circuit_matches_theory(n_mod: int, a: int):
    t = default_num_bits(n_mod)
    probs = exact_probabilities(reference_order_finding_circuit(a, n_mod, measure=False), "count")
    np.testing.assert_allclose(
        probs, ideal_distribution(multiplicative_order(a, n_mod), t), atol=1e-9
    )


# --- gate-level full register -------------------------------------------------------


@pytest.mark.parametrize("a", UNITS_15)
def test_full_register_gate_level_is_exactly_ideal_n15(a: int):
    """Exact statevector of the gate-level circuit = closed-form P(y), so the order is found."""
    probs = exact_probabilities(order_finding_circuit(a, 15, measure=False), "count")
    ideal = ideal_distribution(multiplicative_order(a, 15), 8)
    np.testing.assert_allclose(probs, ideal, atol=1e-9)
    assert success_probability(a, 15) >= 0.5


@pytest.mark.slow
def test_full_register_gate_level_is_exactly_ideal_n21():
    """22-qubit statevector (≈ 30 s)."""
    probs = exact_probabilities(order_finding_circuit(2, 21, measure=False), "count")
    np.testing.assert_allclose(probs, ideal_distribution(6, 10), atol=1e-9)


def test_full_register_samples_agree_with_reference(rng: np.random.Generator):
    """PLAN.md: gate-level measured distribution vs reference, TVD below sampling noise."""
    a, n_mod, shots = 7, 15, 4000
    ref = exact_probabilities(reference_order_finding_circuit(a, n_mod, measure=False), "count")
    counts = sample_counts(order_finding_circuit(a, n_mod), shots, rng)
    tvd = total_variation_distance(_empirical(counts, ref.size), ref)
    assert tvd <= tvd_sampling_threshold(ref, shots)
    # every sample lies on the support of the reference distribution
    assert all(ref[y] > 1e-12 for y in counts)


def test_full_register_success_rate_within_interval(rng: np.random.Generator):
    """Empirical one-run success vs the exact probability from the statevector."""
    a, n_mod, shots = 2, 15, 2000
    probs = exact_probabilities(order_finding_circuit(a, n_mod, measure=False), "count")
    exact = sum(p for y, p in enumerate(probs) if find_order(a, n_mod, y, 8) == 4)
    counts = sample_counts(order_finding_circuit(a, n_mod), shots, rng)
    hits = sum(c for y, c in counts.items() if find_order(a, n_mod, y, 8) == 4)
    assert wilson_interval(hits, shots, confidence=0.999).contains(exact)
    assert exact == pytest.approx(success_probability(a, n_mod))


# --- semiclassical (Griffiths–Niu) ---------------------------------------------------


def test_semiclassical_structure():
    qc = semiclassical_order_finding_circuit(7, 15)
    assert qc.num_qubits == 2 * 4 + 3
    ops = qc.count_ops()
    assert ops["measure"] == 8
    assert ops["reset"] == 7
    # one if_test per (k, i < k) correction: t(t−1)/2
    assert ops["if_else"] == 8 * 7 // 2
    loose = semiclassical_order_finding_circuit(7, 15, approximation_degree=2)
    assert loose.count_ops()["if_else"] == sum(min(k, 2) for k in range(8))


@pytest.mark.parametrize("a", UNITS_15)
def test_semiclassical_n15_all_a(a: int, rng: np.random.Generator):
    """Samples follow the ideal distribution and the order is recovered."""
    shots, t = 300, 8
    ideal = ideal_distribution(multiplicative_order(a, 15), t)
    counts = sample_counts(semiclassical_order_finding_circuit(a, 15), shots, rng)
    assert total_variation_distance(_empirical(counts, ideal.size), ideal) <= (
        tvd_sampling_threshold(ideal, shots)
    )
    assert any(find_order(a, 15, y, t) == multiplicative_order(a, 15) for y in counts)


def test_semiclassical_n21_finds_order(rng: np.random.Generator):
    a, shots, t = 2, 120, 10
    ideal = ideal_distribution(6, t)
    counts = sample_counts(semiclassical_order_finding_circuit(a, 21), shots, rng)
    assert total_variation_distance(_empirical(counts, ideal.size), ideal) <= (
        tvd_sampling_threshold(ideal, shots)
    )
    assert any(find_order(a, 21, y, t) == 6 for y in counts)


@pytest.mark.slow
@pytest.mark.parametrize("a", UNITS_21)
def test_semiclassical_n21_all_a(a: int, rng: np.random.Generator):
    shots, t = 60, 10
    r = multiplicative_order(a, 21)
    counts = sample_counts(semiclassical_order_finding_circuit(a, 21), shots, rng)
    ideal = ideal_distribution(r, t)
    assert total_variation_distance(_empirical(counts, ideal.size), ideal) <= (
        tvd_sampling_threshold(ideal, shots)
    )
    assert any(find_order(a, 21, y, t) == r for y in counts)


def test_semiclassical_with_three_bits_matches_full_register_exactly(rng: np.random.Generator):
    """Small t: same distribution from both constructions (Griffiths–Niu equivalence)."""
    a, n_mod, t, shots = 7, 15, 3, 3000
    full = exact_probabilities(order_finding_circuit(a, n_mod, num_bits=t, measure=False), "count")
    counts = sample_counts(semiclassical_order_finding_circuit(a, n_mod, num_bits=t), shots, rng)
    assert total_variation_distance(_empirical(counts, full.size), full) <= (
        tvd_sampling_threshold(full, shots)
    )


# --- validation ---------------------------------------------------------------------


def test_validation():
    assert default_num_bits(15) == 8
    assert default_num_bits(21) == 10
    with pytest.raises(ValueError, match="N must be"):
        default_num_bits(1)
    with pytest.raises(ValueError, match="not a unit"):
        order_finding_circuit(3, 15)
    with pytest.raises(ValueError, match="num_bits"):
        semiclassical_order_finding_circuit(2, 15, num_bits=0)
    with pytest.raises(ValueError, match="N must be"):
        reference_order_finding_circuit(1, 1)
    with pytest.raises(ValueError, match="order >= 1"):
        ideal_distribution(0, 4)
    with pytest.raises(ValueError, match="unknown register"):
        exact_probabilities(order_finding_circuit(2, 15, measure=False), "nope")
    with pytest.raises(ValueError, match="shots"):
        sample_counts(order_finding_circuit(2, 15), 0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="classical register"):
        sample_counts(order_finding_circuit(2, 15, measure=False), 1, np.random.default_rng(0))


def test_reference_circuit_measured_samples_on_comb(rng: np.random.Generator):
    counts = sample_counts(reference_order_finding_circuit(7, 15), 400, rng)
    assert set(counts) <= {0, 64, 128, 192}
    assert sum(counts.values()) == 400
