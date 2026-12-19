"""Tests for the depolarizing noise model and the no-error-event heuristic."""

import math

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import average_gate_fidelity, process_fidelity
from qiskit_aer.noise import depolarizing_error

from qcrypto.common.rng import make_rng
from qcrypto.common.stats import wilson_interval
from qcrypto.quantum.noise import (
    average_gate_infidelity,
    depolarizing_noise_model,
    model_success_probability,
    no_error_probability,
    noisy_counts,
)
from qcrypto.quantum.order_finding import (
    random_guess_success_probability,
    semiclassical_order_finding_circuit,
    success_probability,
)
from qcrypto.quantum.postprocess import find_order, multiplicative_order


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("lam", [0.0, 1e-3, 0.1, 0.5])
def test_aer_depolarizing_convention(k, lam):
    """Aer's channel: process fidelity 1 - λ(d²-1)/d², average infidelity λ(d-1)/d."""
    d = 2**k
    channel = depolarizing_error(lam, k).to_quantumchannel()
    assert process_fidelity(channel) == pytest.approx(1 - lam * (d * d - 1) / (d * d))
    assert 1 - average_gate_fidelity(channel) == pytest.approx(average_gate_infidelity(lam, k))


def test_average_gate_infidelity_values():
    assert average_gate_infidelity(0.01, 1) == pytest.approx(0.005)
    assert average_gate_infidelity(0.01, 2) == pytest.approx(0.0075)


def test_noise_model_targets_the_right_gates():
    model = depolarizing_noise_model(1e-3)
    assert set(model.noise_instructions) == {"cx", "sx", "x", "measure"}
    assert "rz" not in model.noise_instructions
    assert set(depolarizing_noise_model(0.0).noise_instructions) == set()
    only_readout = depolarizing_noise_model(0.0, readout=0.1)
    assert set(only_readout.noise_instructions) == {"measure"}


@pytest.mark.parametrize(
    "kwargs",
    [{"p2": -0.1}, {"p2": 1.1}, {"p2": 0.1, "p1": 1.5}, {"p2": 0.1, "readout": 0.6}],
)
def test_noise_model_validation(kwargs):
    with pytest.raises(ValueError, match="must lie in"):
        depolarizing_noise_model(**kwargs)


def test_noisy_counts_noiseless_and_reproducible():
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure([0, 1], [0, 1])
    clean = noisy_counts(qc, depolarizing_noise_model(0.0), 50, make_rng(1))
    assert clean == {1: 50}
    noisy = depolarizing_noise_model(0.05)
    assert noisy_counts(qc, noisy, 200, make_rng(7)) == noisy_counts(qc, noisy, 200, make_rng(7))


def test_noisy_counts_readout_rate():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    shots = 4000
    counts = noisy_counts(qc, depolarizing_noise_model(0.0, readout=0.2), shots, make_rng(3))
    ci = wilson_interval(counts.get(1, 0), shots, 0.999)
    assert ci.low <= 0.2 <= ci.high


def test_noisy_counts_validation():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(ValueError, match="shots"):
        noisy_counts(qc, depolarizing_noise_model(0.0), 0, make_rng(0))
    qc2 = QuantumCircuit(1)
    qc2.measure_all()
    qc2.add_register(type(qc.cregs[0])(1, "extra"))
    with pytest.raises(ValueError, match="classical register"):
        noisy_counts(qc2, depolarizing_noise_model(0.0), 1, make_rng(0))


def test_no_error_probability_formula():
    counts = {"cx": 100, "sx": 30, "x": 10, "measure": 8}
    p2 = 1e-3
    expected = (1 - 15 * p2 / 16) ** 100 * (1 - 3 * p2 / 40) ** 40 * (1 - p2) ** 8
    assert no_error_probability(counts, p2) == pytest.approx(expected)
    assert no_error_probability({}, 0.5) == 1.0
    assert no_error_probability(counts, 0.0) == 1.0
    assert no_error_probability({"cx": 1}, 16 / 15, p1=0.0, readout=0.0) == 0.0
    # Explicit p1 / readout override the defaults.
    assert no_error_probability({"x": 1, "measure": 1}, 0.0, p1=0.4, readout=0.5) == (
        pytest.approx(0.7 * 0.5)
    )


def test_model_success_probability_limits():
    assert model_success_probability(1.0, 0.5, 0.17) == 0.5
    assert model_success_probability(0.0, 0.5, 0.17) == 0.17
    assert model_success_probability(0.5, 0.5, 0.1) == pytest.approx(0.3)


def test_no_error_probability_validation():
    with pytest.raises(ValueError, match="must lie in"):
        no_error_probability({"cx": 1}, 2.0)


def test_random_guess_success_probability_known_value():
    # N = 15, a = 7 (r = 4), t = 8: exactly 44 of the 256 outcomes give r.
    assert random_guess_success_probability(7, 15) == pytest.approx(44 / 256)
    assert random_guess_success_probability(7, 15) < success_probability(7, 15)


def test_fully_random_readout_gives_random_baseline():
    """Readout flip 1/2 makes y uniform, so the success rate must match P_random."""
    a, n_mod, t, shots = 7, 15, 8, 300
    r = multiplicative_order(a, n_mod)
    qc = semiclassical_order_finding_circuit(a, n_mod)
    counts = noisy_counts(qc, depolarizing_noise_model(0.0, readout=0.5), shots, make_rng(5))
    hits = sum(c for y, c in counts.items() if find_order(a, n_mod, y, t) == r)
    ci = wilson_interval(hits, shots, 0.999)
    assert ci.low <= random_guess_success_probability(a, n_mod) <= ci.high
    assert not math.isclose(hits / shots, success_probability(a, n_mod), abs_tol=0.15)
