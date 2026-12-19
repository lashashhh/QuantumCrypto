"""Tests for the BBM92/CHSH simulation (density matrices, CHSH, DI rate)."""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, SparsePauliOp

from qcrypto.common.rng import make_rng
from qcrypto.qkd.e91 import (
    ALICE_ANGLES,
    BOB_ANGLES,
    TSIRELSON,
    bbm92_rate,
    bell_state,
    chsh_value,
    chsh_violation_qber,
    correlation,
    di_rate,
    di_threshold,
    intercept_resend_state,
    key_qber,
    mix,
    observable,
    outcome_probabilities,
    simulate_e91,
    werner_chsh,
    werner_state,
)


def test_bell_state_reaches_tsirelson_and_has_no_errors():
    rho = bell_state()
    assert np.trace(rho) == pytest.approx(1.0)
    assert chsh_value(rho) == pytest.approx(TSIRELSON)
    assert key_qber(rho) == pytest.approx(0.0, abs=1e-15)
    for a in np.linspace(-math.pi, math.pi, 9):
        for b in np.linspace(-math.pi, math.pi, 7):
            assert correlation(rho, a, b) == pytest.approx(math.cos(a - b))


@pytest.mark.parametrize("p", [0.0, 0.05, 0.2, 0.29, 0.5, 1.0])
def test_werner_state_chsh_line(p):
    rho = werner_state(p)
    assert key_qber(rho) == pytest.approx(p / 2)
    assert chsh_value(rho) == pytest.approx(TSIRELSON * (1 - p))
    assert chsh_value(rho) == pytest.approx(werner_chsh(key_qber(rho)))


def test_werner_rejects_bad_weight():
    with pytest.raises(ValueError, match="p must"):
        werner_state(1.5)


def test_violation_threshold():
    q = chsh_violation_qber()
    assert q == pytest.approx(0.1464, abs=1e-4)
    assert werner_chsh(q) == pytest.approx(2.0)
    assert chsh_value(werner_state(2 * q - 0.01)) > 2
    assert chsh_value(werner_state(2 * q + 0.01)) < 2


def test_intercept_resend_is_classical():
    eve = intercept_resend_state()
    assert np.trace(eve) == pytest.approx(1.0)
    assert np.all(np.linalg.eigvalsh(eve) >= -1e-12)
    assert chsh_value(eve) == pytest.approx(math.sqrt(2))
    assert chsh_value(eve) <= 2
    assert key_qber(eve) == pytest.approx(0.25)
    for lam in (0.1, 0.4, 0.8):
        rho = mix(bell_state(), eve, lam)
        assert key_qber(rho) == pytest.approx(lam / 4)
        assert chsh_value(rho) == pytest.approx(werner_chsh(lam / 4))


def test_outcome_probabilities_are_a_distribution_and_match_correlation():
    rng = make_rng(3)
    rho = mix(werner_state(0.3), intercept_resend_state(), 0.2)
    for _ in range(10):
        a, b = rng.uniform(-math.pi, math.pi, size=2)
        p = outcome_probabilities(rho, a, b)
        assert p.sum() == pytest.approx(1.0)
        assert p[0, 0] + p[1, 1] - p[0, 1] - p[1, 0] == pytest.approx(correlation(rho, a, b))


def test_observable_has_pm_one_eigenvalues():
    for t in (0.0, 0.3, math.pi / 2, 2.0):
        assert np.linalg.eigvalsh(observable(t)) == pytest.approx([-1.0, 1.0])


def _ry(theta):
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -s], [s, c]])


def test_qiskit_cross_check():
    """Bell circuit in Qiskit: same density matrix and the same correlators.

    Qiskit's label "PQ" acts with P on qubit 1, the most significant one, i.e. kron(P, Q),
    the same order as ours. A rotation on qubit 1 makes the state non-symmetric.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    assert np.allclose(DensityMatrix(qc).data, bell_state())
    qc.ry(0.7, 1)
    dm = DensityMatrix(qc)
    u = np.kron(_ry(0.7), np.eye(2))
    ours = u @ bell_state() @ u.T
    assert np.allclose(dm.data, ours)
    for a in (*ALICE_ANGLES, 0.4):
        for b in BOB_ANGLES:
            op = SparsePauliOp.from_list(
                [
                    ("ZZ", math.cos(a) * math.cos(b)),
                    ("ZX", math.cos(a) * math.sin(b)),
                    ("XZ", math.sin(a) * math.cos(b)),
                    ("XX", math.sin(a) * math.sin(b)),
                ]
            )
            assert dm.expectation_value(op).real == pytest.approx(correlation(ours, a, b))


def test_rates_and_thresholds():
    assert bbm92_rate(0.0) == pytest.approx(1.0)
    assert bbm92_rate(0.1100, 1.0) == pytest.approx(0.0, abs=2e-3)
    assert di_rate(TSIRELSON, 0.0) == pytest.approx(1.0)
    assert di_rate(2.0, 0.0) == pytest.approx(0.0)
    assert di_rate(1.5, 0.01) < 0
    assert di_rate(3.0, 0.0) == pytest.approx(1.0)  # capped at Tsirelson
    q = di_threshold()
    assert q == pytest.approx(0.071, abs=1e-3)  # Acín et al. (2007): 7.1 %
    assert di_threshold(1.2) < q
    for qq in (0.01, 0.03, 0.06):
        assert di_rate(werner_chsh(qq), qq) < bbm92_rate(qq)


def test_simulation_matches_theory():
    rho = werner_state(0.12)
    res = simulate_e91(rho, 400_000, make_rng(11))
    assert res.counts.sum() == 400_000
    assert res.chsh == pytest.approx(chsh_value(rho), abs=4 * res.chsh_std)
    # each CHSH setting pair gets n = 400 000 · 1/2 · 1/4 = 50 000 rounds, |E| = 0.88/√2
    expected_std = math.sqrt(4 * (1 - 0.88**2 / 2) / 50_000)
    assert res.chsh_std == pytest.approx(expected_std, rel=0.03)
    assert res.qber == pytest.approx(0.06, abs=3e-3)
    assert len(res.alice_key) == pytest.approx(100_000, rel=0.02)
    for x, a in enumerate(ALICE_ANGLES):
        for y, b in enumerate(BOB_ANGLES):
            assert res.correlation(x, y) == pytest.approx(correlation(rho, a, b), abs=0.02)


def test_simulated_chsh_spread_matches_standard_error():
    rho = werner_state(0.2)
    values, stds = [], []
    for t in range(60):
        res = simulate_e91(rho, 20_000, make_rng(100 + t))
        values.append(res.chsh)
        stds.append(res.chsh_std)
    assert np.std(values, ddof=1) == pytest.approx(np.mean(stds), rel=0.25)
    assert np.mean(values) == pytest.approx(chsh_value(rho), abs=3 * np.mean(stds) / math.sqrt(60))


def test_intercept_resend_simulation_never_violates():
    res = simulate_e91(intercept_resend_state(), 200_000, make_rng(12))
    assert res.chsh < 2 - 5 * res.chsh_std
    assert res.qber == pytest.approx(0.25, abs=0.01)


def test_empty_and_custom_settings():
    res = simulate_e91(bell_state(), 1_000, make_rng(13), bob_probabilities=(0.0, 0.0, 0.5, 0.5))
    assert len(res.alice_key) == 0
    assert res.qber == 0.0
    assert res.correlation(0, 0) == 0.0
    assert res.chsh > 2
