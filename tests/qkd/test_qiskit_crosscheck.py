"""Cross-check of the NumPy BB84 engine against a gate-level Qiskit implementation.

PLAN.md: the Qiskit engine is used only in tests, on a few thousand qubits, to
confirm that the NumPy engine gives statistically matching QBER for the ideal and
the intercept-resend cases. The Qiskit engine prepares each qubit with X/H gates,
lets Eve measure in her basis (H before and after a mid-circuit measurement, so
the post-measurement state is the BB84 state she resends), and lets Bob measure
in his basis. Pulses with the same (bit, basis, Eve basis, Bob basis) share one
circuit, run with one shot per pulse (``memory=True``).
"""

import itertools

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from qcrypto.common.rng import derive_seed, make_rng
from qcrypto.common.stats import wilson_interval
from qcrypto.qkd.attacks.intercept_resend import InterceptResend
from qcrypto.qkd.bb84 import BB84Config, run_bb84
from qcrypto.qkd.encoding import prob_zero, state_angle
from qcrypto.qkd.sifting import sift

N_QISKIT = 4000


def _circuit(bit, basis, eve_basis, bob_basis):
    qc = QuantumCircuit(1, 2)
    if bit:
        qc.x(0)
    if basis:
        qc.h(0)
    if eve_basis is not None:
        if eve_basis:
            qc.h(0)
        qc.measure(0, 0)
        if eve_basis:
            qc.h(0)
    if bob_basis:
        qc.h(0)
    qc.measure(0, 1)
    return qc


def qiskit_bb84(n, rng, *, eve_fraction=0.0):
    """Return (alice_bits, alice_bases, bob_bases, bob_bits, attacked) from Qiskit runs."""
    alice_bits = rng.integers(0, 2, n)
    alice_bases = rng.integers(0, 2, n)
    bob_bases = rng.integers(0, 2, n)
    attacked = rng.random(n) < eve_fraction
    eve_bases = rng.integers(0, 2, n)
    bob_bits = np.empty(n, dtype=np.uint8)
    sim = AerSimulator(seed_simulator=derive_seed(rng))
    for bit, basis, bb, att, eb in itertools.product((0, 1), (0, 1), (0, 1), (0, 1), (0, 1)):
        if not att and eb:
            continue  # Eve's basis is irrelevant when she does not attack
        sel = (alice_bits == bit) & (alice_bases == basis) & (bob_bases == bb) & (attacked == att)
        if att:
            sel &= eve_bases == eb
        idx = np.flatnonzero(sel)
        if idx.size == 0:
            continue
        qc = _circuit(bit, basis, eb if att else None, bb)
        memory = sim.run(qc, shots=idx.size, memory=True).result().get_memory()
        bob_bits[idx] = [int(m.replace(" ", "")[0]) for m in memory]  # clbit 1 = Bob
    return alice_bits, alice_bases, bob_bases, bob_bits, attacked


def _sifted_errors(alice_bits, alice_bases, bob_bases, bob_bits):
    s = sift(alice_bases, bob_bases, np.ones(alice_bits.size, dtype=bool))
    return int(np.sum(alice_bits[s] != bob_bits[s])), s.size


def test_qiskit_engine_ideal_matches_numpy():
    a, ab, bb, b, _ = qiskit_bb84(N_QISKIT, make_rng(61))
    err_q, n_q = _sifted_errors(a, ab, bb, b)
    res = run_bb84(BB84Config(N_QISKIT), make_rng(62))
    assert err_q == 0
    assert res.sifted_qber() == 0.0
    for k in (n_q, res.sifted.size):
        ci = wilson_interval(k, N_QISKIT, 0.999)
        assert ci.low <= 0.5 <= ci.high


@pytest.mark.parametrize("fraction", [1.0, 0.5])
def test_qiskit_engine_intercept_resend_matches_numpy(fraction):
    a, ab, bb, b, _ = qiskit_bb84(N_QISKIT, make_rng(63), eve_fraction=fraction)
    err_q, n_q = _sifted_errors(a, ab, bb, b)
    res = run_bb84(BB84Config(N_QISKIT), make_rng(64), eve=InterceptResend(fraction))
    s = res.sifted
    err_n, n_n = int(np.sum(res.alice_bits[s] != res.bob_bits[s])), s.size
    # Both engines are consistent with theory (p/4) ...
    for e, k in ((err_q, n_q), (err_n, n_n)):
        ci = wilson_interval(e, k, 0.999)
        assert ci.low <= fraction / 4 <= ci.high
    # ... and with each other (two-proportion z-test, |z| < 3.3 ~ two-sided 0.1 %).
    p_q, p_n = err_q / n_q, err_n / n_n
    pooled = (err_q + err_n) / (n_q + n_n)
    z = (p_q - p_n) / np.sqrt(pooled * (1 - pooled) * (1 / n_q + 1 / n_n))
    assert abs(z) < 3.3


def test_qiskit_engine_conditional_distributions():
    """P(Bob = 0 | Alice state, Bob basis) under full intercept-resend: Qiskit vs Born rule."""
    n = 16_000
    a, ab, bb, b, _ = qiskit_bb84(n, make_rng(65), eve_fraction=1.0)
    for bit, basis, bob_basis in itertools.product((0, 1), repeat=3):
        sel = (a == bit) & (ab == basis) & (bb == bob_basis)
        theta = state_angle(bit, basis)
        # Eve's basis is uniform; she resends her outcome's state; Bob measures it.
        expected = 0.0
        for eb in (0, 1):
            pe0 = float(prob_zero(theta, eb))
            for e_bit, pe in ((0, pe0), (1, 1 - pe0)):
                expected += 0.5 * pe * float(prob_zero(state_angle(e_bit, eb), bob_basis))
        ci = wilson_interval(int(np.sum(b[sel] == 0)), int(sel.sum()), 0.9999)
        assert ci.low <= expected <= ci.high
