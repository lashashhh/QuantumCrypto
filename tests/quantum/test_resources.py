"""Tests for gate-level resource counting and published-estimate formulas."""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit

from qcrypto.quantum.order_finding import order_finding_circuit
from qcrypto.quantum.qft import qft
from qcrypto.quantum.resources import (
    COUNT_FIELDS,
    GIDNEY2025_TABLE5,
    GateCounts,
    classify_rz,
    composed_gate_counts,
    count_circuit,
    default_approximation_degree,
    ge2021_logical_qubits,
    ge2021_toffolis,
    order_finding_resources,
    qft_gate_counts,
    t_count_estimate,
)

PI = math.pi


@pytest.mark.parametrize(
    ("theta", "kind"),
    [
        (0.0, "clifford"),
        (PI / 2, "clifford"),
        (-PI / 2, "clifford"),
        (PI, "clifford"),
        (3 * PI, "clifford"),
        (PI / 4, "t"),
        (-PI / 4, "t"),
        (3 * PI / 4, "t"),
        (7 * PI / 4, "t"),
        (PI / 8, "arbitrary"),
        (PI / 4 + 1e-6, "arbitrary"),
        (1.0, "arbitrary"),
    ],
)
def test_classify_rz(theta, kind):
    assert classify_rz(theta) == kind


def test_t_count_estimate_known_values():
    assert t_count_estimate(0, 5) == 5
    # R = 4, eps_total = 1/2 -> eps = 1/8 -> 3 * 3 = 9 T per rotation.
    assert t_count_estimate(4, 0, epsilon_total=0.5) == pytest.approx(36)
    assert t_count_estimate(1, 2, epsilon_total=1 / 1024) == pytest.approx(2 + 30)


@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((-1,), {}), ((1, -1), {}), ((1,), {"epsilon_total": 0}), ((1,), {"epsilon_total": 1})],
)
def test_t_count_estimate_validation(args, kwargs):
    with pytest.raises(ValueError, match=r"non-negative|epsilon_total"):
        t_count_estimate(*args, **kwargs)


def test_count_known_decompositions():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    toffoli = count_circuit(qc)
    # Textbook Clifford+T Toffoli: 6 CNOT and 7 T/T† (Nielsen & Chuang Fig. 4.9).
    assert (toffoli.cx, toffoli.rz_t, toffoli.rz_arbitrary) == (6, 7, 0)
    qc = QuantumCircuit(2)
    qc.cp(PI / 8, 0, 1)
    cp8 = count_circuit(qc)
    assert (cp8.cx, cp8.rz_arbitrary, cp8.rz_t) == (2, 3, 0)
    qc = QuantumCircuit(1)
    qc.h(0)
    h = count_circuit(qc)
    assert (h.sx, h.rz_clifford, h.single_qubit, h.depth) == (1, 2, 3, 3)


def test_count_rejects_non_unitary_ops():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    with pytest.raises(ValueError, match="unexpected gate"):
        count_circuit(qc)


def test_gate_counts_add():
    a = GateCounts(1, 2, 3, 4, 5, 6, 7)
    b = GateCounts(10, 20, 30, 40, 50, 60, 70)
    assert a + b == GateCounts(11, 22, 33, 44, 55, 66, 77)
    assert a.single_qubit == 2 + 3 + 4 + 5 + 6


@pytest.mark.parametrize(("N", "a", "d"), [(15, 7, None), (15, 7, 2), (21, 2, None)])
def test_blockwise_counts_equal_whole_circuit(N, a, d):
    res = order_finding_resources(N, a, approximation_degree=d)
    whole = count_circuit(order_finding_circuit(a, N, approximation_degree=d, measure=False))
    for field in ("cx", "sx", "x", "rz_clifford", "rz_t", "rz_arbitrary"):
        assert getattr(res.gates, field) == getattr(whole, field), field
    # Summed block depths are an upper bound, and a tight one (< 1 % over).
    assert whole.depth <= res.gates.depth <= 1.01 * whole.depth


def test_resource_qubits_and_approximation_saves_rotations():
    exact = order_finding_resources(55, 2)
    approx = order_finding_resources(55, 2, approximation_degree=3)
    assert (exact.n, exact.num_bits) == (6, 12)
    assert exact.qubits_full == 4 * 6 + 2
    assert exact.qubits_semiclassical == 2 * 6 + 3
    assert approx.gates.rz_arbitrary < exact.gates.rz_arbitrary
    assert approx.gates.cx < exact.gates.cx
    assert approx.t_count() < exact.t_count()
    assert exact.t_count(1e-2) > exact.t_count(1e-1)


def test_resource_validation():
    with pytest.raises(ValueError, match="unit"):
        order_finding_resources(15, 5)


def test_default_approximation_degree():
    assert [default_approximation_degree(n) for n in (1, 4, 5, 16, 2048)] == [2, 4, 5, 6, 13]
    with pytest.raises(ValueError, match="n must be"):
        default_approximation_degree(0)


def test_gidney_ekera_formulas_at_2048():
    # 3n + 0.002 n lg n = 6144 + 45.056
    assert ge2021_logical_qubits(2048) == pytest.approx(6189.056)
    # (0.3 + 0.0005 * 11) * 2048^3
    assert ge2021_toffolis(2048) == pytest.approx(0.3055 * 2048**3)
    assert 2.6e9 < ge2021_toffolis(2048) < 2.65e9


def test_gidney2025_table5_values():
    assert GIDNEY2025_TABLE5[2048] == (6.5e9, 1399)
    sizes = sorted(GIDNEY2025_TABLE5)
    assert sizes == [1024, 1536, 2048, 3072, 4096, 6144, 8192]
    tof = [GIDNEY2025_TABLE5[n][0] for n in sizes]
    qub = [GIDNEY2025_TABLE5[n][1] for n in sizes]
    assert tof == sorted(tof)
    assert qub == sorted(qub)


@pytest.mark.parametrize(
    ("m", "d", "swaps"),
    [
        (1, None, False),
        (5, None, False),
        (6, 2, False),
        (6, 3, True),
        (7, None, True),
        (4, 9, False),
    ],
)
def test_qft_gate_counts_match_built_qft(m, d, swaps):
    for inverse in (False, True):
        built = count_circuit(qft(m, approximation_degree=d, do_swaps=swaps, inverse=inverse))
        expected = [getattr(built, f) for f in COUNT_FIELDS]
        assert list(qft_gate_counts(m, d, do_swaps=swaps)) == expected


@pytest.mark.parametrize(("N", "a", "d"), [(15, 7, None), (15, 2, 2), (21, 2, None), (55, 2, 3)])
def test_composed_counts_equal_built_circuit(N, a, d):
    composed = composed_gate_counts(N, a, approximation_degree=d)
    built = order_finding_resources(N, a, approximation_degree=d)
    for field in COUNT_FIELDS:
        assert composed[field] == getattr(built.gates, field), field
    assert composed["t_count"] == pytest.approx(built.t_count())


def test_composed_counts_sampled():
    exact = composed_gate_counts(253, 2)
    sampled = composed_gate_counts(253, 2, sample_constants=8, rng=np.random.default_rng(0))
    assert sampled["cx"] == pytest.approx(exact["cx"], rel=0.05)
    again = composed_gate_counts(253, 2, sample_constants=8, rng=np.random.default_rng(0))
    assert again == sampled
    with pytest.raises(ValueError, match="sampling needs"):
        composed_gate_counts(253, 2, sample_constants=8)
    with pytest.raises(ValueError, match="unit"):
        composed_gate_counts(15, 5)


def test_composed_counts_large_n_has_no_float_artifacts():
    """At n = 1100 the exact QFT angles π/2^k underflow; they must still count as rotations."""
    n = 1100
    N = 2**n - 1  # any n-bit odd modulus; only its bits matter when sampling
    counts = composed_gate_counts(N, 2, sample_constants=1, rng=np.random.default_rng(1))
    m = n + 1
    rotations_per_qft = m * (m - 1) // 2
    # Each cp(π/2^k), k >= 2, gives 3 arbitrary rz; 4 QFTs per adder, 4n^2 adders.
    assert counts["rz_arbitrary"] > 2 * n * 2 * n * 4 * 3 * (rotations_per_qft - (m - 1))
