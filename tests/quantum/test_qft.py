"""Tests for the hand-built QFT (Phase 3 criterion: QFT matches the DFT matrix for n ≤ 6)."""

import itertools
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qcrypto.quantum.qft import dft_matrix, iqft, qft, qft_rotation_count

SIZES = range(1, 7)


def _bit_reversal(m: int) -> np.ndarray:
    dim = 2**m
    perm = np.zeros((dim, dim))
    for i in range(dim):
        rev = int(f"{i:0{m}b}"[::-1], 2)
        perm[rev, i] = 1
    return perm


# --- known answers ----------------------------------------------------------------


def test_dft_matrix_known_values():
    # m = 1 is the Hadamard matrix.
    np.testing.assert_allclose(dft_matrix(1), np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    # m = 2: omega = i.
    expected = np.array([[1, 1, 1, 1], [1, 1j, -1, -1j], [1, -1, 1, -1], [1, -1j, -1, 1j]]) / 2
    np.testing.assert_allclose(dft_matrix(2), expected, atol=1e-15)


@pytest.mark.parametrize("m", SIZES)
def test_dft_matrix_is_unitary(m: int):
    f = dft_matrix(m)
    np.testing.assert_allclose(f.conj().T @ f, np.eye(2**m), atol=1e-12)


@pytest.mark.parametrize("m", SIZES)
def test_qft_equals_dft_matrix(m: int):
    """Exact match, including global phase: no ``equiv`` up to phase."""
    np.testing.assert_allclose(Operator(qft(m)).data, dft_matrix(m), atol=1e-12)


@pytest.mark.parametrize("m", SIZES)
def test_unswapped_qft_is_bit_reversed_dft(m: int):
    np.testing.assert_allclose(
        Operator(qft(m, do_swaps=False)).data, _bit_reversal(m) @ dft_matrix(m), atol=1e-12
    )


@pytest.mark.parametrize("m", SIZES)
@pytest.mark.parametrize("do_swaps", [True, False])
def test_iqft_is_adjoint(m: int, do_swaps: bool):
    f = Operator(qft(m, do_swaps=do_swaps)).data
    np.testing.assert_allclose(Operator(iqft(m, do_swaps=do_swaps)).data, f.conj().T, atol=1e-12)
    np.testing.assert_allclose(
        Operator(qft(m, do_swaps=do_swaps, inverse=True)).data, f.conj().T, atol=1e-12
    )


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_unswapped_layout_phases(m: int):
    """The convention the arithmetic relies on: qubit j carries phase 2π·b/2^{j+1}."""
    for b in range(2**m):
        prep = QuantumCircuit(m)
        for j in range(m):
            if (b >> j) & 1:
                prep.x(j)
        state = Statevector(prep.compose(qft(m, do_swaps=False)))
        expected = np.array([1.0 + 0j])
        for j in range(m):  # little-endian: kron higher qubits on the left
            qubit = np.array([1, np.exp(2j * np.pi * b / 2 ** (j + 1))]) / math.sqrt(2)
            expected = np.kron(qubit, expected)
        np.testing.assert_allclose(state.data, expected, atol=1e-12)


# --- structure and gate counts ----------------------------------------------------


@pytest.mark.parametrize("m", SIZES)
def test_gate_set_and_counts(m: int):
    ops = qft(m).count_ops()
    assert set(ops) <= {"h", "cp", "swap"}
    assert ops.get("h", 0) == m
    assert ops.get("cp", 0) == m * (m - 1) // 2 == qft_rotation_count(m)
    assert ops.get("swap", 0) == m // 2
    assert "swap" not in qft(m, do_swaps=False).count_ops()


@pytest.mark.parametrize("m", SIZES)
def test_rotation_count_formula_matches_circuit(m: int):
    for d in range(m + 2):
        circuit = qft(m, approximation_degree=d)
        assert circuit.count_ops().get("cp", 0) == qft_rotation_count(m, d)
        # every kept rotation is at least π/2^d
        for inst in circuit.data:
            if inst.operation.name == "cp":
                assert inst.operation.params[0] >= math.pi / 2**d - 1e-15


def test_rotation_count_known_values():
    assert qft_rotation_count(6) == 15
    assert qft_rotation_count(6, 1) == 5
    assert qft_rotation_count(6, 2) == 9
    assert qft_rotation_count(6, 0) == 0  # Hadamards only


# --- approximate QFT --------------------------------------------------------------


@pytest.mark.parametrize("m", SIZES)
def test_high_degree_is_exact(m: int):
    exact = Operator(qft(m)).data
    for d in (m - 1, m, m + 5):
        np.testing.assert_allclose(Operator(qft(m, approximation_degree=d)).data, exact, atol=1e-12)


def test_approximation_error_shrinks_with_degree():
    """Observed property (n = 6): operator-norm error decreases as d grows, 0 at d = n − 1."""
    m = 6
    exact = Operator(qft(m)).data
    errors = [
        np.linalg.norm(Operator(qft(m, approximation_degree=d)).data - exact, ord=2)
        for d in range(m)
    ]
    assert all(e1 > e2 for e1, e2 in itertools.pairwise(errors) if e1 > 1e-12)
    assert errors[0] > 0.5
    assert errors[m - 1] < 1e-12


# --- validation -------------------------------------------------------------------


def test_invalid_arguments():
    with pytest.raises(ValueError, match="num_qubits"):
        qft(0)
    with pytest.raises(ValueError, match="approximation_degree"):
        qft(3, approximation_degree=-1)
    with pytest.raises(ValueError, match="num_qubits"):
        dft_matrix(0)
