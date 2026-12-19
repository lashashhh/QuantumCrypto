"""Tests for the label-register basis simulator and the register helpers."""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister

from qcrypto.quantum.simulate import basis_images, register_index, register_values


def _two_register_circuit() -> QuantumCircuit:
    return QuantumCircuit(QuantumRegister(1, "ctrl"), QuantumRegister(3, "b"))


def test_register_round_trip():
    circuit = _two_register_circuit()
    seen = set()
    for c in (0, 1):
        for b in range(8):
            idx = register_index(circuit, {"ctrl": c, "b": b})
            assert register_values(circuit, idx) == {"ctrl": c, "b": b}
            seen.add(idx)
    assert seen == set(range(16))  # a bijection onto all basis states


def test_register_index_little_endian():
    circuit = _two_register_circuit()
    assert register_index(circuit, {"ctrl": 1}) == 1
    assert register_index(circuit, {"b": 1}) == 2
    assert register_index(circuit, {"b": 4}) == 8


def test_register_index_validation():
    circuit = _two_register_circuit()
    with pytest.raises(ValueError, match="unknown register"):
        register_index(circuit, {"y": 0})
    with pytest.raises(ValueError, match="does not fit"):
        register_index(circuit, {"b": 8})


def test_permutation_circuit_known_answer():
    """x → x + 1 mod 8 built from X/CX/CCX, checked on all 8 inputs (any batch size)."""
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.cx(0, 1)
    qc.x(0)
    for batch in (1, 3, 8, 64):
        images = basis_images(qc, list(range(8)), batch_size=batch)
        assert [im.output for im in images] == [(i + 1) % 8 for i in range(8)]
        assert all(im.leakage < 1e-12 and abs(im.amplitude - 1) < 1e-12 for im in images)


def test_phase_and_superposition_are_reported():
    qc = QuantumCircuit(2)
    qc.z(0)  # |01⟩ → −|01⟩
    qc.h(1)  # spreads every input over two outputs
    images = basis_images(qc, [0, 1])
    assert images[0].leakage == pytest.approx(0.5)
    assert abs(images[0].amplitude) == pytest.approx(1 / math.sqrt(2))
    assert images[1].amplitude.real == pytest.approx(-1 / math.sqrt(2))


def test_inputs_keep_order_and_duplicates():
    qc = QuantumCircuit(2)
    qc.x(1)
    images = basis_images(qc, [3, 0, 3, 2])
    assert [im.input for im in images] == [3, 0, 3, 2]
    assert [im.output for im in images] == [1, 2, 1, 0]


def test_validation():
    with pytest.raises(ValueError, match="classical bits"):
        basis_images(QuantumCircuit(1, 1), [0])
    with pytest.raises(ValueError, match="out of range"):
        basis_images(QuantumCircuit(2), [4])
    with pytest.raises(ValueError, match="batch_size"):
        basis_images(QuantumCircuit(2), [0], batch_size=0)
    assert basis_images(QuantumCircuit(2), []) == []


def test_matches_direct_statevector(rng: np.random.Generator):
    """Label-register result equals a plain single-input statevector run."""
    from qiskit.quantum_info import Statevector

    qc = QuantumCircuit(3)
    for _ in range(12):
        q = int(rng.integers(3))
        qc.rx(float(rng.uniform(0, math.pi)), q)
        qc.cx(q, (q + 1) % 3)
    for image in basis_images(qc, list(range(8)), batch_size=4):
        direct = Statevector.from_int(image.input, 8).evolve(qc).data
        assert int(np.argmax(np.abs(direct))) == image.output
        assert direct[image.output] == pytest.approx(image.amplitude, abs=1e-10)
