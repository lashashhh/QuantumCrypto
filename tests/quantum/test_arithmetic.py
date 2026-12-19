"""Basis-state tests of the Fourier-space arithmetic (PLAN.md Phase 3).

Every check is exact: each basis input must map to the expected basis output
with amplitude 1 (no leakage, no phase), and the ``b``/``anc`` work qubits must
return to ``|0⟩`` where the gate promises it.
"""

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qcrypto.quantum.arithmetic import (
    c_u_a,
    cmult_mod_n,
    cua_num_qubits,
    phi_add,
    phi_add_mod_n,
    phi_add_phases,
)
from qcrypto.quantum.qft import qft
from qcrypto.quantum.simulate import BasisImage, basis_images, register_index, register_values

MODULI = [15, 21]
TOL = 1e-9


def _units(n_mod: int) -> list[int]:
    return [a for a in range(1, n_mod) if math.gcd(a, n_mod) == 1]


def _assert_clean(image: BasisImage) -> None:
    assert image.leakage < TOL, image
    assert abs(image.amplitude - 1) < TOL, image


def _in_fourier_space(core: QuantumCircuit, register: str) -> QuantumCircuit:
    """Wrap ``core`` as QFT(register) · core · QFT†(register) (unswapped layout)."""
    qc = QuantumCircuit(*core.qregs)
    reg = next(r for r in qc.qregs if r.name == register)
    qc.compose(qft(len(reg), do_swaps=False), qubits=reg, inplace=True)
    qc.compose(core, inplace=True)
    qc.compose(qft(len(reg), do_swaps=False, inverse=True), qubits=reg, inplace=True)
    return qc


# --- phi_add ----------------------------------------------------------------------


def test_phi_add_phases_known_values():
    np.testing.assert_allclose(phi_add_phases(1, 3), [math.pi, math.pi / 2, math.pi / 4])
    np.testing.assert_allclose(phi_add_phases(8, 3), [0, 0, 0])  # 8 ≡ 0 mod 2^3
    np.testing.assert_allclose(phi_add_phases(5, 3), [math.pi, math.pi / 2, 5 * math.pi / 4])
    # −1 ≡ 2^3 − 1: subtraction of 1
    np.testing.assert_allclose(phi_add_phases(-1, 3), phi_add_phases(7, 3))


def test_phi_add_phases_exact_for_huge_constants():
    a = 2**2000 + 3  # float(a) would overflow; the reduction is done on integers
    np.testing.assert_allclose(phi_add_phases(a, 4), phi_add_phases(3, 4))


def _shift_matrix(a: int, m: int) -> np.ndarray:
    dim = 2**m
    mat = np.zeros((dim, dim))
    for b in range(dim):
        mat[(a + b) % dim, b] = 1
    return mat


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5])
def test_phi_add_is_modular_shift(m: int):
    """QFT · ADD(a) · QFT† = |b⟩ → |(a + b) mod 2^m⟩ exactly, for every a."""
    for a in range(-(2**m), 2 ** (m + 1)):
        op = Operator(_in_fourier_space(phi_add(a, m), "b")).data
        np.testing.assert_allclose(op, _shift_matrix(a, m), atol=1e-12)


@pytest.mark.parametrize("m", [3, 4])
def test_phi_add_inverse_subtracts(m: int):
    for a in range(2**m):
        op = Operator(_in_fourier_space(phi_add(a, m).inverse(), "b")).data
        np.testing.assert_allclose(op, _shift_matrix(-a, m), atol=1e-12)


@pytest.mark.parametrize("num_controls", [1, 2])
def test_controlled_phi_add(num_controls: int):
    m = 3
    for a in range(2**m):
        circuit = _in_fourier_space(phi_add(a, m, num_controls=num_controls), "b")
        inputs = [
            register_index(circuit, {"ctrl": c, "b": b})
            for c in range(2**num_controls)
            for b in range(2**m)
        ]
        for image in basis_images(circuit, inputs):
            _assert_clean(image)
            given = register_values(circuit, image.input)
            active = given["ctrl"] == 2**num_controls - 1
            want = (given["b"] + a) % 2**m if active else given["b"]
            assert register_values(circuit, image.output) == {"ctrl": given["ctrl"], "b": want}


def test_phi_add_uses_one_gate_per_qubit_and_skips_zeros():
    assert phi_add(0, 4).size() == 0
    assert phi_add(1, 4).count_ops() == {"p": 4}
    assert phi_add(2, 4).count_ops() == {"p": 3}  # qubit 0 gets angle 0
    assert phi_add(3, 4, num_controls=1).count_ops() == {"cp": 4}
    assert phi_add(3, 4, num_controls=2).count_ops() == {"mcphase": 4}


# --- modular adder ----------------------------------------------------------------


@pytest.mark.parametrize("n_mod", MODULI)
def test_phi_add_mod_n_all_inputs(n_mod: int):
    """Every a < N, b < N and both controls: (a + b) mod N iff c1 = c2 = 1; anc stays 0."""
    for a in range(n_mod):
        circuit = _in_fourier_space(phi_add_mod_n(a, n_mod), "b")
        inputs = [
            register_index(circuit, {"ctrl": c, "b": b}) for c in range(4) for b in range(n_mod)
        ]
        for image in basis_images(circuit, inputs, batch_size=128):
            _assert_clean(image)
            given = register_values(circuit, image.input)
            want = (a + given["b"]) % n_mod if given["ctrl"] == 3 else given["b"]
            assert register_values(circuit, image.output) == {
                "ctrl": given["ctrl"],
                "b": want,
                "anc": 0,
            }, (a, given)


def test_phi_add_mod_n_layout_and_validation():
    circuit = phi_add_mod_n(4, 15)
    assert [(r.name, len(r)) for r in circuit.qregs] == [("ctrl", 2), ("b", 5), ("anc", 1)]
    assert [(r.name, len(r)) for r in phi_add_mod_n(4, 15, num_controls=0).qregs] == [
        ("b", 5),
        ("anc", 1),
    ]
    with pytest.raises(ValueError, match="0 <= a < N"):
        phi_add_mod_n(15, 15)
    with pytest.raises(ValueError, match="0 <= a < N"):
        phi_add_mod_n(-1, 15)
    with pytest.raises(ValueError, match="N must be >= 2"):
        phi_add_mod_n(0, 1)


def test_uncontrolled_modular_adder():
    n_mod = 13
    circuit = _in_fourier_space(phi_add_mod_n(9, n_mod, num_controls=0), "b")
    inputs = [register_index(circuit, {"b": b}) for b in range(n_mod)]
    for image in basis_images(circuit, inputs):
        _assert_clean(image)
        b = register_values(circuit, image.input)["b"]
        assert register_values(circuit, image.output) == {"b": (9 + b) % n_mod, "anc": 0}


# --- controlled multiplier --------------------------------------------------------


@pytest.mark.parametrize("n_mod", MODULI)
def test_cmult_all_a_and_x(n_mod: int):
    """|c⟩|x⟩|b⟩ → |c⟩|x⟩|(b + c·a·x) mod N⟩ for every a < N, x < N, b ∈ {0, N−1}."""
    for a in range(n_mod):
        circuit = cmult_mod_n(a, n_mod)
        inputs = [
            register_index(circuit, {"ctrl": c, "x": x, "b": b})
            for c in (0, 1)
            for x in range(n_mod)
            for b in (0, n_mod - 1)
        ]
        for image in basis_images(circuit, inputs, batch_size=128):
            _assert_clean(image)
            g = register_values(circuit, image.input)
            want = (g["b"] + g["ctrl"] * a * g["x"]) % n_mod
            assert register_values(circuit, image.output) == {**g, "b": want, "anc": 0}, (a, g)


def test_cmult_every_accumulator_value(rng: np.random.Generator):
    """One multiplier, every b < N (the accumulator path is otherwise only checked at 0, N−1)."""
    n_mod = 15
    a = int(rng.integers(1, n_mod))
    circuit = cmult_mod_n(a, n_mod)
    inputs = [
        register_index(circuit, {"ctrl": 1, "x": x, "b": b})
        for x in range(n_mod)
        for b in range(n_mod)
    ]
    for image in basis_images(circuit, inputs, batch_size=128):
        _assert_clean(image)
        g = register_values(circuit, image.input)
        assert register_values(circuit, image.output)["b"] == (g["b"] + a * g["x"]) % n_mod


# --- controlled U_a ---------------------------------------------------------------


@pytest.mark.parametrize("n_mod", MODULI)
def test_c_u_a_all_valid_a_and_x(n_mod: int):
    """PLAN.md: |1⟩|x⟩ → |1⟩|a·x mod N⟩, |0⟩|x⟩ unchanged, ancillas back to |0⟩."""
    for a in _units(n_mod):
        circuit = c_u_a(a, n_mod)
        inputs = [
            register_index(circuit, {"ctrl": c, "x": x}) for c in (0, 1) for x in range(n_mod)
        ]
        for image in basis_images(circuit, inputs):
            _assert_clean(image)  # amplitude exactly 1: no x-dependent phase
            g = register_values(circuit, image.input)
            want = (a * g["x"]) % n_mod if g["ctrl"] else g["x"]
            assert register_values(circuit, image.output) == {
                "ctrl": g["ctrl"],
                "x": want,
                "b": 0,
                "anc": 0,
            }, (a, g)


@pytest.mark.parametrize("n_mod", MODULI)
def test_c_u_a_qubit_count_is_2n_plus_3(n_mod: int):
    n = n_mod.bit_length()
    circuit = c_u_a(_units(n_mod)[1], n_mod)
    assert circuit.num_qubits == cua_num_qubits(n_mod) == 2 * n + 3
    assert [(r.name, len(r)) for r in circuit.qregs] == [
        ("ctrl", 1),
        ("x", n),
        ("b", n + 1),
        ("anc", 1),
    ]


def test_c_u_a_composes_to_power():
    """U_a applied twice equals U_{a² mod N} (Beauregard eq. (4)), on every x < N."""
    n_mod, a = 21, 5
    twice = c_u_a(a, n_mod)
    twice.compose(c_u_a(a, n_mod), inplace=True)
    once = c_u_a(pow(a, 2, n_mod), n_mod)
    inputs = [register_index(once, {"ctrl": 1, "x": x}) for x in range(n_mod)]
    for img_twice, img_once in zip(
        basis_images(twice, inputs), basis_images(once, inputs), strict=True
    ):
        _assert_clean(img_twice)
        assert img_twice.output == img_once.output


def test_c_u_a_reduces_a_and_rejects_non_units():
    n_mod = 15
    a = 7
    reduced = c_u_a(a + 3 * n_mod, n_mod)
    inputs = [register_index(reduced, {"ctrl": 1, "x": x}) for x in range(n_mod)]
    for image in basis_images(reduced, inputs):
        assert (
            register_values(reduced, image.output)["x"]
            == (a * register_values(reduced, image.input)["x"]) % n_mod
        )
    with pytest.raises(ValueError, match="not invertible"):
        c_u_a(6, 15)
    with pytest.raises(ValueError, match="not invertible"):
        c_u_a(0, 15)


def test_circuits_have_no_measurements_or_classical_bits():
    for circuit in (phi_add(3, 4, num_controls=2), phi_add_mod_n(4, 15), cmult_mod_n(4, 15)):
        assert circuit.num_clbits == 0
        assert "measure" not in circuit.count_ops()
    assert {"measure", "reset"}.isdisjoint(c_u_a(7, 15).count_ops())


def test_approximate_qft_option_is_threaded_through():
    exact = c_u_a(7, 15)
    loose = c_u_a(7, 15, approximation_degree=1)
    assert loose.count_ops()["cp"] < exact.count_ops()["cp"]
    # degree ≥ n leaves every QFT exact, so the circuit is identical
    assert c_u_a(7, 15, approximation_degree=10) == exact


def test_argument_validation():
    with pytest.raises(ValueError, match="num_qubits"):
        phi_add_phases(1, 0)
    with pytest.raises(ValueError, match="num_controls"):
        phi_add(1, 3, num_controls=-1)
    with pytest.raises(ValueError, match="num_controls"):
        phi_add_mod_n(1, 15, num_controls=-1)


def test_phi_add_phases_large_register():
    """Registers beyond 1024 qubits: no float overflow, and the phases stay exact."""
    m = 2049
    a = 3 * 2**2000 + 5
    phases = phi_add_phases(a, m)
    assert len(phases) == m
    assert all(0 <= th < 2 * math.pi for th in phases)
    assert phases[0] == pytest.approx(math.pi)  # a odd
    assert phases[-1] == pytest.approx(2 * math.pi * (a / 2**m))
