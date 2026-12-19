"""Exact statevector checks of circuits on computational basis inputs.

:func:`basis_images` computes ``U|i⟩`` for many basis inputs ``i`` at once with
a **label register**. For a batch of ``K`` inputs it prepares

    |ψ⟩ = K^{-1/2} Σ_{k<K} |k⟩_label ⊗ |i_k⟩_work,

applies ``U`` to the work qubits only, and reads the final statevector

    (I ⊗ U)|ψ⟩ = K^{-1/2} Σ_k |k⟩_label ⊗ U|i_k⟩.

The label states are orthonormal, so the slice with label ``k`` (times ``√K``)
is *exactly* ``U|i_k⟩``. This is linearity of the tensor product, not a
sampling estimate. One simulation of ``q + ⌈log2 K⌉`` qubits replaces ``K``
separate simulations of ``q`` qubits.

For each input the result records the most likely output basis state, its
amplitude, and the leaked probability ``1 − |amplitude|²``. A reversible
arithmetic circuit that is correct on the input maps it to a single basis
state with amplitude exactly 1 (no phase), so the leakage is ``0`` up to
floating-point error.

Register helpers translate between basis indices and named register values
(Qiskit little-endian: qubit ``j`` of the circuit has weight ``2^j``).

:func:`sample_counts` runs a measured circuit on Aer with a seed drawn from the
caller's ``Generator`` (PLAN.md rule 6). :func:`exact_probabilities` returns the
Born-rule marginal ``P(y) = Σ_rest |⟨y, rest|ψ⟩|²`` of one register.

This module is simulation infrastructure: the only mathematics is the identity above.

References
----------
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 2 (tensor products and linearity).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

from qcrypto.common.rng import derive_seed

__all__ = [
    "BasisImage",
    "basis_images",
    "exact_probabilities",
    "register_index",
    "register_values",
    "sample_counts",
]


@dataclass(frozen=True)
class BasisImage:
    """Image of one basis input under a circuit.

    Attributes
    ----------
    input
        Input basis index.
    output
        Basis index with the largest output probability.
    amplitude
        Complex amplitude ``⟨output|U|input⟩``.
    leakage
        ``1 − |amplitude|²``: probability that is *not* on ``output``.
    """

    input: int
    output: int
    amplitude: complex
    leakage: float


def register_index(circuit: QuantumCircuit, values: Mapping[str, int]) -> int:
    """Pack named register values into a basis index of ``circuit``.

    Parameters
    ----------
    circuit
        Circuit whose quantum registers are named.
    values
        Register name → non-negative integer. Unnamed registers are 0.

    Returns
    -------
    int
        ``Σ_j bit_j·2^{q_j}``, where ``q_j`` is the circuit index of qubit ``j``
        of the register.

    Raises
    ------
    ValueError
        For an unknown register name or a value that does not fit.
    """
    regs = {r.name: r for r in circuit.qregs}
    index = 0
    for name, value in values.items():
        if name not in regs:
            msg = f"unknown register {name!r}; have {sorted(regs)}"
            raise ValueError(msg)
        reg = regs[name]
        if not 0 <= value < 2 ** len(reg):
            msg = f"value {value} does not fit register {name!r} of {len(reg)} qubits"
            raise ValueError(msg)
        for j, qubit in enumerate(reg):
            if (value >> j) & 1:
                index |= 1 << circuit.find_bit(qubit).index
    return index


def register_values(circuit: QuantumCircuit, index: int) -> dict[str, int]:
    """Unpack a basis index of ``circuit`` into named register values.

    Parameters
    ----------
    circuit
        Circuit whose quantum registers are named.
    index
        Basis index.

    Returns
    -------
    dict
        Register name → integer value.
    """
    out: dict[str, int] = {}
    for reg in circuit.qregs:
        value = 0
        for j, qubit in enumerate(reg):
            if (index >> circuit.find_bit(qubit).index) & 1:
                value |= 1 << j
        out[reg.name] = value
    return out


def basis_images(
    circuit: QuantumCircuit,
    inputs: Sequence[int],
    *,
    batch_size: int = 64,
) -> list[BasisImage]:
    """Compute ``U|i⟩`` exactly for every basis input ``i`` (label-register method).

    Parameters
    ----------
    circuit
        Unitary circuit (no classical bits or measurements).
    inputs
        Basis indices of ``circuit`` to evaluate.
    batch_size
        Inputs per simulation; the simulation has
        ``circuit.num_qubits + ⌈log2 batch_size⌉`` qubits.

    Returns
    -------
    list of BasisImage
        One entry per input, in order.

    Raises
    ------
    ValueError
        If the circuit has classical bits, or an input is out of range.
    """
    if circuit.num_clbits:
        msg = "basis_images needs a unitary circuit without classical bits"
        raise ValueError(msg)
    if batch_size < 1:
        msg = f"batch_size must be >= 1, got {batch_size}"
        raise ValueError(msg)
    q = circuit.num_qubits
    dim = 2**q
    for i in inputs:
        if not 0 <= i < dim:
            msg = f"input {i} out of range for {q} qubits"
            raise ValueError(msg)
    sim = AerSimulator(method="statevector")
    core = transpile(circuit, sim, optimization_level=0)
    results: list[BasisImage] = []
    for start in range(0, len(inputs), batch_size):
        batch = list(inputs[start : start + batch_size])
        k = len(batch)
        label_qubits = max(1, math.ceil(math.log2(k))) if k > 1 else 0
        total = q + label_qubits
        init = np.zeros(2**total, dtype=complex)
        for lbl, i in enumerate(batch):
            init[i + (lbl << q)] = 1 / math.sqrt(k)
        qc = QuantumCircuit(total)
        qc.set_statevector(init)
        qc.compose(core, qubits=range(q), inplace=True)
        qc.save_statevector()
        data = np.asarray(sim.run(qc).result().get_statevector())
        rows = data.reshape(2**label_qubits, dim)
        for lbl, i in enumerate(batch):
            image = rows[lbl] * math.sqrt(k)
            out = int(np.argmax(np.abs(image)))
            amp = complex(image[out])
            results.append(
                BasisImage(input=i, output=out, amplitude=amp, leakage=1 - abs(amp) ** 2)
            )
    return results


def sample_counts(
    circuit: QuantumCircuit,
    shots: int,
    rng: np.random.Generator,
) -> dict[int, int]:
    """Sample a measured circuit on the Aer simulator; return ``{integer outcome: count}``.

    The circuit must have exactly one classical register; outcome ``y`` has
    classical bit ``j`` at weight ``2^j``. Seeds for the transpiler and the
    simulator are drawn from ``rng``.

    Parameters
    ----------
    circuit
        Circuit with measurements (dynamic circuits allowed).
    shots
        Number of shots, ``≥ 1``.
    rng
        Seeded generator.

    Returns
    -------
    dict
        Outcome → count, counts summing to ``shots``.
    """
    if shots < 1:
        msg = f"shots must be >= 1, got {shots}"
        raise ValueError(msg)
    if len(circuit.cregs) != 1:
        msg = f"need exactly one classical register, got {len(circuit.cregs)}"
        raise ValueError(msg)
    sim = AerSimulator(method="statevector", seed_simulator=derive_seed(rng))
    compiled = transpile(circuit, sim, optimization_level=0, seed_transpiler=derive_seed(rng))
    counts = sim.run(compiled, shots=shots).result().get_counts()
    return {int(key.replace(" ", ""), 2): int(value) for key, value in counts.items()}


def exact_probabilities(circuit: QuantumCircuit, register: str) -> np.ndarray:
    """Return the exact output distribution of one quantum register (Born rule).

    Final measurements are removed and the state is simulated once.

    Parameters
    ----------
    circuit
        Circuit without mid-circuit measurements.
    register
        Name of the quantum register to marginalise onto.

    Returns
    -------
    numpy.ndarray
        ``P(y)`` for ``y < 2^len(register)`` (qubit ``j`` of the register has
        weight ``2^j``).

    References
    ----------
    Nielsen & Chuang (2010), Ch. 2 (measurement postulate).
    """
    regs = {r.name: r for r in circuit.qregs}
    if register not in regs:
        msg = f"unknown register {register!r}; have {sorted(regs)}"
        raise ValueError(msg)
    qc = circuit.remove_final_measurements(inplace=False)
    sim = AerSimulator(method="statevector")
    qubits = [qc.find_bit(q).index for q in qc.qregs[[r.name for r in qc.qregs].index(register)]]
    qc.save_probabilities(qubits)
    compiled = transpile(qc, sim, optimization_level=0)
    return np.asarray(sim.run(compiled).result().data()["probabilities"])
