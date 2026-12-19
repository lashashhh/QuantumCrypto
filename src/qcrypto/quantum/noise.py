"""Depolarizing gate noise and readout error for Aer, and a no-error-event success model.

**Noise model** (:func:`depolarizing_noise_model`). Circuits are run in the
basis ``{cx, rz, sx, x}``:

* every ``cx`` is followed by a two-qubit depolarizing channel with parameter
  ``λ₂ = p2``;
* every ``sx`` and ``x`` by a one-qubit depolarizing channel with ``λ₁ = p1``
  (default ``p2/10``);
* ``rz`` is noiseless (a virtual frame change on IBM-style hardware);
* every measurement flips its result with probability ``r`` (default ``p2``).

The defaults ``p1 = p2/10`` and ``r = p2`` are modelling **assumptions** (one
knob to sweep), not measured device values. Aer's depolarizing channel is
``E(ρ) = (1 − λ)ρ + λ·Tr(ρ)·I/d`` with ``d = 2^k``; equivalently a uniformly
random non-identity Pauli is applied with probability ``λ(d² − 1)/d²``.
Its average gate infidelity is ``λ(d − 1)/d`` (Nielsen's formula
``F_avg = (d·F_pro + 1)/(d + 1)`` with process fidelity
``F_pro = 1 − λ + λ/d²``), see :func:`average_gate_infidelity`.

**No-error-event model** (:func:`no_error_probability`,
:func:`model_success_probability`). A heuristic, labelled as such: the run is
assumed to succeed as in the ideal circuit if *no* Pauli error and no readout
flip occurs, and otherwise to produce a useless, uniformly random outcome:

    F = (1 − 15λ₂/16)^{#cx} · (1 − 3λ₁/4)^{#sx + #x} · (1 − r)^{#measure},
    P_success ≈ F·P_ideal + (1 − F)·P_random.

It ignores errors that happen to be harmless and errors that leave the output
partly correct, so it is a guide to the *scale* of the threshold
(``F = 1/2`` at ``λ₂ ≈ ln 2 / (15/16·#cx)``), not an exact prediction.

References
----------
M. A. Nielsen, "A simple formula for the average gate fidelity of a quantum
dynamical operation", Phys. Lett. A 303(4) (2002), 249–252,
arXiv:quant-ph/0205035.
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 8 (depolarizing channel).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from qcrypto.common.rng import derive_seed

__all__ = [
    "NOISE_BASIS",
    "average_gate_infidelity",
    "depolarizing_noise_model",
    "model_success_probability",
    "no_error_probability",
    "noisy_counts",
]

NOISE_BASIS = ("cx", "rz", "sx", "x")


def _check_probability(name: str, value: float, upper: float = 1.0) -> None:
    if not 0.0 <= value <= upper:
        msg = f"{name} must lie in [0, {upper:g}], got {value}"
        raise ValueError(msg)


def average_gate_infidelity(lam: float, num_qubits: int) -> float:
    """Return ``1 − F_avg = λ(d − 1)/d`` for a ``k``-qubit depolarizing channel (``d = 2^k``).

    Parameters
    ----------
    lam
        Depolarizing parameter ``λ``.
    num_qubits
        Number of qubits ``k``.

    Returns
    -------
    float
        Average gate infidelity.

    References
    ----------
    Nielsen (2002).
    """
    d = 2**num_qubits
    return lam * (d - 1) / d


def depolarizing_noise_model(
    p2: float,
    *,
    p1: float | None = None,
    readout: float | None = None,
) -> NoiseModel:
    """Build the Aer noise model described in the module docstring.

    Parameters
    ----------
    p2
        Two-qubit depolarizing parameter ``λ₂`` on ``cx``.
    p1
        One-qubit depolarizing parameter on ``sx`` and ``x`` (default ``p2/10``).
    readout
        Symmetric measurement flip probability (default ``p2``).

    Returns
    -------
    NoiseModel
        Aer noise model with basis ``{cx, rz, sx, x}``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 8.
    """
    p1 = p2 / 10 if p1 is None else p1
    r = p2 if readout is None else readout
    _check_probability("p2", p2, 16 / 15)
    _check_probability("p1", p1, 4 / 3)
    _check_probability("readout", r, 0.5)
    model = NoiseModel(basis_gates=list(NOISE_BASIS))
    if p2 > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    if p1 > 0:
        model.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    if r > 0:
        model.add_all_qubit_readout_error(ReadoutError([[1 - r, r], [r, 1 - r]]))
    return model


def noisy_counts(
    circuit: QuantumCircuit,
    noise_model: NoiseModel,
    shots: int,
    rng: np.random.Generator,
) -> dict[int, int]:
    """Run ``circuit`` under ``noise_model`` on Aer; return ``{integer outcome: count}``.

    The circuit is transpiled to ``{cx, rz, sx, x}`` first, so the noise acts
    on exactly the gates that :mod:`qcrypto.quantum.resources` counts.

    Parameters
    ----------
    circuit
        Measured circuit with one classical register (dynamic circuits allowed).
    noise_model
        From :func:`depolarizing_noise_model`.
    shots
        Number of shots.
    rng
        Seeded generator.

    Returns
    -------
    dict
        Outcome → count.
    """
    if shots < 1:
        msg = f"shots must be >= 1, got {shots}"
        raise ValueError(msg)
    if len(circuit.cregs) != 1:
        msg = f"need exactly one classical register, got {len(circuit.cregs)}"
        raise ValueError(msg)
    sim = AerSimulator(
        method="statevector", noise_model=noise_model, seed_simulator=derive_seed(rng)
    )
    compiled = transpile(
        circuit,
        basis_gates=list(NOISE_BASIS),
        optimization_level=0,
        seed_transpiler=derive_seed(rng),
    )
    counts = sim.run(compiled, shots=shots).result().get_counts()
    return {int(key.replace(" ", ""), 2): int(value) for key, value in counts.items()}


def no_error_probability(
    gate_counts: Mapping[str, int],
    p2: float,
    *,
    p1: float | None = None,
    readout: float | None = None,
) -> float:
    """Return ``F``, the probability that no Pauli error and no readout flip occurs.

    ``F = (1 − 15p2/16)^{cx} · (1 − 3p1/4)^{sx + x} · (1 − r)^{measure}``, with the
    same defaults as :func:`depolarizing_noise_model`.

    Parameters
    ----------
    gate_counts
        Counts with keys ``"cx"``, ``"sx"``, ``"x"``, ``"measure"`` (missing = 0).
    p2, p1, readout
        Noise parameters.

    Returns
    -------
    float
        Probability in ``[0, 1]``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 8 (Pauli form of the depolarizing channel).
    """
    p1 = p2 / 10 if p1 is None else p1
    r = p2 if readout is None else readout
    _check_probability("p2", p2, 16 / 15)
    _check_probability("p1", p1, 4 / 3)
    _check_probability("readout", r, 1.0)
    factors = (
        (1 - 15 * p2 / 16, gate_counts.get("cx", 0)),
        (1 - 3 * p1 / 4, gate_counts.get("sx", 0) + gate_counts.get("x", 0)),
        (1 - r, gate_counts.get("measure", 0)),
    )
    # Clamp the base at 0: at the maximal parameter the no-error probability is exactly 0.
    return math.prod(max(base, 0.0) ** count for base, count in factors)


def model_success_probability(no_error: float, p_ideal: float, p_random: float) -> float:
    """Return ``F·P_ideal + (1 − F)·P_random`` (the no-error-event heuristic).

    Parameters
    ----------
    no_error
        ``F`` from :func:`no_error_probability`.
    p_ideal
        Success probability of the ideal circuit.
    p_random
        Success probability of a uniformly random outcome.

    Returns
    -------
    float
        Predicted success probability.

    References
    ----------
    Heuristic defined in this module (see the module docstring).
    """
    return no_error * p_ideal + (1 - no_error) * p_random
