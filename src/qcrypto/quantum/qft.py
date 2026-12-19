"""Quantum Fourier transform built by hand from Hadamard and controlled-phase gates.

Convention (Qiskit little-endian: qubit ``j`` carries weight ``2^j``). On ``m``
qubits the QFT is the unitary

    F |b⟩ = 2^{-m/2} Σ_{k=0}^{2^m − 1} exp(2πi·b·k / 2^m) |k⟩,

i.e. the matrix ``F[k, b] = ω^{bk}/√(2^m)`` with ``ω = e^{2πi/2^m}``. It factorises
into a product state (Nielsen & Chuang 2010, Ch. 5, product representation): the
qubit that ends up with weight ``2^j`` carries the phase ``2π·b·2^j / 2^m``.

**Construction.** For ``j = m−1, …, 0``: apply ``H`` to qubit ``j``, then a
controlled phase ``P(π / 2^{j−k})`` from every lower qubit ``k < j``. After this
loop qubit ``j`` is in the state ``(|0⟩ + e^{2πi·b/2^{j+1}}|1⟩)/√2``, because

    π·b_j + Σ_{k<j} π·b_k / 2^{j−k} = 2π·(b mod 2^{j+1}) / 2^{j+1}.

The qubits are now in bit-reversed order relative to ``F``. A final layer of
``⌊m/2⌋`` SWAPs restores the order. With ``do_swaps=False`` the swaps are
omitted (as in Beauregard 2003, Fig. 9). The Fourier-space arithmetic in
:mod:`qcrypto.quantum.arithmetic` uses that cheaper **unswapped** layout, where
qubit ``j`` holds the phase ``2π·b / 2^{j+1}``.

**Approximate QFT** (Coppersmith 1994). ``approximation_degree = d`` keeps only
the controlled phases ``P(π/2^ℓ)`` with ``ℓ ≤ d``, i.e. drops every rotation
smaller than ``π/2^d``. It uses about ``m·d`` two-qubit gates instead of
``m(m−1)/2``. ``d = 1`` keeps only the ``π/2`` rotations; ``d ≥ m − 1`` (or
``None``) is the exact transform.

References
----------
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 5 (the quantum Fourier transform).
D. Coppersmith, "An approximate Fourier transform useful in quantum factoring",
IBM Research Report RC 19642 (1994), arXiv:quant-ph/0201067.
S. Beauregard, "Circuit for Shor's algorithm using 2n+3 qubits", Quantum Inf.
Comput. 3(2) (2003), 175–185, arXiv:quant-ph/0205095, Fig. 9.
"""

from __future__ import annotations

import math

import numpy as np
from qiskit import QuantumCircuit

__all__ = ["dft_matrix", "iqft", "qft", "qft_rotation_count"]


def _check(num_qubits: int, approximation_degree: int | None) -> None:
    if num_qubits < 1:
        msg = f"num_qubits must be >= 1, got {num_qubits}"
        raise ValueError(msg)
    if approximation_degree is not None and approximation_degree < 0:
        msg = f"approximation_degree must be >= 0 or None, got {approximation_degree}"
        raise ValueError(msg)


def qft(
    num_qubits: int,
    *,
    do_swaps: bool = True,
    approximation_degree: int | None = None,
    inverse: bool = False,
) -> QuantumCircuit:
    """Build the (approximate) quantum Fourier transform on ``num_qubits`` qubits.

    Parameters
    ----------
    num_qubits
        Number of qubits ``m``.
    do_swaps
        Append the bit-reversal swaps, so that the circuit equals
        ``F[k, b] = ω^{bk}/√(2^m)`` exactly (for the exact transform). Without the
        swaps the circuit equals ``R·F``, with ``R`` the bit-reversal permutation.
    approximation_degree
        Keep only controlled rotations ``P(π/2^ℓ)`` with ``ℓ ≤ d``
        (Coppersmith 1994). ``None`` means exact.
    inverse
        Return ``F†`` instead (gates reversed, angles negated).

    Returns
    -------
    QuantumCircuit
        A circuit using only ``h``, ``cp`` and (if ``do_swaps``) ``swap`` gates.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5; Coppersmith (1994).
    """
    _check(num_qubits, approximation_degree)
    m = num_qubits
    qc = QuantumCircuit(m, name="IQFT" if inverse else "QFT")
    for j in reversed(range(m)):
        qc.h(j)
        for k in reversed(range(j)):
            order = j - k
            if approximation_degree is not None and order > approximation_degree:
                continue
            qc.cp(math.pi / 2**order, k, j)
    if do_swaps:
        for j in range(m // 2):
            qc.swap(j, m - 1 - j)
    if inverse:
        inv = qc.inverse()
        inv.name = "IQFT"
        return inv
    return qc


def iqft(
    num_qubits: int,
    *,
    do_swaps: bool = True,
    approximation_degree: int | None = None,
) -> QuantumCircuit:
    """Build the inverse QFT ``F†`` (see :func:`qft`).

    Parameters
    ----------
    num_qubits
        Number of qubits ``m``.
    do_swaps
        Include the bit-reversal swaps (they come first in ``F†``).
    approximation_degree
        As in :func:`qft`.

    Returns
    -------
    QuantumCircuit
        The circuit ``qft(...).inverse()``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5.
    """
    return qft(
        num_qubits,
        do_swaps=do_swaps,
        approximation_degree=approximation_degree,
        inverse=True,
    )


def qft_rotation_count(num_qubits: int, approximation_degree: int | None = None) -> int:
    """Count the controlled-phase gates in :func:`qft`.

    Exact: ``m(m−1)/2``. With degree ``d < m``: ``Σ_{ℓ=1}^{d} (m − ℓ) = d·m − d(d+1)/2``
    (there are ``m − ℓ`` qubit pairs at distance ``ℓ``).

    Parameters
    ----------
    num_qubits
        Number of qubits ``m``.
    approximation_degree
        As in :func:`qft`.

    Returns
    -------
    int
        Number of ``cp`` gates.

    References
    ----------
    Coppersmith (1994) ("about L·m two-bit operations").
    """
    _check(num_qubits, approximation_degree)
    m = num_qubits
    d = m - 1 if approximation_degree is None else min(approximation_degree, m - 1)
    return d * m - d * (d + 1) // 2


def dft_matrix(num_qubits: int) -> np.ndarray:
    """Return the unitary DFT matrix ``F[k, b] = ω^{bk} / √(2^m)``, ``ω = e^{2πi/2^m}``.

    Used as the known answer for testing :func:`qft`. The exponent ``b·k`` is
    reduced mod ``2^m`` in exact integer arithmetic before the exponential.

    Parameters
    ----------
    num_qubits
        Number of qubits ``m``.

    Returns
    -------
    numpy.ndarray
        Complex array of shape ``(2^m, 2^m)``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5 (definition of the discrete Fourier transform).
    """
    _check(num_qubits, None)
    dim = 2**num_qubits
    idx = np.arange(dim, dtype=np.int64)
    exponent = np.outer(idx, idx) % dim
    return np.exp(2j * np.pi * exponent / dim) / math.sqrt(dim)
