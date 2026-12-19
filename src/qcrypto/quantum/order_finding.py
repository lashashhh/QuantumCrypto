"""Quantum order finding: full-register and semiclassical phase estimation, and exact theory.

**Phase estimation on U_a.** ``U_a|x⟩ = |a·x mod N⟩`` permutes the residues and
has eigenvectors ``|u_s⟩ = r^{-1/2} Σ_k e^{−2πi·sk/r}|a^k mod N⟩`` with eigenvalues
``e^{2πi·s/r}``, ``s = 0, …, r−1``, where ``r`` is the order of ``a``. Their
uniform superposition is ``|1⟩ = r^{-1/2} Σ_s |u_s⟩``, so phase estimation
started on ``|1⟩`` estimates ``s/r`` for a uniformly random ``s``.

**Full register** (:func:`order_finding_circuit`). ``t`` counting qubits in
``|+⟩``; counting qubit ``j`` controls ``U_a^{2^j} = U_{a^{2^j} mod N}``,
whose multiplier is computed classically by repeated squaring (Beauregard
eq. (4)); then the inverse QFT and a measurement give ``y``. Qubits:
``t + 2n + 2``. The default is ``t = 2n``, so that ``2^t ≥ N²`` (as Shor
requires; see :mod:`qcrypto.quantum.postprocess`).

**Semiclassical** (:func:`semiclassical_order_finding_circuit`, Griffiths & Niu
1996; Beauregard Fig. 8). The controlled powers commute, and every two-qubit
gate of the inverse QFT is followed only by measurements of its control, so it
can be replaced by a measurement plus a classically controlled one-qubit phase.
One control qubit is reused ``t`` times. Round ``k = 0, …, t−1``: reset, ``H``,
controlled ``U_a^{2^{t−1−k}}``, then for each earlier bit ``y_i = 1`` (``i < k``)
the phase ``P(−π/2^{k−i})`` (via ``if_test``), ``H``, measure ``y_k``. The
derivation: after the controlled power the control holds the phase
``2π·φ·2^{t−1−k}``; for ``φ = y/2^t`` this is
``2π·(y_k/2 + Σ_{i<k} y_i/2^{k+1−i})``, so removing the known bits leaves
``π·y_k``, which ``H`` maps to ``|y_k⟩``. Output distribution identical to
the full register; qubits ``2n + 3``.

**Exact ideal distribution** (:func:`ideal_distribution`). Each ``|u_s⟩`` is
measured independently, with amplitude
``α_s(y) = 2^{−t} Σ_{k<2^t} e^{2πi·k(s/r − y/2^t)}``. Hence

    P(y) = (1/r) Σ_{s=0}^{r−1} F(s/r − y/2^t),
    F(δ) = sin²(π·2^t·δ) / (2^{2t}·sin²(π·δ))   (F = 1 if δ ∈ ℤ).

This depends only on ``r`` and ``t``. If ``r`` divides ``2^t`` the
distribution is exactly uniform on the ``r`` multiples of ``2^t/r``.

The success probability of one run (:func:`success_probability`) is
``Σ_y P(y)·[find_order(y) = r]``, evaluated exactly over all ``2^t`` outcomes
with the same post-processing that Shor's algorithm uses.

The **reference** circuit (:func:`reference_order_finding_circuit`) replaces the
gate-level ``C-U_a`` by an explicit controlled permutation matrix on the ``x``
register. It is used only to cross-check the gate-level circuit (PLAN.md A3)
and is never called by :func:`qcrypto.quantum.shor.shor` (rule 4).

References
----------
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 5 (phase estimation, its output distribution, order finding).
R. B. Griffiths & C.-S. Niu, "Semiclassical Fourier transform for quantum
computation", Phys. Rev. Lett. 76 (1996), 3228–3231, arXiv:quant-ph/9511007.
S. Beauregard, Quantum Inf. Comput. 3(2) (2003), 175–185, §2.4, Figs. 1 and 8.
"""

from __future__ import annotations

import math

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UnitaryGate

from qcrypto.quantum.arithmetic import c_u_a
from qcrypto.quantum.postprocess import find_order, multiplicative_order
from qcrypto.quantum.qft import qft

__all__ = [
    "default_num_bits",
    "ideal_distribution",
    "order_finding_circuit",
    "random_guess_success_probability",
    "reference_order_finding_circuit",
    "semiclassical_order_finding_circuit",
    "success_probability",
]


def default_num_bits(N: int) -> int:
    """Return ``t = 2n`` counting bits, ``n = N.bit_length()``, so that ``2^t ≥ N²``.

    Parameters
    ----------
    N
        Modulus.

    Returns
    -------
    int
        ``2·n``.

    References
    ----------
    Shor (1997); Nielsen & Chuang (2010), Ch. 5.
    """
    if N < 2:
        msg = f"N must be >= 2, got {N}"
        raise ValueError(msg)
    return 2 * N.bit_length()


def _validate(a: int, N: int, num_bits: int | None) -> tuple[int, int]:
    if N < 2:
        msg = f"N must be >= 2, got {N}"
        raise ValueError(msg)
    if math.gcd(a, N) != 1:
        msg = f"a={a} is not a unit mod N={N}"
        raise ValueError(msg)
    t = default_num_bits(N) if num_bits is None else num_bits
    if t < 1:
        msg = f"num_bits must be >= 1, got {t}"
        raise ValueError(msg)
    return N.bit_length(), t


def order_finding_circuit(
    a: int,
    N: int,
    *,
    num_bits: int | None = None,
    approximation_degree: int | None = None,
    measure: bool = True,
) -> QuantumCircuit:
    """Build full-register order finding: ``t`` counting qubits + the ``2n + 2`` work qubits.

    Registers: ``count`` (``t``), ``x`` (``n``, starts in ``|1⟩``), ``b``
    (``n + 1``), ``anc`` (1), and classical ``y`` (``t``) if ``measure``.
    Classical bit ``j`` of ``y`` has weight ``2^j``.

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    num_bits
        Counting bits ``t`` (default ``2n``).
    approximation_degree
        Passed to the inverse QFT and to the arithmetic (``None`` = exact).
    measure
        Measure the counting register into ``y``.

    Returns
    -------
    QuantumCircuit
        The circuit of Beauregard Fig. 1 built from :func:`c_u_a` blocks.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5; Beauregard (2003), Fig. 1.
    """
    n, t = _validate(a, N, num_bits)
    count = QuantumRegister(t, "count")
    x = QuantumRegister(n, "x")
    b = QuantumRegister(n + 1, "b")
    anc = QuantumRegister(1, "anc")
    regs: list[QuantumRegister | ClassicalRegister] = [count, x, b, anc]
    if measure:
        regs.append(ClassicalRegister(t, "y"))
    qc = QuantumCircuit(*regs, name=f"OrderFinding({a},{N})")
    qc.x(x[0])
    qc.h(count)
    for j in range(t):
        power = pow(a, 2**j, N)
        qc.compose(
            c_u_a(power, N, approximation_degree=approximation_degree),
            qubits=[count[j], *x, *b, anc[0]],
            inplace=True,
        )
    qc.compose(
        qft(t, approximation_degree=approximation_degree, inverse=True), qubits=count, inplace=True
    )
    if measure:
        qc.measure(count, qc.cregs[0])
    return qc


def semiclassical_order_finding_circuit(
    a: int,
    N: int,
    *,
    num_bits: int | None = None,
    approximation_degree: int | None = None,
) -> QuantumCircuit:
    """Build one-control-qubit order finding (Griffiths–Niu), ``2n + 3`` qubits.

    Registers: ``ctrl`` (1), ``x`` (``n``), ``b`` (``n + 1``), ``anc`` (1),
    classical ``y`` (``t``); bit ``k`` of ``y`` is measured in round ``k`` and
    has weight ``2^k``. Corrections use ``if_test`` (no ``c_if``).

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    num_bits
        Rounds ``t`` (default ``2n``).
    approximation_degree
        Drop corrections smaller than ``π/2^d`` (as in the approximate QFT) and
        use approximate QFTs inside the arithmetic. ``None`` = exact.

    Returns
    -------
    QuantumCircuit
        Dynamic circuit with ``t`` mid-circuit measurements and resets.

    References
    ----------
    Griffiths & Niu (1996); Beauregard (2003), §2.4, Fig. 8.
    """
    n, t = _validate(a, N, num_bits)
    ctrl = QuantumRegister(1, "ctrl")
    x = QuantumRegister(n, "x")
    b = QuantumRegister(n + 1, "b")
    anc = QuantumRegister(1, "anc")
    y = ClassicalRegister(t, "y")
    qc = QuantumCircuit(ctrl, x, b, anc, y, name=f"SemiclassicalOF({a},{N})")
    qc.x(x[0])
    for k in range(t):
        if k:
            qc.reset(ctrl[0])
        qc.h(ctrl[0])
        power = pow(a, 2 ** (t - 1 - k), N)
        qc.compose(
            c_u_a(power, N, approximation_degree=approximation_degree),
            qubits=[ctrl[0], *x, *b, anc[0]],
            inplace=True,
        )
        for i in range(k):
            order = k - i
            if approximation_degree is not None and order > approximation_degree:
                continue
            with qc.if_test((y[i], 1)):
                qc.p(-math.pi / 2**order, ctrl[0])
        qc.h(ctrl[0])
        qc.measure(ctrl[0], y[k])
    return qc


def _controlled_permutation(a: int, N: int, n: int) -> UnitaryGate:
    """Explicit matrix of controlled ``U_a`` on ``[ctrl, x_0..x_{n−1}]`` (reference only).

    ``x < N`` maps to ``a·x mod N``; ``x ≥ N`` is left alone (a permutation).
    Index of a basis state is ``ctrl + 2·x`` (little-endian).
    """
    dim = 2 ** (n + 1)
    mat = np.zeros((dim, dim))
    for xv in range(2**n):
        mat[2 * xv, 2 * xv] = 1  # ctrl = 0: identity
        image = (a * xv) % N if xv < N else xv
        mat[1 + 2 * image, 1 + 2 * xv] = 1
    return UnitaryGate(mat, label=f"C-P({a})")


def reference_order_finding_circuit(
    a: int,
    N: int,
    *,
    num_bits: int | None = None,
    measure: bool = True,
) -> QuantumCircuit:
    """Build order finding with an explicit permutation-matrix ``U_a`` (cross-check only).

    Registers: ``count`` (``t``), ``x`` (``n``), classical ``y`` (``t``). Same
    phase estimation as :func:`order_finding_circuit` with the arithmetic
    replaced by a classically computed matrix. **Not** a Shor implementation:
    building the matrix needs ``a·x mod N`` for every ``x`` (PLAN.md rule 4).

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    num_bits
        Counting bits ``t`` (default ``2n``).
    measure
        Measure the counting register into ``y``.

    Returns
    -------
    QuantumCircuit
        Circuit on ``t + n`` qubits.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5.
    """
    n, t = _validate(a, N, num_bits)
    count = QuantumRegister(t, "count")
    x = QuantumRegister(n, "x")
    regs: list[QuantumRegister | ClassicalRegister] = [count, x]
    if measure:
        regs.append(ClassicalRegister(t, "y"))
    qc = QuantumCircuit(*regs, name=f"ReferenceOF({a},{N})")
    qc.x(x[0])
    qc.h(count)
    for j in range(t):
        qc.append(_controlled_permutation(pow(a, 2**j, N), N, n), [count[j], *x])
    qc.compose(qft(t, inverse=True), qubits=count, inplace=True)
    if measure:
        qc.measure(count, qc.cregs[0])
    return qc


def ideal_distribution(order: int, num_bits: int) -> np.ndarray:
    """Return the exact phase-estimation output distribution ``P(y)``, ``y < 2^t``.

    ``P(y) = (1/r) Σ_s sin²(π·e_s) / (2^{2t}·sin²(π·e_s/2^t))`` with
    ``e_s = (s·2^t − y·r)/r = 2^t·(s/r − y/2^t)``, and the term is 1 when
    ``s/r − y/2^t`` is an integer. The integer numerator ``s·2^t − y·r`` is
    reduced mod ``r·2^t`` (the period of the term) before conversion to float.

    Parameters
    ----------
    order
        The order ``r ≥ 1``.
    num_bits
        Counting bits ``t``.

    Returns
    -------
    numpy.ndarray
        Probabilities, shape ``(2^t,)``, summing to 1.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5 (phase estimation performance analysis).
    """
    if order < 1 or num_bits < 1:
        msg = f"need order >= 1 and num_bits >= 1, got {order}, {num_bits}"
        raise ValueError(msg)
    r, size = order, 2**num_bits
    y = np.arange(size, dtype=np.int64)
    probs = np.zeros(size)
    for s in range(r):
        numer = (s * size - y * r) % (r * size)  # exact integers
        delta = numer / (r * size)  # δ mod 1, in [0, 1)
        exact = numer == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.sin(np.pi * size * delta) ** 2 / (size**2 * np.sin(np.pi * delta) ** 2)
        probs += np.where(exact, 1.0, term)
    return probs / r


def success_probability(
    a: int,
    N: int,
    *,
    num_bits: int | None = None,
    max_multiple: int = 1,
) -> float:
    """Return the exact probability that one ideal run recovers the order of ``a``.

    ``Σ_y P(y)·[find_order(a, N, y, t) = r]`` over all ``2^t`` outcomes. ``r``
    is computed by brute force (:func:`multiplicative_order`) because this is
    a theory curve, not part of the algorithm.

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    num_bits
        Counting bits ``t`` (default ``2n``).
    max_multiple
        Passed to :func:`qcrypto.quantum.postprocess.find_order`.

    Returns
    -------
    float
        Probability in ``[0, 1]``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5.
    """
    _, t = _validate(a, N, num_bits)
    r = multiplicative_order(a, N)
    probs = ideal_distribution(r, t)
    total = 0.0
    for yv in np.flatnonzero(probs > 0):
        if find_order(a, N, int(yv), t, max_multiple=max_multiple) == r:
            total += float(probs[yv])
    return total


def random_guess_success_probability(a: int, N: int, *, num_bits: int | None = None) -> float:
    """Return the success probability when ``y`` is **uniform** on ``{0, …, 2^t − 1}``.

    ``2^{−t}·#{y : find_order(a, N, y, t) = r}``: the baseline that a fully
    depolarized circuit (whose output is uniformly random) achieves. Counted
    exactly over all ``2^t`` outcomes.

    Parameters
    ----------
    a
        Unit mod ``N``.
    N
        Modulus.
    num_bits
        Counting bits ``t`` (default ``2n``).

    Returns
    -------
    float
        Probability in ``[0, 1]``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5 (post-processing); used as the "random" line of E6.
    """
    _, t = _validate(a, N, num_bits)
    r = multiplicative_order(a, N)
    hits = sum(1 for y in range(2**t) if find_order(a, N, y, t) == r)
    return hits / 2**t
