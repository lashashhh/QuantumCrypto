"""Fourier-space modular arithmetic for Shor's algorithm (Draper 2000; Beauregard 2003).

Everything here acts on registers in the **unswapped Fourier layout** of
:func:`qcrypto.quantum.qft.qft` with ``do_swaps=False``: an ``m``-qubit register
holding ``Φ(b)`` has qubit ``j`` in the state ``(|0⟩ + e^{2πi·b/2^{j+1}}|1⟩)/√2``.

Gates, bottom-up (``n = N.bit_length()``):

``phi_add(a, m)`` — Draper's adder with a classical constant (Beauregard Fig. 3)
    ``Φ(b) → Φ((a + b) mod 2^m)``. Adding ``a`` multiplies the phase of qubit
    ``j`` by ``e^{2πi·a/2^{j+1}}``, so the gate is one phase gate per qubit,
    ``P(2π·(a mod 2^{j+1}) / 2^{j+1})``. Its inverse subtracts ``a``. With
    ``k`` controls each phase becomes a ``k``-controlled phase.

``phi_add_mod_n(a, N)`` — doubly controlled modular adder (Beauregard Fig. 5)
    On ``|c1, c2⟩ Φ(b) |0⟩_anc`` with ``0 ≤ a, b < N`` and the register ``b``
    of ``n + 1`` qubits (one overflow qubit): ``Φ(b) → Φ((a + b) mod N)`` if
    ``c1 = c2 = 1``, identity otherwise, ancilla returned to ``|0⟩``. Sequence:
    add ``a``; subtract ``N``; leave Fourier space and copy the top (sign) bit
    to the ancilla (it is 1 iff ``a + b < N``); re-enter and add ``N`` back
    controlled on the ancilla; then uncompute the ancilla with the identity
    ``(a + b) mod N ≥ a ⇔ a + b < N`` (Beauregard eq. (1)) by subtracting ``a``,
    copying the *negated* sign bit, and adding ``a`` again. Only the ``a``
    additions are controlled. With a control off the rest is the identity
    because ``b < N``.

``cmult_mod_n(a, N)`` — controlled multiply-accumulate (Beauregard Fig. 6)
    ``|c⟩|x⟩|b⟩ → |c⟩|x⟩|(b + c·a·x) mod N⟩`` for ``b < N``, using
    ``a·x = Σ_i 2^i·a·x_i`` (Beauregard eq. (2)): one modular adder of
    ``(2^i·a) mod N`` per bit ``x_i``, controlled on ``(c, x_i)``, between a QFT
    and an inverse QFT on ``b``.

``c_u_a(a, N)`` — controlled modular multiplication (Beauregard Fig. 7, eq. (3))
    ``|c⟩|x⟩|0⟩ → |c⟩|a^c·x mod N⟩|0⟩`` for ``x < N`` and ``gcd(a, N) = 1``:
    ``CMULT(a)``, controlled SWAP of the low ``n`` qubits of ``x`` and ``b``,
    then ``CMULT(a^{-1} mod N)^{-1}``. If ``c = 1`` the registers go
    ``|x⟩|0⟩ → |x⟩|ax⟩ → |ax⟩|x⟩ → |ax⟩|x − a^{-1}·ax⟩ = |ax⟩|0⟩``.
    It uses ``1 + n + (n + 1) + 1 = 2n + 3`` qubits in total.

No gate depends on the order of ``a``; the circuits are built only from ``a``,
``N`` and their modular arithmetic (PLAN.md rule 4: no hard-coded oracles).

References
----------
T. G. Draper, "Addition on a quantum computer", arXiv:quant-ph/0008033 (2000).
S. Beauregard, "Circuit for Shor's algorithm using 2n+3 qubits", Quantum Inf.
Comput. 3(2) (2003), 175–185, arXiv:quant-ph/0205095, §2.1–2.3, Figs. 3, 5–7.
"""

from __future__ import annotations

import math

from qiskit import QuantumCircuit, QuantumRegister

from qcrypto.classical.numtheory import modinv
from qcrypto.quantum.qft import qft

__all__ = [
    "c_u_a",
    "cmult_mod_n",
    "cua_num_qubits",
    "phi_add",
    "phi_add_mod_n",
    "phi_add_phases",
]


def _check_modulus(N: int) -> int:
    if N < 2:
        msg = f"modulus N must be >= 2, got {N}"
        raise ValueError(msg)
    return N.bit_length()


def phi_add_phases(a: int, num_qubits: int) -> list[float]:
    """Return the phase angles of Draper's constant adder, one per qubit.

    Qubit ``j`` (unswapped Fourier layout) gets ``θ_j = 2π·(a mod 2^{j+1}) / 2^{j+1}``.
    The reduction and the division are done on exact integers (the quotient is
    correctly rounded), so any register size works, including ``m > 1024``.
    Negative ``a`` gives the subtraction phases.

    Parameters
    ----------
    a
        Classical integer to add (any sign).
    num_qubits
        Register size ``m``.

    Returns
    -------
    list of float
        ``[θ_0, …, θ_{m−1}]``, each in ``[0, 2π)``.

    References
    ----------
    Draper (2000), §5; Beauregard (2003), §2.1, Fig. 3.
    """
    if num_qubits < 1:
        msg = f"num_qubits must be >= 1, got {num_qubits}"
        raise ValueError(msg)
    # Divide the integers first: int/int true division is correctly rounded for any size,
    # whereas 2π·(a mod 2^{j+1}) would overflow a float once j ≥ 1024.
    return [2 * math.pi * ((a % 2 ** (j + 1)) / 2 ** (j + 1)) for j in range(num_qubits)]


def phi_add(a: int, num_qubits: int, *, num_controls: int = 0) -> QuantumCircuit:
    """Build Draper's adder ``Φ(b) → Φ((a + b) mod 2^m)`` for a classical ``a``.

    Qubit layout: registers ``ctrl`` (``num_controls`` qubits, if any) then
    ``b`` (``m`` qubits, unswapped Fourier layout). Zero angles are skipped. The
    inverse circuit (``.inverse()``) subtracts ``a``.

    Parameters
    ----------
    a
        Classical constant (reduced mod ``2^m`` implicitly by the phases).
    num_qubits
        Size ``m`` of the target register.
    num_controls
        Number of control qubits; the gate acts only when all are ``|1⟩``.

    Returns
    -------
    QuantumCircuit
        At most ``m`` (multi-)controlled phase gates.

    References
    ----------
    Draper (2000), §5; Beauregard (2003), §2.1, Fig. 3.
    """
    if num_controls < 0:
        msg = f"num_controls must be >= 0, got {num_controls}"
        raise ValueError(msg)
    b = QuantumRegister(num_qubits, "b")
    regs = [QuantumRegister(num_controls, "ctrl"), b] if num_controls else [b]
    qc = QuantumCircuit(*regs, name=f"ADD({a})")
    controls = list(regs[0]) if num_controls else []
    for j, theta in enumerate(phi_add_phases(a, num_qubits)):
        if theta == 0.0:
            continue
        if num_controls == 0:
            qc.p(theta, b[j])
        elif num_controls == 1:
            qc.cp(theta, controls[0], b[j])
        else:
            qc.mcp(theta, controls, b[j])
    return qc


def phi_add_mod_n(
    a: int,
    N: int,
    *,
    num_controls: int = 2,
    approximation_degree: int | None = None,
) -> QuantumCircuit:
    """Build Beauregard's controlled modular adder ``Φ(b) → Φ((a + b) mod N)``.

    Qubit layout: ``ctrl`` (``num_controls``), ``b`` (``n + 1`` qubits,
    unswapped Fourier layout, value ``b < N``), ``anc`` (1 qubit, ``|0⟩`` in
    and out). Valid only for ``0 ≤ a < N`` and inputs ``b < N``.

    Parameters
    ----------
    a
        Classical addend, ``0 ≤ a < N``.
    N
        Modulus, ``N ≥ 2``; ``n = N.bit_length()``.
    num_controls
        Controls on the ``ADD(a)`` gates (Beauregard uses 2).
    approximation_degree
        Passed to the internal QFTs (``None`` = exact).

    Returns
    -------
    QuantumCircuit
        The circuit of Beauregard Fig. 5.

    References
    ----------
    Beauregard (2003), §2.2, Fig. 5 and eq. (1).
    """
    n = _check_modulus(N)
    if not 0 <= a < N:
        msg = f"need 0 <= a < N, got a={a}, N={N}"
        raise ValueError(msg)
    if num_controls < 0:
        msg = f"num_controls must be >= 0, got {num_controls}"
        raise ValueError(msg)
    m = n + 1
    b = QuantumRegister(m, "b")
    anc = QuantumRegister(1, "anc")
    regs = [QuantumRegister(num_controls, "ctrl"), b, anc] if num_controls else [b, anc]
    qc = QuantumCircuit(*regs, name=f"ADD({a})MOD({N})")
    ctrl = list(regs[0]) if num_controls else []
    msb = b[m - 1]

    add_a = phi_add(a, m, num_controls=num_controls)
    add_n = phi_add(N, m)
    c_add_n = phi_add(N, m, num_controls=1)
    fwd = qft(m, do_swaps=False, approximation_degree=approximation_degree)
    bwd = qft(m, do_swaps=False, approximation_degree=approximation_degree, inverse=True)

    qc.compose(add_a, qubits=[*ctrl, *b], inplace=True)
    qc.compose(add_n.inverse(), qubits=b, inplace=True)
    qc.compose(bwd, qubits=b, inplace=True)
    qc.cx(msb, anc[0])  # anc = 1 iff a + b < N
    qc.compose(fwd, qubits=b, inplace=True)
    qc.compose(c_add_n, qubits=[anc[0], *b], inplace=True)
    # Uncompute the ancilla: (a + b) mod N >= a  <=>  a + b < N.
    qc.compose(add_a.inverse(), qubits=[*ctrl, *b], inplace=True)
    qc.compose(bwd, qubits=b, inplace=True)
    qc.x(msb)
    qc.cx(msb, anc[0])
    qc.x(msb)
    qc.compose(fwd, qubits=b, inplace=True)
    qc.compose(add_a, qubits=[*ctrl, *b], inplace=True)
    return qc


def cmult_mod_n(
    a: int,
    N: int,
    *,
    approximation_degree: int | None = None,
) -> QuantumCircuit:
    """Build ``CMULT(a) MOD N``: ``|c⟩|x⟩|b⟩ → |c⟩|x⟩|(b + c·a·x) mod N⟩``.

    Qubit layout: ``ctrl`` (1), ``x`` (``n``), ``b`` (``n + 1``, computational
    basis, ``b < N``), ``anc`` (1). Uses ``a·x mod N = Σ_i (2^i·a mod N)·x_i mod N``.

    Parameters
    ----------
    a
        Classical multiplier (reduced mod ``N``).
    N
        Modulus, ``N ≥ 2``.
    approximation_degree
        Passed to every QFT (``None`` = exact).

    Returns
    -------
    QuantumCircuit
        The circuit of Beauregard Fig. 6.

    References
    ----------
    Beauregard (2003), §2.3, Fig. 6 and eq. (2).
    """
    n = _check_modulus(N)
    ctrl = QuantumRegister(1, "ctrl")
    x = QuantumRegister(n, "x")
    b = QuantumRegister(n + 1, "b")
    anc = QuantumRegister(1, "anc")
    qc = QuantumCircuit(ctrl, x, b, anc, name=f"CMULT({a % N})MOD({N})")
    qc.compose(
        qft(n + 1, do_swaps=False, approximation_degree=approximation_degree),
        qubits=b,
        inplace=True,
    )
    for i in range(n):
        adder = phi_add_mod_n((pow(2, i, N) * a) % N, N, approximation_degree=approximation_degree)
        qc.compose(adder, qubits=[ctrl[0], x[i], *b, anc[0]], inplace=True)
    qc.compose(
        qft(n + 1, do_swaps=False, approximation_degree=approximation_degree, inverse=True),
        qubits=b,
        inplace=True,
    )
    return qc


def c_u_a(
    a: int,
    N: int,
    *,
    approximation_degree: int | None = None,
) -> QuantumCircuit:
    """Build controlled ``U_a``: ``|c⟩|x⟩|0⟩|0⟩ → |c⟩|a^c·x mod N⟩|0⟩|0⟩``.

    Qubit layout as :func:`cmult_mod_n`: ``ctrl`` (1), ``x`` (``n``), ``b``
    (``n + 1``, ``|0⟩`` in and out), ``anc`` (1), ``2n + 3`` qubits in all.
    Valid for inputs ``x < N``.

    Parameters
    ----------
    a
        Multiplier with ``gcd(a, N) = 1`` (reduced mod ``N``).
    N
        Modulus, ``N ≥ 2``.
    approximation_degree
        Passed to every QFT (``None`` = exact).

    Returns
    -------
    QuantumCircuit
        ``CMULT(a)``, controlled SWAP, ``CMULT(a^{-1})^{-1}``.

    Raises
    ------
    ValueError
        If ``gcd(a, N) ≠ 1`` (then ``a`` has no inverse and ``U_a`` is not unitary).

    References
    ----------
    Beauregard (2003), §2.3, Fig. 7 and eq. (3).
    """
    n = _check_modulus(N)
    if math.gcd(a, N) != 1:
        msg = f"a={a} is not invertible mod N={N}"
        raise ValueError(msg)
    a %= N
    a_inv = modinv(a, N)
    ctrl = QuantumRegister(1, "ctrl")
    x = QuantumRegister(n, "x")
    b = QuantumRegister(n + 1, "b")
    anc = QuantumRegister(1, "anc")
    qc = QuantumCircuit(ctrl, x, b, anc, name=f"C-U({a})MOD({N})")
    qubits = [ctrl[0], *x, *b, anc[0]]
    qc.compose(
        cmult_mod_n(a, N, approximation_degree=approximation_degree),
        qubits=qubits,
        inplace=True,
    )
    for i in range(n):  # top qubit of b is always 0 here, so n swaps suffice
        qc.cswap(ctrl[0], x[i], b[i])
    qc.compose(
        cmult_mod_n(a_inv, N, approximation_degree=approximation_degree).inverse(),
        qubits=qubits,
        inplace=True,
    )
    return qc


def cua_num_qubits(N: int) -> int:
    """Return the qubit count ``2n + 3`` of :func:`c_u_a` (``n = N.bit_length()``).

    Parameters
    ----------
    N
        Modulus.

    Returns
    -------
    int
        ``2·n + 3``: control, ``x`` (``n``), ``b`` (``n + 1``), ancilla.

    References
    ----------
    Beauregard (2003), abstract and §3.
    """
    return 2 * _check_modulus(N) + 3
