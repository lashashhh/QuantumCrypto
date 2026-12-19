"""Resource counts of the gate-level order-finding circuit, and published RSA-2048 estimates.

**What is counted.** The full-register order-finding circuit
(:func:`qcrypto.quantum.order_finding.order_finding_circuit`, without the final
measurement) is transpiled to the fixed basis ``{cx, rz, sx, x}`` at
optimisation level 0, i.e. gate by gate, with no simplification. The circuit is
**built, never simulated**, so sizes far beyond simulation are cheap to count.
It is counted block by block: the Hadamard layer, ``2n`` controlled-``U_a``
blocks and the inverse QFT. Counts add exactly. The depth is reported as the
sum of block depths, an upper bound (blocks share the whole work register, so
they cannot overlap by much; a test checks the bound against the exact depth
for small ``n``).

The semiclassical circuit (Griffiths–Niu) has the **same** arithmetic. It
replaces the ``t`` counting qubits by one recycled qubit (``2n + 3`` qubits
instead of ``4n + 2``) and the inverse QFT by ``t(t−1)/2`` classically
controlled one-qubit phases. Both qubit counts are reported.

**Rotations and T-count.** Each ``rz(θ)`` is classified by ``θ mod 2π``:

* multiple of ``π/2`` → Clifford (free in the fault-tolerant accounting);
* odd multiple of ``π/4`` → one ``T`` (or ``T†``);
* anything else → an *arbitrary-angle rotation*, which must be synthesised.

*Assumption (stated, as PLAN.md requires):* each arbitrary rotation is
synthesised to accuracy ``ε`` with ``3·log2(1/ε)`` T gates, the typical-case
leading term of Ross & Selinger (the ``O(log log(1/ε))`` term is dropped), and a
total synthesis error budget ``ε_total`` is split evenly, ``ε = ε_total / R``
for ``R`` rotations. Then

    T ≈ T_exact + R · 3·log2(R / ε_total).

**Composed counts for large n** (:func:`composed_gate_counts`). The circuit is a
fixed nesting of blocks: circuit = H layer + ``Σ_j`` C-U(``a^{2^j}``) + inverse QFT;
C-U(c) = cmult(c) + ``n`` CSWAPs + cmult(c⁻¹)†; cmult(c) = QFT + ``Σ_i``
modular adder(``c·2^i mod N``) + inverse QFT; modular adder(k) = 3 CCΦ(k) + Φ(N) +
CΦ(N) + 2 QFT + 2 inverse QFT + 2 X + 2 CX (Beauregard Figs. 5–7). Gate counts add,
so the total is a sum of block counts. The QFT count follows from single-gate counts
(``m`` H and ``m − k`` gates ``cp(π/2^k)`` for each kept ``k``); every ``k ≥ 2`` is
an arbitrary rotation (classified mathematically, so float underflow of
``π/2^k`` for ``k > 1074`` cannot turn it into a "Clifford"). The φ-adders are
built and counted at full size. With the true constants the result equals the
built circuit exactly (tested); for large ``n``, the ``4n²`` adder constants are
replaced by the mean over a few random constants (their counts differ only in
the lowest bits). Depth is not composed.

**Approximate QFT.** With ``approximation_degree = d`` every QFT inside the
arithmetic keeps only rotations ``≥ π/2^d`` (Coppersmith). The default used for
the scaling study, :func:`default_approximation_degree`, is
``d = ⌈log2 n⌉ + 2``. This is an assumption in the spirit of Beauregard's
``k_max = O(log(n/ε))``; its accuracy cost is checked by simulation for small ``N``
in experiment E5.

**Published logical estimates** (abstract circuit model, no error-correction
overhead):

* Gidney & Ekerå (2021): ``3n + 0.002·n·lg n`` logical qubits and
  ``0.3n³ + 0.0005·n³·lg n`` Toffolis (abstract), at a physical gate error rate of
  ``10⁻³``; title: 8 hours with 20 million noisy qubits for ``n = 2048``.
* Gidney (2025), Table 5: ``n = 2048``: 6.5·10⁹ Toffolis (expected per
  factoring), 1399 logical qubits; abstract: less than a week with less than a
  million noisy qubits at a uniform gate error rate of 0.1 %.

References
----------
N. J. Ross & P. Selinger, "Optimal ancilla-free Clifford+T approximation of
z-rotations", Quantum Inf. Comput. 16(11–12) (2016), 901–953, arXiv:1403.2975.
C. Gidney & M. Ekerå, "How to factor 2048 bit RSA integers in 8 hours using 20
million noisy qubits", Quantum 5 (2021), 433, arXiv:1905.09749.
C. Gidney, "How to factor 2048 bit RSA integers with less than a million noisy
qubits", arXiv:2505.15917 (2025), Table 5.
S. Beauregard, Quantum Inf. Comput. 3(2) (2003), 175–185, §3.
D. Coppersmith, IBM Research Report RC 19642 (1994), arXiv:quant-ph/0201067.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit, transpile

from qcrypto.quantum.arithmetic import c_u_a, phi_add
from qcrypto.quantum.order_finding import default_num_bits
from qcrypto.quantum.qft import qft

__all__ = [
    "BASIS_GATES",
    "GIDNEY2025_TABLE5",
    "ResourceCount",
    "classify_rz",
    "composed_gate_counts",
    "count_circuit",
    "default_approximation_degree",
    "ge2021_logical_qubits",
    "ge2021_toffolis",
    "order_finding_resources",
    "qft_gate_counts",
    "t_count_estimate",
]

#: Target basis for all counts (an IBM-style native gate set).
BASIS_GATES = ("cx", "rz", "sx", "x")

#: Gidney (2025), Table 5: n → (expected Toffolis per factoring, logical qubits).
GIDNEY2025_TABLE5: dict[int, tuple[float, int]] = {
    1024: (1.1e9, 742),
    1536: (3.1e9, 1074),
    2048: (6.5e9, 1399),
    3072: (1.9e10, 2043),
    4096: (4.0e10, 2692),
    6144: (1.2e11, 3978),
    8192: (2.7e11, 5261),
}

_TOL = 1e-9


def ge2021_logical_qubits(n: int) -> float:
    """Gidney & Ekerå (2021): ``3n + 0.002·n·lg n`` logical qubits for ``n``-bit RSA.

    Parameters
    ----------
    n
        Modulus size in bits.

    Returns
    -------
    float
        Logical qubit count (abstract circuit model).

    References
    ----------
    Gidney & Ekerå (2021), abstract.
    """
    return 3 * n + 0.002 * n * math.log2(n)


def ge2021_toffolis(n: int) -> float:
    """Gidney & Ekerå (2021): ``0.3n³ + 0.0005·n³·lg n`` Toffolis for ``n``-bit RSA.

    Parameters
    ----------
    n
        Modulus size in bits.

    Returns
    -------
    float
        Toffoli count (abstract circuit model).

    References
    ----------
    Gidney & Ekerå (2021), abstract.
    """
    return 0.3 * n**3 + 0.0005 * n**3 * math.log2(n)


def default_approximation_degree(n: int) -> int:
    """Return the approximate-QFT degree ``d = ⌈log2 n⌉ + 2`` used in the scaling study.

    Parameters
    ----------
    n
        Modulus size in bits (``≥ 1``).

    Returns
    -------
    int
        Degree ``d``.

    References
    ----------
    Coppersmith (1994); Beauregard (2003), §3 (``k_max = O(log(n/ε))``).
    """
    if n < 1:
        msg = f"n must be >= 1, got {n}"
        raise ValueError(msg)
    return math.ceil(math.log2(n)) + 2


def classify_rz(theta: float) -> str:
    """Classify ``rz(θ)`` as ``"clifford"``, ``"t"`` or ``"arbitrary"``.

    ``θ/(π/4)`` an even integer → Clifford; an odd integer → T-type; otherwise
    arbitrary (tolerance ``1e-9``).

    Parameters
    ----------
    theta
        Rotation angle in radians.

    Returns
    -------
    str
        The class name.

    References
    ----------
    Ross & Selinger (2016) (Clifford+T; ``T = rz(π/4)`` up to global phase).
    """
    k = theta / (math.pi / 4)
    nearest = round(k)
    if abs(k - nearest) > _TOL:
        return "arbitrary"
    return "clifford" if nearest % 2 == 0 else "t"


def t_count_estimate(
    arbitrary_rotations: int,
    t_gates: int = 0,
    *,
    epsilon_total: float = 1e-2,
) -> float:
    """Estimate the T-count: ``T_exact + R·3·log2(R/ε_total)`` (Ross–Selinger, typical case).

    Parameters
    ----------
    arbitrary_rotations
        Number ``R`` of arbitrary-angle rotations.
    t_gates
        Rotations that are already exactly ``T``/``T†``.
    epsilon_total
        Total synthesis error budget, split evenly over the ``R`` rotations.

    Returns
    -------
    float
        Estimated number of T gates.

    References
    ----------
    Ross & Selinger (2016), abstract ("T-count 3log_2(1/ε) + O(log(log(1/ε)))").
    """
    if arbitrary_rotations < 0 or t_gates < 0:
        msg = "counts must be non-negative"
        raise ValueError(msg)
    if not 0.0 < epsilon_total < 1.0:
        msg = f"epsilon_total must lie in (0, 1), got {epsilon_total}"
        raise ValueError(msg)
    if arbitrary_rotations == 0:
        return float(t_gates)
    per_rotation = 3 * math.log2(arbitrary_rotations / epsilon_total)
    return t_gates + arbitrary_rotations * per_rotation


@dataclass(frozen=True)
class GateCounts:
    """Counts of one transpiled circuit in :data:`BASIS_GATES`."""

    cx: int
    sx: int
    x: int
    rz_clifford: int
    rz_t: int
    rz_arbitrary: int
    depth: int

    @property
    def single_qubit(self) -> int:
        """All one-qubit gates: ``sx + x + rz``."""
        return self.sx + self.x + self.rz_clifford + self.rz_t + self.rz_arbitrary

    def __add__(self, other: GateCounts) -> GateCounts:
        """Sum counts; depths add (sequential composition, an upper bound)."""
        return GateCounts(
            *(getattr(self, f) + getattr(other, f) for f in self.__dataclass_fields__)
        )


def count_circuit(circuit: QuantumCircuit) -> GateCounts:
    """Transpile to ``{cx, rz, sx, x}`` (level 0) and count gates by class.

    Parameters
    ----------
    circuit
        A unitary circuit (no measurements or control flow).

    Returns
    -------
    GateCounts
        CX, SX, X, rz split into Clifford / T / arbitrary, and the depth.

    Raises
    ------
    ValueError
        If the transpiled circuit contains a gate outside the basis.
    """
    compiled = transpile(circuit, basis_gates=list(BASIS_GATES), optimization_level=0)
    tally = {"cx": 0, "sx": 0, "x": 0, "clifford": 0, "t": 0, "arbitrary": 0}
    for inst in compiled.data:
        name = inst.operation.name
        if name == "rz":
            tally[classify_rz(float(inst.operation.params[0]))] += 1
        elif name in tally:
            tally[name] += 1
        elif name != "barrier":
            msg = f"unexpected gate {name!r} after transpilation"
            raise ValueError(msg)
    return GateCounts(
        cx=tally["cx"],
        sx=tally["sx"],
        x=tally["x"],
        rz_clifford=tally["clifford"],
        rz_t=tally["t"],
        rz_arbitrary=tally["arbitrary"],
        depth=compiled.depth(),
    )


@dataclass(frozen=True)
class ResourceCount:
    """Resources of one order-finding circuit for an ``n``-bit modulus.

    Attributes
    ----------
    n, N, a, num_bits, approximation_degree
        Problem size, modulus, base, counting bits ``t = 2n``, QFT degree.
    qubits_full, qubits_semiclassical
        ``t + 2n + 2`` and ``2n + 3``.
    gates
        Gate counts of the whole circuit (depth = sum of block depths).
    """

    n: int
    N: int
    a: int
    num_bits: int
    approximation_degree: int | None
    qubits_full: int
    qubits_semiclassical: int
    gates: GateCounts

    def t_count(self, epsilon_total: float = 1e-2) -> float:
        """T-count estimate (see :func:`t_count_estimate`)."""
        return t_count_estimate(
            self.gates.rz_arbitrary, self.gates.rz_t, epsilon_total=epsilon_total
        )


def order_finding_resources(
    N: int,
    a: int,
    *,
    approximation_degree: int | None = None,
) -> ResourceCount:
    """Count the full-register order-finding circuit block by block (no simulation).

    Parameters
    ----------
    N
        Modulus; ``n = N.bit_length()``.
    a
        Base coprime to ``N``.
    approximation_degree
        QFT degree for the arithmetic and the final inverse QFT (``None`` = exact).

    Returns
    -------
    ResourceCount
        Qubit and gate counts.

    References
    ----------
    Beauregard (2003), §3; Nielsen & Chuang (2010), Ch. 5.
    """
    if math.gcd(a, N) != 1:
        msg = f"a={a} is not a unit mod N={N}"
        raise ValueError(msg)
    n = N.bit_length()
    t = default_num_bits(N)
    h_layer = QuantumCircuit(t)
    h_layer.h(range(t))
    total = count_circuit(h_layer)
    for j in range(t):
        block = c_u_a(pow(a, 2**j, N), N, approximation_degree=approximation_degree)
        total = total + count_circuit(block)
    total = total + count_circuit(qft(t, approximation_degree=approximation_degree, inverse=True))
    # x[0] = 1 preparation: one X gate, in parallel with the H layer (no extra depth).
    total = total + GateCounts(cx=0, sx=0, x=1, rz_clifford=0, rz_t=0, rz_arbitrary=0, depth=0)
    return ResourceCount(
        n=n,
        N=N,
        a=a,
        num_bits=t,
        approximation_degree=approximation_degree,
        qubits_full=t + 2 * n + 2,
        qubits_semiclassical=2 * n + 3,
        gates=total,
    )


#: Gate-count fields that add exactly (everything but depth).
COUNT_FIELDS = ("cx", "sx", "x", "rz_clifford", "rz_t", "rz_arbitrary")


def _vector(counts: GateCounts) -> np.ndarray:
    return np.array([getattr(counts, f) for f in COUNT_FIELDS], dtype=np.float64)


@functools.cache
def _gate_vector(name: str, k: int = 0) -> tuple[float, ...]:
    """Return counts of one gate: ``h``, ``x``, ``cx``, ``swap``, ``cswap`` or ``cp(π/2^k)``."""
    qc = QuantumCircuit(3)
    if name == "cp":
        qc.cp(math.pi / 2**k, 0, 1)
    elif name == "cswap":
        qc.cswap(0, 1, 2)
    elif name in ("cx", "swap"):
        getattr(qc, name)(0, 1)
    else:
        getattr(qc, name)(0)
    return tuple(_vector(count_circuit(qc)))


def qft_gate_counts(
    m: int, approximation_degree: int | None = None, *, do_swaps: bool = False
) -> np.ndarray:
    """Gate counts (``COUNT_FIELDS`` order) of the hand-built QFT on ``m`` qubits.

    ``m`` Hadamards, ``m − k`` gates ``cp(π/2^k)`` for ``k = 1 … K`` with
    ``K = m − 1`` (exact) or ``min(d, m − 1)``, and ``⌊m/2⌋`` SWAPs if requested.
    The inverse QFT has the same counts (angles negated). ``cp(π/2^k)`` for
    ``k ≥ 2`` is counted as the ``k = 2`` case: an arbitrary rotation.

    Parameters
    ----------
    m
        Number of qubits.
    approximation_degree
        Coppersmith degree ``d`` (``None`` = exact).
    do_swaps
        Include the bit-reversal swaps.

    Returns
    -------
    numpy.ndarray
        Counts in ``COUNT_FIELDS`` order.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 5; Coppersmith (1994).
    """
    top = m - 1 if approximation_degree is None else min(approximation_degree, m - 1)
    total = m * np.array(_gate_vector("h"))
    if top >= 1:
        total += (m - 1) * np.array(_gate_vector("cp", 1))
    if top >= 2:
        # Σ_{k=2}^{top} (m − k) gates, all with the k = 2 counts.
        n_rot = sum(m - k for k in range(2, top + 1))
        total += n_rot * np.array(_gate_vector("cp", 2))
    if do_swaps:
        total += (m // 2) * np.array(_gate_vector("swap"))
    return total


def _phi_add_vector(constant: int, m: int, controls: int) -> np.ndarray:
    return _vector(count_circuit(phi_add(constant % 2**m, m, num_controls=controls)))


def composed_gate_counts(
    N: int,
    a: int,
    *,
    approximation_degree: int | None = None,
    sample_constants: int | None = None,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    """Gate counts of the full-register order-finding circuit, composed from its blocks.

    See the module docstring for the composition. With ``sample_constants=None``
    every adder constant is the true one, and the counts equal those of the built
    circuit (:func:`order_finding_resources`) exactly. With ``sample_constants=K``,
    the doubly controlled φ-adders use the mean count over ``K`` constants drawn
    uniformly from ``[0, N)`` with ``rng``: an estimate that makes ``n = 2048``
    cheap (no ``c_u_a`` circuit is ever built).

    Parameters
    ----------
    N
        Modulus; ``n = N.bit_length()``, ``t = 2n``.
    a
        Base (must be a unit in exact mode; unused when sampling).
    approximation_degree
        QFT degree (``None`` = exact).
    sample_constants
        Number of random constants, or ``None`` for the true constants.
    rng
        Seeded generator, required when sampling.

    Returns
    -------
    dict
        ``COUNT_FIELDS`` → count (float when sampled) plus ``"t_count"``
        (:func:`t_count_estimate`, ``ε_total = 10⁻²``).

    References
    ----------
    Beauregard (2003), §2–3, Figs. 5–7.
    """
    n = N.bit_length()
    m, t = n + 1, default_num_bits(N)
    d = approximation_degree
    qft_m = qft_gate_counts(m, d)
    fixed = _phi_add_vector(N, m, 0) + _phi_add_vector(N, m, 1)
    fixed += 4 * qft_m + 2 * np.array(_gate_vector("x")) + 2 * np.array(_gate_vector("cx"))

    if sample_constants is None:
        if math.gcd(a, N) != 1:
            msg = f"a={a} is not a unit mod N={N}"
            raise ValueError(msg)
        cc_total = np.zeros(len(COUNT_FIELDS))
        for j in range(t):
            c = pow(a, 2**j, N)
            for base in (c, pow(c, -1, N)):
                for i in range(n):
                    cc_total += _phi_add_vector(pow(2, i, N) * base % N, m, 2)
    else:
        if rng is None or sample_constants < 1:
            msg = "sampling needs rng and sample_constants >= 1"
            raise ValueError(msg)
        draws = [int(rng.integers(0, 2**62)) for _ in range(sample_constants)]
        mean = np.mean([_phi_add_vector(_big_uniform(N, r), m, 2) for r in draws], axis=0)
        cc_total = (t * 2 * n) * mean

    adders = t * 2 * n
    total = 3 * cc_total + adders * fixed
    total += t * 2 * 2 * qft_m  # QFT + inverse QFT around each of the 2t multipliers
    total += t * n * np.array(_gate_vector("cswap"))
    total += t * np.array(_gate_vector("h")) + np.array(_gate_vector("x"))
    total += qft_gate_counts(t, d, do_swaps=True)
    out = dict(zip(COUNT_FIELDS, (float(v) for v in total), strict=True))
    out["t_count"] = t_count_estimate(
        round(out["rz_arbitrary"]), round(out["rz_t"]), epsilon_total=1e-2
    )
    return out


def _big_uniform(N: int, seed: int) -> int:
    """Uniform integer in ``[0, N)`` for any size of ``N`` (rejection on random bytes)."""
    gen = np.random.default_rng(seed)
    nbytes = (N.bit_length() + 7) // 8 + 8
    return int.from_bytes(gen.bytes(nbytes), "little") % N
