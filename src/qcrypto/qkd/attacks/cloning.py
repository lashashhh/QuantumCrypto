"""Cloning attacks on BB84 (exact density-matrix calculation, sampled per pulse).

Eve applies a 1→2 cloning isometry ``V: ℂ² → ℂ²_B ⊗ ℂ²_E ⊗ ℂ²_anc`` to Alice's qubit,
sends copy ``B`` to Bob, keeps copy ``E`` (and the ancilla) and measures after the
bases are announced. Qubit order in every vector is ``B ⊗ E ⊗ anc`` and BB84 states
are ``|θ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩`` with ``θ = π·b + (π/2)·β`` (the x–z great
circle of the Bloch sphere, :mod:`qcrypto.qkd.encoding`).

**Universal symmetric cloner** (Bužek & Hillery 1996, eqs. 3.25–3.26; ancilla ``|↑⟩ = |0⟩``,
``|↓⟩ = |1⟩``):

    |0⟩ ↦ √(2/3)|00⟩|↑⟩ + √(1/6)(|01⟩ + |10⟩)|↓⟩,
    |1⟩ ↦ √(2/3)|11⟩|↓⟩ + √(1/6)(|01⟩ + |10⟩)|↑⟩.

Each copy's Bloch vector is the input's scaled by 2/3 (their eq. 3.23), so the
fidelity is ``F = 5/6`` for every input and Bob's error rate is ``1 − F = 1/6``.

**Phase-covariant cloner** (Bruß, Cinchetti, D'Ariano & Macchiavello 2000, §IV, eq. 35):
optimal for the great circle of real states ``α|0⟩ + β|1⟩`` (their §IV takes "the
equator in the xz plane", which contains the four BB84 states),

    |0⟩ ↦ a|00⟩|0⟩ + b(|01⟩ + |10⟩)|1⟩ + c|11⟩|0⟩,
    |1⟩ ↦ a|11⟩|1⟩ + b(|10⟩ + |01⟩)|0⟩ + c|00⟩|1⟩,

with ``a = 1/2 + 1/√8``, ``b = 1/√8``, ``c = 1/2 − 1/√8`` and ``F = 1/2 + 1/√8 ≈ 0.854``
(their eq. 34) for every state of that circle. Bob's error rate is
``1 − F = 1/2 − 1/√8 ≈ 0.146``.

**Sampling.** For every input state Bob's reduced state is diagonal in Alice's basis
(checked in the tests), ``ρ_B = F|θ⟩⟨θ| + (1 − F)|θ + π⟩⟨θ + π|``. The attack
therefore hands the channel the pure state ``|θ⟩`` or ``|θ + π⟩``, sampled *jointly*
with Eve's measurement outcome from the exact distribution

    P(x, g | θ) = ⟨Ψ_θ| Π^B_x ⊗ Π^E_g |Ψ_θ⟩,   Ψ_θ = V|θ⟩,

where ``Π^B_x`` projects Bob's qubit on outcome ``x`` of Alice's basis and ``Π^E_g`` is
Eve's measurement in that (announced) basis. This reproduces Bob's statistics exactly
for any loss, misalignment or dark counts applied afterwards, and keeps the Bob–Eve
correlation on the sifted key. Two Eve measurements are offered: ``"clone"``
measures her copy in Alice's basis (PLAN.md B3); ``"helstrom"`` is the minimum-error
measurement on copy and ancilla together (projector onto the positive part of
``ρ_E^{(0)} − ρ_E^{(1)}``; Helstrom 1976).

The attack acts on single-photon pulses only; other pulses pass untouched (photon-
number splitting is Phase 10).

References
----------
V. Bužek & M. Hillery, "Quantum copying: beyond the no-cloning theorem", Phys. Rev. A
54 (1996), 1844, arXiv:quant-ph/9607018.
D. Bruß, M. Cinchetti, G. M. D'Ariano & C. Macchiavello, "Phase-covariant quantum
cloning", Phys. Rev. A 62 (2000), 012302, arXiv:quant-ph/9909046.
C. W. Helstrom, *Quantum Detection and Estimation Theory*, Academic Press (1976).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from qcrypto.common.entropy import mutual_information
from qcrypto.qkd.encoding import state_angle

__all__ = [
    "Cloner",
    "CloningAttack",
    "joint_table",
    "ket",
    "phase_covariant_cloner",
    "reduced_bob",
    "universal_cloner",
]

EveMeasurement = Literal["clone", "helstrom"]


def ket(theta: float) -> NDArray[np.complex128]:
    """Return ``|θ⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩`` (a point on the x–z great circle)."""
    return np.array([math.cos(theta / 2), math.sin(theta / 2)], dtype=np.complex128)


@dataclass(frozen=True)
class Cloner:
    """A 1→2 cloning isometry ``V`` (8 × 2, output order ``B ⊗ E ⊗ anc``).

    Attributes
    ----------
    name
        Short label.
    isometry
        Columns are ``V|0⟩`` and ``V|1⟩``.
    """

    name: str
    isometry: NDArray[np.complex128] = field(repr=False)

    def __post_init__(self) -> None:
        """Check that ``V†V = 1``."""
        v = self.isometry
        if v.shape != (8, 2) or not np.allclose(v.conj().T @ v, np.eye(2), atol=1e-12):
            msg = "cloner must be an 8 x 2 isometry"
            raise ValueError(msg)

    def apply(self, psi: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """Return ``V|ψ⟩`` on ``B ⊗ E ⊗ anc``."""
        return self.isometry @ psi


def _basis8(b: int, e: int, a: int) -> NDArray[np.complex128]:
    v = np.zeros(8, dtype=np.complex128)
    v[4 * b + 2 * e + a] = 1.0
    return v


def universal_cloner() -> Cloner:
    """Bužek–Hillery universal symmetric cloner (``F = 5/6``).

    References
    ----------
    Bužek & Hillery (1996), eqs. 3.25–3.26.
    """
    s23, s16 = math.sqrt(2 / 3), math.sqrt(1 / 6)
    v0 = s23 * _basis8(0, 0, 0) + s16 * (_basis8(0, 1, 1) + _basis8(1, 0, 1))
    v1 = s23 * _basis8(1, 1, 1) + s16 * (_basis8(0, 1, 0) + _basis8(1, 0, 0))
    return Cloner("universal", np.column_stack([v0, v1]))


def phase_covariant_cloner() -> Cloner:
    """Bruß et al.'s optimal phase-covariant cloner for the x–z circle (``F ≈ 0.854``).

    References
    ----------
    Bruß, Cinchetti, D'Ariano & Macchiavello (2000), §IV, eqs. 33–35.
    """
    a = 0.5 + 1 / math.sqrt(8)
    b = 1 / math.sqrt(8)
    c = 0.5 - 1 / math.sqrt(8)
    v0 = a * _basis8(0, 0, 0) + b * (_basis8(0, 1, 1) + _basis8(1, 0, 1)) + c * _basis8(1, 1, 0)
    v1 = a * _basis8(1, 1, 1) + b * (_basis8(1, 0, 0) + _basis8(0, 1, 0)) + c * _basis8(0, 0, 1)
    return Cloner("phase_covariant", np.column_stack([v0, v1]))


def _density(psi: NDArray[np.complex128]) -> NDArray[np.complex128]:
    return np.outer(psi, psi.conj())


def reduced_bob(cloner: Cloner, theta: float) -> NDArray[np.complex128]:
    """Return Bob's reduced state ``Tr_{E,anc} V|θ⟩⟨θ|V†``."""
    rho = _density(cloner.apply(ket(theta))).reshape(2, 4, 2, 4)
    return np.einsum("ikjk->ij", rho)


def reduced_eve(cloner: Cloner, theta: float, *, with_ancilla: bool) -> NDArray[np.complex128]:
    """Return Eve's reduced state: her copy alone, or copy and ancilla (4 × 4)."""
    rho = _density(cloner.apply(ket(theta))).reshape(2, 4, 2, 4)
    eve = np.einsum("kikj->ij", rho)  # trace out Bob
    if with_ancilla:
        return eve
    return np.einsum("ikjk->ij", eve.reshape(2, 2, 2, 2))


def _eve_projectors(cloner: Cloner, basis: int, how: EveMeasurement) -> list[NDArray]:
    """Eve's two-outcome POVM on ``E ⊗ anc`` for Alice's announced basis."""
    if how == "clone":
        out = []
        for g in (0, 1):
            k = ket(float(state_angle(g, basis)))
            out.append(np.kron(np.outer(k, k.conj()), np.eye(2)))
        return out
    if how == "helstrom":
        diff = reduced_eve(cloner, float(state_angle(0, basis)), with_ancilla=True) - reduced_eve(
            cloner, float(state_angle(1, basis)), with_ancilla=True
        )
        w, u = np.linalg.eigh(diff)
        pos = u[:, w > 1e-12]
        p0 = pos @ pos.conj().T
        return [p0, np.eye(4) - p0]
    msg = f"unknown Eve measurement {how!r}"
    raise ValueError(msg)


def joint_table(cloner: Cloner, how: EveMeasurement = "clone") -> NDArray[np.float64]:
    """Return ``P(x, g | b, β)``: Bob's outcome ``x`` in Alice's basis, Eve's guess ``g``.

    Shape ``(2, 2, 2, 2)`` indexed ``[β, b, x, g]``.

    References
    ----------
    Born rule on ``V|θ⟩``; Helstrom (1976) for ``how="helstrom"``.
    """
    table = np.zeros((2, 2, 2, 2))
    for beta in (0, 1):
        projectors = _eve_projectors(cloner, beta, how)
        for bit in (0, 1):
            psi = cloner.apply(ket(float(state_angle(bit, beta))))
            for x in (0, 1):
                kb = ket(float(state_angle(x, beta)))
                pb = np.outer(kb, kb.conj())
                for g in (0, 1):
                    op = np.kron(pb, projectors[g])
                    table[beta, bit, x, g] = float(np.real(psi.conj() @ op @ psi))
    return table


def bob_error_rate(cloner: Cloner) -> float:
    """Return Bob's error rate ``P(x ≠ b)`` on the sifted key (equals ``1 − F``)."""
    t = joint_table(cloner)
    return float(np.mean([t[beta, b, 1 - b].sum() for beta in (0, 1) for b in (0, 1)]))


def eve_information(cloner: Cloner, how: EveMeasurement = "clone") -> float:
    """Return ``I(A:E)`` per sifted bit (bits), averaged over the two announced bases."""
    t = joint_table(cloner, how)
    values = []
    for beta in (0, 1):
        joint = 0.5 * t[beta].sum(axis=1)  # P(b, g) with b uniform
        values.append(mutual_information(joint))
    return float(np.mean(values))


def bob_eve_information(cloner: Cloner, how: EveMeasurement = "clone") -> float:
    """Return ``I(B:E)`` between Bob's sifted bit and Eve's guess (exact, bits).

    Depends on the Bob–Eve correlation, not only on the marginals: for the
    universal cloner Bob and Eve are never both wrong, giving 0.082 bit instead of
    the 0.148 bit that independent errors would give.
    """
    t = joint_table(cloner, how)
    return float(np.mean([mutual_information(0.5 * t[beta].sum(axis=0)) for beta in (0, 1)]))


@dataclass(frozen=True)
class CloningAttack:
    """Callable Eve applying a cloner to a fraction of the single-photon pulses.

    Attributes
    ----------
    cloner
        The cloning isometry.
    fraction
        Probability that a single-photon pulse is attacked.
    measurement
        Eve's measurement after basis reconciliation (``"clone"`` or ``"helstrom"``).
    """

    cloner: Cloner
    fraction: float = 1.0
    measurement: EveMeasurement = "clone"

    def __post_init__(self) -> None:
        """Validate the fraction and the measurement name."""
        if not 0.0 <= self.fraction <= 1.0:
            msg = f"fraction must lie in [0, 1], got {self.fraction}"
            raise ValueError(msg)
        if self.measurement not in ("clone", "helstrom"):
            msg = f"unknown Eve measurement {self.measurement!r}"
            raise ValueError(msg)

    def __call__(
        self, photons: np.ndarray, theta: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Attack the pulses (see the module docstring for the sampling scheme).

        Returns
        -------
        tuple
            ``(photons, theta, record)``; ``record`` holds ``attacked`` (bool) and
            ``eve_bits`` (Eve's guess of Alice's bit, meaningful where attacked).
        """
        n = theta.size
        # Recover (bit, basis) from θ = π·b + (π/2)·β (θ ∈ {0, π/2, π, 3π/2}).
        k = np.rint(np.asarray(theta) / (math.pi / 2)).astype(np.int64) % 4
        basis = k % 2
        bit = k // 2
        table = joint_table(self.cloner, self.measurement).reshape(2, 2, 4)  # [β, b, 2x+g]
        cdf = np.cumsum(table[basis, bit], axis=1)
        cdf[:, -1] = 1.0
        u = rng.random(n)
        outcome = (u[:, None] > cdf).sum(axis=1)
        bob_x = outcome // 2
        eve_g = outcome % 2
        attacked = (rng.random(n) < self.fraction) & (photons == 1)
        theta_out = np.where(attacked, state_angle(bob_x, basis), theta)
        record = {"attacked": attacked, "eve_bits": eve_g.astype(np.uint8)}
        return photons.copy(), theta_out, record
