"""Entanglement-based QKD: BBM92 key with an Ekert-style CHSH test, simulated with density matrices.

**Setting.** A source emits pairs in ``|Φ⁺⟩ = (|00⟩ + |11⟩)/√2``. Each party measures
a ±1 observable in the X–Z plane, ``A(θ) = cos θ·Z + sin θ·X``. Alice picks
``θ ∈ {0, π/2}`` (Z, X); Bob picks ``θ ∈ {0, π/2, π/4, −π/4}``. Rounds with equal
key bases (Z–Z, X–X) give the key (BBM92: Bennett, Brassard & Mermin 1992); rounds
where Bob used ``±π/4`` give the CHSH value (Clauser, Horne, Shimony & Holt 1969; as
a security test, Ekert 1991)

    S = E(0, π/4) + E(0, −π/4) + E(π/2, π/4) − E(π/2, −π/4),
    E(a, b) = Tr[ρ · A(a) ⊗ A(b)].

For ``|Φ⁺⟩``, ``E(a, b) = cos(a − b)`` and ``S = 2√2``, Tsirelson's maximum (Cirel'son
1980). Any local-hidden-variable model, in particular any separable state, gives
``|S| ≤ 2``.

**Noise.** For the Werner state ``ρ = (1 − p)|Φ⁺⟩⟨Φ⁺| + p·I/4`` all correlators shrink
by ``1 − p``, the key-basis error rate is ``Q = p/2``, and so
``S = 2√2·(1 − 2Q)``; the CHSH inequality is violated iff
``Q < (1 − 1/√2)/2 ≈ 14.6 %``.

**Intercept-resend at the source.** If Eve replaces the source by product states
``|ψ⟩|ψ⟩`` with ``ψ`` a random Z or X eigenstate, ``E(a, b) = cos(a − b)/2``, so
``S = √2 ≤ 2`` and ``Q = 1/4``. Mixing this with ``|Φ⁺⟩`` (Eve attacks a fraction
``λ``) gives ``Q = λ/4`` and again ``S = 2√2(1 − 2Q)``.

**Key rates.** Device-dependent BBM92 (the entanglement version of BB84, same
Shor–Preskill bound): ``r = 1 − h(Q) − f·h(Q)``, zero at ``Q ≈ 11 %`` for ``f = 1``.
Device-independent bound against collective attacks (Acín et al. 2007, eqs. 2–3):

    r_DI ≥ 1 − f·h(Q) − h( (1 + √((S/2)² − 1)) / 2 ),

which uses only ``Q`` and ``S``; with ``S = 2√2(1 − 2Q)`` it vanishes at ``Q ≈ 7.1 %``.

References
----------
J. F. Clauser, M. A. Horne, A. Shimony & R. A. Holt, PRL 23 (1969), 880–884.
B. S. Cirel'son, "Quantum generalizations of Bell's inequality", Lett. Math. Phys. 4
(1980), 93–100, doi:10.1007/BF00417500.
A. K. Ekert, "Quantum cryptography based on Bell's theorem", PRL 67 (1991), 661–663.
C. H. Bennett, G. Brassard & N. D. Mermin, "Quantum cryptography without Bell's
theorem", PRL 68 (1992), 557–559.
A. Acín, N. Brunner, N. Gisin, S. Massar, S. Pironio & V. Scarani, "Device-independent
security of quantum cryptography against collective attacks", PRL 98 (2007), 230501,
doi:10.1103/PhysRevLett.98.230501, arXiv:quant-ph/0702152 (eqs. 2–3, Fig. 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from qcrypto.common.entropy import binary_entropy

__all__ = [
    "ALICE_ANGLES",
    "BOB_ANGLES",
    "CHSH_SETTINGS",
    "TSIRELSON",
    "E91Result",
    "bbm92_rate",
    "bell_state",
    "chsh_value",
    "chsh_violation_qber",
    "correlation",
    "di_rate",
    "di_threshold",
    "intercept_resend_state",
    "key_qber",
    "mix",
    "observable",
    "outcome_probabilities",
    "simulate_e91",
    "werner_chsh",
    "werner_state",
]

TSIRELSON = 2 * math.sqrt(2)
ALICE_ANGLES = (0.0, math.pi / 2)  # Z, X
BOB_ANGLES = (0.0, math.pi / 2, math.pi / 4, -math.pi / 4)  # Z, X, CHSH b0, b1
#: (Alice index, Bob index, sign) of the four CHSH terms.
CHSH_SETTINGS = ((0, 2, 1), (0, 3, 1), (1, 2, 1), (1, 3, -1))
#: (Alice index, Bob index) of the two key-basis pairs.
KEY_SETTINGS = ((0, 0), (1, 1))

_Z = np.array([[1.0, 0.0], [0.0, -1.0]])
_X = np.array([[0.0, 1.0], [1.0, 0.0]])


def observable(theta: float) -> NDArray[np.float64]:
    """Return ``A(θ) = cos θ·Z + sin θ·X`` (eigenvalues ±1)."""
    return math.cos(theta) * _Z + math.sin(theta) * _X


def _projector(theta: float, outcome: int) -> NDArray[np.float64]:
    """Projector ``(I + s·A(θ))/2`` onto outcome ``s = +1`` (index 0) or ``−1`` (index 1)."""
    sign = 1.0 if outcome == 0 else -1.0
    return (np.eye(2) + sign * observable(theta)) / 2


def bell_state() -> NDArray[np.float64]:
    """Return ``|Φ⁺⟩⟨Φ⁺|`` with ``|Φ⁺⟩ = (|00⟩ + |11⟩)/√2``."""
    psi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2)
    return np.outer(psi, psi)


def werner_state(p: float) -> NDArray[np.float64]:
    """Return ``(1 − p)|Φ⁺⟩⟨Φ⁺| + p·I/4`` (white noise of weight ``p``)."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must lie in [0, 1]")
    return (1 - p) * bell_state() + p * np.eye(4) / 4


def intercept_resend_state() -> NDArray[np.float64]:
    """Return Eve's source: ``|ψ⟩|ψ⟩`` with ``ψ`` uniform over the Z and X eigenstates.

    A mixture of product states (separable), so it cannot violate CHSH.
    """
    rho = np.zeros((4, 4))
    for theta in ALICE_ANGLES:
        for outcome in (0, 1):
            proj = _projector(theta, outcome)
            rho += np.kron(proj, proj) / 4
    return rho


def mix(rho: NDArray[np.float64], sigma: NDArray[np.float64], weight: float) -> NDArray[np.float64]:
    """Return ``(1 − weight)·ρ + weight·σ``."""
    return (1 - weight) * rho + weight * sigma


def correlation(rho: NDArray[np.float64], a: float, b: float) -> float:
    """Return ``E(a, b) = Tr[ρ · A(a) ⊗ A(b)]``."""
    return float(np.trace(rho @ np.kron(observable(a), observable(b))))


def outcome_probabilities(rho: NDArray[np.float64], a: float, b: float) -> NDArray[np.float64]:
    """Return the 2×2 table ``P(α, β)`` (index 0 ↔ outcome +1 ↔ bit 0) for angles ``a, b``."""
    table = np.empty((2, 2))
    for i in (0, 1):
        for j in (0, 1):
            table[i, j] = np.trace(rho @ np.kron(_projector(a, i), _projector(b, j)))
    return np.clip(table, 0.0, None)


def chsh_value(rho: NDArray[np.float64]) -> float:
    """Return ``S = E(0, π/4) + E(0, −π/4) + E(π/2, π/4) − E(π/2, −π/4)``."""
    return sum(
        sign * correlation(rho, ALICE_ANGLES[i], BOB_ANGLES[j]) for i, j, sign in CHSH_SETTINGS
    )


def key_qber(rho: NDArray[np.float64]) -> float:
    """Return the error rate of the key rounds, averaged over Z–Z and X–X."""
    errs = []
    for i, j in KEY_SETTINGS:
        p = outcome_probabilities(rho, ALICE_ANGLES[i], BOB_ANGLES[j])
        errs.append(p[0, 1] + p[1, 0])
    return float(np.mean(errs))


def werner_chsh(qber: float) -> float:
    """Return ``S = 2√2·(1 − 2Q)`` for the Werner state with key error rate ``Q``."""
    return TSIRELSON * (1 - 2 * qber)


def chsh_violation_qber() -> float:
    """Return ``(1 − 1/√2)/2 ≈ 0.1464``, the error rate where ``2√2(1 − 2Q) = 2``."""
    return (1 - 1 / math.sqrt(2)) / 2


def _h(p: float) -> float:
    return float(binary_entropy(min(max(p, 0.0), 0.5)))


def bbm92_rate(qber: float, f: float = 1.0) -> float:
    """Return the device-dependent rate ``1 − h(Q) − f·h(Q)`` per key round (signed)."""
    return 1 - (1 + f) * _h(qber)


def di_rate(chsh: float, qber: float, f: float = 1.0) -> float:
    """Return Acín et al.'s DI rate ``1 − f·h(Q) − h((1 + √((S/2)² − 1))/2)`` (signed).

    For ``S ≤ 2`` Eve's Holevo bound is 1 bit; ``S`` is capped at ``2√2``.

    References
    ----------
    Acín, Brunner, Gisin, Massar, Pironio & Scarani (2007), eqs. 2–3.
    """
    s = min(chsh, TSIRELSON)
    # the argument lies in [1/2, 1]; h is symmetric, so no clipping to [0, 1/2] here
    chi = 1.0 if s <= 2 else float(binary_entropy((1 + math.sqrt((s / 2) ** 2 - 1)) / 2))
    return 1 - f * _h(qber) - chi


def di_threshold(f: float = 1.0) -> float:
    """Return the ``Q`` where ``di_rate(2√2(1 − 2Q), Q, f) = 0`` (≈ 7.1 % for ``f = 1``)."""
    return brentq(lambda q: di_rate(werner_chsh(q), q, f), 1e-6, chsh_violation_qber() - 1e-9)


@dataclass(frozen=True)
class E91Result:
    """Outcome of :func:`simulate_e91`.

    ``counts[x, y]`` is the 2×2 outcome table for Alice setting ``x`` and Bob setting
    ``y``. ``alice_key``/``bob_key`` are the bits of the key rounds in order.
    """

    counts: NDArray[np.int64]
    alice_key: NDArray[np.uint8]
    bob_key: NDArray[np.uint8]

    def correlation(self, x: int, y: int) -> float:
        """Estimated ``E`` for settings ``(x, y)``: ``(N_same − N_diff)/N``."""
        c = self.counts[x, y]
        n = c.sum()
        return float((c[0, 0] + c[1, 1] - c[0, 1] - c[1, 0]) / n) if n else 0.0

    @property
    def chsh(self) -> float:
        """Estimated ``S``."""
        return sum(sign * self.correlation(x, y) for x, y, sign in CHSH_SETTINGS)

    @property
    def chsh_std(self) -> float:
        """Standard error of ``S``: ``√Σ (1 − Ê²)/n_xy`` (independent binomial terms)."""
        var = 0.0
        for x, y, _ in CHSH_SETTINGS:
            n = self.counts[x, y].sum()
            var += (1 - self.correlation(x, y) ** 2) / max(n, 1)
        return math.sqrt(var)

    @property
    def qber(self) -> float:
        """Error rate of the key rounds."""
        n = len(self.alice_key)
        return float(np.mean(self.alice_key != self.bob_key)) if n else 0.0


def simulate_e91(
    rho: NDArray[np.float64],
    n_rounds: int,
    rng: np.random.Generator,
    bob_probabilities: tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> E91Result:
    """Sample ``n_rounds`` pairs from ``ρ``: random settings, outcomes from Born's rule.

    Alice's setting is uniform over (Z, X); Bob's follows ``bob_probabilities`` over
    (Z, X, π/4, −π/4). Each round's outcome pair is drawn from
    :func:`outcome_probabilities` for its settings.
    """
    x = rng.integers(0, 2, size=n_rounds)
    y = rng.choice(4, size=n_rounds, p=np.asarray(bob_probabilities))
    u = rng.random(n_rounds)
    outcome = np.empty(n_rounds, dtype=np.int64)  # 0..3 = (α, β) in row-major order
    counts = np.zeros((2, 4, 2, 2), dtype=np.int64)
    for i, a in enumerate(ALICE_ANGLES):
        for j, b in enumerate(BOB_ANGLES):
            mask = (x == i) & (y == j)
            cdf = np.cumsum(outcome_probabilities(rho, a, b).ravel())
            cdf /= cdf[-1]
            draws = np.searchsorted(cdf, u[mask], side="right")
            outcome[mask] = draws
            counts[i, j] = np.bincount(draws, minlength=4).reshape(2, 2)
    key = ((x == 0) & (y == 0)) | ((x == 1) & (y == 1))
    return E91Result(
        counts=counts,
        alice_key=(outcome[key] // 2).astype(np.uint8),
        bob_key=(outcome[key] % 2).astype(np.uint8),
    )
