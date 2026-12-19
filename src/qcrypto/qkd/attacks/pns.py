"""Photon-number-splitting (PNS) attack on weak-coherent-pulse BB84, and its theory.

**The attack** (Brassard, Lütkenhaus, Mor & Sanders 2000, "BLMS"). Eve measures
the photon number ``n`` of every pulse without disturbing its polarisation. From
each multi-photon pulse (``n ≥ 2``) she keeps one photon and forwards the other
``n − 1`` to Bob over a *lossless* line that replaces the fibre. After the bases
are announced she measures her photon in the right basis and learns the bit
exactly. To keep Bob's detection rate at the value he expects from the fibre, she
forwards only a fraction of the pulses: multi-photon ones first, then (if those
are not enough) some single-photon pulses, which she cannot exploit. No
polarisation is ever changed, so **the QBER does not increase**.

**When Eve learns everything.** A Poisson(μ) pulse has ``n ≥ 2`` photons with
probability ``p_multi = 1 − (1 + μ)e^{−μ}``, and an honest channel of overall
transmittance ``T`` makes Bob's detectors fire on signal photons with
probability ``p_signal = 1 − e^{−μT}`` (BLMS, after eq. 6). Eve can block every
single-photon pulse and still match Bob's rate when

* **untrusted detector** (BLMS's assumption that Eve controls Bob's efficiency
  ``η_B``, so every forwarded pulse is detected): ``p_multi ≥ p_signal``
  (BLMS eq. 5), i.e. ``T ≤ T_c(μ) = 1 − ln(1 + μ)/μ``;
* **trusted detector** (what the simulation can do physically: the ``n − 1``
  forwarded photons still meet Bob's efficiency ``η_B``): the click probability
  she can supply, ``C(μ, η_B) = Σ_{n≥2} p_n·[1 − (1 − η_B)^{n−1}]
  = 1 − e^{−μ} − (e^{−μη_B} − e^{−μ})/(1 − η_B)``, is at least ``p_signal``.

With fibre transmittance ``F = 10^{−αL/10}`` and ``T = F·η_B`` each condition
gives a **critical distance** beyond which Eve knows the whole key while every
observable (gain and QBER of the signal) looks honest.

**Detection by decoys** (Hwang 2003; Lo, Ma & Chen 2005). Eve's strategy depends
only on ``n``, not on which intensity Alice chose. Tuned to the signal ``μ``, it
blocks the single-photon pulses that make up most of a weak decoy ``ν``, so the
decoy gain collapses, and the Vacuum+Weak lower bound on the single-photon
yield ``Y1`` (Ma, Qi, Zhao & Lo 2005, eq. 34) drops to zero: the decoy key rate
is non-positive and the protocol aborts.

References
----------
G. Brassard, N. Lütkenhaus, T. Mor & B. C. Sanders, "Limitations on practical
quantum cryptography", Phys. Rev. Lett. 85 (2000), 1330–1333,
doi:10.1103/PhysRevLett.85.1330, arXiv:quant-ph/9911054 (eqs. 2, 5, 6 and the
coherent-state expressions after eq. 6).
W.-Y. Hwang, "Quantum key distribution with high loss: toward global secure
communication", Phys. Rev. Lett. 91 (2003), 057901,
doi:10.1103/PhysRevLett.91.057901, arXiv:quant-ph/0211153 (decoy-state idea).
H.-K. Lo, X. Ma & K. Chen, Phys. Rev. Lett. 94 (2005), 230504.
X. Ma, B. Qi, Y. Zhao & H.-K. Lo, Phys. Rev. A 72 (2005), 012326.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qcrypto.qkd.channel import Channel
from qcrypto.qkd.keyrate import E0, shor_preskill_rate
from qcrypto.qkd.source import multi_photon_probability

__all__ = [
    "PNSAttack",
    "blms_margin",
    "critical_distance",
    "critical_fibre_transmittance",
    "critical_transmittance",
    "eve_known_fraction",
    "naive_rate",
    "pns_gain_qber",
    "signal_detection_probability",
    "split_forward_capacity",
]


def _check_mu(mu: float) -> None:
    if not mu > 0:
        msg = f"mu must be positive, got {mu}"
        raise ValueError(msg)


def _check_eta(eta: float) -> None:
    if not 0.0 < eta <= 1.0:
        msg = f"efficiency must lie in (0, 1], got {eta}"
        raise ValueError(msg)


def signal_detection_probability(mu: float, transmittance: float) -> float:
    """Return ``p_signal = 1 − e^{−μT}``: Bob detects a photon of a Poisson(μ) pulse.

    References
    ----------
    Brassard, Lütkenhaus, Mor & Sanders (2000), expressions after eq. 6.
    """
    return -math.expm1(-mu * transmittance)


def critical_transmittance(mu: float) -> float:
    """Return ``T_c(μ) = 1 − ln(1 + μ)/μ``, where ``p_multi(μ) = 1 − e^{−μT_c}``.

    For an overall transmittance ``T ≤ T_c`` a PNS attacker who controls Bob's
    detector efficiency gets full information (BLMS eq. 5). Small ``μ``:
    ``T_c ≈ μ/2``.

    References
    ----------
    Brassard, Lütkenhaus, Mor & Sanders (2000), eq. 5.
    """
    _check_mu(mu)
    return 1.0 - math.log1p(mu) / mu


def split_forward_capacity(mu: float, eta_det: float) -> float:
    """Return ``C(μ, η) = Σ_{n≥2} p_n·[1 − (1 − η)^{n−1}]``.

    The probability that Bob's detector (efficiency ``η``) fires when Eve forwards
    ``n − 1`` photons of every multi-photon pulse over a lossless line. Closed form
    ``C = 1 − e^{−μ} − (e^{−μη} − e^{−μ})/(1 − η)``; ``C = p_multi`` at ``η = 1``.

    References
    ----------
    Follows from the Poisson sum; attack model of Brassard et al. (2000).
    """
    _check_mu(mu)
    _check_eta(eta_det)
    if eta_det == 1.0:
        return multi_photon_probability(mu)
    # (e^{−μη} − e^{−μ})/(1 − η) = e^{−μη}·(1 − e^{−μ(1−η)})/(1 − η)
    single_term = math.exp(-mu * eta_det) * -math.expm1(-mu * (1.0 - eta_det)) / (1.0 - eta_det)
    return -math.expm1(-mu) - single_term


def critical_fibre_transmittance(mu: float, eta_det: float, *, trusted_detector: bool) -> float:
    """Return the fibre transmittance ``F_c`` below which a PNS attack gives full information.

    * untrusted detector: ``F_c = T_c(μ)/η_B`` (BLMS eq. 5 with ``T = F·η_B``);
    * trusted detector: ``1 − e^{−μF_cη_B} = C(μ, η_B)``, so
      ``F_c = −ln(1 − C)/(μη_B)``.

    A value ``≥ 1`` means Eve succeeds even at zero distance.

    References
    ----------
    Brassard, Lütkenhaus, Mor & Sanders (2000), eq. 5.
    """
    _check_mu(mu)
    _check_eta(eta_det)
    if not trusted_detector:
        return critical_transmittance(mu) / eta_det
    cap = split_forward_capacity(mu, eta_det)
    return -math.log1p(-cap) / (mu * eta_det)


def critical_distance(
    mu: float,
    alpha_db_per_km: float,
    eta_det: float,
    *,
    trusted_detector: bool,
    constant_loss_db: float = 0.0,
) -> float:
    """Return the fibre length beyond which a PNS attacker gets full information.

    ``F = 10^{−(αL + c)/10}`` (BLMS eq. 1, constant loss ``c``), so
    ``L_c = (−10·log10 F_c − c)/α``; ``0`` if ``F_c`` already exceeds ``10^{−c/10}``.

    References
    ----------
    Brassard, Lütkenhaus, Mor & Sanders (2000), eqs. 1 and 5.
    """
    if alpha_db_per_km <= 0:
        msg = "alpha_db_per_km must be positive"
        raise ValueError(msg)
    f_c = critical_fibre_transmittance(mu, eta_det, trusted_detector=trusted_detector)
    loss_db = -10.0 * math.log10(f_c) - constant_loss_db
    return max(loss_db / alpha_db_per_km, 0.0)


def blms_margin(mu: float, fibre: float, eta_det: float, dark: float) -> float:
    """Return ``p_exp − p_multi − 4e`` (BLMS eq. 6); security needs it to be positive.

    ``p_exp ≈ p_signal + d_B`` (eq. 2) with ``p_signal = 1 − e^{−μFη_B}``, and the
    error probability per pulse is ``e ≈ d_B/2`` (dark counts only). For small ``μ``
    the condition reads ``Fη_Bμ − μ²/2 > d_B``, best at ``μ = Fη_B``, which gives
    BLMS's ``F > √(2d_B)/η_B``.

    References
    ----------
    Brassard, Lütkenhaus, Mor & Sanders (2000), eqs. 2, 3, 6 and 8.
    """
    _check_mu(mu)
    p_exp = signal_detection_probability(mu, fibre * eta_det) + dark
    return p_exp - multi_photon_probability(mu) - 4.0 * (dark / 2.0)


@dataclass(frozen=True)
class PNSAttack:
    """Callable Eve performing the PNS attack, tuned to the signal intensity ``mu``.

    She forwards a fraction ``split_fraction`` of the multi-photon pulses (``n − 1``
    photons each) and a fraction ``single_fraction`` of the single-photon pulses,
    all over a lossless line, chosen so that Bob's signal click probability equals
    the honest ``1 − e^{−μT}``; everything else is blocked. She keeps one photon of
    every multi-photon pulse and later measures it in Alice's basis.

    Attributes
    ----------
    mu
        Signal intensity the strategy is tuned to (Eve knows the protocol).
    channel
        The fibre Eve replaces; Bob's detector (``eta_det``, ``y0``, ``e_det``) stays.
    """

    mu: float
    channel: Channel

    def __post_init__(self) -> None:
        """Validate the intensity and Bob's detector efficiency."""
        _check_mu(self.mu)
        _check_eta(self.channel.eta_det)

    @property
    def target(self) -> float:
        """Honest signal click probability ``1 − e^{−μT}`` that Eve must reproduce."""
        return signal_detection_probability(self.mu, self.channel.transmittance)

    @property
    def capacity(self) -> float:
        """``C(μ, η_det)``: click probability if every multi-photon pulse is split and forwarded."""
        return split_forward_capacity(self.mu, self.channel.eta_det)

    @property
    def full_information(self) -> bool:
        """True when Eve blocks all single-photon pulses (``target ≤ capacity``)."""
        return self.target <= self.capacity

    @property
    def split_fraction(self) -> float:
        """Fraction of multi-photon pulses forwarded."""
        return min(self.target / self.capacity, 1.0)

    @property
    def single_fraction(self) -> float:
        """Fraction of single-photon pulses forwarded intact (0 when ``full_information``)."""
        missing = max(self.target - self.capacity, 0.0)
        return min(missing / (self.mu * math.exp(-self.mu) * self.channel.eta_det), 1.0)

    @property
    def matched(self) -> bool:
        """False if even forwarding every pulse cannot reach the honest click rate."""
        p1 = self.mu * math.exp(-self.mu) * self.channel.eta_det
        return self.target <= self.capacity + p1 * (1 + 1e-12)

    def __call__(
        self, photons: np.ndarray, theta: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Attack the pulses.

        Returns
        -------
        tuple
            ``(photons, theta, record)``: forwarded photon numbers (``n − 1`` for
            split pulses, 0 when blocked), unchanged angles, and a record with
            ``attacked`` (Eve holds a photon: every ``n ≥ 2`` pulse), ``eve_bits``
            (Alice's bit, measured in the announced basis) and ``bypass_fibre``
            (forwarded pulses travel over the lossless line).
        """
        photons = np.asarray(photons, dtype=np.int64)
        multi = photons >= 2
        u = rng.random(photons.size)
        forward = (multi & (u < self.split_fraction)) | (
            (photons == 1) & (u < self.single_fraction)
        )
        out = np.where(forward, photons - multi, 0).astype(np.int64)
        # θ = π·b + (π/2)·β; her stored photon measured in basis β gives b exactly.
        k = np.rint(np.asarray(theta) / (math.pi / 2)).astype(np.int64) % 4
        record = {
            "attacked": multi,
            "eve_bits": (k // 2).astype(np.uint8),
            "bypass_fibre": forward,
        }
        return out, np.asarray(theta, dtype=np.float64).copy(), record


def _signal_clicks(intensity: float, attack: PNSAttack) -> float:
    """``S(λ) = s·C(λ, η) + f1·λe^{−λ}·η``: Bob's signal click probability under attack."""
    eta = attack.channel.eta_det
    return (
        attack.split_fraction * split_forward_capacity(intensity, eta)
        + attack.single_fraction * intensity * math.exp(-intensity) * eta
    )


def pns_gain_qber(intensity: float, attack: PNSAttack) -> tuple[float, float]:
    """Return the expected gain ``Q_λ`` and QBER ``E_λ`` of intensity ``λ`` under the attack.

    Same approximations as :func:`~qcrypto.qkd.keyrate.theory_gain_qber`:
    ``Q_λ = Y0 + S(λ)`` and ``E_λ·Q_λ = e0·Y0 + e_det·S(λ)``, with ``S`` Bob's signal
    click probability under the attack. For ``λ = μ`` this equals the honest
    ``(Q_μ, E_μ)`` whenever the attack is :attr:`PNSAttack.matched`.

    References
    ----------
    Lo, Ma & Chen (2005), eqs. 8–9 (honest model); Brassard et al. (2000) (attack).
    """
    _check_mu(intensity)
    s = _signal_clicks(intensity, attack)
    y0 = attack.channel.y0
    gain = y0 + s
    return gain, (E0 * y0 + attack.channel.e_det * s) / gain


def eve_known_fraction(intensity: float, attack: PNSAttack) -> float:
    """Return the fraction of Bob's detections (intensity ``λ``) whose bit Eve knows.

    ``P(n ≥ 2, click)/P(click)`` with the exact yields ``Y_m = 1 − (1 − Y0)(1 − η)^m``:
    ``[(1 − Y0)·s·C(λ, η) + Y0·p_multi(λ)] / [Y0 + (1 − Y0)·S(λ)]``. Since she knows
    those bits exactly and nothing about the others, this is also ``I(A:E)`` per
    sifted bit.

    References
    ----------
    Lo, Ma & Chen (2005), eqs. 6–7 (yields); Brassard et al. (2000) (attack).
    """
    _check_mu(intensity)
    y0 = attack.channel.y0
    known = (1 - y0) * attack.split_fraction * split_forward_capacity(
        intensity, attack.channel.eta_det
    ) + y0 * multi_photon_probability(intensity)
    return known / (y0 + (1 - y0) * _signal_clicks(intensity, attack))


def naive_rate(gain: float, qber: float, f: float = 1.0, q: float = 0.5) -> float:
    """Return ``q·Q·[1 − f·h(E) − h(E)]``: Shor–Preskill as if every detection were one photon.

    This is the "naive" analysis that ignores multi-photon pulses; it is not a
    secure rate for weak coherent pulses.

    References
    ----------
    Shor & Preskill (2000); criticised by Brassard et al. (2000).
    """
    return q * gain * shor_preskill_rate(qber, f)
