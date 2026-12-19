"""Fibre channel and threshold detectors (loss, dark counts, misalignment, double clicks).

**Model** (Lo, Ma & Chen 2005, "Yield" and "QBER" paragraphs):

* each photon independently reaches a detector with overall transmittance
  ``η = 10^{−αL/10} · η_det`` (fibre loss ``α`` dB/km over ``L`` km, detector
  efficiency ``η_det``), so ``k ~ Binomial(n, η)`` of ``n`` photons arrive;
* each arriving photon goes to detector 0 of Bob's basis with the Born probability
  of :func:`~qcrypto.qkd.encoding.prob_zero` (misalignment ``e_det`` included), so
  ``k₀ ~ Binomial(k, P₀)``;
* each of the two threshold detectors also fires on its own (dark count, stray
  light) with probability ``p_d = 1 − √(1 − Y0)``, so that the vacuum yield (the
  probability of *any* click with no photon) is exactly ``Y0``;
* a detector clicks if it received a photon or had a dark count. A double click
  is mapped to a uniformly random bit (squashing model, Beaudry, Moroder &
  Lütkenhaus 2008).

With this model the n-photon yield is exactly ``Yₙ = 1 − (1 − Y0)(1 − η)ⁿ =
ηₙ + Y0 − ηₙ·Y0`` (Lo–Ma–Chen eqs. 6–7, with ``ηₙ = 1 − (1 − η)ⁿ``). For a
Poisson(μ) pulse the two detectors receive independent Poisson(μηP₀) and
Poisson(μη(1 − P₀)) photon numbers (Poisson thinning), which gives the closed
forms of :func:`coherent_click_probabilities`.

The default :class:`Channel` is ideal (lossless, noiseless). Realistic parameter
values (the "GYS" set) are added in Phase 8, after checking them against the papers.

References
----------
H.-K. Lo, X. Ma & K. Chen, Phys. Rev. Lett. 94 (2005), 230504,
arXiv:quant-ph/0411004 (eqs. 6–8).
N. J. Beaudry, T. Moroder & N. Lütkenhaus, "Squashing models for optical
measurements in quantum communication", Phys. Rev. Lett. 101 (2008), 093601,
arXiv:0804.3082 (random assignment of double clicks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from qcrypto.qkd.encoding import prob_zero

__all__ = [
    "Channel",
    "Detection",
    "coherent_click_probabilities",
    "detect",
    "fock_click_probabilities",
    "resolve_clicks",
]


@dataclass(frozen=True)
class Channel:
    """Fibre and detector parameters (defaults: an ideal channel).

    Attributes
    ----------
    distance_km
        Fibre length ``L``.
    alpha_db_per_km
        Fibre loss coefficient ``α``.
    eta_det
        Detector efficiency ``η_det`` (part of the overall transmittance).
    y0
        Vacuum yield: probability of a click with no photon present.
    e_det
        Misalignment probability.
    """

    distance_km: float = 0.0
    alpha_db_per_km: float = 0.0
    eta_det: float = 1.0
    y0: float = 0.0
    e_det: float = 0.0

    def __post_init__(self) -> None:
        """Validate the parameters."""
        if self.distance_km < 0 or self.alpha_db_per_km < 0:
            msg = "distance and loss must be non-negative"
            raise ValueError(msg)
        if not 0.0 <= self.eta_det <= 1.0 or not 0.0 <= self.y0 < 1.0:
            msg = "eta_det must lie in [0, 1] and y0 in [0, 1)"
            raise ValueError(msg)
        if not 0.0 <= self.e_det <= 0.5:
            msg = "e_det must lie in [0, 1/2]"
            raise ValueError(msg)

    @property
    def transmittance(self) -> float:
        """``η = 10^{−αL/10}·η_det`` (Lo, Ma & Chen 2005)."""
        return 10 ** (-self.alpha_db_per_km * self.distance_km / 10) * self.eta_det

    @property
    def dark_count_per_detector(self) -> float:
        """``p_d = 1 − √(1 − Y0)``: two independent detectors give a vacuum yield of ``Y0``."""
        return 1.0 - math.sqrt(1.0 - self.y0)


@dataclass(frozen=True)
class Detection:
    """Raw detector clicks for every pulse."""

    click0: NDArray[np.bool_]
    click1: NDArray[np.bool_]


def detect(
    photons: ArrayLike,
    theta: ArrayLike,
    bob_bases: ArrayLike,
    channel: Channel,
    rng: np.random.Generator,
    bypass_fibre: ArrayLike | None = None,
) -> Detection:
    """Sample both detectors' clicks for every pulse (model in the module docstring).

    Parameters
    ----------
    photons
        Photon number of each pulse entering the fibre.
    theta
        Polarisation angle of each pulse (all photons of a pulse share it).
    bob_bases
        Bob's measurement basis per pulse.
    channel
        Channel and detector parameters.
    rng
        Seeded generator.
    bypass_fibre
        Optional boolean mask of pulses that skip the fibre and meet only Bob's
        detector efficiency (transmittance ``η_det``). Used by the photon-number-
        splitting attack, in which Eve replaces the lossy fibre by a lossless line
        (Brassard, Lütkenhaus, Mor & Sanders 2000).

    Returns
    -------
    Detection
        ``click0`` and ``click1`` boolean arrays.

    References
    ----------
    Lo, Ma & Chen (2005), eqs. 6–8.
    """
    photons = np.asarray(photons, dtype=np.int64)
    n = photons.size
    eta = channel.transmittance
    if bypass_fibre is not None:
        eta = np.where(np.asarray(bypass_fibre, dtype=bool), channel.eta_det, eta)
    arrived = rng.binomial(photons, eta)
    k0 = rng.binomial(arrived, prob_zero(theta, bob_bases, channel.e_det))
    k1 = arrived - k0
    p_d = channel.dark_count_per_detector
    dark0 = rng.random(n) < p_d
    dark1 = rng.random(n) < p_d
    return Detection(click0=(k0 > 0) | dark0, click1=(k1 > 0) | dark1)


def resolve_clicks(
    detection: Detection, rng: np.random.Generator
) -> tuple[NDArray[np.bool_], NDArray[np.uint8]]:
    """Turn clicks into ``(detected, bit)``; a double click gives a uniformly random bit.

    Parameters
    ----------
    detection
        Raw clicks.
    rng
        Seeded generator.

    Returns
    -------
    tuple
        ``detected`` (any click) and Bob's bit (0 where nothing was detected).

    References
    ----------
    Beaudry, Moroder & Lütkenhaus (2008).
    """
    c0, c1 = detection.click0, detection.click1
    detected = c0 | c1
    coin = rng.random(c0.size) < 0.5
    bits = np.where(c0 & c1, coin, c1 & ~c0).astype(np.uint8)
    return detected, bits


def fock_click_probabilities(n: int, p0: float, channel: Channel) -> dict[str, float]:
    """Return the exact click-pattern probabilities for a pulse of ``n`` photons.

    ``p0`` is the probability that an arriving photon is routed to detector 0.
    The sum runs over the binomial numbers of arriving and routed photons.

    Parameters
    ----------
    n
        Photon number.
    p0
        Routing probability to detector 0.
    channel
        Channel parameters.

    Returns
    -------
    dict
        Keys ``"none"``, ``"only0"``, ``"only1"``, ``"both"``.

    References
    ----------
    Lo, Ma & Chen (2005), eqs. 6–7.
    """
    eta, p_d = channel.transmittance, channel.dark_count_per_detector
    out = dict.fromkeys(("none", "only0", "only1", "both"), 0.0)
    for k in range(n + 1):
        pk = math.comb(n, k) * eta**k * (1 - eta) ** (n - k)
        for k0 in range(k + 1):
            pk0 = pk * math.comb(k, k0) * p0**k0 * (1 - p0) ** (k - k0)
            q0 = 1.0 if k0 > 0 else p_d  # P(detector 0 clicks | k0 photons)
            q1 = 1.0 if k - k0 > 0 else p_d
            out["none"] += pk0 * (1 - q0) * (1 - q1)
            out["only0"] += pk0 * q0 * (1 - q1)
            out["only1"] += pk0 * (1 - q0) * q1
            out["both"] += pk0 * q0 * q1
    return out


def coherent_click_probabilities(mu: float, p0: float, channel: Channel) -> dict[str, float]:
    """Return the exact click probabilities for a Poisson(μ) pulse (Poisson thinning).

    Detector ``j`` receives Poisson(``μηP_j``) photons, independently of the other,
    so it stays dark with probability ``(1 − p_d)·e^{−μηP_j}``.

    Parameters
    ----------
    mu
        Mean photon number.
    p0
        Routing probability to detector 0.
    channel
        Channel parameters.

    Returns
    -------
    dict
        Keys ``"none"``, ``"only0"``, ``"only1"``, ``"both"``.

    References
    ----------
    Lo, Ma & Chen (2005), eq. 2 (the gain ``Q_μ`` as a Poisson mixture of yields).
    """
    eta, p_d = channel.transmittance, channel.dark_count_per_detector
    silent0 = (1 - p_d) * math.exp(-mu * eta * p0)
    silent1 = (1 - p_d) * math.exp(-mu * eta * (1 - p0))
    return {
        "none": silent0 * silent1,
        "only0": (1 - silent0) * silent1,
        "only1": silent0 * (1 - silent1),
        "both": (1 - silent0) * (1 - silent1),
    }
