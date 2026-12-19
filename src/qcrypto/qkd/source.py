"""Photon sources: ideal single photons and phase-randomised weak coherent pulses.

A phase-randomised weak coherent pulse of mean photon number ``μ`` is a Poisson
mixture of Fock states: ``n`` photons with probability ``p_n = e^{−μ}μⁿ/n!``
(Lo, Ma & Chen 2005). With decoy states Alice picks, independently for each
pulse, one of several intensities ``μ_k`` with probabilities ``q_k``; Eve sees
only the photon number, never the label. The multi-photon probability of one
intensity is ``P(n ≥ 2) = 1 − (1 + μ)e^{−μ}``.

References
----------
H.-K. Lo, X. Ma & K. Chen, "Decoy state quantum key distribution",
Phys. Rev. Lett. 94 (2005), 230504, arXiv:quant-ph/0411004.
X. Ma, B. Qi, Y. Zhao & H.-K. Lo, "Practical decoy state for quantum key
distribution", Phys. Rev. A 72 (2005), 012326, arXiv:quant-ph/0503005.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "Emission",
    "Source",
    "coherent_source",
    "decoy_source",
    "multi_photon_probability",
    "poisson_probabilities",
    "single_photon_source",
]


@dataclass(frozen=True)
class Emission:
    """Photon number and intensity label of every pulse."""

    photons: NDArray[np.int64]
    intensity_index: NDArray[np.int64]


@dataclass(frozen=True)
class Source:
    """A photon source.

    Attributes
    ----------
    kind
        ``"single_photon"`` (exactly one photon per pulse) or ``"coherent"``
        (Poisson photon number).
    intensities
        Mean photon numbers ``μ_k`` (ignored for single photons); index 0 is the
        signal intensity.
    probabilities
        Probability ``q_k`` of choosing each intensity.
    """

    kind: Literal["single_photon", "coherent"]
    intensities: tuple[float, ...] = (1.0,)
    probabilities: tuple[float, ...] = (1.0,)

    def __post_init__(self) -> None:
        """Validate the parameters."""
        if self.kind not in ("single_photon", "coherent"):
            msg = f"unknown source kind {self.kind!r}"
            raise ValueError(msg)
        if len(self.intensities) != len(self.probabilities) or not self.intensities:
            msg = "need one probability per intensity"
            raise ValueError(msg)
        if any(mu < 0 for mu in self.intensities):
            msg = "intensities must be non-negative"
            raise ValueError(msg)
        if any(q < 0 for q in self.probabilities) or not math.isclose(
            sum(self.probabilities), 1.0, abs_tol=1e-12
        ):
            msg = "probabilities must be non-negative and sum to 1"
            raise ValueError(msg)

    def emit(self, n: int, rng: np.random.Generator) -> Emission:
        """Draw intensity labels and photon numbers for ``n`` pulses.

        Parameters
        ----------
        n
            Number of pulses.
        rng
            Seeded generator.

        Returns
        -------
        Emission
            Photon numbers (all 1 for a single-photon source; Poisson(μ_k)
            otherwise) and intensity labels.

        References
        ----------
        Lo, Ma & Chen (2005) (Poisson photon statistics of phase-randomised pulses).
        """
        if n < 0:
            msg = "n must be non-negative"
            raise ValueError(msg)
        k = len(self.intensities)
        index = (
            np.zeros(n, dtype=np.int64)
            if k == 1
            else rng.choice(k, size=n, p=np.asarray(self.probabilities))
        )
        if self.kind == "single_photon":
            return Emission(np.ones(n, dtype=np.int64), index)
        mu = np.asarray(self.intensities, dtype=np.float64)[index]
        return Emission(rng.poisson(mu).astype(np.int64), index)


def single_photon_source() -> Source:
    """Return an ideal single-photon source (one photon in every pulse)."""
    return Source("single_photon")


def coherent_source(mu: float) -> Source:
    """Return a weak coherent source of mean photon number ``μ`` (no decoys)."""
    return Source("coherent", (mu,), (1.0,))


def decoy_source(intensities: tuple[float, ...], probabilities: tuple[float, ...]) -> Source:
    """Return a weak coherent source choosing intensity ``μ_k`` with probability ``q_k``.

    Index 0 is the signal intensity (e.g. ``(μ, ν, 0)`` for signal, weak decoy and
    vacuum as in Ma, Qi, Zhao & Lo 2005).
    """
    return Source("coherent", tuple(intensities), tuple(probabilities))


def poisson_probabilities(mu: float, n_max: int) -> NDArray[np.float64]:
    """Return ``p_n = e^{−μ}μⁿ/n!`` for ``n = 0 … n_max``.

    References
    ----------
    Lo, Ma & Chen (2005).
    """
    if mu < 0 or n_max < 0:
        msg = "mu and n_max must be non-negative"
        raise ValueError(msg)
    n = np.arange(n_max + 1)
    if mu == 0:
        return (n == 0).astype(np.float64)
    lgamma = np.array([math.lgamma(k + 1) for k in n])
    return np.exp(-mu + n * math.log(mu) - lgamma)


def multi_photon_probability(mu: float) -> float:
    """Return ``P(n ≥ 2) = 1 − (1 + μ)e^{−μ}`` for a Poisson(μ) pulse.

    References
    ----------
    Lo, Ma & Chen (2005).
    """
    return 1.0 - (1.0 + mu) * math.exp(-mu)
