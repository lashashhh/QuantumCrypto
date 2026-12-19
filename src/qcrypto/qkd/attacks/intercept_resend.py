"""Intercept-resend attack in the Z/X bases on a fraction of the pulses.

For each attacked pulse Eve measures the polarisation in a uniformly random BB84
basis (Born rule, no misalignment) and sends Bob a fresh pulse with the same
photon number in the BB84 state she observed. On a single-photon pulse she
guesses the right basis half the time; otherwise Bob's result in the matching
basis is random, so attacking a fraction ``p`` gives the sifted QBER

    QBER = p · ½ · ½ = p/4

(on an otherwise ideal channel). Eve learns which of her bases matched when the
bases are announced, so her information is ``I(A:E) = p/2`` per sifted bit (her
raw guesses are right with probability 3/4).

**Breidbart basis.** :class:`BreidbartInterceptResend` measures every attacked
pulse in the basis midway between Z and X (Bloch angle ``φ = π/4``) and resends
the state found. Each BB84 state is at angle ``π/4`` or ``3π/4`` from the outcome
nearest to it, so

    P(Eve correct) = cos²(π/8) = (2 + √2)/4 ≈ 0.854,
    QBER = 2·cos²(π/8)·sin²(π/8) = 1/4 · p,
    I(A:E) = 1 − h(sin²(π/8)) ≈ 0.399 · p bits per sifted bit,

independently of the announced basis. Compared with Z/X intercept-resend, Eve
guesses more often right (0.854 vs 0.75) but learns less (0.399 vs 0.5 bit), at
the same QBER (Bennett et al. 1992).

For multi-photon pulses both attacks measure the common polarisation once and
resend all photons in Eve's state.

References
----------
C. H. Bennett & G. Brassard, Theor. Comput. Sci. 560 (2014), 7–11 (eavesdropping
by measurement disturbs the state).
C. H. Bennett, F. Bessette, G. Brassard, L. Salvail & J. Smolin, "Experimental
quantum cryptography", J. Cryptology 5 (1992), 3–28, doi:10.1007/BF00191318
(Breidbart basis: Eve's error (2 − √2)/4, Bob's 1/4, "a priori information …
≈ 0.399 bit", "a posteriori information … ½ bit" for the rectilinear basis).
N. Gisin, G. Ribordy, W. Tittel & H. Zbinden, "Quantum cryptography",
Rev. Mod. Phys. 74 (2002), 145 ff., arXiv:quant-ph/0101098, §II.C.3
(intercept-resend: 25 % QBER).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from qcrypto.qkd.encoding import prob_zero, state_angle

__all__ = ["BREIDBART_ANGLE", "BreidbartInterceptResend", "InterceptResend"]

#: Bloch angle of the Breidbart basis, midway between Z (0) and X (π/2).
BREIDBART_ANGLE = math.pi / 4


@dataclass(frozen=True)
class InterceptResend:
    """Callable Eve: ``eve(photons, theta, rng) -> (theta_out, record)``.

    Attributes
    ----------
    fraction
        Probability ``p`` that a given pulse is attacked.
    """

    fraction: float = 1.0

    def __post_init__(self) -> None:
        """Validate the attacked fraction."""
        if not 0.0 <= self.fraction <= 1.0:
            msg = f"fraction must lie in [0, 1], got {self.fraction}"
            raise ValueError(msg)

    def __call__(
        self, photons: np.ndarray, theta: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Attack the pulses; return new photon numbers, angles and Eve's record.

        Parameters
        ----------
        photons, theta
            Photon numbers and polarisation angles leaving Alice.
        rng
            Seeded generator.

        Returns
        -------
        tuple
            ``(photons, theta, record)``; ``record`` holds ``attacked`` (bool),
            ``eve_bases`` and ``eve_bits`` (meaningful where attacked).

        References
        ----------
        Bennett & Brassard (1984/2014); Gisin et al. (2002), §II.C.3.
        """
        n = theta.size
        attacked = (rng.random(n) < self.fraction) & (photons > 0)
        eve_bases = (rng.random(n) < 0.5).astype(np.uint8)
        eve_bits = (rng.random(n) >= prob_zero(theta, eve_bases)).astype(np.uint8)
        theta_out = np.where(attacked, state_angle(eve_bits, eve_bases), theta)
        record = {"attacked": attacked, "eve_bases": eve_bases, "eve_bits": eve_bits}
        return photons.copy(), theta_out, record


@dataclass(frozen=True)
class BreidbartInterceptResend:
    """Callable Eve measuring in the Breidbart basis (Bloch angle π/4) and resending.

    Attributes
    ----------
    fraction
        Probability ``p`` that a given pulse is attacked.
    """

    fraction: float = 1.0

    def __post_init__(self) -> None:
        """Validate the attacked fraction."""
        if not 0.0 <= self.fraction <= 1.0:
            msg = f"fraction must lie in [0, 1], got {self.fraction}"
            raise ValueError(msg)

    def __call__(
        self, photons: np.ndarray, theta: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Attack the pulses; ``record`` holds ``attacked`` and ``eve_bits`` (her guess).

        Outcome 0 (Bloch angle π/4, nearest to Alice's ``b = 0`` states at 0 and π/2)
        is guessed as bit 0; outcome 1 (angle 5π/4) as bit 1. Born rule:
        ``P(0) = 1/2 + cos(θ − π/4)/2``.

        References
        ----------
        Bennett, Bessette, Brassard, Salvail & Smolin (1992).
        """
        n = theta.size
        attacked = (rng.random(n) < self.fraction) & (photons > 0)
        p0 = 0.5 + np.cos(np.asarray(theta) - BREIDBART_ANGLE) / 2
        eve_bits = (rng.random(n) >= p0).astype(np.uint8)
        resend = BREIDBART_ANGLE + math.pi * eve_bits
        theta_out = np.where(attacked, resend, theta)
        return photons.copy(), theta_out, {"attacked": attacked, "eve_bits": eve_bits}
