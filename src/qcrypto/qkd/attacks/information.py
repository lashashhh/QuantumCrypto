"""Eve's information about the sifted key: exact values and estimates from simulated runs.

Every attack records, per pulse, whether it was attacked and Eve's bit ``eve_bits``
(her guess, or for Z/X intercept-resend her outcome, together with ``eve_bases``).
After sifting Eve also knows Alice's announced basis. Her information about Alice's
sifted bit ``A`` is the mutual information with everything she holds,

    I(A:E) = I(A ; (attacked, eve_bits, [eve_bases == alice_bases])),

estimated by the plug-in estimator on the sifted pulses
(:func:`qcrypto.common.entropy.empirical_mutual_information`).

Exact values for single photons on an ideal channel, full attack (``p = 1``; a
fraction ``p`` scales both QBER and ``I(A:E)`` by ``p`` because Eve knows which pulses
she attacked):

==========================  =====================  =================================
attack                      QBER                   I(A:E) per sifted bit
==========================  =====================  =================================
Z/X intercept-resend        1/4                    1/2
Breidbart intercept-resend  1/4                    1 − h(sin²(π/8)) ≈ 0.399
universal cloner            1/6                    1 − h(1/6) ≈ 0.350 (clone measured)
phase-covariant cloner      1/2 − 1/√8 ≈ 0.146      1 − h(1/2 − 1/√8) ≈ 0.399
==========================  =====================  =================================

**Optimal individual attack** (Fuchs, Gisin, Griffiths, Niu & Peres 1997, eq. 65, in
bits): for disturbance ``D`` equal in both bases,

    I(A:E) ≤ 1 − h(1/2 + √(D(1 − D))),

which equals ``I(A:B) = 1 − h(D)`` at ``D = 1/2 − 1/(2√2) ≈ 0.146`` (their eq. 76), the
phase-covariant cloner's point.

References
----------
C. A. Fuchs, N. Gisin, R. B. Griffiths, C.-S. Niu & A. Peres, "Optimal eavesdropping in
quantum cryptography. I. Information bound and optimal strategy", Phys. Rev. A 56
(1997), 1163–1172, doi:10.1103/PhysRevA.56.1163, arXiv:quant-ph/9701039, eqs. 65, 74–76.
C. H. Bennett, F. Bessette, G. Brassard, L. Salvail & J. Smolin, J. Cryptology 5
(1992), 3–28 (Breidbart basis).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from qcrypto.common.entropy import binary_entropy, empirical_mutual_information
from qcrypto.qkd.bb84 import BB84Result

__all__ = [
    "AttackPoint",
    "breidbart_theory",
    "eve_information",
    "fuchs_bound",
    "fuchs_threshold",
    "intercept_resend_theory",
]


def fuchs_bound(disturbance: float | np.ndarray) -> float | np.ndarray:
    """Return ``1 − h(1/2 + √(D(1 − D)))``, the optimal individual-attack ``I(A:E)``.

    References
    ----------
    Fuchs et al. (1997), eq. 65 (converted from nats to bits).
    """
    d = np.asarray(disturbance, dtype=np.float64)
    if np.any((d < 0) | (d > 0.5)):
        msg = "disturbance must lie in [0, 1/2]"
        raise ValueError(msg)
    p = np.clip(0.5 + np.sqrt(d * (1 - d)), 0.0, 1.0)
    out = 1.0 - binary_entropy(p)
    return float(out) if np.ndim(out) == 0 else out


def fuchs_threshold() -> float:
    """Return ``D = 1/2 − 1/(2√2)``, where ``I(A:B) = I(A:E)`` for the optimal attack.

    References
    ----------
    Fuchs et al. (1997), eqs. 75–76.
    """
    return 0.5 - 1 / (2 * math.sqrt(2))


class AttackPoint(NamedTuple):
    """QBER and ``I(A:E)`` per sifted bit for a full-strength attack."""

    qber: float
    information: float


def intercept_resend_theory() -> AttackPoint:
    """Return ``(1/4, 1/2)`` for full Z/X intercept-resend.

    References
    ----------
    Bennett et al. (1992) ("a posteriori information … ½ bit").
    """
    return AttackPoint(0.25, 0.5)


def breidbart_theory() -> AttackPoint:
    """Return ``(1/4, 1 − h(sin²(π/8)))`` for full Breidbart intercept-resend.

    References
    ----------
    Bennett et al. (1992) (Eve's error ``(2 − √2)/4``; ≈ 0.399 bit).
    """
    return AttackPoint(0.25, 1.0 - float(binary_entropy(math.sin(math.pi / 8) ** 2)))


def eve_information(run: BB84Result) -> float:
    """Estimate ``I(A:E)`` per sifted bit from a run's Eve record (see module docstring)."""
    rec = run.eve_record
    if not rec:
        return 0.0
    s = run.sifted
    if s.size == 0:
        msg = "no sifted bits"
        raise ValueError(msg)
    attacked = rec["attacked"][s].astype(np.int64)
    symbol = attacked * (1 + rec["eve_bits"][s].astype(np.int64))
    if "eve_bases" in rec:
        match = (rec["eve_bases"][s] == run.alice_bases[s]).astype(np.int64)
        symbol = symbol + 3 * attacked * match
    return empirical_mutual_information(run.alice_bits[s].astype(np.int64), symbol)
