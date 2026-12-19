"""Basis sifting: keep the detected pulses where Alice's and Bob's bases agree.

Bob announces which pulses he detected and in which basis; Alice announces which
bases matched. Bits from mismatched bases are uncorrelated (probability 1/2 each)
and are discarded. With uniform basis choices about half of the detected pulses
survive; with biased choices ``P(Z) = p_A, p_B`` the expected fraction is
``p_A·p_B + (1 − p_A)(1 − p_B)``.

References
----------
C. H. Bennett & G. Brassard, Theor. Comput. Sci. 560 (2014), 7–11 (BB84, reprint
of the 1984 paper); H.-K. Lo, H. F. Chau & M. Ardehali, J. Cryptology 18 (2005),
133–165 (biased basis choice).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["expected_sift_fraction", "sift"]


def sift(alice_bases: ArrayLike, bob_bases: ArrayLike, detected: ArrayLike) -> NDArray[np.int64]:
    """Return the indices of detected pulses measured in Alice's basis.

    Parameters
    ----------
    alice_bases, bob_bases
        Basis labels per pulse.
    detected
        Whether Bob registered a click.

    Returns
    -------
    numpy.ndarray
        Sorted pulse indices of the sifted key.

    References
    ----------
    Bennett & Brassard (1984/2014).
    """
    a, b, d = np.asarray(alice_bases), np.asarray(bob_bases), np.asarray(detected, dtype=bool)
    if not a.shape == b.shape == d.shape:
        msg = "alice_bases, bob_bases and detected must have the same shape"
        raise ValueError(msg)
    return np.flatnonzero(d & (a == b))


def expected_sift_fraction(p_z_alice: float, p_z_bob: float) -> float:
    """Return ``p_A·p_B + (1 − p_A)(1 − p_B)``, the probability that the bases match.

    References
    ----------
    Lo, Chau & Ardehali (2005).
    """
    for p in (p_z_alice, p_z_bob):
        if not 0.0 <= p <= 1.0:
            msg = f"basis probabilities must lie in [0, 1], got {p}"
            raise ValueError(msg)
    return p_z_alice * p_z_bob + (1 - p_z_alice) * (1 - p_z_bob)
