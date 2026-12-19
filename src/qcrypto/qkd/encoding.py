"""BB84 states and measurement probabilities (Born rule), vectorised.

All BB84 states are real qubit states on the x–z great circle of the Bloch
sphere. A polarisation state is stored as one angle ``θ``:

    |ψ(θ)⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩,  Bloch vector (sin θ, 0, cos θ).

Alice encodes bit ``b`` in basis ``β`` (``Z = 0``, ``X = 1``) as
``θ = π·b + (π/2)·β``: ``|0⟩`` (θ = 0), ``|1⟩`` (π), ``|+⟩`` (π/2), ``|−⟩`` (3π/2).
Measuring in basis ``β`` (Bloch axis at angle ``φ_β = (π/2)·β``) gives outcome 0
with the Born probability

    P(0 | θ, β) = |⟨ψ(φ_β)|ψ(θ)⟩|² = (1 + cos(θ − φ_β)) / 2.

Detector misalignment ``e_det`` sends a detected photon to the wrong detector of
the chosen basis with probability ``e_det``, which shrinks the Bloch vector:

    P(0 | θ, β, e_det) = 1/2 + (1 − 2·e_det)·cos(θ − φ_β) / 2.

For an encoded state measured in its own basis this is ``1 − e_det``; in the other
basis it is ``1/2`` whatever ``e_det`` is.
Angles other than the four BB84 states (e.g. Eve's Breidbart basis, Phase 9) use the
same formulas.

References
----------
C. H. Bennett & G. Brassard, "Quantum cryptography: Public key distribution and
coin tossing", Proc. IEEE Int. Conf. Computers, Systems and Signal Processing,
Bangalore (1984); reprinted in Theor. Comput. Sci. 560 (2014), 7–11,
doi:10.1016/j.tcs.2014.05.025.
M. A. Nielsen & I. L. Chuang, *Quantum Computation and Quantum Information*,
CUP (2010), Ch. 1 and 12 (Bloch sphere, Born rule, BB84).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["X", "Z", "basis_angle", "prob_zero", "state_angle"]

#: Basis labels (stored in ``uint8`` arrays).
Z = 0
X = 1


def basis_angle(bases: ArrayLike) -> NDArray[np.float64]:
    """Return the Bloch angle ``φ_β = (π/2)·β`` of measurement basis ``β``.

    Parameters
    ----------
    bases
        Basis labels, 0 (Z) or 1 (X).

    Returns
    -------
    numpy.ndarray
        Angles in radians.

    References
    ----------
    Bennett & Brassard (1984/2014).
    """
    return (np.pi / 2) * np.asarray(bases, dtype=np.float64)


def state_angle(bits: ArrayLike, bases: ArrayLike) -> NDArray[np.float64]:
    """Return ``θ = π·b + (π/2)·β``, the BB84 state encoding bit ``b`` in basis ``β``.

    Parameters
    ----------
    bits
        Bit values, 0 or 1.
    bases
        Basis labels, 0 (Z) or 1 (X).

    Returns
    -------
    numpy.ndarray
        Angles in radians (``|0⟩, |1⟩, |+⟩, |−⟩`` → ``0, π, π/2, 3π/2``).

    References
    ----------
    Bennett & Brassard (1984/2014).
    """
    return np.pi * np.asarray(bits, dtype=np.float64) + basis_angle(bases)


def prob_zero(theta: ArrayLike, bases: ArrayLike, e_det: float = 0.0) -> NDArray[np.float64]:
    """Return ``P(0) = 1/2 + (1 − 2e_det)·cos(θ − φ_β)/2`` for a measurement in basis ``β``.

    Parameters
    ----------
    theta
        State angle(s) on the x–z circle.
    bases
        Measurement basis label(s).
    e_det
        Misalignment probability in ``[0, 1/2]``.

    Returns
    -------
    numpy.ndarray
        Probability of outcome 0, in ``[0, 1]``.

    References
    ----------
    Nielsen & Chuang (2010), Ch. 1 (Born rule); misalignment model as in
    Lo, Ma & Chen, PRL 94 (2005) 230504 (``e_detector``).
    """
    if not 0.0 <= e_det <= 0.5:
        msg = f"e_det must lie in [0, 1/2], got {e_det}"
        raise ValueError(msg)
    c = np.cos(np.asarray(theta, dtype=np.float64) - basis_angle(bases))
    return np.clip(0.5 + (1 - 2 * e_det) * c / 2, 0.0, 1.0)
