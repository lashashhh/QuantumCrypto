"""Asymptotic cost formulas for classical factoring, in log space.

``L``-notation: ``L_N[α, c] = exp((c + o(1))·(ln N)^α·(ln ln N)^{1−α})``. It
interpolates between polynomial (``α = 0``) and exponential (``α = 1``) cost in
``ln N``. The general number field sieve (GNFS) heuristically runs in
``L_N[1/3, (64/9)^{1/3}]`` with ``(64/9)^{1/3} ≈ 1.923``.

Everything is returned as ``log10`` so that 2048-bit values do not overflow a
float. The ``o(1)`` term is dropped, so these are *shapes*, meaningful only up
to a constant factor that must be fixed by an anchor (see experiment E2).

References
----------
R. Crandall & C. Pomerance, *Prime Numbers: A Computational Perspective*,
2nd ed., Springer (2005) (L-notation; number field sieve complexity).
The constant (64/9)^{1/3} is cross-checked in PROGRESS_REPORT.md (citation table).
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["GNFS_C", "log10_l_notation"]

#: GNFS constant ``c = (64/9)^{1/3} ≈ 1.923``.
GNFS_C = (64 / 9) ** (1 / 3)


def log10_l_notation(bits: ArrayLike, alpha: float, c: float) -> NDArray[np.float64]:
    """Return ``log10 L_N[α, c] = c·(ln N)^α·(ln ln N)^{1−α} / ln 10`` for ``N = 2^bits``.

    Parameters
    ----------
    bits
        Bit size(s) of ``N`` (``> 1`` so that ``ln ln N`` is defined and positive).
    alpha
        Exponent ``α ∈ [0, 1]``.
    c
        Constant ``c > 0``.

    Returns
    -------
    numpy.ndarray
        ``log10`` of the L-value (``o(1)`` dropped).

    References
    ----------
    Crandall & Pomerance (2005) (L-notation).
    """
    ln_n = np.asarray(bits, dtype=np.float64) * math.log(2)
    return c * ln_n**alpha * np.log(ln_n) ** (1 - alpha) / math.log(10)
