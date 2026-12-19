"""Entropies and mutual information (in bits).

These quantities appear throughout the key-rate formulas of Part B:

* the binary entropy ``h(p) = −p log2 p − (1−p) log2(1−p)`` gives the
  error-correction cost per bit at QBER ``p`` and, in the Shor–Preskill rate
  ``r = 1 − 2 h(Q)``, also the privacy-amplification cost;
* the mutual information ``I(A:E)`` measures what an eavesdropper learns.

The convention ``0 · log 0 = 0`` (the limit as ``p → 0``) is used throughout.

References
----------
T. M. Cover & J. A. Thomas, *Elements of Information Theory*, 2nd ed., Wiley
(2006), Ch. 2 (entropy, mutual information; §2.4) and Ch. 7 (binary symmetric
channel).
T. Vidick & S. Wehner, *Introduction to Quantum Cryptography*, CUP (2023),
chapter on quantifying information.
"""

from __future__ import annotations

from typing import overload

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import xlogy

__all__ = [
    "binary_entropy",
    "binary_entropy_inverse",
    "bsc_mutual_information",
    "empirical_mutual_information",
    "mutual_information",
    "shannon_entropy",
]

_LN2 = np.log(2.0)
_PROB_TOL = 1e-9  # tolerance when checking that probabilities sum to one


@overload
def binary_entropy(p: float) -> float: ...
@overload
def binary_entropy(p: NDArray[np.floating]) -> NDArray[np.float64]: ...
def binary_entropy(p: float | NDArray[np.floating]) -> float | NDArray[np.float64]:
    """Return the binary entropy ``h(p) = −p log2 p − (1−p) log2(1−p)``.

    ``h`` is symmetric about 1/2, concave, ``h(0) = h(1) = 0`` and
    ``h(1/2) = 1``. Vectorised: an array input gives an array output.

    Parameters
    ----------
    p
        Probability (or array of probabilities) in ``[0, 1]``.

    Returns
    -------
    float or numpy.ndarray
        Entropy in bits, with the same shape as ``p``.

    References
    ----------
    Cover & Thomas (2006), Ch. 2.
    """
    arr = np.asarray(p, dtype=np.float64)
    if np.any((arr < 0.0) | (arr > 1.0)) or np.any(np.isnan(arr)):
        raise ValueError("binary entropy requires probabilities in [0, 1]")
    # xlogy(x, y) = x·ln(y) with the convention 0·ln(0) = 0.
    h = -(xlogy(arr, arr) + xlogy(1.0 - arr, 1.0 - arr)) / _LN2
    return float(h) if h.ndim == 0 else h


def binary_entropy_inverse(y: float) -> float:
    """Return the unique ``p`` in ``[0, 1/2]`` with ``h(p) = y``.

    ``h`` is strictly increasing on ``[0, 1/2]``, so the inverse exists there;
    it is found with Brent's root-finding method to machine precision. Useful
    for questions like "at which QBER does error correction cost ``y`` bits per
    bit?".

    Parameters
    ----------
    y
        Entropy value in ``[0, 1]``.

    Returns
    -------
    float
    """
    if not 0.0 <= y <= 1.0:
        raise ValueError("binary entropy values lie in [0, 1]")
    if y == 0.0:
        return 0.0
    if y == 1.0:
        return 0.5
    return float(brentq(lambda q: binary_entropy(q) - y, 0.0, 0.5, xtol=1e-15))


def _as_distribution(probs: ArrayLike) -> NDArray[np.float64]:
    """Validate that ``probs`` is a probability distribution (any shape)."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("empty distribution")
    if np.any(arr < 0.0):
        raise ValueError("probabilities must be non-negative")
    if abs(arr.sum() - 1.0) > _PROB_TOL:
        raise ValueError(f"probabilities must sum to 1 (sum = {arr.sum()!r})")
    return arr


def shannon_entropy(probs: ArrayLike) -> float:
    """Return the Shannon entropy ``H(X) = −Σ p(x) log2 p(x)`` in bits.

    Parameters
    ----------
    probs
        Probability distribution of any shape (a joint distribution is fine:
        its entropy is the joint entropy). Must be non-negative and sum to 1.

    Returns
    -------
    float

    References
    ----------
    Cover & Thomas (2006), Ch. 2.
    """
    p = _as_distribution(probs)
    return float(-xlogy(p, p).sum() / _LN2)


def mutual_information(joint: ArrayLike) -> float:
    """Return ``I(X:Y) = H(X) + H(Y) − H(X,Y)`` from a joint distribution.

    Parameters
    ----------
    joint
        2-D array with ``joint[x, y] = P(X = x, Y = y)``.

    Returns
    -------
    float
        Mutual information in bits; clipped at 0 to remove round-off of order
        1e-16 (the exact value is never negative).

    References
    ----------
    Cover & Thomas (2006), §2.4.
    """
    pxy = _as_distribution(joint)
    if pxy.ndim != 2:
        raise ValueError("joint distribution must be a 2-D array")
    h_x = shannon_entropy(pxy.sum(axis=1))
    h_y = shannon_entropy(pxy.sum(axis=0))
    return max(0.0, h_x + h_y - shannon_entropy(pxy))


def bsc_mutual_information(q: float) -> float:
    """Return ``I(X:Y) = 1 − h(q)`` for a uniform bit sent through a BSC(q).

    In a binary symmetric channel each bit is flipped independently with
    probability ``q``. For uniform input this is the channel capacity. It is the
    information Bob has about Alice's sifted key at QBER ``q``, and the
    information an eavesdropper has when her guesses err with probability ``q``.

    References
    ----------
    Cover & Thomas (2006), Ch. 7 (binary symmetric channel).
    """
    return 1.0 - binary_entropy(q)


def empirical_mutual_information(x: ArrayLike, y: ArrayLike) -> float:
    """Estimate ``I(X:Y)`` from paired samples by the plug-in estimator.

    Builds the empirical joint distribution of ``(x_i, y_i)`` and applies
    :func:`mutual_information`. The plug-in estimator is consistent but biased
    upwards by roughly ``(|X|−1)(|Y|−1) / (2 n ln 2)`` bits (Miller–Madow
    correction); for binary data and ``n ≥ 10^4`` this is below 10^-4 bits.

    Parameters
    ----------
    x, y
        Equal-length 1-D arrays of non-negative integer symbols (e.g. Alice's
        key bits and Eve's guesses).

    Returns
    -------
    float
        Estimated mutual information in bits.
    """
    a = np.asarray(x)
    b = np.asarray(y)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("x and y must be 1-D arrays of the same length")
    if a.size == 0:
        raise ValueError("need at least one sample")
    if not (np.issubdtype(a.dtype, np.integer) or a.dtype == bool):
        raise ValueError("samples must be integer symbols")
    if a.min() < 0 or b.min() < 0:
        raise ValueError("symbols must be non-negative")
    a = a.astype(np.int64)
    b = b.astype(np.int64)
    counts = np.zeros((a.max() + 1, b.max() + 1), dtype=np.float64)
    np.add.at(counts, (a, b), 1.0)
    return mutual_information(counts / a.size)
