"""Wiener's attack: recover a small private exponent from ``(N, e)`` alone.

**Theorem (Wiener 1990).** Let ``N = pq`` with ``q < p < 2q`` and let
``d < N^{1/4}/3``. Given ``(N, e)`` with ``ed ≡ 1 (mod φ(N))``, ``d`` can be
computed in time polynomial in ``log N``.

**Why.** Write ``ed − kφ(N) = 1``. Since ``N − φ(N) = p + q − 1 < 3√N``,

    |e/N − k/d| = |ed − kN| / (dN) = |1 − k(N − φ(N))| / (dN) < 3k√N / (dN) = 3k / (d√N).

``k < d`` (because ``e < φ(N)``), so this is below ``3 / √N``, and
``d < N^{1/4}/3`` gives ``3/√N < 1/(3d²)``, which is less than ``1/(2d²)``.
By **Legendre's theorem**
(``|x − a/b| < 1/(2b²)`` ⇒ ``a/b`` is a convergent of ``x``), ``k/d`` is one of
the ``O(log N)`` convergents of ``e/N``. For each convergent ``k/d`` the
candidate ``φ = (ed − 1)/k`` is tested: ``p`` and ``q`` must then be the
integer roots of ``x² − (N − φ + 1)x + N = 0``.

References
----------
M. J. Wiener, "Cryptanalysis of short RSA secret exponents", IEEE Trans. Inf.
Theory 36 (1990), 553–558. D. Boneh, "Twenty years of attacks on the RSA cryptosystem",
Notices AMS 46 (1999), §3, Theorem 2 (the proof followed here).
Hardy & Wright (2008), chapter on continued fractions (Legendre's criterion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from qcrypto.classical.numtheory import continued_fraction, convergents

__all__ = ["WienerResult", "wiener"]


@dataclass(frozen=True)
class WienerResult:
    """Outcome of Wiener's attack.

    ``d``, ``p``, ``q`` are ``None`` on failure. ``convergents_tried`` is the
    number of convergents of ``e/N`` examined (the attack's operation count).
    """

    d: int | None
    p: int | None
    q: int | None
    convergents_tried: int

    @property
    def success(self) -> bool:
        """Whether the private exponent was recovered."""
        return self.d is not None


def wiener(e: int, n: int) -> WienerResult:
    """Run Wiener's continued-fraction attack on the public key ``(n, e)``.

    Parameters
    ----------
    e
        Public exponent.
    n
        Modulus ``n = pq``.

    Returns
    -------
    WienerResult
        On success: ``d`` and the factors ``p > q``. On failure (``d`` too
        large) all three are ``None``.
    """
    if n < 6 or not 1 < e < n:
        raise ValueError("need n >= 6 and 1 < e < n")
    tried = 0
    for k, d in convergents(continued_fraction(e, n)):
        tried += 1
        if k == 0 or (e * d - 1) % k != 0:
            continue  # φ = (ed − 1)/k must be an integer
        phi = (e * d - 1) // k
        s = n - phi + 1  # = p + q if the guess is right
        disc = s * s - 4 * n  # = (p − q)²
        if disc < 0:
            continue
        t = math.isqrt(disc)
        if t * t != disc or (s + t) % 2:
            continue
        p, q = (s + t) // 2, (s - t) // 2
        if q > 1 and p * q == n:
            return WienerResult(d, p, q, tried)
    return WienerResult(None, None, None, tried)
