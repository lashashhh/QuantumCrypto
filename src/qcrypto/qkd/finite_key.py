"""Finite-key BB84: the key length of Tomamichel, Lim, Gisin & Renner (TLGR 2012).

**Protocol** (TLGR Table I). Alice and Bob pick basis X with probability ``p_x`` and Z
with ``p_z = 1 − p_x``; they keep sending until ``n`` sifted X bits (the raw key) and
``k`` sifted Z bits (for parameter estimation) are collected. The Z error rate ``δ``
is measured and the protocol aborts if ``δ > Q_tol``. Error correction leaks
``leak_EC`` bits, a hash of ``log2(1/ε_cor)`` bits checks it, and privacy amplification
extracts ``ℓ`` bits.

**Key length** (TLGR eq. 2). The protocol is ``ε_sec``-secret and ``ε_cor``-correct if

    ℓ ≤ n·[q − h(Q_tol + μ)] − leak_EC − log2(2/(ε_sec²·ε_cor)),
    μ = √( (n + k)/(n·k) · (k + 1)/k · ln(4/ε_sec) ),

with ``q = 1`` for ideal qubits in mutually unbiased bases. ``μ`` is the statistical
correction for estimating the X error rate from ``k`` Z bits.

**Rate.** ``p_x = 1/(1 + √(k/n))`` minimises the expected number of exchanged signals
``M(n, k)``; to first order ``M = n/p_x² = k/p_z²`` (both bases fill up together). The
expected rate per detected signal is ``r = (1 − ε_rob)·ℓ/M(n, k)`` (TLGR eq. 3), where the
robustness ``ε_rob`` is the probability that an honest run aborts. For a depolarizing
channel with error rate ``Q``, ``k·δ ~ Binomial(k, Q)``, so
``ε_rob = P[Binomial(k, Q) > k·Q_tol]``; :func:`robustness` also offers Hoeffding's
bound ``exp(−2k(Q_tol − Q)²)``. As ``n → ∞`` the rate tends to ``1 − h(Q) − f·h(Q)``
(``1 − 2h(Q)`` for ``f = 1``), the efficient-BB84 asymptote (TLGR, Discussion).

TLGR's numerics use ``leak_EC = ξ·n·h(Q_tol)`` with ``ξ = 1.1`` and maximise ``r`` over
``k`` and ``Q_tol`` at a fixed security rate ``ε/ℓ = 10⁻¹⁴`` (``ε = ε_sec + ε_cor``);
they bound ``ε_rob`` by an unspecified quantity that "decays exponentially in
``Q_tol − Q``". :func:`optimize_security_rate` follows that recipe. The published
Table II rates lie between the rates found with the exact binomial robustness
(higher) and with Hoeffding's bound (lower); see the tests.

**Lossy channel.** With a single-photon source over a channel of yield ``Y1`` and
error rate ``e1`` (:func:`single_photon_finite_rate`), a fraction ``Y1`` of pulses is
detected, so the key per *pulse* is ``Y1·r``.

References
----------
M. Tomamichel, C. C. W. Lim, N. Gisin & R. Renner, "Tight finite-key analysis for
quantum cryptography", Nat. Commun. 3 (2012), 634, doi:10.1038/ncomms1631,
arXiv:1103.4130 (Table I protocol, eq. 2 key length, eq. 3 rate, Table II).
W. Hoeffding, "Probability inequalities for sums of bounded random variables",
J. Amer. Statist. Assoc. 58 (1963), 13–30 (the tail bound).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import binom

from qcrypto.common.entropy import binary_entropy
from qcrypto.qkd.channel import Channel
from qcrypto.qkd.keyrate import E0

__all__ = [
    "TLGR_TABLE_II",
    "TLGR_XI",
    "FiniteKeyResult",
    "asymptotic_rate",
    "basis_probability_x",
    "expected_signals",
    "key_length",
    "optimize_finite_key",
    "optimize_security_rate",
    "robustness",
    "single_photon_finite_rate",
    "statistical_correction",
]

#: Error-correction leakage factor used in TLGR's numerics (``leak_EC = ξ·n·h(Q_tol)``).
TLGR_XI = 1.1

#: TLGR Table II (``ε/ℓ = 10⁻¹⁴``): (n, Q) -> (r, r_rel, p_z, Q_tol, ε_rob), fractions.
TLGR_TABLE_II: dict[tuple[int, float], tuple[float, float, float, float, float]] = {
    (10**4, 0.010): (0.117, 0.140, 0.382, 0.0248, 0.023),
    (10**4, 0.025): (0.068, 0.104, 0.430, 0.0378, 0.030),
    (10**5, 0.010): (0.304, 0.364, 0.220, 0.0214, 0.008),
    (10**5, 0.025): (0.215, 0.326, 0.233, 0.0358, 0.010),
    (10**6, 0.010): (0.478, 0.571, 0.125, 0.0173, 0.006),
    (10**6, 0.025): (0.357, 0.539, 0.137, 0.0321, 0.007),
}

RobustnessBound = Literal["binomial", "hoeffding"]


def _h(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Binary entropy with ``h = 1`` for arguments ``≥ 1/2``."""
    return np.where(p >= 0.5, 1.0, binary_entropy(np.clip(p, 0.0, 0.5)))


def statistical_correction(n: ArrayLike, k: ArrayLike, eps_sec: float) -> NDArray[np.float64]:
    """Return ``μ = √((n + k)/(n·k) · (k + 1)/k · ln(4/ε_sec))`` (TLGR eq. 2)."""
    n_a, k_a = np.asarray(n, dtype=np.float64), np.asarray(k, dtype=np.float64)
    return np.sqrt((n_a + k_a) / (n_a * k_a) * (k_a + 1) / k_a * math.log(4 / eps_sec))


def key_length(
    n: ArrayLike,
    k: ArrayLike,
    q_tol: ArrayLike,
    eps_sec: float,
    eps_cor: float,
    f: float = TLGR_XI,
    q: float = 1.0,
) -> NDArray[np.float64]:
    """Return the TLGR eq. 2 key length ``ℓ`` (signed; negative means no key).

    ``ℓ = n·[q − h(Q_tol + μ)] − f·n·h(Q_tol) − log2(2/(ε_sec²·ε_cor))``, with the
    leakage modelled as ``leak_EC = f·n·h(Q_tol)`` as in TLGR's numerics.

    References
    ----------
    Tomamichel, Lim, Gisin & Renner (2012), eq. 2 and Discussion.
    """
    n_a = np.asarray(n, dtype=np.float64)
    tol = np.asarray(q_tol, dtype=np.float64)
    mu = statistical_correction(n_a, k, eps_sec)
    hash_cost = math.log2(2.0) - 2 * math.log2(eps_sec) - math.log2(eps_cor)
    return n_a * (q - _h(tol + mu)) - f * n_a * _h(tol) - hash_cost


def basis_probability_x(n: ArrayLike, k: ArrayLike) -> NDArray[np.float64]:
    """Return TLGR's ``p_x = 1/(1 + √(k/n))``, which minimises the signals needed."""
    return 1.0 / (1.0 + np.sqrt(np.asarray(k, dtype=np.float64) / np.asarray(n)))


def expected_signals(n: ArrayLike, k: ArrayLike) -> NDArray[np.float64]:
    """Return ``M(n, k) ≈ n/p_x² = (√n + √k)²`` detected signals to collect ``n`` and ``k``.

    With ``p_x = 1/(1 + √(k/n))`` both bases fill at the same rate, so to first order
    ``M = n/p_x² = k/p_z²``. Fluctuations of the stopping time are neglected.
    """
    return (np.sqrt(np.asarray(n, dtype=np.float64)) + np.sqrt(np.asarray(k))) ** 2


def robustness(
    k: ArrayLike, qber: float, q_tol: ArrayLike, bound: RobustnessBound = "binomial"
) -> NDArray[np.float64]:
    """Return ``ε_rob``, the probability that an honest run aborts (``δ > Q_tol``).

    ``"binomial"``: exact ``P[Binomial(k, Q) > k·Q_tol]`` for independent errors with
    rate ``Q``. ``"hoeffding"``: ``exp(−2k·(Q_tol − Q)²)`` for ``Q_tol > Q`` (Hoeffding
    1963), an upper bound on the former.
    """
    k_a = np.asarray(k, dtype=np.float64)
    tol = np.asarray(q_tol, dtype=np.float64)
    if bound == "binomial":
        return binom.sf(np.floor(k_a * tol + 1e-9), np.round(k_a), qber)
    if bound == "hoeffding":
        gap = np.maximum(tol - qber, 0.0)
        return np.exp(-2.0 * k_a * gap**2)
    raise ValueError(f"unknown robustness bound {bound!r}")


def asymptotic_rate(qber: float, f: float = 1.0) -> float:
    """Return ``1 − h(Q) − f·h(Q)`` per detected signal (efficient BB84, ``n → ∞``)."""
    return float(1.0 - (1.0 + f) * _h(np.asarray(qber)))


@dataclass(frozen=True)
class FiniteKeyResult:
    """Optimised TLGR protocol parameters and the resulting rate.

    ``rate`` is secret bits per detected signal, ``(1 − ε_rob)·ℓ/M``; it is 0 when no
    positive key length exists.
    """

    n: float
    k: float
    q_tol: float
    p_x: float
    key_length: float
    robustness: float
    signals: float
    rate: float
    eps_sec: float
    eps_cor: float

    @property
    def p_z(self) -> float:
        """Probability of the parameter-estimation basis."""
        return 1.0 - self.p_x


def _rate_grid(
    n: float,
    qber: float,
    ratios: NDArray[np.float64],
    gaps: NDArray[np.float64],
    eps_sec: float,
    eps_cor: float,
    f: float,
    q: float,
    bound: RobustnessBound,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    k = np.maximum(np.round(n * ratios), 1.0)[:, None]
    tol = qber + gaps[None, :]
    ell = key_length(n, k, tol, eps_sec, eps_cor, f, q)
    rate = (1 - robustness(k, qber, tol, bound)) * ell / expected_signals(n, k)
    return np.where(ell > 0, rate, 0.0), k, tol


def optimize_finite_key(
    n: float,
    qber: float,
    eps_sec: float = 1e-10,
    eps_cor: float = 1e-10,
    f: float = TLGR_XI,
    q: float = 1.0,
    bound: RobustnessBound = "binomial",
) -> FiniteKeyResult:
    """Maximise ``r = (1 − ε_rob)·ℓ/M`` over ``k`` and ``Q_tol`` for fixed ``n``, ``Q``, ``ε``.

    Two-stage grid search: ``k/n`` log-spaced in ``[10⁻⁶, 2]`` and ``Q_tol − Q``
    log-spaced in ``[10⁻⁶, 0.2]`` (plus ``Q_tol = Q``), then a finer grid around the
    best cell. The grid resolution (about 1 % in ``k`` and ``Q_tol − Q`` after
    refinement) limits the optimum's precision, not the rate's correctness.

    References
    ----------
    Tomamichel, Lim, Gisin & Renner (2012), eqs. 2–3.
    """
    ratios = np.logspace(-6, math.log10(2.0), 121)
    gaps = np.concatenate(([0.0], np.logspace(-6, math.log10(0.2), 161)))
    rate, _, _ = _rate_grid(n, qber, ratios, gaps, eps_sec, eps_cor, f, q, bound)
    i, j = np.unravel_index(int(np.argmax(rate)), rate.shape)
    lo_r, hi_r = ratios[max(i - 1, 0)], ratios[min(i + 1, len(ratios) - 1)]
    lo_g, hi_g = gaps[max(j - 1, 0)], gaps[min(j + 1, len(gaps) - 1)]
    ratios = np.geomspace(lo_r, hi_r, 81)
    gaps = np.linspace(lo_g, hi_g, 81)
    rate, k, tol = _rate_grid(n, qber, ratios, gaps, eps_sec, eps_cor, f, q, bound)
    i, j = np.unravel_index(int(np.argmax(rate)), rate.shape)
    k_best, tol_best = float(k[i, 0]), float(tol[0, j])
    ell = float(key_length(n, k_best, tol_best, eps_sec, eps_cor, f, q))
    return FiniteKeyResult(
        n=float(n),
        k=k_best,
        q_tol=tol_best,
        p_x=float(basis_probability_x(n, k_best)),
        key_length=ell,
        robustness=float(robustness(k_best, qber, tol_best, bound)),
        signals=float(expected_signals(n, k_best)),
        rate=float(rate[i, j]),
        eps_sec=eps_sec,
        eps_cor=eps_cor,
    )


def optimize_security_rate(
    n: float,
    qber: float,
    eps_per_bit: float = 1e-14,
    f: float = TLGR_XI,
    bound: RobustnessBound = "binomial",
    cor_fractions: tuple[float, ...] = (0.5, 0.1, 0.01, 0.001),
) -> FiniteKeyResult:
    """TLGR's Table II setting: maximise the rate at fixed ``ε/ℓ`` (``ε = ε_sec + ε_cor``).

    ``ε`` depends on ``ℓ``, so iterate ``ε ← eps_per_bit·ℓ`` to a fixed point (the
    dependence is logarithmic; five passes suffice), trying several splits
    ``ε_cor = c·ε`` and keeping the best.

    References
    ----------
    Tomamichel, Lim, Gisin & Renner (2012), Discussion and Table II.
    """
    best: FiniteKeyResult | None = None
    for c in cor_fractions:
        ell = 0.3 * n
        res = None
        for _ in range(5):
            eps = eps_per_bit * max(ell, 1.0)
            res = optimize_finite_key(n, qber, (1 - c) * eps, c * eps, f, 1.0, bound)
            ell = res.key_length
        assert res is not None
        if best is None or res.rate > best.rate:
            best = res
    assert best is not None
    return best


def single_photon_finite_rate(
    channel: Channel,
    n: float,
    eps_sec: float = 1e-10,
    eps_cor: float = 1e-10,
    f: float = TLGR_XI,
    bound: RobustnessBound = "binomial",
) -> tuple[float, FiniteKeyResult]:
    """Return (secret bits per pulse, optimised protocol) for a single-photon source.

    Detected fraction ``Y1 = Y0 + η − η·Y0`` and error rate
    ``e1 = (e0·Y0 + e_det·η·(1 − Y0))/Y1`` (dark count and signal click are
    independent; with ``Y0·η → 0`` these are the LMC 2005 expressions used in
    :mod:`qcrypto.qkd.keyrate`). The rate per pulse is ``Y1·r``.

    References
    ----------
    Tomamichel, Lim, Gisin & Renner (2012); Lo, Ma & Chen (2005), eqs. 6–8.
    """
    eta, y0 = channel.transmittance, channel.y0
    y1 = y0 + eta - eta * y0
    e1 = (E0 * y0 + channel.e_det * eta * (1 - y0)) / y1
    res = optimize_finite_key(n, e1, eps_sec, eps_cor, f, 1.0, bound)
    return y1 * res.rate, res
