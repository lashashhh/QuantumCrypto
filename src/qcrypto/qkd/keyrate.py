"""Asymptotic BB84 key rates: Shor–Preskill, GLLP, and decoy states (infinite, Vacuum+Weak).

Notation (Lo, Ma & Chen 2005; Ma, Qi, Zhao & Lo 2005): ``η`` is the overall
transmittance (fibre × Bob, :attr:`Channel.transmittance`), ``Y0`` the vacuum yield,
``e_det`` the misalignment error, ``e0 = 1/2`` the error rate of background clicks,
``f ≥ 1`` the error-correction inefficiency and ``q`` the sifting factor (``1/2`` for
symmetric BB84). All rates are secret bits **per pulse**. Rate functions return the
signed value of the bound: a negative value means no key can be distilled, and the
zero crossing is the maximal distance.

**Channel model** (LMC eqs. 2–8; Ma et al. eqs. 6–11, neglecting the ``Y0·η`` cross terms):

    Yₙ = Y0 + 1 − (1 − η)ⁿ,  eₙ = (e0·Y0 + e_det·(1 − (1 − η)ⁿ)) / Yₙ,
    Q_μ = Y0 + 1 − e^{−ημ},  E_μ·Q_μ = e0·Y0 + e_det·(1 − e^{−ημ}),
    Y1 = Y0 + η,  e1 = (e0·Y0 + e_det·η)/Y1,  Q1 = Y1·μ·e^{−μ}.

**Rates**

* Single photons (Shor & Preskill 2000, with inefficiency ``f``):
  ``R = q·Y1·[1 − f·h(e1) − h(e1)]``; per sifted bit ``r = 1 − f·h(Q) − h(Q)``, which
  vanishes at ``Q ≈ 11.0 %`` for ``f = 1``.
* Weak coherent pulses without decoys (GLLP eq. 50, as written in LMC eq. 12, with
  ``f``): every multi-photon pulse is assumed tagged,
  ``Δ = p_multi/Q_μ``, ``p_multi = 1 − (1 + μ)e^{−μ}``,
  ``R = q·Q_μ·[−f·h(E_μ) + (1 − Δ)·(1 − h(E_μ/(1 − Δ)))]``.
* Decoy states, infinitely many (LMC eq. 11): ``R = q·{−Q_μ·f·h(E_μ) + Q1·[1 − h(e1)]}``.
* Vacuum + weak decoy ``ν < μ`` (Ma et al. eqs. 34, 35, 37, 42):

      Y1ᴸ = μ/(μν − ν²)·(Q_ν e^ν − Q_μ e^μ ν²/μ² − (μ² − ν²)/μ²·Y0),
      Q1ᴸ = μ e^{−μ}·Y1ᴸ,   e1ᵁ = (E_ν Q_ν e^ν − e0·Y0)/(Y1ᴸ·ν),
      R = q·{−Q_μ·f·h(E_μ) + Q1ᴸ·[1 − h(e1ᵁ)]}.

  These take *observed* gains and error rates, so the same function serves the
  analytical curve and the simulated points.

**GYS parameters** (Gobby, Yuan & Shields 2004, as tabulated by Ma et al., Table 1):
``α = 0.21 dB/km``, ``e_det = 3.3 %``, ``Y0 = 1.7·10⁻⁶``, ``η_Bob = 0.045``; Ma et al.
use ``f = 1.22`` ("the upper bound of f(e) in secure distance for this experiment",
citing Cascade). Published checkpoints reproduced in the tests: ``μ_opt ≈ 0.54``
(f = 1) and ``0.48`` (f = 1.22) from Ma et al. eq. 12; maximal distance 142.05 km
(infinite decoys) and 140.55 km (Vacuum+Weak, μ = 0.48, ν = 0.05) from Ma et al.
Fig. 2; ``e1 = 1/4`` at about 208 km (LMC Fig. 1 caption).

References
----------
P. W. Shor & J. Preskill, PRL 85 (2000), 441–444, arXiv:quant-ph/0003004.
D. Gottesman, H.-K. Lo, N. Lütkenhaus & J. Preskill, "Security of quantum key
distribution with imperfect devices", Quantum Inf. Comput. 4(5) (2004), 325–360,
arXiv:quant-ph/0212066, Theorem 6 and eqs. 50–51.
H.-K. Lo, X. Ma & K. Chen, "Decoy state quantum key distribution", PRL 94 (2005),
230504, arXiv:quant-ph/0411004.
X. Ma, B. Qi, Y. Zhao & H.-K. Lo, "Practical decoy state for quantum key
distribution", PRA 72 (2005), 012326, arXiv:quant-ph/0503005.
C. Gobby, Z. L. Yuan & A. J. Shields, "Quantum key distribution over 122 km of
standard telecom fiber", Appl. Phys. Lett. 84 (2004), 3762–3764.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from qcrypto.common.entropy import binary_entropy
from qcrypto.qkd.bb84 import BB84Config, BB84Result, Eavesdropper, run_bb84
from qcrypto.qkd.channel import Channel
from qcrypto.qkd.source import Source, multi_photon_probability

__all__ = [
    "E0",
    "GYS_ALPHA_DB_PER_KM",
    "GYS_ETA_BOB",
    "GYS_E_DET",
    "GYS_F",
    "GYS_Y0",
    "IntensityCounts",
    "VacuumWeakBounds",
    "decoy_infinite_rate",
    "decoy_rate_from_observed",
    "gllp_rate",
    "gllp_rate_from_observed",
    "gys_channel",
    "intensity_counts",
    "max_distance",
    "optimal_mu",
    "optimal_mu_ma_eq12",
    "shor_preskill_rate",
    "shor_preskill_threshold",
    "simulate_counts",
    "single_photon_rate",
    "theory_gain_qber",
    "vacuum_weak_bounds",
    "vacuum_weak_rate",
    "vacuum_weak_rate_from_observed",
]

#: Error rate of background (dark-count) clicks.
E0 = 0.5
#: GYS experiment (Ma, Qi, Zhao & Lo 2005, Table 1).
GYS_ALPHA_DB_PER_KM = 0.21
GYS_E_DET = 0.033
GYS_Y0 = 1.7e-6
GYS_ETA_BOB = 0.045
#: Error-correction inefficiency used with GYS by Ma et al. (2005), §3.3.
GYS_F = 1.22


def _h(p: float) -> float:
    """Binary entropy with its argument clipped to ``[0, 1/2]`` (``h = 1`` beyond 1/2)."""
    return float(binary_entropy(min(max(p, 0.0), 0.5)))


def gys_channel(distance_km: float) -> Channel:
    """Return the GYS channel (Gobby, Yuan & Shields 2004) at a given fibre length.

    References
    ----------
    Ma, Qi, Zhao & Lo (2005), Table 1.
    """
    return Channel(
        distance_km=distance_km,
        alpha_db_per_km=GYS_ALPHA_DB_PER_KM,
        eta_det=GYS_ETA_BOB,
        y0=GYS_Y0,
        e_det=GYS_E_DET,
    )


def shor_preskill_rate(qber: float, f: float = 1.0) -> float:
    """Return ``r = 1 − f·h(Q) − h(Q)`` secret bits per sifted bit (signed).

    References
    ----------
    Shor & Preskill (2000) (``1 − 2h(Q)``); inefficiency ``f`` as in LMC (2005), eq. 11.
    """
    if not 0.0 <= qber <= 1.0:
        msg = f"qber must lie in [0, 1], got {qber}"
        raise ValueError(msg)
    return 1.0 - (f + 1.0) * _h(qber)


def shor_preskill_threshold(f: float = 1.0) -> float:
    """Return the QBER at which ``1 − f·h(Q) − h(Q) = 0`` (``≈ 0.110028`` for ``f = 1``).

    References
    ----------
    Shor & Preskill (2000).
    """
    if f < 0:
        msg = "f must be non-negative"
        raise ValueError(msg)
    return float(brentq(lambda q: shor_preskill_rate(q, f), 1e-12, 0.5, xtol=1e-14))


def theory_gain_qber(mu: float, channel: Channel) -> tuple[float, float]:
    """Return ``(Q_μ, E_μ)`` for intensity ``μ`` (LMC eqs. 2–3; Ma et al. eqs. 10–11).

    References
    ----------
    Ma, Qi, Zhao & Lo (2005), eqs. 10–11.
    """
    if mu < 0:
        msg = "mu must be non-negative"
        raise ValueError(msg)
    eta = channel.transmittance
    signal = 1.0 - math.exp(-eta * mu)
    gain = channel.y0 + signal
    if gain == 0:
        return 0.0, 0.0
    return gain, (E0 * channel.y0 + channel.e_det * signal) / gain


def _single_photon_yield_error(channel: Channel) -> tuple[float, float]:
    eta = channel.transmittance
    y1 = channel.y0 + eta
    if y1 == 0:
        return 0.0, 0.0
    return y1, (E0 * channel.y0 + channel.e_det * eta) / y1


def single_photon_rate(channel: Channel, f: float = 1.0, q: float = 0.5) -> float:
    """Return ``q·Y1·[1 − f·h(e1) − h(e1)]`` for an ideal single-photon source (signed).

    References
    ----------
    Shor & Preskill (2000); Y1, e1 from LMC (2005), eqs. 6–8.
    """
    y1, e1 = _single_photon_yield_error(channel)
    return q * y1 * shor_preskill_rate(e1, f)


def gllp_rate(mu: float, channel: Channel, f: float = 1.0, q: float = 0.5) -> float:
    """Return the GLLP rate for weak coherent pulses without decoys (signed).

    ``R = q·Q_μ·[−f·h(E_μ) + (1 − Δ)·(1 − h(E_μ/(1 − Δ)))]`` with ``Δ = p_multi/Q_μ``.
    When ``Δ ≥ 1`` (every detection may come from a multi-photon pulse) the second
    term is zero.

    References
    ----------
    GLLP (2004), eqs. 50–51; LMC (2005), eqs. 12–13.
    """
    gain, qber = theory_gain_qber(mu, channel)
    return gllp_rate_from_observed(gain, qber, mu, f, q)


def gllp_rate_from_observed(
    gain: float, qber: float, mu: float, f: float = 1.0, q: float = 0.5
) -> float:
    """GLLP rate from an observed gain ``Q_μ`` and error rate ``E_μ`` (signed).

    References
    ----------
    GLLP (2004), eqs. 50–51; LMC (2005), eqs. 12–13.
    """
    if gain <= 0:
        return 0.0
    untagged = 1.0 - multi_photon_probability(mu) / gain
    privacy = untagged * (1.0 - _h(qber / untagged)) if untagged > 0 else 0.0
    return q * gain * (-f * _h(qber) + privacy)


def decoy_infinite_rate(mu: float, channel: Channel, f: float = 1.0, q: float = 0.5) -> float:
    """Return ``q·{−Q_μ·f·h(E_μ) + Q1·[1 − h(e1)]}`` with exact ``Y1, e1`` (signed).

    References
    ----------
    LMC (2005), eq. 11; Ma, Qi, Zhao & Lo (2005), eq. 1.
    """
    gain, qber = theory_gain_qber(mu, channel)
    y1, e1 = _single_photon_yield_error(channel)
    return decoy_rate_from_observed(gain, qber, y1 * mu * math.exp(-mu), e1, f, q)


def decoy_rate_from_observed(
    gain: float, qber: float, q1: float, e1: float, f: float = 1.0, q: float = 0.5
) -> float:
    """Return ``q·{−Q_μ·f·h(E_μ) + Q1·[1 − h(e1)]}`` for given ``Q_μ, E_μ, Q1, e1`` (signed).

    References
    ----------
    LMC (2005), eq. 11.
    """
    return q * (-gain * f * _h(qber) + q1 * (1.0 - _h(e1)))


@dataclass(frozen=True)
class VacuumWeakBounds:
    """Ma et al.'s Vacuum+Weak bounds: ``Y1ᴸ``, ``Q1ᴸ`` and ``e1ᵁ`` (clipped to ≤ 1/2)."""

    y1_lower: float
    q1_lower: float
    e1_upper: float


def vacuum_weak_bounds(
    mu: float, nu: float, gain_mu: float, gain_nu: float, qber_nu: float, y0: float
) -> VacuumWeakBounds:
    """Lower-bound ``Y1``, ``Q1`` and upper-bound ``e1`` from vacuum and weak-decoy data.

    Parameters
    ----------
    mu, nu
        Signal and weak-decoy intensities, ``0 < ν < μ``.
    gain_mu, gain_nu
        Observed gains ``Q_μ``, ``Q_ν`` (detections per pulse).
    qber_nu
        Observed error rate ``E_ν`` of the weak decoy.
    y0
        Background yield, measured with the vacuum decoy.

    Returns
    -------
    VacuumWeakBounds
        ``Y1ᴸ`` (clipped at 0), ``Q1ᴸ = μe^{−μ}Y1ᴸ`` and ``e1ᵁ`` (1/2 if ``Y1ᴸ = 0``).

    References
    ----------
    Ma, Qi, Zhao & Lo (2005), eqs. 34, 35 and 37.
    """
    if not 0.0 < nu < mu:
        msg = f"need 0 < nu < mu, got mu={mu}, nu={nu}"
        raise ValueError(msg)
    y1 = (
        mu
        / (mu * nu - nu**2)
        * (
            gain_nu * math.exp(nu)
            - gain_mu * math.exp(mu) * nu**2 / mu**2
            - (mu**2 - nu**2) / mu**2 * y0
        )
    )
    y1 = max(y1, 0.0)
    if y1 == 0:
        return VacuumWeakBounds(0.0, 0.0, 0.5)
    e1 = (qber_nu * gain_nu * math.exp(nu) - E0 * y0) / (y1 * nu)
    return VacuumWeakBounds(y1, mu * math.exp(-mu) * y1, min(max(e1, 0.0), 0.5))


def vacuum_weak_rate_from_observed(
    mu: float,
    nu: float,
    gain_mu: float,
    qber_mu: float,
    gain_nu: float,
    qber_nu: float,
    y0: float,
    f: float = 1.0,
    q: float = 0.5,
) -> float:
    """Return ``q·{−Q_μ·f·h(E_μ) + Q1ᴸ·[1 − h(e1ᵁ)]}`` from observed statistics (signed).

    References
    ----------
    Ma, Qi, Zhao & Lo (2005), eq. 42.
    """
    b = vacuum_weak_bounds(mu, nu, gain_mu, gain_nu, qber_nu, y0)
    return q * (-gain_mu * f * _h(qber_mu) + b.q1_lower * (1.0 - _h(b.e1_upper)))


def vacuum_weak_rate(
    mu: float, nu: float, channel: Channel, f: float = 1.0, q: float = 0.5
) -> float:
    """Return the Vacuum+Weak rate with the channel's expected statistics (signed).

    References
    ----------
    Ma, Qi, Zhao & Lo (2005), eq. 42 with eqs. 10–11.
    """
    gain_mu, qber_mu = theory_gain_qber(mu, channel)
    gain_nu, qber_nu = theory_gain_qber(nu, channel)
    return vacuum_weak_rate_from_observed(
        mu, nu, gain_mu, qber_mu, gain_nu, qber_nu, channel.y0, f, q
    )


def optimal_mu_ma_eq12(e_det: float, f: float = 1.0) -> float:
    """Solve ``(1 − μ)e^{−μ} = f·h(e_det)/(1 − h(e_det))`` for ``μ ∈ (0, 1)``.

    This is Ma et al.'s closed-form optimum for small ``η`` and ``Y0`` (GYS: 0.54 for
    ``f = 1`` and 0.48 for ``f = 1.22``).

    References
    ----------
    Ma, Qi, Zhao & Lo (2005), eq. 12.
    """
    h = _h(e_det)
    rhs = f * h / (1.0 - h)
    if not 0.0 < rhs < 1.0:
        msg = "no optimum in (0, 1): f·h/(1 − h) must lie in (0, 1)"
        raise ValueError(msg)
    return float(brentq(lambda m: (1.0 - m) * math.exp(-m) - rhs, 0.0, 1.0, xtol=1e-14))


def optimal_mu(
    rate: Callable[[float], float], log10_bounds: tuple[float, float] = (-6.0, 0.0)
) -> tuple[float, float]:
    """Maximise ``rate(μ)`` over ``μ`` on a log scale (grid, then bounded refinement).

    Parameters
    ----------
    rate
        Key rate as a function of ``μ``.
    log10_bounds
        Search range for ``log10 μ``.

    Returns
    -------
    tuple[float, float]
        ``(μ*, rate(μ*))``.
    """
    lo, hi = log10_bounds
    grid = np.linspace(lo, hi, 121)
    values = [rate(10**x) for x in grid]
    best = int(np.argmax(values))
    a, b = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    res = minimize_scalar(
        lambda x: -rate(10**x), bounds=(a, b), method="bounded", options={"xatol": 1e-9}
    )
    if -res.fun >= values[best]:
        return float(10**res.x), float(-res.fun)
    return float(10 ** grid[best]), float(values[best])


def max_distance(
    rate_at: Callable[[float], float], lo_km: float = 0.0, hi_km: float = 400.0
) -> float:
    """Return the distance where ``rate_at(L)`` crosses zero (``nan`` if it never does).

    ``rate_at`` must be positive at ``lo_km``; the zero is bracketed on a 1 km grid
    and refined with Brent's method.
    """
    if rate_at(lo_km) <= 0:
        return float("nan")
    prev = lo_km
    for x in np.arange(lo_km + 1.0, hi_km + 1.0, 1.0):
        if rate_at(float(x)) <= 0:
            return float(brentq(rate_at, prev, float(x), xtol=1e-9))
        prev = float(x)
    return float("nan")


@dataclass
class IntensityCounts:
    """Counts per intensity from simulated runs; add batches with ``+=``.

    ``pulses``, ``detected``, ``sifted`` and ``errors`` are per intensity; the
    ``single_*`` arrays count only the pulses that carried exactly one photon (known
    to the simulation, used for the infinite-decoy "oracle" point).
    """

    pulses: np.ndarray
    detected: np.ndarray
    sifted: np.ndarray
    errors: np.ndarray
    single_pulses: np.ndarray
    single_detected: np.ndarray
    single_sifted: np.ndarray
    single_errors: np.ndarray

    def __iadd__(self, other: IntensityCounts) -> IntensityCounts:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))
        return self

    def gain(self, k: int) -> float:
        """``Q_k`` = detections per pulse of intensity ``k``."""
        return float(self.detected[k] / self.pulses[k]) if self.pulses[k] else 0.0

    def qber(self, k: int) -> float:
        """``E_k`` = error rate of the sifted bits of intensity ``k``."""
        return float(self.errors[k] / self.sifted[k]) if self.sifted[k] else 0.0

    def single_yield(self, k: int) -> float:
        """Observed ``Y1`` among single-photon pulses of intensity ``k``."""
        n = self.single_pulses[k]
        return float(self.single_detected[k] / n) if n else 0.0

    def single_error(self, k: int) -> float:
        """Observed ``e1`` among sifted single-photon pulses of intensity ``k``."""
        n = self.single_sifted[k]
        return float(self.single_errors[k] / n) if n else 0.0


def intensity_counts(run: BB84Result, n_intensities: int) -> IntensityCounts:
    """Tally a :class:`~qcrypto.qkd.bb84.BB84Result` per intensity (sifted = all bases matched).

    Errors are counted on the full sifted key (the simulation knows both strings),
    which is what an estimate from a large random sample converges to.
    """
    k = n_intensities
    idx = run.intensity_index
    one = run.photons == 1
    sifted_mask = np.zeros(idx.size, dtype=bool)
    sifted_mask[run.sifted] = True
    err = sifted_mask & (run.alice_bits != run.bob_bits)

    def tally(mask: np.ndarray) -> np.ndarray:
        return np.bincount(idx[mask], minlength=k).astype(np.int64)

    every = np.ones(idx.size, dtype=bool)
    return IntensityCounts(
        pulses=tally(every),
        detected=tally(run.detected),
        sifted=tally(sifted_mask),
        errors=tally(err),
        single_pulses=tally(one),
        single_detected=tally(one & run.detected),
        single_sifted=tally(one & sifted_mask),
        single_errors=tally(one & err),
    )


def simulate_counts(
    source: Source,
    channel: Channel,
    pulses: int,
    rng: np.random.Generator,
    *,
    batch: int = 10_000_000,
    eve: Eavesdropper | None = None,
) -> IntensityCounts:
    """Run BB84 (NumPy engine) in batches and tally the statistics per intensity.

    Parameters
    ----------
    source, channel
        Source and channel.
    pulses
        Total number of pulses.
    rng
        Seeded generator.
    batch
        Pulses per batch (bounds memory).
    eve
        Optional eavesdropper.

    Returns
    -------
    IntensityCounts
        Summed counts.
    """
    if pulses < 1 or batch < 1:
        msg = "pulses and batch must be >= 1"
        raise ValueError(msg)
    k = len(source.intensities)
    total: IntensityCounts | None = None
    left = pulses
    while left > 0:
        n = min(batch, left)
        run = run_bb84(
            BB84Config(n, abort_threshold=0.5), rng, source=source, channel=channel, eve=eve
        )
        counts = intensity_counts(run, k)
        if total is None:
            total = counts
        else:
            total += counts
        left -= n
    assert total is not None
    return total
