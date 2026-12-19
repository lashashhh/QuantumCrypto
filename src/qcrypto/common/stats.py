"""Statistics: confidence intervals, distribution distances and scaling fits.

* Binomial confidence intervals (Wilson, Clopper–Pearson) for estimated error
  rates such as the QBER and Shor's success probability.
* A Hoeffding deviation bound, the simplest finite-sample tail bound.
* Median and interquartile range for benchmark timings (PLAN.md A2).
* Total variation distance between measured and ideal output distributions
  (PLAN.md A3 verification), and a sampling-noise threshold for it.
* Least-squares fits of power-law, exponential and fixed-shape models, used to
  fit benchmark timings and resource counts and to extrapolate them.

References
----------
E. B. Wilson, "Probable inference, the law of succession, and statistical
inference", J. Am. Stat. Assoc. 22 (1927), 209–212.
C. J. Clopper & E. S. Pearson, "The use of confidence or fiducial limits
illustrated in the case of the binomial", Biometrika 26 (1934), 404–413.
L. D. Brown, T. T. Cai & A. DasGupta, "Interval estimation for a binomial
proportion", Statistical Science 16 (2001), 101–133.
W. Hoeffding, "Probability inequalities for sums of bounded random variables",
J. Am. Stat. Assoc. 58 (1963), 13–30.
C. McDiarmid, "On the method of bounded differences", Surveys in Combinatorics
1989, LMS Lecture Note Series 141, CUP (1989), 148–188.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import beta, linregress, norm

__all__ = [
    "ExponentialFit",
    "LinearFit",
    "PowerLawFit",
    "ProportionInterval",
    "ScaledModelFit",
    "SummaryStats",
    "clopper_pearson_interval",
    "fit_exponential",
    "fit_power_law",
    "fit_scaled_model",
    "hoeffding_deviation",
    "linear_fit",
    "median_iqr",
    "normalise_counts",
    "total_variation_distance",
    "tvd_sampling_threshold",
    "wilson_interval",
]

K = TypeVar("K", bound=Hashable)


# --------------------------------------------------------------------------- intervals


@dataclass(frozen=True)
class ProportionInterval:
    """Point estimate ``k/n`` of a binomial proportion with a confidence interval."""

    estimate: float
    low: float
    high: float
    confidence: float

    def contains(self, value: float) -> bool:
        """Return whether ``value`` lies in the closed interval ``[low, high]``."""
        return self.low <= value <= self.high


def _check_binomial(k: int, n: int, confidence: float) -> None:
    """Validate ``0 <= k <= n``, ``n >= 1`` and ``0 < confidence < 1``."""
    if n < 1:
        raise ValueError("need at least one trial")
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> ProportionInterval:
    """Wilson score interval for a binomial proportion.

    Inverts the normal-approximation score test. With ``p̂ = k/n`` and ``z`` the
    two-sided normal quantile,

        centre = (p̂ + z²/2n) / (1 + z²/n),
        half   = z / (1 + z²/n) · sqrt(p̂(1−p̂)/n + z²/4n²).

    Unlike the textbook Wald interval ``p̂ ± z sqrt(p̂(1−p̂)/n)`` it stays inside
    [0, 1] and has close to nominal coverage even for ``p̂`` near 0, which
    matters for small QBERs. For ``k = 0`` it gives ``[0, z²/(n + z²)]``.

    References
    ----------
    Wilson (1927); Brown, Cai & DasGupta (2001).
    """
    _check_binomial(k, n, confidence)
    z = float(norm.ppf(0.5 + confidence / 2.0))
    p_hat = k / n
    denom = 1.0 + z * z / n
    centre = (p_hat + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n + z * z / (4.0 * n * n))
    # In exact arithmetic centre − half = 0 when k = 0 and centre + half = 1 when
    # k = n; set those endpoints exactly to avoid round-off of order 1e-19.
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return ProportionInterval(p_hat, low, high, confidence)


def clopper_pearson_interval(k: int, n: int, confidence: float = 0.95) -> ProportionInterval:
    """Exact (Clopper–Pearson) interval for a binomial proportion.

    Built from Beta quantiles, with ``α = 1 − confidence``:
    ``low = B⁻¹(α/2; k, n−k+1)`` and ``high = B⁻¹(1−α/2; k+1, n−k)``, with
    ``low = 0`` when ``k = 0`` and ``high = 1`` when ``k = n``. Its coverage is
    guaranteed to be at least ``confidence`` for every true ``p`` (it is
    conservative). For ``k = 0`` it reduces to ``[0, 1 − (α/2)^{1/n}]``.

    References
    ----------
    Clopper & Pearson (1934); Brown, Cai & DasGupta (2001).
    """
    _check_binomial(k, n, confidence)
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return ProportionInterval(k / n, low, high, confidence)


def hoeffding_deviation(n: int, epsilon: float) -> float:
    """One-sided Hoeffding deviation ``t = sqrt(ln(1/ε) / (2n))``.

    For ``n`` i.i.d. random variables in ``[0, 1]`` with mean ``μ``, Hoeffding's
    inequality gives ``P(X̄ − μ ≥ t) ≤ exp(−2 n t²)``. Setting the right-hand
    side to ``ε`` gives ``t``: with probability at least ``1 − ε`` the true mean
    is at most ``X̄ + t``. (For a two-sided bound use ``ε/2``.)

    References
    ----------
    Hoeffding (1963) (bounded variables in [0, 1]).
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must lie strictly between 0 and 1")
    return math.sqrt(math.log(1.0 / epsilon) / (2.0 * n))


# --------------------------------------------------------------------------- summaries


@dataclass(frozen=True)
class SummaryStats:
    """Robust summary of repeated measurements (e.g. benchmark timings)."""

    median: float
    q1: float
    q3: float
    n: int

    @property
    def iqr(self) -> float:
        """Interquartile range ``q3 − q1``."""
        return self.q3 - self.q1


def median_iqr(samples: ArrayLike) -> SummaryStats:
    """Return median and quartiles (NumPy's default linear interpolation).

    Median and IQR are used instead of mean and standard deviation for timings
    because timing distributions are skewed (occasional slow runs from OS
    scheduling, or lucky early factor hits in Pollard's rho).
    """
    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("need at least one sample")
    q1, med, q3 = np.percentile(x, [25.0, 50.0, 75.0])
    return SummaryStats(float(med), float(q1), float(q3), int(x.size))


# --------------------------------------------------------------------------- distances


def normalise_counts(counts: Mapping[K, float]) -> dict[K, float]:
    """Turn a histogram (e.g. Qiskit ``get_counts()``) into probabilities."""
    total = float(sum(counts.values()))
    if total <= 0.0 or any(v < 0 for v in counts.values()):
        raise ValueError("counts must be non-negative with a positive total")
    return {key: value / total for key, value in counts.items()}


def total_variation_distance(
    p: Mapping[K, float] | ArrayLike, q: Mapping[K, float] | ArrayLike
) -> float:
    """Return the total variation distance ``½ Σ_x |p(x) − q(x)|``.

    Both inputs are normalised first, so raw counts are accepted. Inputs are
    either two mappings (outcome → weight; missing outcomes count as 0, as in
    Qiskit count dictionaries) or two arrays of the same shape. The result lies
    in [0, 1]; it is the largest difference in probability that the two
    distributions assign to any single event.

    References
    ----------
    D. A. Levin & Y. Peres, *Markov Chains and Mixing Times*, 2nd ed., AMS
    (2017), Proposition 4.2.
    """
    if isinstance(p, Mapping) and isinstance(q, Mapping):
        pn, qn = normalise_counts(p), normalise_counts(q)
        keys = pn.keys() | qn.keys()
        return 0.5 * sum(abs(pn.get(k, 0.0) - qn.get(k, 0.0)) for k in keys)
    if isinstance(p, Mapping) or isinstance(q, Mapping):
        raise TypeError("pass two mappings or two arrays, not a mix")
    a = np.asarray(p, dtype=np.float64)
    b = np.asarray(q, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    for arr in (a, b):
        if np.any(arr < 0.0) or arr.sum() <= 0.0:
            raise ValueError("weights must be non-negative with a positive total")
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


def tvd_sampling_threshold(p: ArrayLike, shots: int, delta: float = 1e-3) -> float:
    """Return ``τ`` with ``P(TVD(p̂, p) > τ) ≤ δ`` for the empirical ``p̂`` of ``shots`` samples.

    ``τ = ½ Σ_i √(p_i(1 − p_i)/S) + √(ln(1/δ) / (2S))``.

    *Mean.* ``S·p̂_i`` is binomial, so ``E|p̂_i − p_i| ≤ √Var(p̂_i) = √(p_i(1−p_i)/S)``
    (Jensen), and ``E[TVD] = ½ Σ_i E|p̂_i − p_i|`` is at most the first term.
    *Tail.* Changing one of the ``S`` independent samples moves the TVD by at
    most ``1/S``, so McDiarmid's bounded-differences inequality gives
    ``P(TVD − E[TVD] ≥ ε) ≤ exp(−2Sε²)``; ``ε`` is the second term.

    A correct sampler therefore exceeds ``τ`` with probability at most ``δ``;
    the bound is conservative (it uses no information about ``p̂``).

    Parameters
    ----------
    p
        True distribution (normalised internally).
    shots
        Number of samples ``S ≥ 1``.
    delta
        Allowed false-alarm probability, ``0 < δ < 1``.

    Returns
    -------
    float
        Threshold ``τ``.

    References
    ----------
    McDiarmid (1989) (bounded-differences inequality).
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if not 0.0 < delta < 1.0:
        raise ValueError(f"delta must lie in (0, 1), got {delta}")
    arr = np.asarray(p, dtype=np.float64)
    if np.any(arr < 0.0) or arr.sum() <= 0.0:
        raise ValueError("weights must be non-negative with a positive total")
    arr = arr / arr.sum()
    mean_bound = 0.5 * float(np.sqrt(arr * (1.0 - arr) / shots).sum())
    return mean_bound + math.sqrt(math.log(1.0 / delta) / (2.0 * shots))


# --------------------------------------------------------------------------- fits


def _xy(x: ArrayLike, y: ArrayLike, min_points: int = 3) -> tuple[NDArray, NDArray]:
    """Validate and return paired 1-D float arrays with at least ``min_points``."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError("x and y must have the same length")
    if xa.size < min_points:
        raise ValueError(f"need at least {min_points} points for a fit with error estimates")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("x and y must be finite")
    return xa, ya


@dataclass(frozen=True)
class LinearFit:
    """Ordinary least-squares line ``y = slope · x + intercept``."""

    slope: float
    intercept: float
    slope_stderr: float
    intercept_stderr: float
    r_squared: float
    n_points: int

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the fitted line at ``x``."""
        return self.slope * np.asarray(x, dtype=np.float64) + self.intercept


def linear_fit(x: ArrayLike, y: ArrayLike) -> LinearFit:
    """Fit ``y = a x + b`` by ordinary least squares (``scipy.stats.linregress``).

    Standard errors assume independent, homoscedastic Gaussian residuals; treat
    them as rough indications for timing data.
    """
    xa, ya = _xy(x, y)
    if np.ptp(xa) == 0.0:
        raise ValueError("x values must not all be equal")
    res = linregress(xa, ya)
    return LinearFit(
        slope=float(res.slope),
        intercept=float(res.intercept),
        slope_stderr=float(res.stderr),
        intercept_stderr=float(res.intercept_stderr),
        r_squared=float(res.rvalue) ** 2,
        n_points=int(xa.size),
    )


@dataclass(frozen=True)
class PowerLawFit:
    """Fit of ``y = coefficient · x^exponent`` (linear in log–log space)."""

    coefficient: float
    exponent: float
    log_fit: LinearFit

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the power law at ``x``."""
        return self.coefficient * np.asarray(x, dtype=np.float64) ** self.exponent


def fit_power_law(x: ArrayLike, y: ArrayLike) -> PowerLawFit:
    """Fit ``y = c · x^k`` via the straight line ``ln y = ln c + k ln x``.

    Used for polynomial scaling, e.g. Shor gate counts ~ ``n^3`` in the bit
    length ``n``. Fitting in log space weights relative (not absolute) errors
    equally, which suits data spanning orders of magnitude.
    """
    xa, ya = _xy(x, y)
    if np.any(xa <= 0.0) or np.any(ya <= 0.0):
        raise ValueError("power-law fit needs positive x and y")
    lf = linear_fit(np.log(xa), np.log(ya))
    return PowerLawFit(coefficient=math.exp(lf.intercept), exponent=lf.slope, log_fit=lf)


@dataclass(frozen=True)
class ExponentialFit:
    """Fit of ``y = coefficient · base^(rate · x)`` (linear in semi-log space)."""

    coefficient: float
    rate: float
    base: float
    log_fit: LinearFit

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evaluate the exponential at ``x``."""
        return self.coefficient * self.base ** (self.rate * np.asarray(x, dtype=np.float64))


def fit_exponential(x: ArrayLike, y: ArrayLike, base: float = 2.0) -> ExponentialFit:
    """Fit ``y = c · base^(r x)`` via the line ``log_base y = log_base c + r x``.

    With ``x`` the bit length of ``N`` and ``base = 2``, trial division should
    give ``r ≈ 1/2`` (cost ~ ``√N = 2^{n/2}``) and Pollard's rho ``r ≈ 1/4``
    (cost ~ ``N^{1/4}``).
    """
    if base <= 0.0 or base == 1.0:
        raise ValueError("base must be positive and different from 1")
    xa, ya = _xy(x, y)
    if np.any(ya <= 0.0):
        raise ValueError("exponential fit needs positive y")
    lf = linear_fit(xa, np.log(ya) / math.log(base))
    return ExponentialFit(
        coefficient=float(base**lf.intercept), rate=lf.slope, base=base, log_fit=lf
    )


@dataclass(frozen=True)
class ScaledModelFit:
    """Fit of ``y = scale · model(x)`` for a model of fixed shape."""

    scale: float
    log_residual_std: float
    n_points: int
    model: Callable[[NDArray[np.float64]], NDArray[np.float64]]

    def predict(self, x: ArrayLike) -> NDArray[np.float64]:
        """Evaluate ``scale · model(x)``."""
        return self.scale * self.model(np.asarray(x, dtype=np.float64))


def fit_scaled_model(
    x: ArrayLike,
    y: ArrayLike,
    model: Callable[[NDArray[np.float64]], NDArray[np.float64]],
) -> ScaledModelFit:
    """Fit only the constant ``A`` in ``y ≈ A · model(x)``.

    Minimises ``Σ (ln y_i − ln A − ln model(x_i))²``, whose solution is the
    closed form ``ln A = mean(ln y − ln model(x))``. Used when theory fixes the
    shape of the cost curve but not its constant, e.g. the quadratic sieve's
    ``L_N[1/2, 1]``. The spread of the log residuals shows how well the
    theoretical shape fits.

    Parameters
    ----------
    x, y
        Data, with ``y > 0``.
    model
        Vectorised function returning positive values.

    Returns
    -------
    ScaledModelFit
    """
    xa, ya = _xy(x, y, min_points=2)
    m = np.asarray(model(xa), dtype=np.float64)
    if m.shape != xa.shape:
        raise ValueError("model must be vectorised (return one value per x)")
    if np.any(ya <= 0.0) or np.any(m <= 0.0):
        raise ValueError("data and model values must be positive")
    residuals = np.log(ya) - np.log(m)
    log_a = float(residuals.mean())
    return ScaledModelFit(
        scale=math.exp(log_a),
        log_residual_std=float(np.std(residuals - log_a, ddof=1)),
        n_points=int(xa.size),
        model=model,
    )
