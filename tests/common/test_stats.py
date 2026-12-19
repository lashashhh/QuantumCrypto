import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from qcrypto.common.rng import make_rng
from qcrypto.common.stats import (
    clopper_pearson_interval,
    fit_exponential,
    fit_power_law,
    fit_scaled_model,
    hoeffding_deviation,
    linear_fit,
    median_iqr,
    normalise_counts,
    total_variation_distance,
    wilson_interval,
)

Z95 = 1.959963984540054


# ---------------------------------------------------------------- intervals


@pytest.mark.parametrize("n", [10, 100, 1000])
def test_wilson_k0_closed_form(n):
    ci = wilson_interval(0, n)
    assert ci.low == 0.0
    assert ci.high == pytest.approx(Z95**2 / (n + Z95**2))


@pytest.mark.parametrize("n", [10, 100, 1000])
def test_clopper_pearson_closed_forms(n):
    alpha = 0.05
    assert clopper_pearson_interval(0, n).high == pytest.approx(1 - (alpha / 2) ** (1 / n))
    assert clopper_pearson_interval(n, n).low == pytest.approx((alpha / 2) ** (1 / n))


@given(n=st.integers(1, 10_000), data=st.data())
def test_intervals_contain_estimate(n, data):
    k = data.draw(st.integers(0, n))
    for f in (wilson_interval, clopper_pearson_interval):
        ci = f(k, n)
        assert 0.0 <= ci.low <= ci.estimate <= ci.high <= 1.0
        assert ci.contains(k / n)


def test_clopper_pearson_wider_than_wilson():
    w, cp = wilson_interval(30, 200), clopper_pearson_interval(30, 200)
    assert cp.low <= w.low
    assert cp.high >= w.high


@pytest.mark.parametrize("method", [wilson_interval, clopper_pearson_interval])
def test_interval_coverage(method):
    rng = make_rng(17)
    p, n, trials = 0.05, 400, 4000
    ks = rng.binomial(n, p, trials)
    coverage = np.mean([method(int(k), n).contains(p) for k in ks])
    assert coverage >= 0.93


@pytest.mark.parametrize(("k", "n", "c"), [(1, 0, 0.95), (5, 4, 0.95), (1, 4, 1.0)])
def test_interval_validation(k, n, c):
    with pytest.raises(ValueError, match=r"trial|k <= n|confidence"):
        wilson_interval(k, n, c)


def test_hoeffding():
    assert hoeffding_deviation(1000, 1e-10) == pytest.approx(math.sqrt(math.log(1e10) / 2000))
    # Empirically, the one-sided violation rate must not exceed epsilon (by much).
    rng = make_rng(23)
    n, eps = 200, 0.05
    t = hoeffding_deviation(n, eps)
    means = rng.random((20_000, n)).mean(axis=1)  # true mean 1/2
    assert np.mean(means - 0.5 >= t) <= eps
    with pytest.raises(ValueError, match="at least 1"):
        hoeffding_deviation(0, 0.1)
    with pytest.raises(ValueError, match="epsilon"):
        hoeffding_deviation(10, 1.0)


# ---------------------------------------------------------------- summaries / distances


def test_median_iqr():
    s = median_iqr(range(1, 10))
    assert (s.median, s.q1, s.q3, s.n) == (5.0, 3.0, 7.0, 9)
    assert s.iqr == 4.0
    with pytest.raises(ValueError, match="at least one"):
        median_iqr([])


def test_normalise_counts():
    assert normalise_counts({"00": 3, "11": 1}) == {"00": 0.75, "11": 0.25}
    with pytest.raises(ValueError, match="positive total"):
        normalise_counts({"0": 0})


def test_tvd_mappings():
    assert total_variation_distance({"0": 5, "1": 5}, {"0": 1, "1": 1}) == pytest.approx(0.0)
    assert total_variation_distance({"0": 1}, {"1": 1}) == pytest.approx(1.0)
    assert total_variation_distance({"0": 3, "1": 1}, {"0": 1, "1": 1}) == pytest.approx(0.25)


def test_tvd_arrays_and_errors():
    assert total_variation_distance([1, 0, 0], [0, 0, 2]) == pytest.approx(1.0)
    with pytest.raises(TypeError):
        total_variation_distance({"0": 1}, [1.0])
    with pytest.raises(ValueError, match="shape"):
        total_variation_distance([1, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="positive total"):
        total_variation_distance([0, 0], [1, 0])


@given(
    p=st.lists(st.floats(0, 10), min_size=3, max_size=3).filter(lambda v: sum(v) > 0.1),
    q=st.lists(st.floats(0, 10), min_size=3, max_size=3).filter(lambda v: sum(v) > 0.1),
)
def test_tvd_metric_properties(p, q):
    d = total_variation_distance(p, q)
    assert 0.0 <= d <= 1.0 + 1e-12
    assert d == pytest.approx(total_variation_distance(q, p))


# ---------------------------------------------------------------- fits


def test_linear_fit_exact():
    f = linear_fit([0, 1, 2, 3], [1, 3, 5, 7])
    assert f.slope == pytest.approx(2.0)
    assert f.intercept == pytest.approx(1.0)
    assert f.r_squared == pytest.approx(1.0)
    np.testing.assert_allclose(f.predict([10]), [21.0])


def test_linear_fit_validation():
    with pytest.raises(ValueError, match="at least 3"):
        linear_fit([0, 1], [0, 1])
    with pytest.raises(ValueError, match="all be equal"):
        linear_fit([1, 1, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="same length"):
        linear_fit([0, 1, 2], [0, 1])
    with pytest.raises(ValueError, match="finite"):
        linear_fit([0, 1, np.inf], [0, 1, 2])


def test_power_law_exact():
    x = np.arange(4, 17)
    f = fit_power_law(x, 3.0 * x**2.5)
    assert f.exponent == pytest.approx(2.5)
    assert f.coefficient == pytest.approx(3.0)
    assert f.predict(1024) == pytest.approx(3.0 * 1024**2.5)


def test_power_law_noisy_recovers_exponent():
    rng = make_rng(2)
    x = np.arange(4, 30, dtype=float)
    y = 0.7 * x**3 * np.exp(rng.normal(0, 0.05, x.size))  # 5 % multiplicative noise
    f = fit_power_law(x, y)
    assert abs(f.exponent - 3.0) < 3 * f.log_fit.slope_stderr + 0.05


def test_exponential_exact():
    x = np.arange(16, 65, 8)
    f = fit_exponential(x, 5e-6 * 2.0 ** (0.25 * x))
    assert f.rate == pytest.approx(0.25)
    assert f.coefficient == pytest.approx(5e-6)
    with pytest.raises(ValueError, match="base"):
        fit_exponential(x, x, base=1.0)


def test_positive_data_required():
    with pytest.raises(ValueError, match="positive"):
        fit_power_law([1, 2, 3], [1, 0, 2])
    with pytest.raises(ValueError, match="positive"):
        fit_exponential([1, 2, 3], [1, -1, 2])


def test_scaled_model_exact():
    def model(n):
        return np.exp(np.sqrt(n * np.log(n)))

    x = np.array([20.0, 30.0, 40.0, 50.0])
    f = fit_scaled_model(x, 1e-4 * model(x), model)
    assert f.scale == pytest.approx(1e-4)
    assert f.log_residual_std == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(f.predict(x), 1e-4 * model(x))


def test_scaled_model_validation():
    with pytest.raises(ValueError, match="vectorised"):
        fit_scaled_model([1, 2], [1, 2], lambda _x: np.array([1.0]))
    with pytest.raises(ValueError, match="positive"):
        fit_scaled_model([1, 2], [1, 2], lambda x: -x)


# --- TVD sampling threshold ---------------------------------------------------------


def test_tvd_threshold_formula():
    from qcrypto.common.stats import tvd_sampling_threshold

    p = [0.25, 0.25, 0.25, 0.25]
    shots, delta = 400, 1e-3
    expected = 0.5 * 4 * math.sqrt(0.25 * 0.75 / shots) + math.sqrt(
        math.log(1 / delta) / (2 * shots)
    )
    assert tvd_sampling_threshold(p, shots, delta) == pytest.approx(expected)
    # point mass: only the tail term remains
    assert tvd_sampling_threshold([0, 1, 0], 100, 0.5) == pytest.approx(
        math.sqrt(math.log(2) / 200)
    )
    # raw counts are normalised
    assert tvd_sampling_threshold([1, 1, 1, 1], shots, delta) == pytest.approx(expected)


def test_tvd_threshold_false_alarm_rate():
    """Monte Carlo: honest samples exceed the δ = 0.05 threshold in at most ~5 % of runs."""
    from qcrypto.common.stats import total_variation_distance, tvd_sampling_threshold

    rng = np.random.default_rng(7)
    p = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
    shots, delta, trials = 200, 0.05, 2000
    tau = tvd_sampling_threshold(p, shots, delta)
    exceed = sum(
        total_variation_distance(rng.multinomial(shots, p).astype(float), p) > tau
        for _ in range(trials)
    )
    assert exceed / trials <= delta


def test_tvd_threshold_validation():
    from qcrypto.common.stats import tvd_sampling_threshold

    with pytest.raises(ValueError, match="shots"):
        tvd_sampling_threshold([1.0], 0)
    with pytest.raises(ValueError, match="delta"):
        tvd_sampling_threshold([1.0], 10, delta=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        tvd_sampling_threshold([-1.0, 2.0], 10)


def test_exponential_fit_predict_round_trip():
    from qcrypto.common.stats import fit_exponential

    x = np.array([10.0, 20.0, 30.0, 40.0])
    fit = fit_exponential(x, 3.0 * 2.0 ** (0.25 * x))
    np.testing.assert_allclose(fit.predict([50.0]), [3.0 * 2.0**12.5], rtol=1e-9)
