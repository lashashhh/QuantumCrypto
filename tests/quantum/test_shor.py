"""Tests for the Shor driver (PLAN.md Phase 4: factors 15, 21, 33, 35 with full logs)."""

import logging
import math

import numpy as np
import pytest

from qcrypto.quantum.shor import ShorAttempt, run_order_finding, shor

QUANTUM = {"order_not_found", "odd_order", "trivial_root", "factor"}


def _check_result(result, n_mod: int) -> None:
    assert result.success
    f, g = result.factors
    assert f * g == n_mod
    assert 1 < f <= g < n_mod
    # the log is complete and consistently numbered
    assert [a.index for a in result.attempts] == list(range(1, len(result.attempts) + 1))
    assert result.attempts[-1].factor == result.factor


@pytest.mark.parametrize(
    ("n_mod", "method"),
    [
        (15, "full"),
        (15, "semiclassical"),
        pytest.param(21, "semiclassical", marks=pytest.mark.slow),
    ],
)
def test_shor_factors_via_quantum_step(n_mod: int, method: str, rng: np.random.Generator):
    result = shor(n_mod, rng, method=method, skip_non_units=True)
    _check_result(result, n_mod)
    last = result.attempts[-1]
    assert last.outcome == "factor"
    assert last.measurement is not None
    assert pow(last.a, last.order, n_mod) == 1
    assert result.quantum_runs >= 1


@pytest.mark.slow
@pytest.mark.parametrize("n_mod", [33, 35])
def test_shor_factors_33_and_35_semiclassical(n_mod: int, rng: np.random.Generator):
    """15 qubits each; ≈ 0.4 s per quantum run."""
    result = shor(n_mod, rng, method="semiclassical", skip_non_units=True)
    _check_result(result, n_mod)
    assert result.attempts[-1].outcome == "factor"


def test_shor_with_lucky_gcd_allowed():
    """Default Shor: a non-unit base ends the run classically, without a quantum step."""
    calls: list[int] = []

    def runner(a: int, n: int, t: int, g: np.random.Generator) -> int:
        calls.append(a)
        return 0  # never yields an order, so only a lucky gcd can finish the run

    for seed in range(20):
        calls.clear()
        result = shor(15, np.random.default_rng(seed), order_runner=runner, max_attempts=10)
        if result.success:
            _check_result(result, 15)
            assert result.attempts[-1].outcome == "gcd"
            assert math.gcd(result.attempts[-1].a, 15) == result.factor
            assert result.quantum_runs == len(calls)  # only units reached the runner
            assert all(math.gcd(a, 15) == 1 for a in calls)
            return
    pytest.fail("no lucky gcd in 20 seeds (probability < 1e-60)")


def test_classical_prechecks():
    rng = np.random.default_rng(0)
    even = shor(22, rng)
    assert even.factor == 2
    assert even.attempts == [ShorAttempt(1, "even", factor=2)]
    power = shor(3**4, rng)
    assert power.factor == 3
    assert power.attempts[0].outcome == "perfect_power"
    assert shor(7**2, rng).factor == 7
    with pytest.raises(ValueError, match="prime"):
        shor(13, rng)
    with pytest.raises(ValueError, match="composite"):
        shor(3, rng)
    with pytest.raises(ValueError, match="max_attempts"):
        shor(15, rng, max_attempts=0)


def test_failure_outcomes_are_logged_and_loop_continues(caplog: pytest.LogCaptureFixture):
    """Scripted measurements exercise every failure branch before the success."""
    script = iter([0, 0, 0, 0, 0, 0])

    def runner(a: int, n: int, t: int, g: np.random.Generator) -> int:
        return next(script)

    with caplog.at_level(logging.INFO, logger="qcrypto.quantum.shor"):
        result = shor(
            15, np.random.default_rng(3), order_runner=runner, max_attempts=3, skip_non_units=True
        )
    assert not result.success
    assert result.factor is None
    assert result.factors is None
    assert len(result.attempts) == 3
    assert {a.outcome for a in result.attempts} <= {"order_not_found", "gcd_skipped"}
    assert len(caplog.records) == 3
    assert result.method == "custom"


def test_odd_order_and_trivial_root_are_classified():
    # N = 33, a = 4 has order 5 (odd). 4/5 -> y = round(4096·1/5) = 819.
    def odd(a: int, n: int, t: int, g: np.random.Generator) -> int:
        return round(2**t * 1 / 5) if a == 4 else 0

    # N = 35, a = 24 has order 6 and 24^3 ≡ −1. 1/6 -> y = 683.
    def trivial(a: int, n: int, t: int, g: np.random.Generator) -> int:
        return round(2**t / 6) if a == 24 else 0

    seen = set()
    for seed in range(400):
        for n_mod, runner in ((33, odd), (35, trivial)):
            res = shor(
                n_mod,
                np.random.default_rng(seed),
                order_runner=runner,
                max_attempts=2,
                skip_non_units=True,
            )
            seen |= {a.outcome for a in res.attempts}
        if {"odd_order", "trivial_root"} <= seen:
            break
    assert {"odd_order", "trivial_root"} <= seen


def test_attempt_describe_and_log_lines(rng: np.random.Generator):
    attempt = ShorAttempt(2, "factor", a=7, measurement=64, order=4, factor=3)
    assert attempt.describe() == "#2 factor a=7 measurement=64 order=4 factor=3"
    result = shor(15, rng, order_runner=lambda a, n, t, g: 64, skip_non_units=True, max_attempts=50)
    assert len(result.log_lines()) == len(result.attempts)


def test_run_order_finding_methods(rng: np.random.Generator):
    for method in ("semiclassical", "full"):
        y = run_order_finding(7, 15, 8, rng, method=method)
        assert y in {0, 64, 128, 192}
    with pytest.raises(ValueError, match="unknown method"):
        run_order_finding(7, 15, 8, rng, method="magic")  # type: ignore[arg-type]


def test_shor_is_reproducible():
    a = shor(15, np.random.default_rng(5), skip_non_units=True)
    b = shor(15, np.random.default_rng(5), skip_non_units=True)
    assert a.attempts == b.attempts
