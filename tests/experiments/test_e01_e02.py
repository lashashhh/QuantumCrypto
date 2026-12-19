"""Smoke and known-answer tests for experiments E1 and E2.

The scripts live in ``experiments/`` (not a package), so they are loaded from
their file paths. The end-to-end test swaps in a tiny configuration and writes
into a temporary folder, so it never touches the real results/ and figures/.
"""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look the module up while it executes
    spec.loader.exec_module(module)
    return module


e01 = _load("e01_factoring_times")
e02 = _load("e02_extrapolation")

TINY = e01.E1Config(sizes={m: [16, 20, 24] for m in e01.METHODS}, samples=2)


def test_e01_rows_and_exact_theory():
    rows = e01.run(TINY, seed=1)
    assert len(rows) == len(e01.METHODS) * 3 * 2
    for r in rows:
        assert r["p"] * r["q"] == r["n"]
        assert r["n"].bit_length() == r["bits"]
        if r["method"] in ("trial_division", "fermat"):
            # operation counts of these two methods are exactly predictable
            assert r["operations"] == r["theory_operations"]
    # every method factors the same inputs
    by_method = {m: [r["n"] for r in rows if r["method"] == m] for m in e01.METHODS}
    assert len({tuple(v) for v in by_method.values()}) == 1


def test_e01_reproducible():
    strip = lambda rows: [(r["method"], r["n"], r["operations"]) for r in rows]  # noqa: E731
    assert strip(e01.run(TINY, seed=3)) == strip(e01.run(TINY, seed=3))


def test_e02_recovers_known_rates():
    # Synthetic timings t = c · 2^{r·b} must give back r and the exact extrapolation.
    rows = []
    for method, rate in e02.THEORY_RATE.items():
        for bits in range(40, 81, 8):
            rows.append(
                {"method": method, "bits": str(bits), "seconds": str(1e-6 * 2 ** (rate * bits))}
            )
    analysis = e02.analyse(rows)
    for method, rate in e02.THEORY_RATE.items():
        fit = analysis["fits"][method]
        assert fit["free_rate"] == pytest.approx(rate, abs=1e-9)
        assert not fit["fit_below_time_threshold"]
        expected = math.log10(1e-6) + rate * 2048 * math.log10(2)
        assert fit["extrapolated_log10_seconds"][2048] == pytest.approx(expected)
        assert fit["extrapolated_log10_years"][2048] == pytest.approx(expected - e02.LOG10_YEAR)


def test_e02_recovers_l_notation_scale_for_the_quadratic_sieve():
    # Synthetic t = A · L_N[1/2, 1]: the shaped fit must return A and extrapolate exactly.
    def log10_l(bits):
        ln_n = bits * math.log(2)
        return math.sqrt(ln_n * math.log(ln_n)) / math.log(10)

    rows = [
        {"method": "quadratic_sieve", "bits": str(b), "seconds": str(1e-5 * 10 ** log10_l(b))}
        for b in range(48, 113, 8)
    ]
    fit = e02.analyse(rows)["fits"]["quadratic_sieve"]
    assert fit["theory_model"] == "L_N[0.5, 1.0]"
    assert fit["theory_log10_scale"] == pytest.approx(-5.0)
    assert fit["theory_log_residual_std"] == pytest.approx(0.0, abs=1e-9)
    assert fit["extrapolated_log10_seconds"][1024] == pytest.approx(-5.0 + log10_l(1024))
    # sub-exponential: the local exponential slope falls as the range moves up
    assert 0 < fit["free_rate"] < 0.25


def test_e01_quadratic_sieve_theory_is_l_scale():
    n_bits = 64
    ln_n = n_bits * math.log(2)
    expected = math.exp(math.sqrt(ln_n * math.log(ln_n)))
    p, q = 4294967291, 4294967279  # largest 32-bit primes; N has 64 bits
    assert (p * q).bit_length() == n_bits
    assert e01.theory_operations("quadratic_sieve", p, q) == pytest.approx(expected)


def test_e02_fallback_when_runs_are_too_fast():
    times = {16: 1e-6, 20: 2e-6, 24: 4e-6, 28: 8e-6}
    fit = e02.fit_method(times, 0.25)
    assert fit["fit_below_time_threshold"]
    assert fit["fit_bits"] == [20.0, 24.0, 28.0]


def test_gnfs_anchor_and_l_notation():
    assert e02.gnfs_log10_seconds(np.array([829.0]))[0] == pytest.approx(
        math.log10(e02.GNFS_ANCHOR_SECONDS)
    )
    # log-space L-notation matches the direct formula where it does not overflow
    bits = 512.0
    ln_n = bits * math.log(2)
    direct = math.exp(e02.GNFS_C * ln_n ** (1 / 3) * math.log(ln_n) ** (2 / 3))
    assert 10 ** e02.log10_l_notation(np.array([bits]), 1 / 3, e02.GNFS_C)[0] == pytest.approx(
        direct, rel=1e-9
    )
    # GNFS grows sub-exponentially: far below rho's N^{1/4} at 2048 bits
    assert e02.gnfs_log10_seconds(np.array([2048.0]))[0] < 2048 * 0.25 * math.log10(2)


def test_end_to_end_with_plot_only(tmp_path, monkeypatch):
    monkeypatch.setattr(e01, "QUICK", TINY)
    out = ["--quick", "--out-root", str(tmp_path)]
    assert e01.main(out) == 0
    assert e02.main(out) == 0
    for name in ("e01_factoring_times", "e02_extrapolation"):
        for ext in ("pdf", "png"):
            assert (tmp_path / "figures" / f"{name}.{ext}").stat().st_size > 0
    assert (tmp_path / "results" / "e01_factoring_times.csv").exists()
    meta = e02.load_json(e02.ExperimentPaths.at(tmp_path), "e02_extrapolation")["metadata"]
    assert meta["params"]["source_seed"] == e01.DEFAULT_SEED
    # re-plot from saved results only
    assert e01.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
    assert e02.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
