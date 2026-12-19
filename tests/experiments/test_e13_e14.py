"""Smoke and known-answer tests for experiments E13 and E14 (tiny configurations)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e13 = _load("e13_finite_key")
e14 = _load("e14_chsh")


def test_e13_main_end_to_end(tmp_path, monkeypatch):
    tiny = e13.E13Config(
        block_sizes=(1e4, 1e6), distances=(0.0, 100.0), sim_distances=(0.0,), sim_trials=8
    )
    monkeypatch.setattr(e13, "QUICK", tiny)
    assert e13.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e13_finite_key.{ext}").exists()
    data = json.loads((tmp_path / "results" / "e13_finite_key.json").read_text())["data"]
    (row,) = data["simulated"]
    assert row["delta_mean"] == pytest.approx(row["e1"], abs=3 * row["delta_std_theory"])
    assert row["short_runs"] == 0
    assert row["key_bits_mean"] == pytest.approx(1.10 * row["n"], rel=0.03)
    curves = data["block"]["curves"]["0.01"]
    assert all(h <= b + 1e-12 for h, b in zip(curves["hoeffding"], curves["binomial"], strict=True))
    far = data["distance"]["n=1e+06"]["rate"]
    assert far[1] < far[0]
    assert e13.main(["--plot-only", "--out-root", str(tmp_path)]) == 0


def test_e14_theory_thresholds():
    t = e14.theory()
    assert t["violation_qber"] == pytest.approx(0.1464, abs=1e-4)
    assert t["di_threshold"] == pytest.approx(0.071, abs=1e-3)
    assert t["bbm92_threshold"] == pytest.approx(0.110, abs=1e-3)


def test_e14_main_end_to_end(tmp_path, monkeypatch):
    tiny = e14.E14Config(
        werner_p=(0.0, 0.2), attack_fraction=(1.0,), rounds=20_000, hist_rounds=1_000, hist_trials=5
    )
    monkeypatch.setattr(e14, "QUICK", tiny)
    assert e14.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e14_chsh.{ext}").exists()
    data = json.loads((tmp_path / "results" / "e14_chsh.json").read_text())["data"]
    for row in data["simulated"]:
        assert row["chsh"] == pytest.approx(row["chsh_theory"], abs=5 * row["chsh_std"])
    eve = next(r for r in data["simulated"] if r["kind"] == "intercept_resend")
    assert eve["chsh"] < 2
    assert eve["di_rate"] < 0
    assert e14.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
