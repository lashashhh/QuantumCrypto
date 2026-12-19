"""Smoke and known-answer tests for experiments E3 and E4 (tiny configurations)."""

import importlib.util
import math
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


e03 = _load("e03_qpe_histograms")
e04 = _load("e04_order_finding_success")

TINY3 = e03.E3Config(full_shots_15=200, semi_shots_15=60, full_shots_21=0, semi_shots_21=30)
TINY4 = e04.E4Config(
    full_shots_15=0, semi_shots_15=40, full_shots_21=0, semi_shots_21=20, bases_21=(4,)
)


def test_e03_run_structure_and_agreement():
    data = e03.run(TINY3, seed=1)
    case15, case21 = data["cases"]
    assert (case15["N"], case15["a"], case15["order"]) == (15, 7, 4)
    assert (case21["N"], case21["a"], case21["order"]) == (21, 2, 6)
    assert case15["reference_minus_theory_max"] < 1e-9
    assert set(case15["runs"]) == {"full", "semiclassical"}
    assert set(case21["runs"]) == {"semiclassical"}  # full register skipped (0 shots)
    for case in data["cases"]:
        assert sum(case["ideal"]) == pytest.approx(1)
        for run in case["runs"].values():
            assert sum(run["counts"].values()) == run["shots"]
            assert run["tvd_vs_theory"] <= run["tvd_threshold"]
    # r = 4 divides 2^8: samples only on the exact comb
    assert set(case15["runs"]["full"]["counts"]) <= {0, 64, 128, 192}


def test_e04_rows_and_theory():
    rows = e04.run(TINY4, seed=2)
    assert {(r["N"], r["a"]) for r in rows} == {(15, a) for a in e04.units(15)} | {(21, 4)}
    for r in rows:
        assert 0 <= r["hits"] <= r["shots"]
        assert r["ci95_low"] <= r["rate"] <= r["ci95_high"]
        if 2 ** r["num_bits"] % r["order"] == 0:
            # r | 2^t: theory is exactly φ(r)/r
            phi = sum(math.gcd(s, r["order"]) == 1 for s in range(r["order"]))
            assert r["theory"] == pytest.approx(phi / r["order"])
    summary = e04.summarise(rows)
    assert summary["runs"] == len(rows)
    assert summary["mean_theory_15"] == pytest.approx(0.5)


def test_end_to_end_with_plot_only(tmp_path, monkeypatch):
    monkeypatch.setattr(e03, "QUICK", TINY3)
    monkeypatch.setattr(e04, "QUICK", TINY4)
    out = ["--quick", "--out-root", str(tmp_path)]
    assert e03.main(out) == 0
    assert e04.main(out) == 0
    for name in (e03.NAME, e04.NAME):
        for ext in ("pdf", "png"):
            assert (tmp_path / "figures" / f"{name}.{ext}").stat().st_size > 0
    meta = e03.load_json(e03.ExperimentPaths.at(tmp_path), e03.NAME)["metadata"]
    assert meta["seed"] == e03.DEFAULT_SEED
    assert e03.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
    assert e04.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
