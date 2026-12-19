"""Smoke and known-answer tests for experiment E8 (tiny configuration)."""

import importlib.util
import json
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


e08 = _load("e08_keyrate_distance")


def test_e08_main_end_to_end(tmp_path, monkeypatch):
    tiny = e08.E8Config(
        curve_step_km=20.0,
        sim_distances={m: (0,) for m in e08.METHODS},
        repetitions=2,
        target_detections=2000,
        max_pulses=1_000_000,
    )
    monkeypatch.setattr(e08, "QUICK", tiny)
    assert e08.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e08_keyrate_distance.{ext}").exists()
    for name in ("e08_keyrate_distance.csv", "e08_keyrate_distance_simulated.csv"):
        assert (tmp_path / "results" / name).exists()
    data = json.loads((tmp_path / "results" / "e08_keyrate_distance.json").read_text())["data"]
    limits = data["limits"]
    assert limits["decoy_infinite_ma_fig2_mu0.48"] == pytest.approx(142.05, abs=0.2)
    assert limits["vacuum_weak_ma_fig2_mu0.48_nu0.05"] == pytest.approx(140.55, abs=0.2)
    assert limits["single_photon"] > limits["decoy_infinite"] > limits["gllp"]
    assert len(data["simulated"]) == len(e08.METHODS)
    for p in data["simulated"]:
        assert p["theory"] > 0
        assert math.isfinite(p["rate_mean"])
    assert e08.main(["--plot-only", "--out-root", str(tmp_path)]) == 0


def test_e08_theory_rate_dispatch():
    ch = e08.gys_channel(20)
    assert e08.theory_rate("single_photon", 0.5, ch) == e08.single_photon_rate(ch, e08.GYS_F)
    assert e08.theory_rate("gllp", 0.01, ch) == e08.gllp_rate(0.01, ch, e08.GYS_F)
    mu, rate = e08.best_mu("vacuum_weak", 20)
    assert mu > e08.NU
    assert rate > 0
