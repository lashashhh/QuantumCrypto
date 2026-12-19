"""Smoke and known-answer tests for experiments E11 and E12 (tiny configurations)."""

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


e11 = _load("e11_pns_critical_distance")
e12 = _load("e12_pns_vs_decoy")


def test_e11_theory_known_values():
    t = e11.theory()
    assert t["critical_mu_sim"]["trusted"] == pytest.approx(32.09, abs=0.01)
    assert t["critical_mu_sim"]["untrusted"] == 0.0
    for gllp, limit in zip(t["gllp_reach"], t["untrusted"], strict=True):
        if gllp is not None:
            assert gllp <= limit + 1e-6


def test_e11_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(e11, "QUICK", e11.E11Config(distances=(60,), runs=1, pulses=400_000))
    assert e11.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e11_pns_critical_distance.{ext}").exists()
    data = json.loads((tmp_path / "results" / "e11_pns_critical_distance.json").read_text())
    (row,) = data["data"]["simulated"]
    assert row["full_information"]
    assert row["attack_qber_low"] <= row["honest_qber_theory"] <= row["attack_qber_high"]
    assert row["eve_information"] == pytest.approx(row["known_fraction_theory"], abs=0.02)
    assert e11.main(["--plot-only", "--out-root", str(tmp_path)]) == 0


def test_e12_theory_rates():
    t = e12.theory()
    rows = {r["distance_km"]: r for r in t["rows"]}
    far = rows[60.0]
    assert far["attack_naive_rate"] == pytest.approx(far["honest_naive_rate"], rel=1e-12)
    assert far["attack_decoy_rate"] <= 0 < far["honest_decoy_rate"]
    assert far["attack_y1_lower"] == 0.0


def test_e12_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(e12, "QUICK", e12.E12Config(distances=(60,), pulses=3_000_000))
    assert e12.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e12_pns_vs_decoy.{ext}").exists()
    data = json.loads((tmp_path / "results" / "e12_pns_vs_decoy.json").read_text())
    (row,) = data["data"]["simulated"]
    assert row["abort"]
    assert row["naive_rate"] > 0
    assert row["gain_nu_ratio"] < 0.4
    assert e12.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
