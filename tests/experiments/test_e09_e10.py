"""Smoke and known-answer tests for experiments E9 and E10 (tiny configurations)."""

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


e09 = _load("e09_intercept_resend")
e10 = _load("e10_attack_comparison")


def test_e09_abort_probability_known_values():
    assert e09.abort_probability(0.0, 1000) == 0.0
    assert e09.abort_probability(1.0, 1000) == pytest.approx(1.0)
    assert 0.3 < e09.abort_probability(0.44, 1000) < 0.6  # threshold at p = 4 × 0.11


def test_e09_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(e09, "QUICK", e09.E9Config(fractions=(0.0, 1.0), runs=2, pulses=8000))
    assert e09.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e09_intercept_resend.{ext}").exists()
    rows = json.loads((tmp_path / "results" / "e09_intercept_resend.json").read_text())["data"][
        "rows"
    ]
    assert len(rows) == 4
    for r in rows:
        if r["p"] == 0.0:
            assert r["qber"] == 0.0
            assert r["abort_rate"] == 0.0
            assert r["final_per_sifted_mean"] > 0.5
        else:
            assert r["qber"] == pytest.approx(0.25, abs=0.03)
            assert r["abort_rate"] == 1.0
            assert r["final_per_sifted_mean"] == 0.0
    assert e09.main(["--plot-only", "--out-root", str(tmp_path)]) == 0


def test_e10_theory_points():
    t = e10.theory()
    assert t["zx"] == {"qber": 0.25, "info": 0.5}
    assert t["breidbart"]["info"] == pytest.approx(0.399, abs=1e-3)
    assert t["universal"]["qber"] == pytest.approx(1 / 6)
    assert t["phase_covariant"]["qber"] == pytest.approx(0.146447, abs=1e-6)
    assert t["_thresholds"]["shor_preskill"] == pytest.approx(0.110028, abs=1e-6)


def test_e10_main_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(e10, "QUICK", e10.E10Config(fractions=(1.0,), runs=2, pulses=20_000))
    assert e10.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e10_attack_comparison.{ext}").exists()
    sim = json.loads((tmp_path / "results" / "e10_attack_comparison.json").read_text())["data"][
        "simulated"
    ]
    assert len(sim) == 4
    for r in sim:
        assert r["qber"] == pytest.approx(r["qber_theory"], abs=0.02)
        assert r["info"] == pytest.approx(r["info_theory"], abs=0.04)
    assert e10.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
