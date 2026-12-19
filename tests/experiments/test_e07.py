"""Smoke and known-answer tests for experiment E7 (tiny configuration)."""

import importlib.util
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e07 = _load("e07_bb84_accounting")


def test_e07_main_end_to_end(tmp_path, monkeypatch):
    tiny = e07.E7Config(pulses=20_000, qbers=(0.03, 0.08), trials=((2000, 3),))
    monkeypatch.setattr(e07, "QUICK", tiny)
    assert e07.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for ext in ("pdf", "png"):
        assert (tmp_path / "figures" / f"e07_bb84_accounting.{ext}").exists()
    for name in ("e07_bb84_accounting.csv", "e07_bb84_accounting_table.csv"):
        assert (tmp_path / "results" / name).exists()
    data = json.loads((tmp_path / "results" / "e07_bb84_accounting.json").read_text())["data"]
    acc = data["accounting"]
    assert acc["keys_match"]
    bits = [r["bits"] for r in acc["table"]]
    assert bits[0] == 20_000
    assert all(a >= b for a, b in itertools.pairwise(bits))  # monotone shrinkage
    assert 0 < acc["final_bits"] < bits[3]
    assert len(data["cascade"]) == 2
    for row in data["cascade"]:
        assert row["success_ci95_low"] <= row["success_rate"] <= row["success_ci95_high"]
        assert row["f_mean"] > 1.0
    assert e07.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
