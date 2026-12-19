"""Smoke and known-answer tests for experiments E5 and E6 (tiny configurations)."""

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from qcrypto.common.experiment import ExperimentPaths
from qcrypto.quantum.noise import no_error_probability

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


e05 = _load("e05_resources")
e06 = _load("e06_noise")


def test_balanced_semiprime_known_values():
    assert [e05.balanced_semiprime(n) for n in (4, 5, 6, 8)] == [15, 21, 55, 253]
    with pytest.raises(ValueError, match="no balanced"):
        e05.balanced_semiprime(3)


def test_e05_counts_fits_and_published():
    rows = e05.count_sizes(e05.E5Config(sizes=(4, 5, 6)))
    assert len(rows) == 6
    exact = [r for r in rows if r["variant"] == "exact"]
    approx = [r for r in rows if r["variant"] == "approx"]
    assert [r["qubits_full"] for r in exact] == [18, 22, 26]
    assert [r["qubits_semiclassical"] for r in exact] == [11, 13, 15]
    assert all(e["cx"] >= a["cx"] for e, a in zip(exact, approx, strict=True))
    fits = e05.fit_and_extrapolate(rows)
    assert set(fits) == {"exact", "approx"}
    f = fits["exact"]["cx"]
    assert f["fit_sizes"] == [4, 5, 6]  # fallback: fewer than three sizes >= FIT_MIN_N
    assert 2 < f["exponent"] < 5
    assert f["extrapolated"][2048] > f["extrapolated"][1024]
    pub = e05.published()
    assert pub["gidney_2025"] == {"logical_qubits": 1399.0, "toffolis": 6.5e9}
    assert pub["gidney_ekera_2021"]["logical_qubits"] == pytest.approx(6189.056)


def test_e05_composed_depth_and_checks():
    rng = np.random.default_rng(3)
    config = e05.E5Config(sizes=(), composed_sizes=(6, 32), sample_constants=2)
    composed = e05.composed_sizes(config, rng)
    assert [(r["n"], r["variant"]) for r in composed] == [
        (6, "exact"),
        (6, "approx"),
        (32, "exact"),
        (32, "approx"),
    ]
    built = e05.count_sizes(e05.E5Config(sizes=(6,)))
    check = e05.sampling_check(built, composed)
    assert set(check) == {"6_exact", "6_approx"}
    assert all(abs(v) < 0.2 for errs in check.values() for v in errs.values())
    slopes = e05.local_exponents(composed)
    assert slopes["exact"]["cx"][0][0] == 32
    assert 3 < slopes["exact"]["cx"][0][1] < 4.5
    # A pure cubic is recovered exactly by the depth fit.
    rows = [{"n": n, "variant": "exact", "depth": 2 * n**3 + 5 * n} for n in range(6, 14)]
    fit = e05.depth_fits(rows)["exact"]
    assert fit["coefficients"] == pytest.approx([2, 0, 5], abs=1e-6)
    assert all(abs(v) < 1e-9 for v in fit["holdout_relative_error"].values())
    assert fit["extrapolated"][2048] == pytest.approx(2 * 2048**3 + 5 * 2048)


def test_e05_accuracy_check_degrees():
    rows = e05.accuracy_check((1,))
    assert rows[0] == {"degree": "exact", "success": pytest.approx(0.5)}
    assert 0 < rows[1]["success"] < 0.5  # degree 1 loses accuracy


def test_e05_classical_curves(tmp_path):
    paths = ExperimentPaths.at(tmp_path)
    assert e05.classical_curves(paths) == {}  # no E1 results yet
    paths.results.mkdir(parents=True, exist_ok=True)
    rows = ["method,bits,operations"]
    for bits in (32, 40):
        rows.append(f"trial_division,{bits},{2 ** (bits / 2) * 3}")
        rows.append(f"pollard_rho_brent,{bits},{2 ** (bits / 4) * 5}")
        rows.append(f"fermat,{bits},1")
    (paths.results / f"{e05.SOURCE}.csv").write_text("\n".join(rows), encoding="utf-8")
    curves = e05.classical_curves(paths)
    assert set(curves) == {"trial_division", "pollard_rho_brent"}
    assert curves["trial_division"]["log10_offset"] == pytest.approx(math.log10(3))
    assert curves["pollard_rho_brent"]["log10_offset"] == pytest.approx(math.log10(5))


def test_e05_main_end_to_end(tmp_path, monkeypatch):
    tiny = e05.E5Config(
        sizes=(4, 5, 6), composed_sizes=(8, 24), sample_constants=1, check_degrees=(1,)
    )
    monkeypatch.setattr(e05, "QUICK", tiny)
    assert e05.main(["--quick", "--out-root", str(tmp_path)]) == 0
    for name in ("e05_resources", "e05_cost_comparison"):
        for ext in ("pdf", "png"):
            assert (tmp_path / "figures" / f"{name}.{ext}").exists()
    assert (tmp_path / "results" / "e05_resources.csv").exists()
    assert (tmp_path / "results" / "e05_resources_composed.csv").exists()
    assert e05.main(["--plot-only", "--out-root", str(tmp_path)]) == 0


def test_e06_p2_at_half():
    counts = {"cx": 1000, "sx": 100, "x": 10, "measure": 8}
    p = e06.p2_at_half(counts)
    assert no_error_probability(counts, p) == pytest.approx(0.5, abs=1e-9)
    # Leading order: ln 2 / (15/16 * cx + 3/40 * (sx + x) + measure)
    assert p == pytest.approx(math.log(2) / (15 / 16 * 1000 + 3 / 40 * 110 + 8), rel=0.01)


def test_e06_run_and_main(tmp_path, monkeypatch):
    tiny = e06.E6Config(grid_15=(1e-5, 2e-2), grid_21=(), shots_15=30, shots_21=0)
    data = e06.run(tiny, seed=1)
    case15, case21 = data["cases"]
    assert (case15["N"], case15["order"], case15["num_bits"]) == (15, 4, 8)
    assert case15["p_ideal"] == pytest.approx(0.5)
    assert case15["p_random"] == pytest.approx(44 / 256)
    assert case15["gate_counts"]["measure"] == 8
    assert case15["gate_counts"]["cx"] > 10_000
    assert [pt["p2"] for pt in case15["points"]] == [1e-5, 2e-2]
    low, high = case15["points"]
    assert low["model"] > high["model"] == pytest.approx(case15["p_random"], abs=1e-6)
    assert case15["p2_indistinguishable"] in (1e-5, 2e-2)
    assert case21["points"] == []
    assert case21["p2_indistinguishable"] is None
    monkeypatch.setattr(e06, "QUICK", tiny)
    assert e06.main(["--quick", "--out-root", str(tmp_path)]) == 0
    assert (tmp_path / "figures" / "e06_noise.png").exists()
    assert e06.main(["--plot-only", "--out-root", str(tmp_path)]) == 0
