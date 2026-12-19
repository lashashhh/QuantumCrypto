"""E6: order-finding success probability vs two-qubit depolarizing error rate.

The semiclassical gate-level circuits for ``N = 15, a = 7`` and ``N = 21, a = 2``
are run on Aer with ``qcrypto.quantum.noise.depolarizing_noise_model``:
depolarizing ``λ₂ = p2`` on every CX, ``λ₁ = p2/10`` on SX and X, noiseless RZ,
and readout flips with probability ``p2`` (modelling assumptions, one knob).
Each shot is post-processed as in Shor's algorithm. A shot succeeds if it returns
the true order.

Reference lines:

* ``P_ideal``: exact noiseless success probability
  (``order_finding.success_probability``);
* ``P_random``: success probability of a uniformly random outcome
  (``order_finding.random_guess_success_probability``), what a fully
  depolarized circuit gives;
* the no-error-event heuristic ``F·P_ideal + (1 − F)·P_random`` with
  ``F = (1 − 15p2/16)^{#cx}·(1 − 3p1/4)^{#sx+#x}·(1 − r)^{#measure}``, using the
  gate counts of the transpiled circuit.

**Threshold.** The output is called *indistinguishable from random* at the
smallest swept ``p2`` whose 99 % Wilson interval for the success rate reaches
down to ``P_random``. The heuristic's own scale is ``p2(F = 1/2)``.

Usage: ``python experiments/e06_noise.py [--quick] [--seed S] [--plot-only]``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from qiskit import transpile

from qcrypto.common.experiment import (
    ExperimentPaths,
    base_parser,
    load_json,
    run_metadata,
    save_csv,
    save_figure,
    save_json,
    timed,
)
from qcrypto.common.plotting import SERIES, TEXT_SECONDARY, apply_style
from qcrypto.common.rng import make_rng, spawn_rngs
from qcrypto.common.stats import wilson_interval
from qcrypto.quantum.noise import (
    NOISE_BASIS,
    depolarizing_noise_model,
    model_success_probability,
    no_error_probability,
    noisy_counts,
)
from qcrypto.quantum.order_finding import (
    default_num_bits,
    random_guess_success_probability,
    semiclassical_order_finding_circuit,
    success_probability,
)
from qcrypto.quantum.postprocess import find_order, multiplicative_order

NAME = "e06_noise"
DEFAULT_SEED = 20261206
CASES = ((15, 7), (21, 2))
CASE_COLORS = {15: SERIES[0], 21: SERIES[1]}
CASE_MARKERS = {15: "o", 21: "s"}
GRID = (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2)


@dataclass(frozen=True)
class E6Config:
    """Error-rate grid and shots per point for each modulus."""

    grid_15: tuple[float, ...]
    grid_21: tuple[float, ...]
    shots_15: int
    shots_21: int

    def grid(self, n_mod: int) -> tuple[float, ...]:
        """Return the p2 values swept for ``n_mod``."""
        return self.grid_15 if n_mod == 15 else self.grid_21

    def shots(self, n_mod: int) -> int:
        """Return the shots per point for ``n_mod``."""
        return self.shots_15 if n_mod == 15 else self.shots_21


FULL = E6Config(grid_15=GRID, grid_21=GRID, shots_15=300, shots_21=150)
QUICK = E6Config(grid_15=(1e-4, 1e-3, 1e-2), grid_21=(1e-4, 1e-2), shots_15=40, shots_21=20)


def gate_counts(n_mod: int, a: int) -> dict[str, int]:
    """Return gate counts of the transpiled semiclassical circuit (what the noise acts on)."""
    compiled = transpile(
        semiclassical_order_finding_circuit(a, n_mod),
        basis_gates=list(NOISE_BASIS),
        optimization_level=0,
    )
    ops = compiled.count_ops()
    return {k: int(ops.get(k, 0)) for k in ("cx", "sx", "x", "rz", "measure", "reset")}


def p2_at_half(counts: dict[str, int]) -> float:
    """``p2`` at which the no-error probability F equals 1/2 (bisection in log space)."""
    lo, hi = 1e-9, 0.5
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if no_error_probability(counts, mid) > 0.5:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def run(config: E6Config, seed: int) -> dict[str, object]:
    """Sweep the error rate for each case and collect success rates and references."""
    jobs = [(n_mod, a, p2) for n_mod, a in CASES for p2 in config.grid(n_mod)]
    rngs = spawn_rngs(make_rng(seed), len(jobs))
    cases: dict[int, dict[str, object]] = {}
    for n_mod, a in CASES:
        counts = gate_counts(n_mod, a)
        cases[n_mod] = {
            "N": n_mod,
            "a": a,
            "order": multiplicative_order(a, n_mod),
            "num_bits": default_num_bits(n_mod),
            "p_ideal": success_probability(a, n_mod),
            "p_random": random_guess_success_probability(a, n_mod),
            "gate_counts": counts,
            "p2_model_half": p2_at_half(counts),
            "points": [],
        }
    circuits = {n: semiclassical_order_finding_circuit(a, n) for n, a in CASES}
    for (n_mod, a, p2), gen in zip(jobs, rngs, strict=True):
        case = cases[n_mod]
        shots, t, r = config.shots(n_mod), case["num_bits"], case["order"]
        out, seconds = timed(
            lambda n=n_mod, p=p2, s=shots, g=gen: noisy_counts(
                circuits[n], depolarizing_noise_model(p), s, g
            )
        )
        hits = sum(c for y, c in out.items() if find_order(a, n_mod, y, t) == r)
        ci95 = wilson_interval(hits, shots, 0.95)
        ci99 = wilson_interval(hits, shots, 0.99)
        model = model_success_probability(
            no_error_probability(case["gate_counts"], p2), case["p_ideal"], case["p_random"]
        )
        case["points"].append(
            {
                "p2": p2,
                "shots": shots,
                "hits": hits,
                "rate": hits / shots,
                "ci95_low": ci95.low,
                "ci95_high": ci95.high,
                "ci99_low": ci99.low,
                "model": model,
                "seconds": seconds,
            }
        )
        print(
            f"  N={n_mod} p2={p2:.0e} {hits:3d}/{shots} = {hits / shots:.3f} "
            f"(model {model:.3f}, random {case['p_random']:.3f}) {seconds:.1f}s"
        )
    for case in cases.values():
        threshold = next(
            (pt["p2"] for pt in case["points"] if pt["ci99_low"] <= case["p_random"]), None
        )
        case["p2_indistinguishable"] = threshold
    return {"cases": list(cases.values())}


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Success rate vs p2 (log x) with ideal, random and model lines, one colour per N."""
    apply_style()
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    all_p = [pt["p2"] for case in data["cases"] for pt in case["points"]]
    xs = np.logspace(math.log10(min(all_p)) - 0.2, math.log10(max(all_p)) + 0.2, 200)
    notes = []
    for case in data["cases"]:
        n_mod = case["N"]
        color, marker = CASE_COLORS[n_mod], CASE_MARKERS[n_mod]
        pts = case["points"]
        p = np.array([pt["p2"] for pt in pts])
        rate = np.array([pt["rate"] for pt in pts])
        err = np.array(
            [rate - [pt["ci95_low"] for pt in pts], [pt["ci95_high"] for pt in pts] - rate]
        )
        label = f"N = {n_mod}, a = {case['a']} ({case['gate_counts']['cx']:,} CX)"
        ax.errorbar(
            p,
            rate,
            yerr=err,
            marker=marker,
            linestyle="none",
            color=color,
            capsize=2.5,
            markersize=6,
            label=f"{label}: simulated",
        )
        model = [
            model_success_probability(
                no_error_probability(case["gate_counts"], x), case["p_ideal"], case["p_random"]
            )
            for x in xs
        ]
        ax.plot(
            xs,
            model,
            color=color,
            linestyle="--",
            linewidth=1.4,
            label=f"N = {n_mod}: no-error-event model",
        )
        ax.axhline(case["p_ideal"], color=color, linewidth=0.9, alpha=0.6)
        ax.axhline(case["p_random"], color=color, linewidth=1.1, linestyle=":")
        thr = case["p2_indistinguishable"]
        notes.append(
            f"N = {n_mod}: indistinguishable from random at p2 ≈ "
            + (f"{thr:.0e}" if thr is not None else "> grid")
            + f"; model F = 1/2 at {case['p2_model_half']:.1e}"
        )
    ax.set_xscale("log")
    ax.set_ylim(0, 0.6)
    ax.set_xlabel("Two-qubit depolarizing parameter p2 (p1 = p2/10, readout = p2)")
    ax.set_ylabel("P(one run returns the order)")
    ax.set_title("Shor's order finding under depolarizing noise (semiclassical circuits)")
    ax.legend(fontsize=8, loc="upper right")
    ax.text(
        0.02,
        0.03,
        "\n".join(notes),
        transform=ax.transAxes,
        fontsize=8.5,
        color=TEXT_SECONDARY,
        va="bottom",
    )
    fig.text(
        0.5,
        -0.05,
        "Thin solid: noiseless P_ideal. Dotted: P_random (uniform outcomes). Error bars: 95 % "
        "Wilson. Threshold: first p2 whose 99 % interval reaches P_random.",
        ha="center",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    save_figure(fig, paths, NAME)
    plt.close(fig)


def _csv_rows(data: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "N": case["N"],
            "a": case["a"],
            **pt,
            "p_ideal": case["p_ideal"],
            "p_random": case["p_random"],
        }
        for case in data["cases"]
        for pt in case["points"]
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = base_parser(__doc__.splitlines()[0], DEFAULT_SEED).parse_args(argv)
    paths = ExperimentPaths.at(args.out_root)
    if args.plot_only:
        data = load_json(paths, NAME)["data"]
    else:
        config = QUICK if args.quick else FULL
        print(f"E6: noise sweep ({'quick' if args.quick else 'full'}, seed {args.seed})")
        data = run(config, args.seed)
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, _csv_rows(data))
        for case in data["cases"]:
            print(
                f"  N={case['N']}: indistinguishable at p2 = {case['p2_indistinguishable']}, "
                f"model F=1/2 at {case['p2_model_half']:.2e}"
            )
    plot(data, paths)
    print(f"E6: wrote {paths.results / NAME}.json/.csv and {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
