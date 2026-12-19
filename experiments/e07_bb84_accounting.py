"""E7: BB84 key accounting for one run, and Cascade's success rate and efficiency.

Part 1 (the accounting table): one complete BB84 run (NumPy engine):
pulses → detected → sifted → after estimation → after Cascade → after
verification → final key, with the bits disclosed at every step. Single-photon
source; misalignment ``e_det = 3 %`` on an otherwise ideal channel, an
*illustrative* setting (realistic channel parameters come in Phase 8).

Part 2 (Cascade acceptance, PLAN.md Phase 7): independent frames with
i.i.d. errors at rate ``Q`` (binary symmetric channel), original Cascade
(``k_1 = ⌈0.73/Q⌉``, 4 passes) with ``Q`` known exactly. Reported per (n, Q): the
fraction of frames with no residual error (Wilson 95 % interval) and the
efficiency ``f = leak/(n·h(Q_frame))``.

Usage: ``python experiments/e07_bb84_accounting.py [--quick] [--seed S] [--plot-only]``.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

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
from qcrypto.qkd.bb84 import BB84Config, finish_bb84, run_bb84
from qcrypto.qkd.cascade import cascade
from qcrypto.qkd.channel import Channel

NAME = "e07_bb84_accounting"
DEFAULT_SEED = 20261207
E_DET = 0.03
QBERS = (0.01, 0.02, 0.03, 0.05, 0.07, 0.10)


@dataclass(frozen=True)
class E7Config:
    """Pulses for the accounting run; frames per (n, Q) for the Cascade sweep."""

    pulses: int
    qbers: tuple[float, ...]
    trials: tuple[tuple[int, int], ...]  # (frame length, number of frames)


FULL = E7Config(pulses=1_000_000, qbers=QBERS, trials=((10_000, 1000), (100_000, 300)))
QUICK = E7Config(pulses=100_000, qbers=(0.02, 0.05, 0.10), trials=((10_000, 50), (100_000, 5)))


def accounting_run(pulses: int, rng: np.random.Generator) -> dict[str, object]:
    """One complete BB84 run; returns its accounting table and summary numbers."""
    run_rng, finish_rng = spawn_rngs(rng, 2)
    run = run_bb84(BB84Config(pulses), run_rng, channel=Channel(e_det=E_DET))
    final, seconds = timed(lambda: finish_bb84(run, finish_rng))
    table = final.accounting()
    print("  stage                                      bits   disclosed")
    for row in table:
        print(f"  {row['stage']:<38s} {row['bits']:>10,d} {row['disclosed']:>10,d}  {row['note']}")
    return {
        "table": table,
        "keys_match": final.keys_match,
        "final_bits": int(final.alice_final.size),
        "final_per_pulse": final.alice_final.size / pulses,
        "cascade_efficiency": final.cascade.efficiency() if final.cascade else None,
        "postprocessing_seconds": seconds,
    }


def cascade_sweep(config: E7Config, rng: np.random.Generator) -> list[dict[str, object]]:
    """Success rate and efficiency of Cascade per (frame length, QBER)."""
    rows = []
    for n, trials in config.trials:
        for q in config.qbers:
            gen = spawn_rngs(rng, 1)[0]
            ok, fs, leaks = 0, [], []
            for _ in range(trials):
                a = gen.integers(0, 2, n, dtype=np.uint8)
                b = a ^ (gen.random(n) < q).astype(np.uint8)
                res = cascade(a, b, q, gen)
                ok += res.success
                fs.append(res.efficiency())
                leaks.append(res.leaked_bits)
            ci = wilson_interval(ok, trials, 0.95)
            rows.append(
                {
                    "n": n,
                    "qber": q,
                    "trials": trials,
                    "successes": ok,
                    "success_rate": ok / trials,
                    "success_ci95_low": ci.low,
                    "success_ci95_high": ci.high,
                    "f_mean": float(np.mean(fs)),
                    "f_std": float(np.std(fs, ddof=1)) if trials > 1 else 0.0,
                    "leak_mean": float(np.mean(leaks)),
                }
            )
            print(
                f"  n={n:>6d} Q={q:.2f}: {ok}/{trials} corrected "
                f"(95% CI low {ci.low:.4f}), f = {np.mean(fs):.3f}"
            )
    return rows


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Left: bits per protocol stage. Right: Cascade efficiency vs QBER."""
    apply_style()
    import matplotlib.pyplot as plt

    fig, (ax_a, ax_c) = plt.subplots(
        1, 2, figsize=(13, 4.8), constrained_layout=True, gridspec_kw={"width_ratios": [1.3, 1]}
    )
    table = data["accounting"]["table"]
    stages = [r["stage"] for r in table][::-1]
    bits = [r["bits"] for r in table][::-1]
    disclosed = [r["disclosed"] for r in table][::-1]
    y = np.arange(len(stages))
    ax_a.barh(y, bits, height=0.6, color=SERIES[0], label="Key bits at this stage")
    ax_a.barh(y, disclosed, height=0.25, color=SERIES[1], label="Bits disclosed at this step")
    for yi, b, d in zip(y, bits, disclosed, strict=True):
        label = f" {b:,}" + (f"   (disclosed {d:,})" if d else "")
        ax_a.text(b, yi, label, va="center", fontsize=8, color=TEXT_SECONDARY)
    ax_a.set_yticks(y, stages, fontsize=8.5)
    ax_a.set_xlabel("Bits")
    ax_a.set_xlim(0, max(bits) * 1.45)
    acc = data["accounting"]
    ax_a.set_title(
        f"One BB84 run: {acc['final_bits']:,} final bits "
        f"({acc['final_per_pulse']:.3f} per pulse), keys match: {acc['keys_match']}"
    )
    ax_a.legend(fontsize=8, loc="lower right")

    markers = ("o", "s", "^")
    for (n, _), color, marker in zip(
        sorted({(r["n"], 0) for r in data["cascade"]}), SERIES, markers, strict=False
    ):
        sel = [r for r in data["cascade"] if r["n"] == n]
        q = [r["qber"] for r in sel]
        ax_c.errorbar(
            q,
            [r["f_mean"] for r in sel],
            yerr=[r["f_std"] for r in sel],
            marker=marker,
            color=color,
            capsize=3,
            label=f"n = {n:,} ({sel[0]['trials']} frames per point)",
        )
        for r in sel:
            if r["successes"] < r["trials"]:
                ax_c.annotate(
                    f"{r['trials'] - r['successes']} failed",
                    (r["qber"], r["f_mean"]),
                    textcoords="offset points",
                    xytext=(4, 6),
                    fontsize=7.5,
                    color=TEXT_SECONDARY,
                )
    ax_c.axhline(1.0, color=TEXT_SECONDARY, linestyle=":", linewidth=1, label="Shannon limit f = 1")
    ax_c.set_xlabel("QBER Q")
    ax_c.set_ylabel("Efficiency f = leak / (n·h(Q))")
    total = sum(r["trials"] for r in data["cascade"])
    ok = sum(r["successes"] for r in data["cascade"])
    ax_c.set_title(f"Original Cascade, 4 passes: {ok:,}/{total:,} frames fully corrected")
    ax_c.set_ylim(0.95, None)
    ax_c.legend(fontsize=8, loc="lower right")
    fig.text(
        0.5,
        -0.05,
        f"Left: single-photon source, misalignment e_det = {E_DET:.0%} (illustrative), "
        "sample 10 % for estimation, 64-bit verification hash, ℓ = ⌊n(1 − h(Q_ph)) − leak − 64⌋ "
        "with Q_ph the 95 % upper bound. Right: error bars ±1 s.d. over frames.",
        ha="center",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    save_figure(fig, paths, NAME)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = base_parser(__doc__.splitlines()[0], DEFAULT_SEED).parse_args(argv)
    paths = ExperimentPaths.at(args.out_root)
    if args.plot_only:
        data = load_json(paths, NAME)["data"]
    else:
        config = QUICK if args.quick else FULL
        mode = "quick" if args.quick else "full"
        print(f"E7: BB84 accounting and Cascade ({mode}, seed {args.seed})")
        acc_rng, sweep_rng = spawn_rngs(make_rng(args.seed), 2)
        data = {
            "accounting": accounting_run(config.pulses, acc_rng),
            "cascade": cascade_sweep(config, sweep_rng),
            "e_det": E_DET,
        }
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, data["cascade"])
        save_csv(paths, f"{NAME}_table", data["accounting"]["table"])
    plot(data, paths)
    print(f"E7: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
