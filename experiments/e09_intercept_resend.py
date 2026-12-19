"""E9: partial intercept-resend: QBER, abort probability and final key vs attacked fraction p.

Single-photon source, ideal channel (so every error is Eve's). Eve attacks each
pulse with probability ``p``, measuring in a random Z/X basis or in the Breidbart
basis, and resends. Each run goes through the full pipeline: sifting, 10 % sample
for estimation (abort if the estimate exceeds 11 %), Cascade, 64-bit verification
and Toeplitz privacy amplification (``ℓ = ⌊n(1 − h(Q_ph)) − leak − 64⌋``).

Theory: QBER = p/4 for both attacks; the abort probability is the binomial tail
``P[Binom(m, p/4) > 0.11·m]`` for a sample of ``m`` bits; the asymptotic
Shor–Preskill key fraction ``1 − 2h(p/4)`` is drawn for reference.

Usage: ``python experiments/e09_intercept_resend.py [--quick] [--seed S] [--plot-only]``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binom

from qcrypto.common.entropy import binary_entropy
from qcrypto.common.experiment import (
    ExperimentPaths,
    base_parser,
    load_json,
    run_metadata,
    save_csv,
    save_figure,
    save_json,
)
from qcrypto.common.plotting import SERIES, TEXT_SECONDARY, apply_style
from qcrypto.common.rng import make_rng, spawn_rngs
from qcrypto.common.stats import clopper_pearson_interval, wilson_interval
from qcrypto.qkd.attacks.information import eve_information
from qcrypto.qkd.attacks.intercept_resend import BreidbartInterceptResend, InterceptResend
from qcrypto.qkd.bb84 import BB84Config, finish_bb84, run_bb84
from qcrypto.qkd.estimation import DEFAULT_ABORT_THRESHOLD

NAME = "e09_intercept_resend"
DEFAULT_SEED = 20261209
SAMPLE_FRACTION = 0.1
ATTACKS = {"zx": InterceptResend, "breidbart": BreidbartInterceptResend}
LABELS = {"zx": "Z/X intercept-resend", "breidbart": "Breidbart intercept-resend"}


@dataclass(frozen=True)
class E9Config:
    """Attacked fractions, runs per fraction and pulses per run."""

    fractions: tuple[float, ...]
    runs: int
    pulses: int


FULL = E9Config(fractions=tuple(np.round(np.linspace(0, 1, 21), 3)), runs=40, pulses=200_000)
QUICK = E9Config(fractions=(0.0, 0.2, 0.4, 0.44, 0.6, 1.0), runs=4, pulses=20_000)


def abort_probability(p: float, sample_size: int) -> float:
    """``P[k > 0.11·m]`` for ``k ~ Binom(m, p/4)`` (the estimate strictly above 11 %)."""
    return float(binom.sf(math.floor(DEFAULT_ABORT_THRESHOLD * sample_size), sample_size, p / 4))


def sweep(config: E9Config, rng: np.random.Generator) -> list[dict[str, float]]:
    """Run every (attack, p) combination ``config.runs`` times through the full pipeline."""
    rows = []
    for attack, cls in ATTACKS.items():
        for p in config.fractions:
            errors = sifted = aborts = 0
            finals, infos, samples = [], [], []
            for run_rng in spawn_rngs(rng, config.runs):
                a, b = spawn_rngs(run_rng, 2)
                run = run_bb84(
                    BB84Config(config.pulses, sample_fraction=SAMPLE_FRACTION), a, eve=cls(p)
                )
                s = run.sifted
                errors += int(np.sum(run.alice_bits[s] != run.bob_bits[s]))
                sifted += s.size
                samples.append(run.estimate.sample_size)
                infos.append(eve_information(run))
                fin = finish_bb84(run, b)
                aborts += fin.aborted
                finals.append(fin.alice_final.size / s.size)
            ci = clopper_pearson_interval(errors, sifted, 0.95)
            ab = wilson_interval(aborts, config.runs, 0.95)
            m = round(float(np.mean(samples)))
            rows.append(
                {
                    "attack": attack,
                    "p": float(p),
                    "qber": errors / sifted,
                    "qber_low": ci.low,
                    "qber_high": ci.high,
                    "qber_theory": p / 4,
                    "qber_in_ci": bool(ci.low <= p / 4 <= ci.high),
                    "eve_information": float(np.mean(infos)),
                    "abort_rate": aborts / config.runs,
                    "abort_low": ab.low,
                    "abort_high": ab.high,
                    "abort_theory": abort_probability(p, m),
                    "final_per_sifted_mean": float(np.mean(finals)),
                    "final_per_sifted_sd": float(np.std(finals, ddof=1)) if config.runs > 1 else 0,
                    "sample_size": m,
                }
            )
            print(
                f"  {attack:<9s} p={p:.2f}: QBER {errors / sifted:.4f} (theory {p / 4:.4f}), "
                f"I(A:E) {np.mean(infos):.3f}, aborted {aborts}/{config.runs}, "
                f"final/sifted {np.mean(finals):.3f}"
            )
    return rows


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Three panels: QBER, abort probability and final key per sifted bit vs p."""
    apply_style()
    import matplotlib.pyplot as plt

    rows = data["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    pp = np.linspace(0, 1, 201)
    m = rows[0]["sample_size"]
    markers = {"zx": "o", "breidbart": "s"}
    # Both attacks give the same QBER, aborts and key: Z/X as large open circles,
    # Breidbart as small filled squares, so neither hides the other.
    style = {
        "zx": {"markersize": 10, "markerfacecolor": "none", "markeredgewidth": 1.6},
        "breidbart": {"markersize": 5, "markeredgecolor": "white", "markeredgewidth": 0.6},
    }
    for (attack, label), color in zip(LABELS.items(), SERIES, strict=False):
        sel = [r for r in rows if r["attack"] == attack]
        p = np.array([r["p"] for r in sel])
        q = np.array([r["qber"] for r in sel])
        err = [q - [r["qber_low"] for r in sel], [r["qber_high"] for r in sel] - q]
        axes[0].errorbar(
            p,
            q,
            yerr=err,
            fmt=markers[attack],
            color=color,
            label=label,
            capsize=2,
            **style[attack],
        )
        ab = np.array([r["abort_rate"] for r in sel])
        ab_err = [ab - [r["abort_low"] for r in sel], [r["abort_high"] for r in sel] - ab]
        axes[1].errorbar(
            p,
            ab,
            yerr=ab_err,
            fmt=markers[attack],
            color=color,
            label=label,
            capsize=2,
            **style[attack],
        )
        fk = np.array([r["final_per_sifted_mean"] for r in sel])
        axes[2].errorbar(
            p,
            fk,
            yerr=[r["final_per_sifted_sd"] for r in sel],
            fmt=markers[attack],
            color=color,
            label=label,
            capsize=2,
            **style[attack],
        )
    axes[0].plot(
        pp, pp / 4, color=TEXT_SECONDARY, linestyle="--", linewidth=1.2, label="Theory: p/4"
    )
    axes[0].axhline(DEFAULT_ABORT_THRESHOLD, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    axes[0].text(
        0.01,
        DEFAULT_ABORT_THRESHOLD + 0.004,
        "abort threshold 11 %",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    axes[0].set(
        xlabel="Attacked fraction p", ylabel="Sifted QBER", title="QBER = p/4 for both attacks"
    )
    axes[1].plot(
        pp,
        [abort_probability(x, m) for x in pp],
        color=TEXT_SECONDARY,
        linestyle="--",
        linewidth=1.2,
        label=f"Theory: P[Binom({m}, p/4) > 0.11 m]",
    )
    axes[1].set(
        xlabel="Attacked fraction p",
        ylabel="Abort probability",
        title=f"Protocol aborts above p ≈ {4 * DEFAULT_ABORT_THRESHOLD:.2f}",
    )
    sp = np.clip(1 - 2 * binary_entropy(pp / 4), 0, None)
    axes[2].plot(
        pp,
        sp,
        color=TEXT_SECONDARY,
        linestyle="--",
        linewidth=1.2,
        label="Shor–Preskill 1 − 2h(p/4) (asymptotic, ideal EC)",
    )
    axes[2].set(
        xlabel="Attacked fraction p",
        ylabel="Final key bits per sifted bit",
        title="Secret key after Cascade + privacy amplification",
    )
    for ax, loc in zip(axes, ("upper left", "center right", "upper right"), strict=True):
        ax.set_xlim(-0.02, 1.02)
        ax.legend(fontsize=8, loc=loc)
    fig.text(
        0.5,
        -0.06,
        f"Single photons, ideal channel; {data['config']['runs']} runs of "
        f"{data['config']['pulses']:,} pulses per point; 10 % of the sifted key sampled for "
        "estimation. Error bars: 95 % Clopper–Pearson (QBER), Wilson (abort), ±1 s.d. (key). "
        "Aborted runs count as zero key.",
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
        print(f"E9: partial intercept-resend ({mode}, seed {args.seed})")
        rows = sweep(config, make_rng(args.seed))
        data = {"rows": rows, "config": asdict(config)}
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, rows)
    plot(data, paths)
    print(f"E9: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
