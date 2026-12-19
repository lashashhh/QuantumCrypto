"""E10: QBER vs Eve's information I(A:E) for every attack, on one figure.

Single photons, ideal channel. For each attack (Z/X and Breidbart intercept-resend,
universal and phase-covariant cloner) a fraction ``p`` of pulses is attacked; QBER
and ``I(A:E)`` per sifted bit both scale with ``p``, so each attack traces a straight
line from the origin to its full-strength point. Lines: exact values (closed form
or density matrices). Markers: simulated runs (mean ± s.e.), with ``I(A:E)``
estimated from Eve's recorded guesses and the public bases.

Reference curves: the optimal individual attack (Fuchs et al. 1997, eq. 65),
Alice–Bob information ``I(A:B) = 1 − h(Q)``, and the Shor–Preskill threshold 11 %.

Usage: ``python experiments/e10_attack_comparison.py [--quick] [--seed S] [--plot-only]``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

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
from qcrypto.qkd.attacks.cloning import (
    CloningAttack,
    bob_error_rate,
    phase_covariant_cloner,
    universal_cloner,
)
from qcrypto.qkd.attacks.cloning import eve_information as cloner_information
from qcrypto.qkd.attacks.information import (
    breidbart_theory,
    eve_information,
    fuchs_bound,
    fuchs_threshold,
    intercept_resend_theory,
)
from qcrypto.qkd.attacks.intercept_resend import BreidbartInterceptResend, InterceptResend
from qcrypto.qkd.bb84 import BB84Config, Eavesdropper, run_bb84
from qcrypto.qkd.keyrate import shor_preskill_threshold

NAME = "e10_attack_comparison"
DEFAULT_SEED = 20261210


def _attacks() -> dict[str, tuple[str, Callable[[float], Eavesdropper], float, float]]:
    """Name -> (label, factory(p), full QBER, full I(A:E))."""
    u, pc = universal_cloner(), phase_covariant_cloner()
    ir, bb = intercept_resend_theory(), breidbart_theory()
    return {
        "zx": ("Z/X intercept-resend", InterceptResend, ir.qber, ir.information),
        "breidbart": (
            "Breidbart intercept-resend",
            BreidbartInterceptResend,
            bb.qber,
            bb.information,
        ),
        "universal": (
            "Universal cloner (Bužek–Hillery)",
            lambda p: CloningAttack(u, p),
            bob_error_rate(u),
            cloner_information(u),
        ),
        "phase_covariant": (
            "Phase-covariant cloner (Bruß et al.)",
            lambda p: CloningAttack(pc, p),
            bob_error_rate(pc),
            cloner_information(pc),
        ),
    }


@dataclass(frozen=True)
class E10Config:
    """Attacked fractions simulated, repetitions and pulses per run."""

    fractions: tuple[float, ...]
    runs: int
    pulses: int


FULL = E10Config(fractions=(0.25, 0.5, 0.75, 1.0), runs=8, pulses=400_000)
QUICK = E10Config(fractions=(0.5, 1.0), runs=2, pulses=30_000)


def simulate(config: E10Config, rng: np.random.Generator) -> list[dict[str, float]]:
    """Simulate (QBER, I(A:E)) points per attack and fraction."""
    rows = []
    for name, (_, factory, q_full, i_full) in _attacks().items():
        for p in config.fractions:
            qs, infos = [], []
            for r in spawn_rngs(rng, config.runs):
                run = run_bb84(BB84Config(config.pulses, abort_threshold=0.5), r, eve=factory(p))
                qs.append(run.sifted_qber())
                infos.append(eve_information(run))
            n = config.runs
            rows.append(
                {
                    "attack": name,
                    "p": p,
                    "qber": float(np.mean(qs)),
                    "qber_se": float(np.std(qs, ddof=1) / math.sqrt(n)),
                    "info": float(np.mean(infos)),
                    "info_se": float(np.std(infos, ddof=1) / math.sqrt(n)),
                    "qber_theory": p * q_full,
                    "info_theory": p * i_full,
                }
            )
            print(
                f"  {name:<16s} p={p:.2f}: QBER {np.mean(qs):.4f} ({p * q_full:.4f})  "
                f"I(A:E) {np.mean(infos):.4f} ({p * i_full:.4f})"
            )
    return rows


def theory() -> dict[str, dict[str, float]]:
    """Full-strength exact points and the reference thresholds."""
    pts = {k: {"qber": v[2], "info": v[3]} for k, v in _attacks().items()}
    pts["_thresholds"] = {
        "shor_preskill": shor_preskill_threshold(),
        "fuchs_crossing": fuchs_threshold(),
    }
    return pts


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """QBER on x, I(A:E) on y; attack lines, simulated points and reference curves."""
    apply_style()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.5, 6.2), constrained_layout=True)
    d = np.linspace(0, 0.3, 301)
    ax.plot(
        d,
        fuchs_bound(d),
        color=TEXT_SECONDARY,
        linewidth=1.6,
        linestyle="-",
        label="Optimal individual attack (Fuchs et al. 1997)",
    )
    ax.plot(
        d,
        1 - binary_entropy(d),
        color=TEXT_SECONDARY,
        linewidth=1.2,
        linestyle="--",
        label="Alice–Bob information I(A:B) = 1 − h(Q)",
    )
    th = data["theory"]["_thresholds"]
    ax.axvline(th["shor_preskill"], color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)
    ax.text(
        th["shor_preskill"] + 0.002,
        0.62,
        "Shor–Preskill\nthreshold 11.0 %",
        fontsize=8,
        color=TEXT_SECONDARY,
        va="top",
    )
    markers = {"zx": "o", "breidbart": "s", "universal": "^", "phase_covariant": "D"}
    labels = {k: v[0] for k, v in _attacks().items()}
    for name, color in zip(labels, SERIES, strict=False):
        full = data["theory"][name]
        ax.plot(
            [0, full["qber"]],
            [0, full["info"]],
            color=color,
            linewidth=2,
            label=f"{labels[name]}: Q = {full['qber']:.3f}, I = {full['info']:.3f}",
        )
        pts = [r for r in data["simulated"] if r["attack"] == name]
        ax.errorbar(
            [r["qber"] for r in pts],
            [r["info"] for r in pts],
            xerr=[r["qber_se"] for r in pts],
            yerr=[r["info_se"] for r in pts],
            fmt=markers[name],
            color=color,
            markersize=7,
            capsize=2,
            markeredgecolor="white",
            markeredgewidth=1,
        )
    ax.set_xlim(0, 0.3)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Sifted QBER Q")
    ax.set_ylabel("Eve's information I(A:E) (bits per sifted bit)")
    ax.set_title("Every attack's information costs errors; key needs Q < 11 %")
    ax.legend(fontsize=8, loc="upper left")
    fractions = ", ".join(f"{x:g}" for x in sorted({r["p"] for r in data["simulated"]}))
    fig.text(
        0.5,
        -0.03,
        "Single photons, ideal channel. Lines: exact (fraction p of pulses attacked, 0 ≤ p ≤ 1); "
        f"markers: simulation at p = {fractions} (mean ± s.e.). Fuchs curve: "
        "I = 1 − h(1/2 + √(Q(1 − Q))), crossing I(A:B) at Q = 0.146.",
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
        print(f"E10: attack comparison ({mode}, seed {args.seed})")
        data = {"theory": theory(), "simulated": simulate(config, make_rng(args.seed))}
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, data["simulated"])
    plot(data, paths)
    print(f"E10: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
