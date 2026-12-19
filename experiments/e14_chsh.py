"""E14: BBM92 with a CHSH test: Bell violation vs QBER, and device-independent key rates.

The pair source emits ``|Φ⁺⟩``. Alice measures Z or X; Bob measures Z, X, or at
``±π/4`` (NumPy density matrices, outcomes sampled with Born's rule; see
:mod:`qcrypto.qkd.e91`).

Panel (a): estimated CHSH value ``Ŝ`` against the key error rate ``Q̂`` for two ways
of degrading the pairs: white (Werner) noise, and Eve intercepting a fraction ``λ`` of
pairs and resending product states. Both follow ``S = 2√2(1 − 2Q)``; full
intercept-resend gives ``S = √2 < 2``. Reference lines: the classical bound 2 and
Tsirelson's ``2√2``; the violation is lost at ``Q = (1 − 1/√2)/2 ≈ 14.6 %``.

Panel (b): secret key per key round from the measured ``(Q̂, Ŝ)``:
device-dependent BBM92 ``1 − 2h(Q)`` (zero at 11 %) and the device-independent bound
of Acín et al. (2007), ``1 − h(Q) − h((1 + √((S/2)² − 1))/2)`` (zero at 7.1 %).

Panel (c): distribution of ``Ŝ`` over many short runs (``N`` pairs each), showing how
many pairs a CHSH test needs to separate an honest source from intercept-resend.

Usage: ``python experiments/e14_chsh.py [--quick] [--seed S] [--plot-only]``.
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
)
from qcrypto.common.plotting import SERIES, TEXT_SECONDARY, apply_style
from qcrypto.common.rng import make_rng, spawn_rngs
from qcrypto.qkd.e91 import (
    TSIRELSON,
    bbm92_rate,
    bell_state,
    chsh_value,
    chsh_violation_qber,
    di_rate,
    di_threshold,
    intercept_resend_state,
    key_qber,
    mix,
    simulate_e91,
    werner_chsh,
    werner_state,
)
from qcrypto.qkd.keyrate import shor_preskill_threshold

NAME = "e14_chsh"
DEFAULT_SEED = 20261214


@dataclass(frozen=True)
class E14Config:
    """Noise grids, pairs per point, and the short-run histogram settings."""

    werner_p: tuple[float, ...]
    attack_fraction: tuple[float, ...]
    rounds: int
    hist_rounds: int
    hist_trials: int


FULL = E14Config(
    werner_p=tuple(np.round(np.arange(0.0, 0.401, 0.025), 3).tolist()),
    attack_fraction=tuple(np.round(np.arange(0.1, 1.001, 0.1), 3).tolist()),
    rounds=1_000_000,
    hist_rounds=4_000,
    hist_trials=500,
)
QUICK = E14Config(
    werner_p=(0.0, 0.1, 0.3),
    attack_fraction=(0.5, 1.0),
    rounds=40_000,
    hist_rounds=2_000,
    hist_trials=30,
)

#: Sources compared in panel (c): label -> density matrix.
HIST_SOURCES = {
    "honest, Q = 2 %": werner_state(0.04),
    "honest, Q = 10 %": werner_state(0.20),
    "intercept-resend (λ = 1)": intercept_resend_state(),
}


def simulate(config: E14Config, rng: np.random.Generator) -> list[dict[str, object]]:
    """Run the protocol for every noise setting; one row per run."""
    settings = [("werner", p, werner_state(p)) for p in config.werner_p]
    settings += [
        ("intercept_resend", lam, mix(bell_state(), intercept_resend_state(), lam))
        for lam in config.attack_fraction
    ]
    rows = []
    for (kind, param, rho), r in zip(settings, spawn_rngs(rng, len(settings)), strict=True):
        res = simulate_e91(rho, config.rounds, r)
        q_hat, s_hat = res.qber, res.chsh
        rows.append(
            {
                "kind": kind,
                "parameter": param,
                "rounds": config.rounds,
                "key_rounds": len(res.alice_key),
                "qber": q_hat,
                "qber_theory": key_qber(rho),
                "chsh": s_hat,
                "chsh_std": res.chsh_std,
                "chsh_theory": chsh_value(rho),
                "bbm92_rate": bbm92_rate(q_hat),
                "di_rate": di_rate(s_hat, q_hat),
            }
        )
        print(f"  {kind:16s} {param:5.3f}: Q {q_hat:.4f}  S {s_hat:.4f} +/- {res.chsh_std:.4f}")
    return rows


def histograms(config: E14Config, rng: np.random.Generator) -> dict[str, list[float]]:
    """``Ŝ`` from ``hist_trials`` independent runs of ``hist_rounds`` pairs per source."""
    out = {}
    for (label, rho), r in zip(
        HIST_SOURCES.items(), spawn_rngs(rng, len(HIST_SOURCES)), strict=True
    ):
        out[label] = [
            simulate_e91(rho, config.hist_rounds, t).chsh for t in spawn_rngs(r, config.hist_trials)
        ]
    return out


def theory() -> dict[str, object]:
    """Curves of S and both key rates against Q, and the three thresholds."""
    q = np.linspace(0.0, 0.26, 261)
    return {
        "qber": q.tolist(),
        "chsh": [werner_chsh(x) for x in q],
        "bbm92_rate": [bbm92_rate(x) for x in q],
        "di_rate": [di_rate(werner_chsh(x), x) for x in q],
        "violation_qber": chsh_violation_qber(),
        "di_threshold": di_threshold(),
        "bbm92_threshold": shor_preskill_threshold(1.0),
    }


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """S vs Q; key rates vs Q; histograms of Ŝ."""
    apply_style()
    import matplotlib.pyplot as plt

    th = data["theory"]
    sim = data["simulated"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    q = np.array(th["qber"])

    ax = axes[0]
    ax.plot(q, th["chsh"], color=TEXT_SECONDARY, linewidth=1.4, label="S = 2√2(1 − 2Q)")
    for kind, color, marker, label in (
        ("werner", SERIES[0], "o", "White (Werner) noise"),
        ("intercept_resend", SERIES[1], "s", "Intercept-resend on a fraction λ"),
    ):
        rows = [r for r in sim if r["kind"] == kind]
        ax.errorbar(
            [r["qber"] for r in rows],
            [r["chsh"] for r in rows],
            yerr=[2 * r["chsh_std"] for r in rows],
            fmt=marker,
            color=color,
            markersize=6,
            markeredgecolor="white",
            label=label,
        )
    ax.axhline(2.0, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax.axhline(TSIRELSON, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(0.255, 2.03, "classical bound 2", ha="right", fontsize=8, color=TEXT_SECONDARY)
    ax.text(0.255, TSIRELSON - 0.1, "Tsirelson 2√2", ha="right", fontsize=8, color=TEXT_SECONDARY)
    vq = th["violation_qber"]
    ax.axvline(vq, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
    ax.text(vq + 0.004, 1.45, f"Q = {vq:.1%}", fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(-0.005, 0.26)
    ax.set_xlabel("Key error rate Q")
    ax.set_ylabel("CHSH value S")
    ax.set_title("(a) Bell violation vs QBER (±2σ)")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[1]
    ax.plot(
        q,
        np.maximum(th["bbm92_rate"], 0),
        color=SERIES[2],
        linewidth=2,
        label="BBM92, trusted devices",
    )
    ax.plot(
        q,
        np.maximum(th["di_rate"], 0),
        color=SERIES[4],
        linewidth=2,
        label="Device-independent (Acín et al.)",
    )
    ax.plot([], [], "o", color=TEXT_SECONDARY, label="simulated (Werner noise)")
    werner = [r for r in sim if r["kind"] == "werner"]
    ax.plot([r["qber"] for r in werner], [max(r["bbm92_rate"], 0) for r in werner], "o",
            color=SERIES[2], markeredgecolor="white", markersize=6)  # fmt: skip
    ax.plot([r["qber"] for r in werner], [max(r["di_rate"], 0) for r in werner], "D",
            color=SERIES[4], markeredgecolor="white", markersize=6)  # fmt: skip
    for x, text in ((th["di_threshold"], "7.1 %"), (th["bbm92_threshold"], "11.0 %")):
        ax.axvline(x, color=TEXT_SECONDARY, linestyle=":", linewidth=1)
        ax.text(x + 0.003, 0.85, text, fontsize=8, color=TEXT_SECONDARY)
    ax.set_xlim(-0.005, 0.16)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Key error rate Q")
    ax.set_ylabel("Secret bits per key round")
    ax.set_title("(b) Key rate from measured (Q, S)")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[2]
    hist = data["histograms"]
    all_vals = np.concatenate([np.array(v) for v in hist.values()])
    bins = np.linspace(all_vals.min() - 0.05, all_vals.max() + 0.05, 60)
    for (label, values), color in zip(hist.items(), (SERIES[0], SERIES[3], SERIES[1]), strict=True):
        ax.hist(values, bins=bins, color=color, alpha=0.6, label=label)
    ax.axvline(2.0, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    n_rounds = data["config"]["hist_rounds"]
    ax.set_xlabel(f"Estimated S from {n_rounds:,} pairs")
    ax.set_ylabel("Runs")
    ax.set_title(f"(c) {data['config']['hist_trials']} short runs per source")
    ax.legend(fontsize=8, loc="upper left")

    fig.text(
        0.0,
        -0.05,
        "Alice: Z, X (1/2 each); Bob: Z, X, +π/4, −π/4 (1/4 each). Key rounds: equal bases; "
        "CHSH rounds: Bob at ±π/4. Rates assume error correction at the Shannon limit (f = 1).",
        color=TEXT_SECONDARY,
        fontsize=8.5,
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
        print(f"E14: BBM92 + CHSH ({mode}, seed {args.seed})")
        sim_rng, hist_rng = spawn_rngs(make_rng(args.seed), 2)
        data = {
            "config": asdict(config),
            "theory": theory(),
            "simulated": simulate(config, sim_rng),
            "histograms": histograms(config, hist_rng),
        }
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, data["simulated"])
    plot(data, paths)
    print(f"E14: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
