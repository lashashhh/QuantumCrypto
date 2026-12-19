"""E8: BB84 key rate vs distance: single photons, WCP without decoys (GLLP), decoy states.

Analytical curves (GYS channel, f = 1.22, q = 1/2, μ optimised at every distance with
``scipy.optimize``):

* ideal single-photon source (Shor–Preskill with ``f``);
* weak coherent pulses without decoys (GLLP, all multi-photon pulses tagged);
* decoy states, infinitely many (LMC 2005, eq. 11);
* Vacuum + weak decoy ``ν = 0.1`` (Ma et al. 2005, eq. 42).

Simulated points: the NumPy BB84 engine at the same μ, with the gains and error
rates *measured* from the simulated detections and inserted into the same formulas.
For the infinite-decoy limit the simulation's own photon-number record supplies
``Y1`` and ``e1`` (what infinitely many decoys would estimate). Points show the mean
± standard error over independent repetitions; rates are per signal pulse.

Usage: ``python experiments/e08_keyrate_distance.py [--quick] [--seed S] [--plot-only]``.
"""

from __future__ import annotations

import math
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
from qcrypto.qkd.channel import Channel
from qcrypto.qkd.keyrate import (
    GYS_F,
    IntensityCounts,
    decoy_infinite_rate,
    decoy_rate_from_observed,
    gllp_rate,
    gllp_rate_from_observed,
    gys_channel,
    max_distance,
    optimal_mu,
    shor_preskill_rate,
    simulate_counts,
    single_photon_rate,
    theory_gain_qber,
    vacuum_weak_rate,
    vacuum_weak_rate_from_observed,
)
from qcrypto.qkd.source import Source, coherent_source, decoy_source, single_photon_source

NAME = "e08_keyrate_distance"
DEFAULT_SEED = 20261208
NU = 0.1
DECOY_PROBS = (0.5, 0.4, 0.1)  # signal, weak decoy, vacuum
Q_SIFT = 0.5
METHODS = ("single_photon", "decoy_infinite", "vacuum_weak", "gllp")
LABELS = {
    "single_photon": "Ideal single photons",
    "decoy_infinite": "WCP + decoy (infinite)",
    "vacuum_weak": f"WCP + vacuum & weak decoy (ν = {NU})",
    "gllp": "WCP, no decoy (GLLP)",
}


@dataclass(frozen=True)
class E8Config:
    """Curve grid, simulated distances per method, repetitions and detection target."""

    curve_step_km: float
    sim_distances: dict[str, tuple[float, ...]]
    repetitions: int
    target_detections: int
    max_pulses: int


FULL = E8Config(
    curve_step_km=1.0,
    sim_distances={
        "single_photon": (0, 25, 50, 75, 100, 125, 150),
        "decoy_infinite": (0, 25, 50, 75, 100, 125),
        "vacuum_weak": (0, 25, 50, 75, 100),
        "gllp": (0, 10, 20, 30),
    },
    repetitions=4,
    target_detections=40_000,
    max_pulses=300_000_000,
)
QUICK = E8Config(
    curve_step_km=5.0,
    sim_distances={
        "single_photon": (0, 50, 100),
        "decoy_infinite": (0, 50),
        "vacuum_weak": (0, 50),
        "gllp": (0, 20),
    },
    repetitions=2,
    target_detections=3_000,
    max_pulses=5_000_000,
)


def _mu_bounds(method: str) -> tuple[float, float]:
    return (math.log10(NU) + 1e-6, 0.0) if method == "vacuum_weak" else (-6.0, 0.0)


def theory_rate(method: str, mu: float, ch: Channel) -> float:
    """Signed analytical rate of ``method`` at intensity ``μ``."""
    if method == "single_photon":
        return single_photon_rate(ch, GYS_F, Q_SIFT)
    if method == "decoy_infinite":
        return decoy_infinite_rate(mu, ch, GYS_F, Q_SIFT)
    if method == "vacuum_weak":
        return vacuum_weak_rate(mu, NU, ch, GYS_F, Q_SIFT)
    return gllp_rate(mu, ch, GYS_F, Q_SIFT)


def best_mu(method: str, distance: float) -> tuple[float, float]:
    """Optimal μ and rate at a distance (μ is irrelevant for single photons)."""
    ch = gys_channel(distance)
    if method == "single_photon":
        return 1.0, theory_rate(method, 1.0, ch)
    return optimal_mu(lambda m: theory_rate(method, m, ch), _mu_bounds(method))


def curves(step: float) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Analytical rate and optimal μ on a distance grid, plus maximal distances."""
    grid = np.arange(0.0, 200.0 + step / 2, step)
    rows = []
    for d in grid:
        row: dict[str, float] = {"distance_km": float(d)}
        for m in METHODS:
            mu, rate = best_mu(m, float(d))
            row[f"{m}_rate"] = max(rate, 0.0)
            row[f"{m}_mu"] = mu if rate > 0 else float("nan")
        rows.append(row)
    limits = {m: max_distance(lambda d, m=m: best_mu(m, d)[1]) for m in METHODS}
    limits["vacuum_weak_ma_fig2_mu0.48_nu0.05"] = max_distance(
        lambda d: vacuum_weak_rate(0.48, 0.05, gys_channel(d), GYS_F, Q_SIFT)
    )
    limits["decoy_infinite_ma_fig2_mu0.48"] = max_distance(
        lambda d: decoy_infinite_rate(0.48, gys_channel(d), GYS_F, Q_SIFT)
    )
    return rows, limits


def _observed_rate(method: str, mu: float, c: IntensityCounts) -> float:
    if method == "single_photon":
        y1, e1 = c.gain(0), c.qber(0)
        return Q_SIFT * y1 * shor_preskill_rate(e1, GYS_F)
    if method == "gllp":
        return gllp_rate_from_observed(c.gain(0), c.qber(0), mu, GYS_F, Q_SIFT)
    if method == "decoy_infinite":
        # Photon-resolved Q1 and e1 from the simulation: the infinite-decoy limit.
        q1 = c.single_detected[0] / c.pulses[0]
        return decoy_rate_from_observed(c.gain(0), c.qber(0), q1, c.single_error(0), GYS_F, Q_SIFT)
    return vacuum_weak_rate_from_observed(
        mu, NU, c.gain(0), c.qber(0), c.gain(1), c.qber(1), c.gain(2), GYS_F, Q_SIFT
    )


def _source(method: str, mu: float) -> Source:
    if method == "single_photon":
        return single_photon_source()
    if method == "vacuum_weak":
        return decoy_source((mu, NU, 0.0), DECOY_PROBS)
    return coherent_source(mu)


def simulate(config: E8Config, rng: np.random.Generator) -> list[dict[str, float]]:
    """Simulate rate points: mean and standard error over repetitions."""
    rows = []
    for method in METHODS:
        for d in config.sim_distances[method]:
            mu, theory = best_mu(method, float(d))
            ch = gys_channel(float(d))
            gain = (
                ch.y0 + ch.transmittance
                if method == "single_photon"
                else theory_gain_qber(mu, ch)[0]
            )
            share = DECOY_PROBS[0] if method == "vacuum_weak" else 1.0
            pulses = int(
                min(config.max_pulses, math.ceil(config.target_detections / (gain * share)))
            )
            reps = []
            for r_rng in spawn_rngs(rng, config.repetitions):
                counts = simulate_counts(_source(method, mu), ch, pulses, r_rng)
                reps.append(_observed_rate(method, mu, counts))
            mean = float(np.mean(reps))
            se = float(np.std(reps, ddof=1) / math.sqrt(len(reps)))
            rows.append(
                {
                    "method": method,
                    "distance_km": float(d),
                    "mu": mu,
                    "pulses_per_rep": pulses,
                    "rate_mean": mean,
                    "rate_se": se,
                    "theory": theory,
                    "z": (mean - theory) / se if se > 0 else 0.0,
                    "negative_reps": int(sum(x <= 0 for x in reps)),
                }
            )
            print(
                f"  {method:<15s} {d:>5.0f} km  mu={mu:.4f}  sim {mean:.3e} +- {se:.1e}"
                f"  theory {theory:.3e}  ({pulses:,} pulses x {config.repetitions})"
            )
    return rows


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Left: key rate per pulse vs distance (log). Right: optimal μ vs distance."""
    apply_style()
    import matplotlib.pyplot as plt

    fig, (ax, ax_mu) = plt.subplots(
        1, 2, figsize=(13, 5), constrained_layout=True, gridspec_kw={"width_ratios": [1.6, 1]}
    )
    rows = data["curves"]
    d = np.array([r["distance_km"] for r in rows])
    markers = {"single_photon": "o", "decoy_infinite": "s", "vacuum_weak": "^", "gllp": "D"}
    styles = {"single_photon": "-", "decoy_infinite": "-", "vacuum_weak": "--", "gllp": "-"}
    for m, color in zip(METHODS, SERIES, strict=False):
        rate = np.array([r[f"{m}_rate"] for r in rows])
        pos = rate > 0
        limit = data["limits"][m]
        ax.semilogy(d[pos], rate[pos], styles[m], color=color, label=f"{LABELS[m]}: {limit:.1f} km")
        pts = [p for p in data["simulated"] if p["method"] == m and p["rate_mean"] > 0]
        if pts:
            ax.errorbar(
                [p["distance_km"] for p in pts],
                [p["rate_mean"] for p in pts],
                yerr=[p["rate_se"] for p in pts],
                fmt=markers[m],
                color=color,
                markersize=7,
                capsize=3,
                markeredgecolor="white",
                markeredgewidth=1,
            )
        if m != "single_photon":
            mu = np.array([r[f"{m}_mu"] for r in rows])
            ax_mu.semilogy(d, mu, styles[m], color=color, label=LABELS[m])
    ax.set_xlabel("Fibre length L (km)")
    ax.set_ylabel("Secret key rate (bits per pulse)")
    ax.set_xlim(0, 200)
    ax.set_ylim(1e-8, 1)
    ax.set_title(
        "BB84 key rate vs distance (GYS channel, f = 1.22): lines theory, markers simulation"
    )
    ax.legend(fontsize=8.5, loc="upper right", title="Method: maximal distance", title_fontsize=8.5)
    ax_mu.set_xlabel("Fibre length L (km)")
    ax_mu.set_ylabel("Optimal mean photon number μ")
    ax_mu.set_xlim(0, 200)
    ax_mu.set_title("Decoys allow μ = O(1); without them μ = O(η)")
    ax_mu.set_ylim(1e-3, 1.5)
    ax_mu.legend(fontsize=8.5, loc="center right")
    fig.text(
        0.5,
        -0.05,
        "GYS (Gobby, Yuan & Shields 2004; Ma et al. 2005 Table 1): α = 0.21 dB/km, η_Bob = 0.045, "
        "Y0 = 1.7·10⁻⁶, e_det = 3.3 %; q = 1/2. Markers: mean ± s.e. over repetitions, "
        "rates from measured gains and QBERs; negative estimates are not drawn.",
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
        print(f"E8: key rate vs distance ({mode}, seed {args.seed})")
        rows, limits = curves(config.curve_step_km)
        for k, v in limits.items():
            print(f"  max distance {k}: {v:.2f} km")
        data = {
            "curves": rows,
            "limits": limits,
            "simulated": simulate(config, make_rng(args.seed)),
        }
        meta = run_metadata(
            NAME,
            args.seed,
            {
                "quick": args.quick,
                "nu": NU,
                "f": GYS_F,
                "decoy_probs": DECOY_PROBS,
                **asdict(config),
            },
        )
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, rows)
        save_csv(paths, f"{NAME}_simulated", data["simulated"])
    plot(data, paths)
    print(f"E8: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
