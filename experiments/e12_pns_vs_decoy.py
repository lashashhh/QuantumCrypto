"""E12: naive vs decoy-state key rate under the PNS attack; decoys detect the attack.

Alice sends a signal (μ = 0.5), a weak decoy (ν = 0.1) and vacuum with
probabilities 0.5 / 0.4 / 0.1 over the GYS channel. Eve runs the PNS attack tuned
to the signal (she cannot see which intensity a pulse has). Bob's signal gain
and QBER are exactly the honest ones, so:

* the **naive** analysis (every detection treated as a single photon,
  ``q·Q_μ·[1 − f·h(E_μ) − h(E_μ)]``) claims the same key with or without Eve,
  positive far beyond the critical distance where Eve knows the whole key;
* the **Vacuum+Weak decoy** analysis (Ma, Qi, Zhao & Lo 2005, eqs. 34–42) sees
  the weak-decoy gain collapse, its lower bound on ``Y1`` drops to zero, and the
  key rate becomes non-positive: Alice and Bob abort.

Panel (a): key rate per pulse vs distance (lines: expected statistics; markers:
simulation under attack). Panel (b): attacked / honest ratios of the signal gain,
the weak-decoy gain and the estimated ``Y1ᴸ``.

Usage: ``python experiments/e12_pns_vs_decoy.py [--quick] [--seed S] [--plot-only]``.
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
from qcrypto.common.rng import make_rng
from qcrypto.qkd.attacks.pns import (
    PNSAttack,
    critical_distance,
    eve_known_fraction,
    naive_rate,
    pns_gain_qber,
)
from qcrypto.qkd.keyrate import (
    GYS_ALPHA_DB_PER_KM,
    GYS_ETA_BOB,
    GYS_F,
    gys_channel,
    simulate_counts,
    theory_gain_qber,
    vacuum_weak_bounds,
    vacuum_weak_rate_from_observed,
)
from qcrypto.qkd.source import decoy_source

NAME = "e12_pns_vs_decoy"
DEFAULT_SEED = 20261212
MU, NU = 0.5, 0.1
PROBABILITIES = (0.5, 0.4, 0.1)


@dataclass(frozen=True)
class E12Config:
    """Simulated distances (km) and pulses per distance."""

    distances: tuple[float, ...]
    pulses: int


FULL = E12Config(distances=(5, 10, 20, 30, 40, 60, 80, 100), pulses=50_000_000)
QUICK = E12Config(distances=(20, 50), pulses=2_000_000)


def _rates(
    gain_mu: float, qber_mu: float, gain_nu: float, qber_nu: float, y0: float
) -> dict[str, float]:
    """Naive and Vacuum+Weak rates (per signal pulse) and ``Y1ᴸ`` from statistics."""
    b = vacuum_weak_bounds(MU, NU, gain_mu, gain_nu, qber_nu, y0)
    return {
        "naive_rate": naive_rate(gain_mu, qber_mu, GYS_F),
        "decoy_rate": vacuum_weak_rate_from_observed(
            MU, NU, gain_mu, qber_mu, gain_nu, qber_nu, y0, GYS_F
        ),
        "y1_lower": b.y1_lower,
    }


def theory() -> dict[str, object]:
    """Compute expected statistics and rates, honest and under attack, on a distance grid."""
    rows = []
    for d in np.arange(1.0, 161.0, 1.0):
        channel = gys_channel(float(d))
        attack = PNSAttack(MU, channel)
        hq_mu, he_mu = theory_gain_qber(MU, channel)
        hq_nu, he_nu = theory_gain_qber(NU, channel)
        aq_mu, ae_mu = pns_gain_qber(MU, attack)
        aq_nu, ae_nu = pns_gain_qber(NU, attack)
        honest = _rates(hq_mu, he_mu, hq_nu, he_nu, channel.y0)
        attacked = _rates(aq_mu, ae_mu, aq_nu, ae_nu, channel.y0)
        rows.append(
            {
                "distance_km": float(d),
                "matched": bool(attack.matched),
                "known_fraction": eve_known_fraction(MU, attack),
                **{f"honest_{k}": v for k, v in honest.items()},
                **{f"attack_{k}": v for k, v in attacked.items()},
                "gain_mu_ratio": aq_mu / hq_mu,
                "gain_nu_ratio": aq_nu / hq_nu,
            }
        )
    l_c = critical_distance(MU, GYS_ALPHA_DB_PER_KM, GYS_ETA_BOB, trusted_detector=True)
    return {"rows": rows, "critical_distance_km": l_c}


def simulate(config: E12Config, rng: np.random.Generator) -> list[dict[str, float]]:
    """Simulate the decoy protocol under the PNS attack and analyse it both ways."""
    source = decoy_source((MU, NU, 0.0), PROBABILITIES)
    rows = []
    for d in config.distances:
        channel = gys_channel(float(d))
        attack = PNSAttack(MU, channel)
        c = simulate_counts(source, channel, config.pulses, rng, eve=attack)
        y0 = c.gain(2)  # vacuum decoy measures the background
        rates = _rates(c.gain(0), c.qber(0), c.gain(1), c.qber(1), y0)
        honest_mu, _ = theory_gain_qber(MU, channel)
        honest_nu, _ = theory_gain_qber(NU, channel)
        honest_y1 = vacuum_weak_bounds(
            MU, NU, honest_mu, honest_nu, theory_gain_qber(NU, channel)[1], channel.y0
        ).y1_lower
        row = {
            "distance_km": float(d),
            "gain_mu": c.gain(0),
            "qber_mu": c.qber(0),
            "gain_nu": c.gain(1),
            "qber_nu": c.qber(1),
            "y0_measured": y0,
            "detected_mu": int(c.detected[0]),
            "detected_nu": int(c.detected[1]),
            **rates,
            "gain_mu_ratio": c.gain(0) / honest_mu,
            "gain_nu_ratio": c.gain(1) / honest_nu,
            "y1_ratio": rates["y1_lower"] / honest_y1,
            "abort": bool(rates["decoy_rate"] <= 0),
        }
        rows.append(row)
        print(
            f"  L={d:5.1f} km: Q_mu ratio {row['gain_mu_ratio']:.3f}, Q_nu ratio "
            f"{row['gain_nu_ratio']:.3f}, Y1L {rates['y1_lower']:.2e}, naive "
            f"{rates['naive_rate']:.2e}, decoy {rates['decoy_rate']:.2e}"
            f"{'  -> ABORT' if row['abort'] else ''}"
        )
    return rows


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Key rates vs distance; attacked/honest ratios of the decoy statistics."""
    apply_style()
    import matplotlib.pyplot as plt

    th = data["theory"]["rows"]
    sim = data["simulated"]
    l_c = data["theory"]["critical_distance_km"]
    d = np.array([r["distance_km"] for r in th])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)

    def positive(key: str, rows: list[dict[str, float]]) -> np.ndarray:
        v = np.array([r[key] for r in rows], dtype=float)
        return np.where(v > 0, v, np.nan)

    ax = axes[0]
    ax.plot(
        d,
        positive("honest_naive_rate", th),
        color=SERIES[1],
        linewidth=2,
        label="Naive (all detections = single photons); same with or without Eve",
    )
    ax.plot(
        d,
        positive("honest_decoy_rate", th),
        color=SERIES[0],
        linewidth=2,
        label="Vacuum+Weak decoy, no Eve",
    )
    ax.plot(
        d,
        positive("attack_decoy_rate", th),
        color=SERIES[0],
        linewidth=2,
        linestyle="--",
        label="Vacuum+Weak decoy, under PNS (≤ 0 beyond)",
    )
    sd = [r["distance_km"] for r in sim]
    ax.plot(
        sd,
        positive("naive_rate", sim),
        "o",
        color=SERIES[1],
        markersize=7,
        markeredgecolor="white",
        label="Simulated under PNS: naive",
    )
    ax.plot(
        sd,
        positive("decoy_rate", sim),
        "s",
        color=SERIES[0],
        markersize=7,
        markeredgecolor="white",
        label="Simulated under PNS: decoy",
    )
    for r in sim:
        if r["abort"]:
            ax.annotate(
                "",
                xy=(r["distance_km"], 2e-7),
                xytext=(r["distance_km"], 6e-7),
                arrowprops={"arrowstyle": "->", "color": SERIES[0], "linewidth": 1.2},
            )
    ax.text(
        l_c + 2,
        1.2e-7,
        "arrows: simulated decoy rate ≤ 0 → abort",
        fontsize=8,
        color=SERIES[0],
    )
    ax.axvline(l_c, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)
    ax.text(
        l_c + 2,
        3e-6,
        f"beyond {l_c:.1f} km Eve knows the bit of\nevery detection that is not a dark count",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 5e-2)
    ax.set_xlim(0, 160)
    ax.set_xlabel("Fibre length (km)")
    ax.set_ylabel("Key rate (bits per pulse)")
    ax.set_title("(a) The naive rate is fooled; the decoy rate is not")
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1]
    for key, label, color, style in (
        ("gain_mu_ratio", "Signal gain Q_μ", SERIES[1], "-"),
        ("gain_nu_ratio", "Weak-decoy gain Q_ν", SERIES[2], "-"),
    ):
        ax.plot(d, [r[key] for r in th], color=color, linewidth=2, linestyle=style, label=label)
        ax.plot(sd, [r[key] for r in sim], "o", color=color, markersize=7, markeredgecolor="white")
    y1 = [
        r["attack_y1_lower"] / r["honest_y1_lower"] if r["honest_y1_lower"] > 0 else np.nan
        for r in th
    ]
    ax.plot(d, y1, color=SERIES[0], linewidth=2, label="Estimated Y1ᴸ")
    ax.plot(
        sd,
        [r["y1_ratio"] for r in sim],
        "s",
        color=SERIES[0],
        markersize=7,
        markeredgecolor="white",
    )
    ax.axvline(l_c, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)
    ax.axhline(1.0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 1.4)
    ax.set_xlabel("Fibre length (km)")
    ax.set_ylabel("Under PNS attack / honest")
    ax.set_title("(b) The weak decoy gives Eve away")
    ax.legend(fontsize=8, loc="upper right")
    pulses = f"{data['simulated_pulses']:,}" if "simulated_pulses" in data else "?"
    fig.text(
        0.5,
        -0.09,
        f"GYS channel, μ = {MU}, ν = {NU}, vacuum; intensity probabilities "
        f"{PROBABILITIES[0]}/{PROBABILITIES[1]}/{PROBABILITIES[2]}; f = {GYS_F}, q = 1/2. "
        "Lines: expected statistics (honest model; PNS attack tuned to the signal). "
        f"Markers: simulation under attack, {pulses} pulses per distance, point estimates.\n"
        f"Dotted line: critical distance {l_c:.1f} km (trusted detector). Below ≈ 12 km Eve must "
        "forward some single photons over her lossless line, so the decoy rate under attack "
        "exceeds the honest one;\nit never exceeds the fraction of bits she does not know.",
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
        print(f"E12: PNS vs decoy ({mode}, seed {args.seed})")
        data = {
            "theory": theory(),
            "simulated": simulate(config, make_rng(args.seed)),
            "simulated_pulses": config.pulses,
        }
        params = {"quick": args.quick, "mu": MU, "nu": NU, "probabilities": PROBABILITIES}
        meta = run_metadata(NAME, args.seed, {**params, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, data["simulated"])
    plot(data, paths)
    print(f"E12: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
