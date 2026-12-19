"""E11: PNS critical distance vs mean photon number μ, and the attack simulated at μ = 0.5.

Panel (a): fibre length beyond which a photon-number-splitting attacker blocks
every single-photon pulse, matches Bob's count rate with split multi-photon
pulses, and so learns the whole key (Brassard, Lütkenhaus, Mor & Sanders 2000,
eq. 5), for the GYS parameters (α = 0.21 dB/km, η_B = 4.5 %):

* untrusted detector (BLMS: Eve controls Bob's efficiency): ``p_multi = 1 − e^{−μFη_B}``;
* trusted detector (forwarded photons still meet ``η_B``): ``C(μ, η_B) = 1 − e^{−μFη_B}``;
* a perfect detector (η_B = 1), where both coincide;
* GLLP's maximum distance without decoys at the same μ (it must stay below the
  untrusted curve, since GLLP allows every multi-photon pulse to be attacked).

Panels (b, c): the attack simulated at μ = 0.5 on the GYS channel (NumPy engine,
fibre replaced by a lossless line): Eve's information per sifted bit against the
exact fraction of detections she knows, and the sifted QBER with and without
Eve against the honest model, showing the attack adds no errors.

Usage: ``python experiments/e11_pns_critical_distance.py [--quick] [--seed S] [--plot-only]``.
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
from qcrypto.common.stats import clopper_pearson_interval
from qcrypto.qkd.attacks.information import eve_information
from qcrypto.qkd.attacks.pns import PNSAttack, critical_distance, eve_known_fraction
from qcrypto.qkd.bb84 import BB84Config, run_bb84
from qcrypto.qkd.keyrate import (
    GYS_ALPHA_DB_PER_KM,
    GYS_ETA_BOB,
    GYS_F,
    gllp_rate,
    gys_channel,
    max_distance,
    theory_gain_qber,
)
from qcrypto.qkd.source import coherent_source

NAME = "e11_pns_critical_distance"
DEFAULT_SEED = 20261211
MU_SIM = 0.5


@dataclass(frozen=True)
class E11Config:
    """Simulated distances (km), repetitions and pulses per run (μ = 0.5)."""

    distances: tuple[float, ...]
    runs: int
    pulses: int


FULL = E11Config(distances=(5, 10, 20, 30, 40, 50, 70, 90), runs=4, pulses=5_000_000)
QUICK = E11Config(distances=(20, 50), runs=2, pulses=300_000)


def theory() -> dict[str, object]:
    """Critical distances on a μ grid, GLLP's reach, and the μ = 0.5 known-fraction curve."""
    mus = np.geomspace(1e-3, 1.0, 121)

    def crit(mu: float, eta: float, trusted: bool) -> float:
        return critical_distance(mu, GYS_ALPHA_DB_PER_KM, eta, trusted_detector=trusted)

    gllp = [max_distance(lambda d, m=float(m): gllp_rate(m, gys_channel(d), GYS_F)) for m in mus]
    distances = np.linspace(0.0, 100.0, 201)
    known = [
        eve_known_fraction(MU_SIM, PNSAttack(MU_SIM, gys_channel(float(d))))
        if PNSAttack(MU_SIM, gys_channel(float(d))).matched
        else float("nan")
        for d in distances
    ]
    return {
        "mu": mus.tolist(),
        "untrusted": [crit(float(m), GYS_ETA_BOB, False) for m in mus],
        "trusted": [crit(float(m), GYS_ETA_BOB, True) for m in mus],
        "perfect_detector": [crit(float(m), 1.0, True) for m in mus],
        "gllp_reach": [None if math.isnan(g) else g for g in gllp],
        "distance": distances.tolist(),
        "known_fraction": [None if math.isnan(k) else k for k in known],
        "honest_qber": [theory_gain_qber(MU_SIM, gys_channel(float(d)))[1] for d in distances],
        "critical_mu_sim": {
            "trusted": crit(MU_SIM, GYS_ETA_BOB, True),
            "untrusted": crit(MU_SIM, GYS_ETA_BOB, False),
        },
    }


def simulate(config: E11Config, rng: np.random.Generator) -> list[dict[str, float]]:
    """Run BB84 with and without the PNS attack at each distance (μ = 0.5)."""
    rows = []
    for distance in config.distances:
        channel = gys_channel(float(distance))
        attack = PNSAttack(MU_SIM, channel)
        honest_gain, honest_qber = theory_gain_qber(MU_SIM, channel)
        tallies = {"attack": [0, 0, 0, 0, 0.0], "honest": [0, 0, 0, 0, 0.0]}
        for r in spawn_rngs(rng, config.runs):
            for label, eve in (("attack", attack), ("honest", None)):
                run = run_bb84(
                    BB84Config(config.pulses, abort_threshold=0.5),
                    r,
                    source=coherent_source(MU_SIM),
                    channel=channel,
                    eve=eve,
                )
                s = run.sifted
                t = tallies[label]
                t[0] += int(run.detected.sum())
                t[1] += int(s.size)
                t[2] += int((run.alice_bits[s] != run.bob_bits[s]).sum())
                if eve is not None:
                    t[3] += int(run.eve_record["attacked"][s].sum())
                    t[4] += eve_information(run) * s.size
        pulses = config.runs * config.pulses
        row: dict[str, float] = {
            "distance_km": float(distance),
            "full_information": bool(attack.full_information),
            "split_fraction": attack.split_fraction,
            "single_fraction": attack.single_fraction,
            "honest_gain_theory": honest_gain,
            "honest_qber_theory": honest_qber,
            "known_fraction_theory": eve_known_fraction(MU_SIM, attack),
        }
        for label, (det, sift, err, known, info) in tallies.items():
            ci = clopper_pearson_interval(err, sift)
            row |= {
                f"{label}_gain": det / pulses,
                f"{label}_sifted": sift,
                f"{label}_qber": err / sift,
                f"{label}_qber_low": ci.low,
                f"{label}_qber_high": ci.high,
            }
            if label == "attack":
                kci = clopper_pearson_interval(known, sift)
                row |= {
                    "known_fraction": known / sift,
                    "known_low": kci.low,
                    "known_high": kci.high,
                    "eve_information": info / sift,
                }
        rows.append(row)
        print(
            f"  L={distance:5.1f} km: gain attack/honest {row['attack_gain'] / honest_gain:.3f}, "
            f"QBER attack {row['attack_qber']:.4f} honest {row['honest_qber']:.4f} "
            f"(theory {honest_qber:.4f}), I(A:E) {row['eve_information']:.4f} "
            f"(theory {row['known_fraction_theory']:.4f})"
        )
    return rows


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Critical distance vs μ; Eve's information and QBER vs distance at μ = 0.5."""
    apply_style()
    import matplotlib.pyplot as plt

    th = data["theory"]
    sim = data["simulated"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)

    ax = axes[0]
    mu = np.array(th["mu"])
    ax.plot(mu, th["trusted"], color=SERIES[0], linewidth=2, label="PNS, trusted detector")
    ax.plot(
        mu,
        th["untrusted"],
        color=SERIES[1],
        linewidth=2,
        label="PNS, Eve controls η_B (BLMS eq. 5)",
    )
    ax.plot(
        mu,
        th["perfect_detector"],
        color=SERIES[2],
        linewidth=2,
        linestyle="--",
        label="PNS, perfect detector (η_B = 1)",
    )
    gllp = np.array([np.nan if g is None else g for g in th["gllp_reach"]])
    ax.plot(mu, gllp, color=TEXT_SECONDARY, linewidth=1.4, linestyle=":", label="GLLP key range")
    ax.axvline(MU_SIM, color=TEXT_SECONDARY, linewidth=0.8, linestyle="--")
    ax.set_xscale("log")
    ax.set_xlabel("Mean photon number μ")
    ax.set_ylabel("Critical distance (km)")
    ax.set_title("(a) Beyond this, PNS gives Eve the whole key")
    ax.legend(fontsize=8, loc="upper right")

    l_c = th["critical_mu_sim"]["trusted"]
    d = np.array(th["distance"])
    ax = axes[1]
    known = np.array([np.nan if k is None else k for k in th["known_fraction"]])
    ax.plot(d, known, color=SERIES[0], linewidth=2, label="Exact fraction of detections Eve knows")
    ax.errorbar(
        [r["distance_km"] for r in sim],
        [r["eve_information"] for r in sim],
        fmt="o",
        color=SERIES[0],
        markersize=7,
        markeredgecolor="white",
        label="Simulated I(A:E) per sifted bit",
    )
    ax.axvline(l_c, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)
    ax.text(l_c + 1.5, 0.15, f"critical distance\n{l_c:.1f} km", fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Fibre length (km)")
    ax.set_ylabel("Eve's information (bits per sifted bit)")
    ax.set_title(f"(b) μ = {MU_SIM}: Eve's knowledge")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[2]
    ax.plot(d, th["honest_qber"], color=TEXT_SECONDARY, linewidth=1.4, label="Honest channel model")
    for label, color, marker, size in (
        ("attack", SERIES[1], "o", 10),
        ("honest", SERIES[0], "s", 5),
    ):
        q = np.array([r[f"{label}_qber"] for r in sim])
        err = [
            q - [r[f"{label}_qber_low"] for r in sim],
            [r[f"{label}_qber_high"] for r in sim] - q,
        ]
        style = (
            {"markerfacecolor": "none", "markeredgewidth": 1.6}
            if label == "attack"
            else {"markeredgecolor": "white"}
        )
        ax.errorbar(
            [r["distance_km"] for r in sim],
            q,
            yerr=err,
            fmt=marker,
            color=color,
            markersize=size,
            capsize=2,
            label="Simulated, PNS attack" if label == "attack" else "Simulated, no Eve",
            **style,
        )
    ax.axvline(l_c, color=TEXT_SECONDARY, linestyle=":", linewidth=1.2)
    ax.set_ylim(0, 0.06)
    ax.set_xlabel("Fibre length (km)")
    ax.set_ylabel("Sifted QBER")
    ax.set_title("(c) ... at no cost in errors")
    ax.legend(fontsize=8, loc="upper left")
    runs = sim[0]["attack_sifted"] if sim else 0
    fig.text(
        0.5,
        -0.04,
        "GYS parameters (α = 0.21 dB/km, η_B = 4.5 %, Y0 = 1.7·10⁻⁶, e_det = 3.3 %). "
        "(a) Critical distance from BLMS eq. 5 (Eve controls η_B) or from the click probability "
        "she can supply with a trusted η_B; GLLP = maximum key distance without decoys (f = 1.22). "
        f"(b, c) Simulation at μ = {MU_SIM}; error bars 95 % Clopper–Pearson "
        f"(e.g. {runs:,} sifted bits per attacked point at {sim[0]['distance_km']:g} km).",
        ha="center",
        fontsize=8,
        color=TEXT_SECONDARY,
        wrap=True,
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
        print(f"E11: PNS critical distance ({mode}, seed {args.seed})")
        data = {"theory": theory(), "simulated": simulate(config, make_rng(args.seed))}
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, "mu": MU_SIM, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, data["simulated"])
    plot(data, paths)
    print(f"E11: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
