"""E13: finite-key BB84 (Tomamichel, Lim, Gisin & Renner 2012) vs block size and distance.

Panel (a): expected secret key rate per detected signal ``r = (1 − ε_rob)·ℓ/M`` against
the block size ``n`` for channel error rates ``Q`` = 1, 2.5, 5 %, in TLGR's setting:
security rate ``ε/ℓ = 10⁻¹⁴``, leakage ``1.1·n·h(Q_tol)``, ``k`` and ``Q_tol``
optimised. Solid curves use the exact binomial robustness, dashed ones Hoeffding's
bound; TLGR's Table II values (markers) lie between the two. Horizontal ticks mark
the asymptote ``1 − 2.1·h(Q)``.

Panel (b): secret bits per pulse for an ideal single-photon source on the GYS channel
(α = 0.21 dB/km, η_B = 4.5 %, Y0 = 1.7·10⁻⁶, e_det = 3.3 %) with
``ε_sec = ε_cor = 10⁻¹⁰`` and ``f = 1.22``, for block sizes ``n = 10⁶, 10⁸, 10¹⁰``,
against the asymptotic rate of efficient BB84 (``p_x → 1``) and of symmetric BB84
(``q = 1/2``).

Panel (c): the protocol run end to end in the BB84 simulator at the parameters
optimised for ``n = 10⁴``: Alice and Bob use TLGR's basis probability, send 10 % more
pulses than expected (about 8 standard deviations of the sifted counts, so
both bases fill, as TLGR's "repeat until" requires), estimate ``δ`` on the
first ``k`` sifted bits of the
parameter-estimation basis and abort if ``δ > Q_tol``. The histogram of ``δ`` is
compared with Binomial(k, e1)/k and the abort frequency with ``ε_rob``.

Usage: ``python experiments/e13_finite_key.py [--quick] [--seed S] [--plot-only]``.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import binom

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
from qcrypto.qkd.bb84 import BB84Config, run_bb84
from qcrypto.qkd.encoding import X, Z
from qcrypto.qkd.finite_key import (
    TLGR_TABLE_II,
    TLGR_XI,
    asymptotic_rate,
    optimize_security_rate,
    single_photon_finite_rate,
)
from qcrypto.qkd.keyrate import GYS_F, gys_channel, single_photon_rate

NAME = "e13_finite_key"
DEFAULT_SEED = 20261213
EPS_SEC = 1e-10
EPS_COR = 1e-10
QBERS = (0.01, 0.025, 0.05)
CHANNEL_BLOCKS = (1e6, 1e8, 1e10)
SIM_BLOCK = 10_000


@dataclass(frozen=True)
class E13Config:
    """Grids for the theory curves and the simulation (distances in km)."""

    block_sizes: tuple[float, ...]
    distances: tuple[float, ...]
    sim_distances: tuple[float, ...]
    sim_trials: int


FULL = E13Config(
    block_sizes=tuple(np.logspace(3, 10, 29).tolist()),
    distances=tuple(float(d) for d in range(0, 201, 5)),
    sim_distances=(0.0, 25.0),
    sim_trials=400,
)
QUICK = E13Config(
    block_sizes=tuple(np.logspace(3, 8, 6).tolist()),
    distances=(0.0, 50.0, 100.0, 150.0),
    sim_distances=(0.0,),
    sim_trials=20,
)


def rate_vs_block(config: E13Config) -> dict[str, object]:
    """TLGR-setting rates per detected signal vs n (binomial and Hoeffding robustness)."""
    curves: dict[str, dict[str, list[float]]] = {}
    for q in QBERS:
        curves[str(q)] = {
            bound: [optimize_security_rate(n, q, bound=bound).rate for n in config.block_sizes]
            for bound in ("binomial", "hoeffding")
        }
    table = [
        {"n": n, "qber": q, "rate": v[0], "rate_rel": v[1], "p_z": v[2], "q_tol": v[3]}
        for (n, q), v in TLGR_TABLE_II.items()
    ]
    return {
        "block_sizes": list(config.block_sizes),
        "curves": curves,
        "asymptote": {str(q): asymptotic_rate(q, TLGR_XI) for q in QBERS},
        "table_ii": table,
    }


def rate_vs_distance(config: E13Config) -> dict[str, object]:
    """Key per pulse on the GYS channel for several block sizes, and the asymptotes."""
    out: dict[str, object] = {"distance": list(config.distances)}
    for n in CHANNEL_BLOCKS:
        rates, p_z, q_tol = [], [], []
        for d in config.distances:
            r, res = single_photon_finite_rate(gys_channel(d), n, EPS_SEC, EPS_COR, f=GYS_F)
            rates.append(r)
            p_z.append(res.p_z)
            q_tol.append(res.q_tol)
        out[f"n={n:.0e}"] = {"rate": rates, "p_z": p_z, "q_tol": q_tol}
    out["asymptotic_efficient"] = [
        max(2 * single_photon_rate(gys_channel(d), f=GYS_F, q=0.5), 0.0) for d in config.distances
    ]
    out["asymptotic_symmetric"] = [
        max(single_photon_rate(gys_channel(d), f=GYS_F, q=0.5), 0.0) for d in config.distances
    ]
    return out


def simulate(config: E13Config, rng: np.random.Generator) -> list[dict[str, object]]:
    """Run the n = 10⁴ protocol in the BB84 simulator; record δ, aborts and sifted counts.

    The simulator's Z basis plays TLGR's key basis X (chosen with probability ``p_x``)
    and its X basis the parameter-estimation basis.
    """
    rows = []
    for d, d_rng in zip(
        config.sim_distances, spawn_rngs(rng, len(config.sim_distances)), strict=True
    ):
        channel = gys_channel(d)
        per_pulse, res = single_photon_finite_rate(channel, SIM_BLOCK, EPS_SEC, EPS_COR, f=GYS_F)
        y1 = per_pulse / res.rate
        k = int(res.k)
        pulses = math.ceil(1.10 * res.signals / y1)  # margin: both bases must fill
        bb84 = BB84Config(n_pulses=pulses, p_z_alice=res.p_x, sample_fraction=1.0)
        deltas, n_key, n_test = [], [], []
        for t_rng in spawn_rngs(d_rng, config.sim_trials):
            run = run_bb84(bb84, t_rng, channel=channel)
            s = run.sifted
            basis = run.alice_bases[s]
            test = s[basis == X]
            n_key.append(int(np.sum(basis == Z)))
            n_test.append(len(test))
            sample = test[:k]
            errors = int(np.sum(run.alice_bits[sample] != run.bob_bits[sample]))
            deltas.append(errors / max(len(sample), 1))
        deltas_a = np.array(deltas)
        aborts = int(np.sum(deltas_a > res.q_tol + 1e-12))
        e1 = (0.5 * channel.y0 + channel.e_det * channel.transmittance * (1 - channel.y0)) / y1
        ci = clopper_pearson_interval(aborts, config.sim_trials)
        rows.append(
            {
                "distance_km": d,
                "n": SIM_BLOCK,
                "k": k,
                "p_x": res.p_x,
                "q_tol": res.q_tol,
                "pulses": pulses,
                "e1": e1,
                "trials": config.sim_trials,
                "aborts": aborts,
                "abort_low": ci.low,
                "abort_high": ci.high,
                "robustness_theory": res.robustness,
                "delta_mean": float(deltas_a.mean()),
                "delta_std": float(deltas_a.std(ddof=1)) if len(deltas) > 1 else 0.0,
                "delta_std_theory": float(np.sqrt(e1 * (1 - e1) / k)),
                "key_bits_mean": float(np.mean(n_key)),
                "test_bits_mean": float(np.mean(n_test)),
                "short_runs": int(np.sum((np.array(n_key) < SIM_BLOCK) | (np.array(n_test) < k))),
                "key_length": res.key_length,
                "deltas": deltas,
            }
        )
        print(
            f"  {d:5.1f} km: abort {aborts}/{config.sim_trials} (eps_rob {res.robustness:.3f}), "
            f"delta {deltas_a.mean():.4f} vs e1 {e1:.4f}, key bits {np.mean(n_key):.0f}/{SIM_BLOCK}"
        )
    return rows


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Rate vs block size; key per pulse vs distance; simulated δ histogram."""
    apply_style()
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)

    ax = axes[0]
    blk = data["block"]
    n = np.array(blk["block_sizes"])
    x_right = n.max() * 1.6
    for i, q in enumerate(QBERS):
        c = blk["curves"][str(q)]
        color = SERIES[i]
        ax.plot(n, c["binomial"], color=color, linewidth=2, label=f"Q = {q:.1%} (exact ε_rob)")
        ax.plot(n, c["hoeffding"], color=color, linewidth=1.2, linestyle="--")
        asym = blk["asymptote"][str(q)]
        ax.plot([n.max(), x_right], [asym, asym], color=color, linewidth=3)
        pts = [r for r in blk["table_ii"] if abs(r["qber"] - q) < 1e-9]
        if pts:
            ax.plot(
                [r["n"] for r in pts],
                [r["rate"] for r in pts],
                "o",
                color=color,
                markersize=8,
                markeredgecolor="white",
            )
    ax.plot([], [], "o", color=TEXT_SECONDARY, label="TLGR Table II")
    ax.plot([], [], "--", color=TEXT_SECONDARY, label="Hoeffding ε_rob")
    ax.set_xscale("log")
    ax.set_xlim(n.min(), x_right)
    ax.set_ylim(0, None)
    ax.set_xlabel("Block size n (sifted key bits)")
    ax.set_ylabel("Secret bits per detected signal")
    ax.set_title("(a) TLGR setting, ε/ℓ = 1e-14 (bars: n → ∞)")
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1]
    dist = data["distance"]
    d = np.array(dist["distance"])
    ax.plot(
        d, dist["asymptotic_efficient"], color=TEXT_SECONDARY, linewidth=1.6, label="n → ∞, p_x → 1"
    )
    ax.plot(
        d,
        dist["asymptotic_symmetric"],
        color=TEXT_SECONDARY,
        linewidth=1.2,
        linestyle=":",
        label="n → ∞, symmetric BB84 (q = 1/2)",
    )
    for i, blk_n in enumerate(CHANNEL_BLOCKS):
        r = np.array(dist[f"n={blk_n:.0e}"]["rate"])
        ax.plot(
            d,
            np.where(r > 0, r, np.nan),
            color=SERIES[i + 3],
            linewidth=2,
            label=f"n = {blk_n:.0e}",
        )
    ax.set_yscale("log")
    ax.set_ylim(1e-7, None)
    ax.set_xlabel("Fibre length (km)")
    ax.set_ylabel("Secret bits per pulse")
    ax.set_title("(b) Single-photon source, GYS channel, ε = 1e-10")
    ax.legend(fontsize=8, loc="lower left")

    ax = axes[2]
    sim = data["simulated"]
    row = sim[0]
    deltas = np.array(row["deltas"])
    k = row["k"]
    # δ = errors/k takes values on a 1/k grid: bin the integer error counts (3 per bin)
    errors = np.round(deltas * k).astype(int)
    width = 3
    edges = np.arange(errors.min() - width, errors.max() + 2 * width, width) - 0.5
    ax.hist(errors / k, bins=edges / k, color=SERIES[0], alpha=0.55, label="Simulated δ")
    counts = np.arange(edges[0] + 0.5, edges[-1] + 0.5)
    pmf = binom.pmf(counts, k, row["e1"])
    ax.plot(counts / k, pmf * width * len(deltas), color=SERIES[1], linewidth=2,
            label="Binomial(k, e1)/k")  # fmt: skip
    ax.axvline(row["q_tol"], color=TEXT_SECONDARY, linestyle="--", linewidth=1.2)
    ax.text(
        row["q_tol"],
        ax.get_ylim()[1] * 0.95,
        f" Q_tol = {row['q_tol']:.2%}\n aborts {row['aborts']}/{row['trials']}"
        f"\n ε_rob = {row['robustness_theory']:.3f}",
        fontsize=8,
        color=TEXT_SECONDARY,
        va="top",
    )
    ax.set_xlabel("Estimated error rate δ (k test bits)")
    ax.set_ylabel("Runs")
    ax.set_title(
        f"(c) Simulated protocol, n = {row['n']:,}, k = {k:,}, {row['distance_km']:.0f} km"
    )
    ax.legend(fontsize=8, loc="upper left")

    fig.text(
        0.0,
        -0.05,
        "(a) leak_EC = 1.1·n·h(Q_tol); dashed = Hoeffding robustness bound. (b) f = 1.22, "
        "ε_sec = ε_cor = 1e-10, binomial robustness. (c) GYS channel; Alice and Bob use TLGR's "
        "p_x = 1/(1 + √(k/n)).",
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
        print(f"E13: finite-key BB84 ({mode}, seed {args.seed})")
        data = {
            "block": rate_vs_block(config),
            "distance": rate_vs_distance(config),
            "simulated": simulate(config, make_rng(args.seed)),
        }
        params = {
            "quick": args.quick,
            "eps_sec": EPS_SEC,
            "eps_cor": EPS_COR,
            "f": GYS_F,
            **asdict(config),
        }
        meta = run_metadata(NAME, args.seed, params)
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(
            paths, NAME, [{k: v for k, v in r.items() if k != "deltas"} for r in data["simulated"]]
        )
    plot(data, paths)
    print(f"E13: wrote {paths.results / NAME}.json/.csv, {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
