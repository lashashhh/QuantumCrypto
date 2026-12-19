"""E4: probability that one order-finding run recovers the order, empirical vs exact theory.

For every base ``a`` coprime to ``N`` (``N = 15`` and ``N = 21``), the gate-level
circuits are sampled and each shot is post-processed exactly as in Shor's
algorithm (continued fractions + check ``a^q ≡ 1``,
``qcrypto.quantum.postprocess.find_order``). A shot *succeeds* if it returns the
true order ``r``.

Theory: ``P(success) = Σ_y P(y)·[find_order(y) = r]``, summed exactly over all
``2^t`` outcomes of the closed-form distribution
(``qcrypto.quantum.order_finding.success_probability``). It depends only on
``r`` and ``t``: for ``r | 2^t`` it equals ``φ(r)/r`` (the fraction of ``s``
coprime to ``r``); otherwise the leakage of each peak lowers it somewhat.

Each empirical rate carries a 95 % Wilson interval; the JSON also records
whether the theory lies inside the 99.9 % interval. Full mode samples both
circuits for every ``a``; quick mode skips the 22-qubit full register for
``N = 21`` and uses two bases there.

Usage: ``python experiments/e04_order_finding_success.py [--quick] [--seed S] [--plot-only]``.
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
    load_csv,
    run_metadata,
    save_csv,
    save_figure,
    save_json,
    timed,
)
from qcrypto.common.plotting import SERIES, TEXT_SECONDARY, apply_style
from qcrypto.common.rng import make_rng, spawn_rngs
from qcrypto.common.stats import wilson_interval
from qcrypto.quantum.order_finding import default_num_bits, success_probability
from qcrypto.quantum.postprocess import find_order, multiplicative_order
from qcrypto.quantum.shor import sample_order_finding

NAME = "e04_order_finding_success"
DEFAULT_SEED = 20261204
MODULI = (15, 21)
METHODS = ("full", "semiclassical")
METHOD_STYLE = {
    "full": {"color": SERIES[0], "marker": "o", "label": "Gate level, full register"},
    "semiclassical": {"color": SERIES[1], "marker": "s", "label": "Gate level, semiclassical"},
}
THEORY_COLOR = "#b5b5b5"


@dataclass(frozen=True)
class E4Config:
    """Shots per (N, method); 0 skips. ``bases_21`` limits N = 21 (empty = all units)."""

    full_shots_15: int
    semi_shots_15: int
    full_shots_21: int
    semi_shots_21: int
    bases_21: tuple[int, ...] = ()

    def shots(self, n_mod: int, method: str) -> int:
        """Return the number of shots for one modulus and method."""
        prefix = "full" if method == "full" else "semi"
        return int(getattr(self, f"{prefix}_shots_{n_mod}"))


FULL = E4Config(full_shots_15=4000, semi_shots_15=1000, full_shots_21=4000, semi_shots_21=400)
QUICK = E4Config(
    full_shots_15=500, semi_shots_15=200, full_shots_21=0, semi_shots_21=100, bases_21=(2, 4)
)


def units(n_mod: int) -> list[int]:
    """Bases ``2 ≤ a < N`` with ``gcd(a, N) = 1``."""
    return [a for a in range(2, n_mod) if math.gcd(a, n_mod) == 1]


def run(config: E4Config, seed: int) -> list[dict[str, object]]:
    """Return one row per (N, a, method) with theory, hits and intervals."""
    jobs = []
    for n_mod in MODULI:
        bases = list(config.bases_21) if n_mod == 21 and config.bases_21 else units(n_mod)
        for a in bases:
            for method in METHODS:
                if config.shots(n_mod, method):
                    jobs.append((n_mod, a, method))
    rngs = spawn_rngs(make_rng(seed), len(jobs))
    rows: list[dict[str, object]] = []
    for (n_mod, a, method), gen in zip(jobs, rngs, strict=True):
        t = default_num_bits(n_mod)
        r = multiplicative_order(a, n_mod)
        shots = config.shots(n_mod, method)
        counts, seconds = timed(
            lambda a=a, n=n_mod, s=shots, m=method, g=gen: sample_order_finding(
                a, n, s, g, method=m
            )
        )
        hits = sum(c for y, c in counts.items() if find_order(a, n_mod, y, t) == r)
        theory = success_probability(a, n_mod)
        ci95 = wilson_interval(hits, shots, 0.95)
        ci999 = wilson_interval(hits, shots, 0.999)
        rows.append(
            {
                "N": n_mod,
                "a": a,
                "order": r,
                "num_bits": t,
                "method": method,
                "shots": shots,
                "hits": hits,
                "rate": hits / shots,
                "ci95_low": ci95.low,
                "ci95_high": ci95.high,
                "theory": theory,
                "theory_in_ci999": ci999.contains(theory),
                "seconds": seconds,
            }
        )
        print(
            f"  N={n_mod} a={a:2d} r={r:2d} {method:13s} {hits:4d}/{shots:<4d} "
            f"= {hits / shots:.3f}  theory {theory:.3f}  {seconds:.1f}s"
        )
    return rows


def summarise(rows: list[dict[str, object]]) -> dict[str, object]:
    """Agreement counts and the mean theory per modulus."""
    out: dict[str, object] = {
        "runs": len(rows),
        "theory_in_ci999": sum(bool(r["theory_in_ci999"]) for r in rows),
    }
    for n_mod in MODULI:
        sel = [r for r in rows if r["N"] == n_mod]
        if sel:
            thy = {r["a"]: r["theory"] for r in sel}
            out[f"mean_theory_{n_mod}"] = float(np.mean(list(thy.values())))
    return out


def plot(rows: list[dict[str, object]], paths: ExperimentPaths) -> None:
    """One panel per modulus: theory bars per base a, empirical rates with 95 % Wilson bars."""
    apply_style()
    import matplotlib.pyplot as plt

    present = [n for n in MODULI if any(r["N"] == n for r in rows)]
    widths = [len({r["a"] for r in rows if r["N"] == n}) for n in present]
    fig, axes = plt.subplots(
        1,
        len(present),
        figsize=(12, 4.3),
        constrained_layout=True,
        gridspec_kw={"width_ratios": widths},
        squeeze=False,
    )
    for ax, n_mod in zip(axes[0], present, strict=True):
        sel = [r for r in rows if r["N"] == n_mod]
        bases = sorted({int(r["a"]) for r in sel})
        xpos = {a: i for i, a in enumerate(bases)}
        theory = {int(r["a"]): float(r["theory"]) for r in sel}
        orders = {int(r["a"]): int(r["order"]) for r in sel}
        ax.bar(
            [xpos[a] for a in bases],
            [theory[a] for a in bases],
            width=0.7,
            color=THEORY_COLOR,
            label="Exact theory (ideal circuit)",
        )
        for k, method in enumerate(METHODS):
            pts = [r for r in sel if r["method"] == method]
            if not pts:
                continue
            style = METHOD_STYLE[method]
            offset = -0.14 if k == 0 else 0.14
            x = np.array([xpos[int(r["a"])] for r in pts]) + offset
            rate = np.array([float(r["rate"]) for r in pts])
            err = np.array(
                [
                    [rate[i] - float(p["ci95_low"]) for i, p in enumerate(pts)],
                    [float(p["ci95_high"]) - rate[i] for i, p in enumerate(pts)],
                ]
            )
            shots = int(pts[0]["shots"])
            ax.errorbar(
                x,
                rate,
                yerr=err,
                linestyle="none",
                marker=style["marker"],
                markersize=6,
                markerfacecolor="none" if method == "semiclassical" else style["color"],
                markeredgewidth=1.4,
                elinewidth=1.4,
                capsize=2.5,
                color=style["color"],
                label=f"{style['label']} ({shots} shots / a)",
            )
        ax.set_xticks(range(len(bases)))
        ax.set_xticklabels([f"{a}\nr={orders[a]}" for a in bases], fontsize=8.5)
        ax.set_xlabel("Base a (and its order r)")
        ax.set_ylim(0, 1)
        ax.set_title(f"N = {n_mod} (t = {default_num_bits(n_mod)} counting bits)")
    axes[0][0].set_ylabel("P(one run returns the order)")
    axes[0][0].legend(loc="upper left", fontsize=8.5)
    agree = sum(bool(r["theory_in_ci999"]) for r in rows)
    fig.text(
        0.5,
        -0.04,
        f"Error bars: 95 % Wilson intervals. Theory inside the 99.9 % interval in {agree} of "
        f"{len(rows)} runs. Bars depend only on r: φ(r)/r when r divides 2^t.",
        ha="center",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    save_figure(fig, paths, NAME)
    plt.close(fig)


_INT = ("N", "a", "order", "num_bits", "shots", "hits")
_FLOAT = ("rate", "ci95_low", "ci95_high", "theory", "seconds")


def _rows_from_csv(paths: ExperimentPaths) -> list[dict[str, object]]:
    out = []
    for raw in load_csv(paths, NAME):
        row: dict[str, object] = dict(raw)
        for key in _INT:
            row[key] = int(raw[key])
        for key in _FLOAT:
            row[key] = float(raw[key])
        row["theory_in_ci999"] = raw["theory_in_ci999"] == "True"
        out.append(row)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = base_parser(__doc__.splitlines()[0], DEFAULT_SEED).parse_args(argv)
    paths = ExperimentPaths.at(args.out_root)
    if args.plot_only:
        rows = _rows_from_csv(paths)
    else:
        config = QUICK if args.quick else FULL
        print(f"E4: order-finding success ({'quick' if args.quick else 'full'}, seed {args.seed})")
        rows = run(config, args.seed)
        save_csv(paths, NAME, rows)
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "summary": summarise(rows)})
    plot(rows, paths)
    print(f"E4: wrote {paths.results / NAME}.csv/.json and {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
