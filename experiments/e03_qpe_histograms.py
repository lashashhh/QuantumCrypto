"""E3: phase-estimation output histograms of the gate-level circuits vs exact theory.

Two cases with different structure:

* ``N = 15, a = 7``: order ``r = 4`` divides ``2^t = 256``, so the ideal output is
  an exact comb on ``y ∈ {0, 64, 128, 192}``, each with probability 1/4.
* ``N = 21, a = 2``: order ``r = 6`` does not divide ``2^t = 1024``, so each peak
  near ``2^t·s/6`` leaks into its neighbours (the sinc² tails of
  ``qcrypto.quantum.order_finding.ideal_distribution``).

For each case the gate-level **full-register** circuit (``4n + 2`` qubits) and
the **semiclassical** circuit (``2n + 3`` qubits, Griffiths–Niu) are sampled.
Each histogram is compared with (i) the closed-form ``P(y)`` and (ii) the exact
output of the reference circuit (explicit permutation matrix), via the total
variation distance and the sampling-noise threshold
``qcrypto.common.stats.tvd_sampling_threshold`` (δ = 10⁻³). A TVD below the
threshold means "indistinguishable from the ideal distribution at this number
of shots".

Usage: ``python experiments/e03_qpe_histograms.py [--quick] [--seed S] [--plot-only]``.
Quick mode skips the 22-qubit full-register run for ``N = 21``.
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
from qcrypto.common.stats import total_variation_distance, tvd_sampling_threshold
from qcrypto.quantum.order_finding import (
    default_num_bits,
    ideal_distribution,
    reference_order_finding_circuit,
)
from qcrypto.quantum.postprocess import multiplicative_order
from qcrypto.quantum.shor import sample_order_finding
from qcrypto.quantum.simulate import exact_probabilities

NAME = "e03_qpe_histograms"
DEFAULT_SEED = 20261203
DELTA = 1e-3
CASES = ((15, 7), (21, 2))
METHOD_STYLE = {
    "full": {"color": SERIES[0], "marker": "o", "label": "Gate level, full register"},
    "semiclassical": {"color": SERIES[1], "marker": "s", "label": "Gate level, semiclassical"},
}
IDEAL_COLOR = "#9a9a9a"


@dataclass(frozen=True)
class E3Config:
    """Shots per (case, method); 0 skips that run."""

    full_shots_15: int
    semi_shots_15: int
    full_shots_21: int
    semi_shots_21: int

    def shots(self, n_mod: int, method: str) -> int:
        """Return the number of shots for one case and method."""
        prefix = "full" if method == "full" else "semi"
        return int(getattr(self, f"{prefix}_shots_{n_mod}"))


FULL = E3Config(full_shots_15=8192, semi_shots_15=2000, full_shots_21=8192, semi_shots_21=1000)
QUICK = E3Config(full_shots_15=2000, semi_shots_15=300, full_shots_21=0, semi_shots_21=200)


def run(config: E3Config, seed: int) -> dict[str, object]:
    """Sample every (case, method) and compare with theory and the reference circuit."""
    rngs = spawn_rngs(make_rng(seed), 2 * len(CASES))
    cases = []
    for idx, (n_mod, a) in enumerate(CASES):
        t = default_num_bits(n_mod)
        r = multiplicative_order(a, n_mod)
        ideal = ideal_distribution(r, t)
        reference = exact_probabilities(
            reference_order_finding_circuit(a, n_mod, measure=False), "count"
        )
        runs = {}
        for m_idx, method in enumerate(("full", "semiclassical")):
            shots = config.shots(n_mod, method)
            if shots == 0:
                continue
            counts, seconds = timed(
                lambda a=a, n=n_mod, s=shots, m=method, g=rngs[2 * idx + m_idx]: (
                    sample_order_finding(a, n, s, g, method=m)
                )
            )
            emp = np.zeros(2**t)
            for y, c in counts.items():
                emp[y] = c / shots
            runs[method] = {
                "shots": shots,
                "seconds": seconds,
                "counts": {int(y): int(c) for y, c in sorted(counts.items())},
                "tvd_vs_theory": total_variation_distance(emp, ideal),
                "tvd_vs_reference": total_variation_distance(emp, reference),
                "tvd_threshold": tvd_sampling_threshold(ideal, shots, DELTA),
            }
            print(
                f"  N={n_mod} a={a} {method:13s} shots={shots:5d} "
                f"TVD={runs[method]['tvd_vs_theory']:.4f} "
                f"(threshold {runs[method]['tvd_threshold']:.4f}) {seconds:.1f}s"
            )
        cases.append(
            {
                "N": n_mod,
                "a": a,
                "order": r,
                "num_bits": t,
                "ideal": ideal.tolist(),
                "reference_minus_theory_max": float(np.abs(reference - ideal).max()),
                "runs": runs,
            }
        )
    return {"cases": cases, "delta": DELTA}


def _draw(ax, case: dict, *, lo: int, hi: int, bar_width: float) -> list[str]:  # noqa: ANN001
    """Draw ideal bars and sampled markers for outcomes ``lo ≤ y < hi``; return TVD notes."""
    ideal = np.asarray(case["ideal"])
    ys = np.arange(lo, hi)
    ax.bar(ys, ideal[lo:hi], width=bar_width, color=IDEAL_COLOR, label="Ideal P(y), closed form")
    notes = []
    for method, run in case["runs"].items():
        style = METHOD_STYLE[method]
        shots = run["shots"]
        pairs = [(int(y), c / shots) for y, c in run["counts"].items() if lo <= int(y) < hi]
        yv = [y for y, _ in pairs]
        fv = [f for _, f in pairs]
        ax.plot(
            yv,
            fv,
            linestyle="none",
            marker=style["marker"],
            markersize=6,
            markerfacecolor="none" if method == "semiclassical" else style["color"],
            markeredgewidth=1.4,
            color=style["color"],
            label=f"{style['label']} ({shots} shots)",
        )
        verdict = "<" if run["tvd_vs_theory"] <= run["tvd_threshold"] else "ABOVE"
        short = "Full register" if method == "full" else "Semiclassical"
        notes.append(
            f"{short}: TVD {run['tvd_vs_theory']:.3f} {verdict} {run['tvd_threshold']:.3f}"
        )
    return notes


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Panels: N = 15 (full range), N = 21 (full range), N = 21 zoomed on the s = 1 peak."""
    apply_style()
    import matplotlib.pyplot as plt

    cases = data["cases"]
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.4),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1.25, 0.8]},
    )
    for ax, case in zip(axes[:2], cases, strict=True):
        size = len(case["ideal"])
        notes = _draw(ax, case, lo=0, hi=size, bar_width=max(1.0, size / 150))
        r, t = case["order"], case["num_bits"]
        ax.set_title(f"N = {case['N']}, a = {case['a']}: order r = {r}, t = {t}")
        ax.set_xlabel(f"Measured y (0 … 2^{t} − 1)")
        ax.set_xlim(-size * 0.03, size * 1.03)
        ax.set_ylim(0, 0.42)
        ax.text(
            0.98,
            0.97,
            "\n".join(notes),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color=TEXT_SECONDARY,
        )
    axes[0].set_ylabel("Probability / relative frequency")
    handles, labels = axes[0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: not labels[i].startswith("Ideal"))
    axes[0].legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        fontsize=8.5,
        bbox_to_anchor=(0, 0.86),
    )

    # Zoom: the s = 1 peak of N = 21 sits between two integers, so it leaks.
    case = cases[-1]
    size, r = len(case["ideal"]), case["order"]
    centre = size / r
    lo, hi = int(centre) - 10, int(centre) + 12
    _draw(axes[2], case, lo=lo, hi=hi, bar_width=0.7)
    axes[2].axvline(centre, color=TEXT_SECONDARY, linewidth=1, linestyle="--")
    top = 1.25 * max(float(np.max(case["ideal"][lo:hi])), 0.02)
    axes[2].text(
        centre + 0.4, 0.92 * top, f"2^t/r = {centre:.2f}", color=TEXT_SECONDARY, fontsize=8
    )
    axes[2].set_title(f"N = {case['N']} zoom: peak s = 1 is not an integer")
    axes[2].set_xlabel("Measured y")
    axes[2].set_ylim(0, top)
    axes[2].set_xlim(lo - 1, hi)
    fig.text(
        0.5,
        -0.03,
        "TVD threshold: the sampling-noise bound at δ = "
        f"{data['delta']:g} (McDiarmid). Below it, samples are indistinguishable from theory.",
        ha="center",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    save_figure(fig, paths, NAME)
    plt.close(fig)


def _csv_rows(data: dict[str, object]) -> list[dict[str, object]]:
    rows = []
    for case in data["cases"]:
        for method, run in case["runs"].items():
            for y, count in run["counts"].items():
                rows.append(
                    {
                        "N": case["N"],
                        "a": case["a"],
                        "method": method,
                        "y": y,
                        "count": count,
                        "shots": run["shots"],
                        "ideal_probability": case["ideal"][int(y)],
                    }
                )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = base_parser(__doc__.splitlines()[0], DEFAULT_SEED).parse_args(argv)
    paths = ExperimentPaths.at(args.out_root)
    if args.plot_only:
        data = load_json(paths, NAME)["data"]
    else:
        config = QUICK if args.quick else FULL
        print(f"E3: QPE histograms ({'quick' if args.quick else 'full'}, seed {args.seed})")
        data = run(config, args.seed)
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, _csv_rows(data))
    plot(data, paths)
    print(f"E3: wrote {paths.results / NAME}.json/.csv and {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
