"""E2 — Fit the E1 timings to complexity models and extrapolate to RSA sizes (PLAN.md A2).

Input: the raw timings of E1 (``results/e01_factoring_times.csv``). Run E1 first.

For each method, the median time per bit size ``b`` is fitted in two ways,
using only sizes whose median is at least ``MIN_FIT_SECONDS`` (below that,
interpreter overhead dominates and the asymptotic model does not apply yet; 50 ms for the
quadratic sieve, whose fixed set-up cost is about 10 ms):

1. **Free exponential** ``t = c · 2^{r b}``. The fitted rate ``r`` tests the theory:
   ``r = 1/2`` for trial division and Fermat (``√N``), ``r = 1/4`` for Pollard
   rho (``N^{1/4}``). For the quadratic sieve, whose cost is sub-exponential, ``r``
   is only the local slope over the measured range.
2. **Theory shape** with only the constant ``A`` fitted: ``t = A · 2^{r_theory · b}``
   for the exponential methods and ``t = A · L_N[1/2, 1]``,
   ``L_N[1/2, 1] = exp(√(ln N · ln ln N))``, for the quadratic sieve (Pomerance 1985;
   the ``o(1)`` in the exponent is dropped, so this shape is itself an approximation).
   This is the curve used for extrapolation, because a free rate fitted over a short
   range can drift.

Both are extrapolated to 512, 1024 and 2048 bits. **These are extrapolations,
not measurements**, and they assume the same pure-Python, single-core
implementation.

For comparison the figure adds the heuristic complexity of the general number
field sieve (GNFS), ``L_N[1/3, (64/9)^{1/3}] = exp((64/9)^{1/3} (ln N)^{1/3} (ln ln N)^{2/3})``.
It is *not implemented*. Because L-notation hides an ``o(1)`` term and a
constant, the curve is anchored to one record: RSA-250 (829 bits), factored
with CADO-NFS in February 2020 in about 2700 core-years (Intel Xeon Gold 6130
2.1 GHz reference; Boudot, Gaudry, Guillevic, Heninger, Thomé & Zimmermann).
That anchor uses optimised C on modern cores, so the GNFS curve and the Python
curves differ by a constant hardware/implementation factor as well.

Outputs: ``results/e02_extrapolation.json``, ``figures/e02_extrapolation.{pdf,png}``.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from qcrypto.classical.complexity import GNFS_C, log10_l_notation
from qcrypto.common.experiment import (
    ExperimentPaths,
    base_parser,
    load_csv,
    load_json,
    run_metadata,
    save_figure,
    save_json,
)
from qcrypto.common.plotting import (
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_MARKERS,
    TEXT_SECONDARY,
    apply_style,
    label_line_end,
)
from qcrypto.common.stats import fit_exponential, fit_scaled_model

NAME = "e02_extrapolation"
SOURCE = "e01_factoring_times"
DEFAULT_SEED = 20261202  # unused (no randomness); kept for a uniform CLI

MIN_FIT_SECONDS = 1e-3
# The QS has a fixed cost of ~10 ms (factor base, first sieve block) that dominates below
# about 60 bits, so it is fitted only where its time is well above that floor.
MIN_FIT_SECONDS_BY_METHOD = {"quadratic_sieve": 0.05}
TARGET_BITS = (512, 1024, 2048)
THEORY_RATE = {  # exponent r in t ∝ 2^{r·b}
    "trial_division": 0.5,
    "fermat": 0.5,
    "pollard_rho_floyd": 0.25,
    "pollard_rho_brent": 0.25,
}
L_MODELS = {"quadratic_sieve": (0.5, 1.0)}  # (α, c) in t ∝ L_N[α, c]

SECONDS_PER_YEAR = 365.25 * 86400
# ≈ 13.8 Gyr (Planck Collaboration 2018, arXiv:1807.06209); the exact value depends on the
# data combination (13.787 ± 0.020 and 13.800 ± 0.024 Gyr are both quoted). Reference line only.
AGE_OF_UNIVERSE_YEARS = 13.8e9
GNFS_ANCHOR_BITS = 829  # RSA-250
GNFS_ANCHOR_SECONDS = 2700 * SECONDS_PER_YEAR  # ≈ 2700 core-years


LOG10_2 = math.log10(2.0)
LOG10_YEAR = math.log10(SECONDS_PER_YEAR)


def gnfs_log10_seconds(bits: np.ndarray) -> np.ndarray:
    """``log10`` of the GNFS heuristic cost, scaled so that 829 bits takes ≈ 2700 core-years."""
    anchor = log10_l_notation(np.array([GNFS_ANCHOR_BITS]), 1 / 3, GNFS_C)[0]
    offset = math.log10(GNFS_ANCHOR_SECONDS) - anchor
    return offset + log10_l_notation(bits, 1 / 3, GNFS_C)


def median_times(rows: Sequence[dict[str, str]]) -> dict[str, dict[int, float]]:
    """Median wall-clock time per (method, bits) from E1's raw rows."""
    groups: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["method"]][int(r["bits"])].append(float(r["seconds"]))
    return {
        m: {b: statistics.median(ts) for b, ts in sorted(by_bits.items())}
        for m, by_bits in groups.items()
    }


def shaped_log10_seconds(fit: dict[str, object], bits: np.ndarray) -> np.ndarray:
    """``log10 t`` of the theory-shaped fit, computed in logs (no float overflow).

    Exponential methods: ``log10 A + r · b · log10 2``; L-notation methods:
    ``log10 A + log10 L_N[α, c]``. Logs are needed because e.g.
    ``2^{0.5 · 2048} = 2^{1024}`` exceeds the largest float64.
    """
    if "l_alpha" in fit:
        return float(fit["theory_log10_scale"]) + log10_l_notation(
            np.asarray(bits, dtype=np.float64), float(fit["l_alpha"]), float(fit["l_c"])
        )
    return (
        float(fit["theory_log10_scale"])
        + float(fit["theory_rate"]) * np.asarray(bits, dtype=np.float64) * LOG10_2
    )


def fit_method(
    times: dict[int, float],
    theory_rate: float | None,
    l_model: tuple[float, float] | None = None,
    min_seconds: float = MIN_FIT_SECONDS,
) -> dict[str, object]:
    """Fit one method's medians; return fit parameters and extrapolated log10 times.

    The theory shape is ``2^{theory_rate · b}``, or ``L_N[α, c]`` when ``l_model = (α, c)``.
    """
    above = [b for b, t in sorted(times.items()) if t >= min_seconds]
    # Too few slow-enough sizes (e.g. a --quick run): fall back to the 3 largest, and say so.
    below_threshold = len(above) < 3
    chosen = sorted(times)[-3:] if below_threshold else above
    if len(chosen) < 3:
        raise ValueError("need at least 3 bit sizes to fit")
    bits = np.array(chosen, dtype=float)
    secs = np.array([times[b] for b in chosen])
    free = fit_exponential(bits, secs, base=2.0)
    if l_model is None:
        assert theory_rate is not None
        shaped = fit_scaled_model(bits, secs, lambda b: 2.0 ** (theory_rate * b))
        model: dict[str, object] = {"theory_model": f"2^({theory_rate} b)"}
    else:
        alpha, c = l_model
        shaped = fit_scaled_model(bits, secs, lambda b: 10.0 ** log10_l_notation(b, alpha, c))
        model = {"theory_model": f"L_N[{alpha}, {c}]", "l_alpha": alpha, "l_c": c}
    fit: dict[str, object] = {
        **model,
        "fit_bits": bits.tolist(),
        "fit_below_time_threshold": below_threshold,
        "free_rate": free.rate,
        "free_rate_stderr": free.log_fit.slope_stderr,
        "free_coefficient": free.coefficient,
        "free_r_squared": free.log_fit.r_squared,
        "theory_rate": theory_rate,
        "theory_log10_scale": math.log10(shaped.scale),
        "theory_log_residual_std": shaped.log_residual_std,
    }
    log_t = shaped_log10_seconds(fit, np.array(TARGET_BITS, dtype=float))
    fit["extrapolated_log10_seconds"] = dict(zip(TARGET_BITS, log_t.tolist(), strict=True))
    fit["extrapolated_log10_years"] = dict(
        zip(TARGET_BITS, (log_t - LOG10_YEAR).tolist(), strict=True)
    )
    return fit


def analyse(rows: Sequence[dict[str, str]]) -> dict[str, object]:
    """Fits for every method plus the anchored GNFS reference values."""
    med = median_times(rows)
    fits = {m: fit_method(med[m], THEORY_RATE[m]) for m in THEORY_RATE if m in med}
    fits |= {
        m: fit_method(med[m], None, L_MODELS[m], MIN_FIT_SECONDS_BY_METHOD.get(m, MIN_FIT_SECONDS))
        for m in L_MODELS
        if m in med
    }
    gnfs = gnfs_log10_seconds(np.array(TARGET_BITS, dtype=float))
    return {
        "medians": med,
        "fits": fits,
        "gnfs": {
            "formula": "L_N[1/3, (64/9)^(1/3)], anchored at RSA-250 (829 bits) = 2700 core-years",
            "extrapolated_log10_seconds": dict(zip(TARGET_BITS, gnfs.tolist(), strict=True)),
            "extrapolated_log10_years": dict(
                zip(TARGET_BITS, (gnfs - LOG10_YEAR).tolist(), strict=True)
            ),
        },
    }


def plot(analysis: dict[str, object], paths: ExperimentPaths) -> None:
    """log10(time) vs bits up to 2048: data, fitted/extrapolated curves, GNFS, reference times."""
    apply_style()
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    med: dict[str, dict] = analysis["medians"]  # type: ignore[assignment]
    fits: dict[str, dict] = analysis["fits"]  # type: ignore[assignment]
    fig, ax = plt.subplots(figsize=(9.5, 5.4), constrained_layout=True)
    x_max = 2048
    for method, fit in fits.items():
        color, label = METHOD_COLORS[method], METHOD_LABELS[method]
        data_bits = np.array(sorted(int(b) for b in med[method]))
        data_t = np.log10([med[method][b] for b in data_bits])
        ax.plot(
            data_bits,
            data_t,
            METHOD_MARKERS[method],
            color=color,
            markersize=4,
            label=f"{label} (measured)",
        )
        b_in = np.linspace(min(fit["fit_bits"]), data_bits.max(), 50)
        b_out = np.linspace(data_bits.max(), x_max, 200)
        ax.plot(b_in, shaped_log10_seconds(fit, b_in), color=color)
        ax.plot(b_out, shaped_log10_seconds(fit, b_out), color=color, linestyle="--", linewidth=1.4)
    # Direct labels at x = 2048; rho variants (and TD/Fermat) nearly coincide, so name the pairs.
    ends = {m: float(shaped_log10_seconds(f, np.array([x_max]))[0]) for m, f in fits.items()}
    for group, text in (
        (("trial_division", "fermat"), "Trial division, Fermat  ~√N"),
        (("pollard_rho_floyd", "pollard_rho_brent"), "Pollard rho  ~N^(1/4)"),
        (("quadratic_sieve",), "Quadratic sieve  L[1/2, 1]"),
    ):
        ys = [ends[m] for m in group if m in ends]
        if ys:
            label_line_end(ax, x_max, sum(ys) / len(ys), text)
    gb = np.linspace(64, x_max, 300)
    ax.plot(gb, gnfs_log10_seconds(gb), color=METHOD_COLORS["gnfs"], linestyle=":", linewidth=2.2)
    ax.plot(
        [GNFS_ANCHOR_BITS],
        [math.log10(GNFS_ANCHOR_SECONDS)],
        marker=METHOD_MARKERS["gnfs"],
        markersize=9,
        color=METHOD_COLORS["gnfs"],
        label="RSA-250 record, GNFS (2020)",
        linestyle="none",
    )
    label_line_end(ax, x_max, gnfs_log10_seconds(np.array([x_max]))[0], "GNFS  L[1/3, 1.923]")
    for log_s, text in (
        (LOG10_YEAR, "1 year"),
        (math.log10(AGE_OF_UNIVERSE_YEARS) + LOG10_YEAR, "age of the universe"),
    ):
        ax.axhline(log_s, color=TEXT_SECONDARY, linewidth=0.8, linestyle=(0, (1, 3)))
        ax.annotate(  # below the line, right of where the GNFS curve passes
            text, (1700, log_s), xytext=(0, -3), textcoords="offset points",
            va="top", fontsize=8, color=TEXT_SECONDARY,
        )  # fmt: skip
    ax.yaxis.set_major_locator(MultipleLocator(50))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"$10^{{{int(v)}}}$"))
    ax.set_xlim(0, x_max * 1.42)
    ax.set_xticks([0, 256, 512, 768, 1024, 1536, 2048])
    ax.set_xlabel("Modulus size N (bits)")
    ax.set_ylabel("Time to factor (s, log scale)")
    ax.set_title("Classical factoring: measured, fitted and extrapolated cost")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.text(
        0.0,
        -0.06,
        "Solid: fit over the measured range; dashed: EXTRAPOLATION of the theory-shaped fit "
        "(single-core pure Python).\nDotted: GNFS heuristic, not implemented, anchored at "
        "RSA-250 (829 bits, ≈2700 core-years with optimised C).",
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
        analysis = load_json(paths, NAME)["analysis"]
        # JSON turned integer keys into strings; restore them for plotting.
        analysis["medians"] = {
            m: {int(b): t for b, t in v.items()} for m, v in analysis["medians"].items()
        }
    else:
        analysis = analyse(load_csv(paths, SOURCE))
        source_meta = load_json(paths, SOURCE)["metadata"]
        meta = run_metadata(
            NAME,
            args.seed,
            {
                "min_fit_seconds": MIN_FIT_SECONDS,
                "min_fit_seconds_by_method": MIN_FIT_SECONDS_BY_METHOD,
                "target_bits": TARGET_BITS,
                "source_experiment": SOURCE,
                "source_seed": source_meta["seed"],
                "source_quick": source_meta["params"]["quick"],
            },
        )
        save_json(paths, NAME, {"metadata": meta, "analysis": analysis})
    plot(analysis, paths)
    for method, fit in analysis["fits"].items():
        years = {int(b): y for b, y in fit["extrapolated_log10_years"].items()}  # str keys
        print(
            f"  {method:18s} rate {fit['free_rate']:.3f} +/- {fit['free_rate_stderr']:.3f} "
            f"(theory {fit['theory_model']}) -> 2048 bits ~ 10^{years[2048]:.0f} years"
        )
    print(f"E2: wrote {paths.results / NAME}.json and {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
