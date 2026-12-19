"""E5: quantum resources of gate-level Shor vs n, extrapolated, against classical cost.

For each size n the order-finding circuit for a balanced n-bit semiprime is
**built and counted, not simulated** (``qcrypto.quantum.resources``), with the
exact QFT and with the approximate QFT of degree ``⌈log2 n⌉ + 2``. Recorded:
qubits (full register ``4n + 2``, semiclassical ``2n + 3``), CX count, one-qubit
gate count, depth (sum of block depths, an upper bound), arbitrary-angle
rotations and the T-count estimate (Ross–Selinger ``3·log2(1/ε)`` per rotation,
total synthesis budget ``ε_total = 10⁻²``).

**Large n without extrapolation.** Gate counts for n = 16 … 2048 are *composed*
from block counts (``resources.composed_gate_counts``): every block is built at
full size and counted, and the ``4n²`` modular-adder constants are represented by
the mean over a few random constants (about 1 % error at n = 12–16, where the
lowest bits are a large share; less for large n). The composition is exact with the true constants
(tested against the built circuits). Depth is not composed: it comes from a
theory-shaped fit ``αn³ + βn² + γn`` on n ≥ 8 (holdout-checked). A free power law
``c·n^k`` on n ≥ 8 is also fitted and extrapolated, as a check: its exponents are
pre-asymptotic (below the asymptotic ``n⁴`` exact / ``n³ log n`` approximate of
Beauregard §3), so it underestimates the counts at 2048 bits.

The results are compared with published logical estimates for RSA-2048
(Gidney & Ekerå 2021; Gidney 2025, Table 5) and with classical cost curves
from E1 operation counts (theory-shaped: trial division ``2^{n/2}``, Pollard rho
``2^{n/4}``) and the GNFS heuristic ``L_N[1/3, 1.923]`` (``o(1)`` dropped).

PLAN.md rule 7: no simulated wall-clock time is compared, only counts. Classical
operations, quantum gates and Toffolis are **different units**. The comparison
figure shows growth rates on one log axis, not a like-for-like price.

Two figures: ``e05_resources`` (gate counts and qubits vs n) and
``e05_cost_comparison`` (the efficiency comparison with the classical curves).

A small accuracy check simulates N = 15 exactly with low QFT degrees, to show
what the approximation costs in success probability.

Usage: ``python experiments/e05_resources.py [--quick] [--seed S] [--plot-only]``
(the seed draws the large moduli and the sampled adder constants).
"""

from __future__ import annotations

import itertools
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from qcrypto.classical.complexity import GNFS_C, log10_l_notation
from qcrypto.classical.primes import is_probable_prime, random_semiprime
from qcrypto.common.experiment import (
    ExperimentPaths,
    base_parser,
    load_csv,
    load_json,
    run_metadata,
    save_csv,
    save_figure,
    save_json,
    timed,
)
from qcrypto.common.plotting import (
    METHOD_COLORS,
    METHOD_LABELS,
    SERIES,
    TEXT_SECONDARY,
    apply_style,
)
from qcrypto.common.rng import make_rng
from qcrypto.common.stats import fit_power_law
from qcrypto.quantum.order_finding import order_finding_circuit, success_probability
from qcrypto.quantum.postprocess import find_order, multiplicative_order
from qcrypto.quantum.resources import (
    GIDNEY2025_TABLE5,
    composed_gate_counts,
    default_approximation_degree,
    ge2021_logical_qubits,
    ge2021_toffolis,
    order_finding_resources,
)
from qcrypto.quantum.simulate import exact_probabilities

NAME = "e05_resources"
SOURCE = "e01_factoring_times"
DEFAULT_SEED = 20261205
TARGET_BITS = (1024, 2048)
EPSILON_TOTAL = 1e-2
FIT_MIN_N = 8
METRICS = ("cx", "t_count", "depth")
COMPOSED_METRICS = ("cx", "t_count")
METRIC_LABELS = {"cx": "CX gates", "t_count": "T-count (estimate)", "depth": "Depth"}
METRIC_COLORS = {"cx": SERIES[0], "t_count": SERIES[1], "depth": SERIES[2]}
METRIC_MARKERS = {"cx": "o", "t_count": "s", "depth": "^"}
CLASSICAL_RATE = {"trial_division": 0.5, "pollard_rho_brent": 0.25}


@dataclass(frozen=True)
class E5Config:
    """Sizes to count; QFT degrees for the accuracy check on N = 15."""

    sizes: tuple[int, ...]
    composed_sizes: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024, 2048)
    sample_constants: int = 8
    check_degrees: tuple[int, ...] = (1, 2, 3)


FULL = E5Config(sizes=tuple(range(4, 17)))
QUICK = E5Config(
    sizes=(4, 5, 6, 7, 8, 9),
    composed_sizes=(16, 64, 256),
    sample_constants=2,
    check_degrees=(1, 2),
)


def balanced_semiprime(n: int) -> int:
    """Largest n-bit ``N = p·q`` with distinct primes ``p < q < 4p`` (deterministic).

    Resource counts depend on ``N`` only through which phase angles vanish, so
    any balanced modulus of the right size is representative.
    """
    for candidate in range(2**n - 1, 2 ** (n - 1) - 1, -2):
        for p in range(3, math.isqrt(candidate) + 1, 2):
            if candidate % p == 0:
                q = candidate // p
                if p != q and q < 4 * p and is_probable_prime(p) and is_probable_prime(q):
                    return candidate
                break
    msg = f"no balanced semiprime with {n} bits"
    raise ValueError(msg)


def count_sizes(config: E5Config) -> list[dict[str, object]]:
    """One row per (n, variant) with all counts."""
    rows = []
    for n in config.sizes:
        N = balanced_semiprime(n)
        a = 2
        for variant, degree in (("exact", None), ("approx", default_approximation_degree(n))):
            res, seconds = timed(
                lambda N=N, a=a, d=degree: order_finding_resources(N, a, approximation_degree=d)
            )
            g = res.gates
            rows.append(
                {
                    "n": n,
                    "N": N,
                    "a": a,
                    "variant": variant,
                    "approximation_degree": degree if degree is not None else "",
                    "qubits_full": res.qubits_full,
                    "qubits_semiclassical": res.qubits_semiclassical,
                    "cx": g.cx,
                    "single_qubit": g.single_qubit,
                    "rz_arbitrary": g.rz_arbitrary,
                    "rz_t": g.rz_t,
                    "depth": g.depth,
                    "t_count": res.t_count(EPSILON_TOTAL),
                    "count_seconds": seconds,
                }
            )
            print(
                f"  n={n:2d} N={N:5d} {variant:6s} cx={g.cx:>10,d} depth={g.depth:>10,d} "
                f"T~{res.t_count(EPSILON_TOTAL):.3g} ({seconds:.1f}s)"
            )
    return rows


def composed_sizes(config: E5Config, rng: np.random.Generator) -> list[dict[str, object]]:
    """Composed gate counts (sampled adder constants) for each size and QFT variant."""
    rows = []
    for n in config.composed_sizes:
        N = balanced_semiprime(n) if n <= 20 else random_semiprime(n, rng)[0]
        for variant, degree in (("exact", None), ("approx", default_approximation_degree(n))):
            counts, seconds = timed(
                lambda N=N, d=degree: composed_gate_counts(
                    N,
                    2,
                    approximation_degree=d,
                    sample_constants=config.sample_constants,
                    rng=rng,
                )
            )
            single = sum(counts[f] for f in ("sx", "x", "rz_clifford", "rz_t", "rz_arbitrary"))
            rows.append(
                {
                    "n": n,
                    "variant": variant,
                    "approximation_degree": degree if degree is not None else "",
                    "qubits_full": 4 * n + 2,
                    "qubits_semiclassical": 2 * n + 3,
                    "cx": counts["cx"],
                    "single_qubit": single,
                    "rz_arbitrary": counts["rz_arbitrary"],
                    "rz_t": counts["rz_t"],
                    "t_count": counts["t_count"],
                    "count_seconds": seconds,
                }
            )
            print(
                f"  composed n={n:4d} {variant:6s} cx={counts['cx']:.3e} "
                f"T~{counts['t_count']:.3e} ({seconds:.1f}s)"
            )
    return rows


def _cubic_basis(n: np.ndarray) -> np.ndarray:
    return np.column_stack([n**3, n**2, n])


def depth_fits(rows: Sequence[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Theory-shaped depth fit ``αn³ + βn² + γn`` per variant; holdout and extrapolation.

    Fitted on n ≥ FIT_MIN_N (or the three largest sizes). The holdout fits on all
    but the two largest sizes and reports the relative error there.
    """
    out: dict[str, dict[str, object]] = {}
    for variant in ("exact", "approx"):
        sel = sorted((r for r in rows if r["variant"] == variant), key=lambda r: int(r["n"]))
        use = [r for r in sel if int(r["n"]) >= FIT_MIN_N]
        if len(use) < 3:
            use = sel[-3:]
        if len(use) < 3:
            continue
        n = np.array([float(r["n"]) for r in use])
        y = np.array([float(r["depth"]) for r in use])
        coef, *_ = np.linalg.lstsq(_cubic_basis(n), y, rcond=None)
        holdout = {}
        if len(use) >= 6:
            c2, *_ = np.linalg.lstsq(_cubic_basis(n[:-2]), y[:-2], rcond=None)
            pred = _cubic_basis(n[-2:]) @ c2
            holdout = {int(k): float(v) for k, v in zip(n[-2:], pred / y[-2:] - 1, strict=True)}
        out[variant] = {
            "coefficients": [float(c) for c in coef],
            "fit_sizes": [int(r["n"]) for r in use],
            "holdout_relative_error": holdout,
            "extrapolated": {
                b: float((_cubic_basis(np.array([float(b)])) @ coef)[0]) for b in TARGET_BITS
            },
        }
    return out


def local_exponents(composed: Sequence[dict[str, object]]) -> dict[str, dict[str, list]]:
    """Log-log slopes between successive composed sizes: approach to the asymptotic exponent."""
    out: dict[str, dict[str, list]] = {}
    for variant in ("exact", "approx"):
        sel = sorted((r for r in composed if r["variant"] == variant), key=lambda r: int(r["n"]))
        out[variant] = {
            metric: [
                [
                    int(b["n"]),
                    math.log(float(b[metric]) / float(a[metric]))
                    / math.log(int(b["n"]) / int(a["n"])),
                ]
                for a, b in itertools.pairwise(sel)
            ]
            for metric in COMPOSED_METRICS
        }
    return out


def sampling_check(
    rows: Sequence[dict[str, object]], composed: Sequence[dict[str, object]]
) -> dict[str, dict[str, float]]:
    """Relative error of composed (sampled) vs built counts where both exist."""
    built = {(int(r["n"]), r["variant"]): r for r in rows}
    out: dict[str, dict[str, float]] = {}
    for c in composed:
        key = (int(c["n"]), c["variant"])
        if key in built:
            out[f"{key[0]}_{key[1]}"] = {
                m: float(c[m]) / float(built[key][m]) - 1 for m in ("cx", "rz_arbitrary", "t_count")
            }
    return out


def fit_and_extrapolate(rows: Sequence[dict[str, object]]) -> dict[str, dict[str, object]]:
    """Free power-law fit per (variant, metric) on n ≥ FIT_MIN_N; values at TARGET_BITS.

    If fewer than three sizes reach FIT_MIN_N (quick mode), the three largest are used.
    """
    out: dict[str, dict[str, object]] = {}
    for variant in ("exact", "approx"):
        all_sel = sorted((r for r in rows if r["variant"] == variant), key=lambda r: int(r["n"]))
        sel = [r for r in all_sel if int(r["n"]) >= FIT_MIN_N]
        if len(sel) < 3:
            sel = all_sel[-3:]
        if len(sel) < 3:
            continue
        n = np.array([float(r["n"]) for r in sel])
        out[variant] = {}
        for metric in METRICS:
            y = np.array([float(r[metric]) for r in sel])
            fit = fit_power_law(n, y)
            out[variant][metric] = {
                "fit_sizes": [int(r["n"]) for r in sel],
                "coefficient": fit.coefficient,
                "exponent": fit.exponent,
                "exponent_stderr": fit.log_fit.slope_stderr,
                "r_squared": fit.log_fit.r_squared,
                "extrapolated": {b: float(fit.predict([b])[0]) for b in TARGET_BITS},
            }
    return out


def published() -> dict[str, dict[str, float]]:
    """Return the published RSA-2048 logical estimates (verified; see resources.py)."""
    tof25, q25 = GIDNEY2025_TABLE5[2048]
    return {
        "gidney_ekera_2021": {
            "logical_qubits": ge2021_logical_qubits(2048),
            "toffolis": ge2021_toffolis(2048),
        },
        "gidney_2025": {"logical_qubits": float(q25), "toffolis": tof25},
    }


def accuracy_check(degrees: Sequence[int]) -> list[dict[str, object]]:
    """Exact success probability of the N = 15, a = 7 circuit for low QFT degrees."""
    n_mod, a, t = 15, 7, 8
    r = multiplicative_order(a, n_mod)
    rows = [{"degree": "exact", "success": success_probability(a, n_mod)}]
    for d in degrees:
        probs = exact_probabilities(
            order_finding_circuit(a, n_mod, approximation_degree=d, measure=False), "count"
        )
        succ = float(sum(p for y, p in enumerate(probs) if find_order(a, n_mod, y, t) == r))
        rows.append({"degree": d, "success": succ})
        print(f"  accuracy check N=15: QFT degree {d}: success {succ:.4f}")
    return rows


def classical_curves(paths: ExperimentPaths) -> dict[str, dict[str, float]]:
    """Theory-shaped fits of E1 median operation counts: log10 ops = c + rate·bits·log10 2."""
    try:
        rows = load_csv(paths, SOURCE)
    except FileNotFoundError:
        return {}
    ops: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["method"] in CLASSICAL_RATE:
            ops[r["method"]][int(r["bits"])].append(float(r["operations"]))
    out = {}
    for method, by_bits in ops.items():
        rate = CLASSICAL_RATE[method]
        bits = sorted(b for b in by_bits if b >= 32) or sorted(by_bits)
        offsets = [
            math.log10(statistics.median(by_bits[b])) - rate * b * math.log10(2) for b in bits
        ]
        out[method] = {"log10_offset": float(np.mean(offsets)), "rate": rate}
    return out


GE_COLOR, G25_COLOR, OURS_COLOR = SERIES[5], SERIES[7], METHOD_COLORS["shor"]


def _published_markers(ax, pub: dict, *, log10: bool = False) -> None:  # noqa: ANN001
    """Toffoli counts of the two published RSA-2048 estimates at n = 2048."""
    for key, color, marker, label in (
        ("gidney_ekera_2021", GE_COLOR, "*", "Toffolis, Gidney & Ekerå 2021"),
        ("gidney_2025", G25_COLOR, "P", "Toffolis, Gidney 2025"),
    ):
        value = pub[key]["toffolis"]
        ax.plot(
            [2048],
            [math.log10(value) if log10 else value],
            marker=marker,
            markersize=11,
            color=color,
            linestyle="none",
            label=label,
        )


def _series(rows: Sequence[dict[str, object]], variant: str, metric: str) -> tuple[list, list]:
    sel = sorted((r for r in rows if r["variant"] == variant), key=lambda r: int(r["n"]))
    return [int(r["n"]) for r in sel], [float(r[metric]) for r in sel]


def plot(data: dict[str, object], paths: ExperimentPaths) -> None:
    """Figure 1: gate counts and qubits vs n. Figure 2: cost growth vs classical methods."""
    apply_style()
    import matplotlib.pyplot as plt

    rows, composed, pub = data["rows"], data["composed"], data["published"]
    nn = np.logspace(math.log10(4), math.log10(2048), 200)
    variants = (("exact", "-", True, "exact QFT"), ("approx", "--", False, "approx. QFT"))

    fig, (ax_g, ax_q) = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)
    for metric in METRICS:
        color, marker = METRIC_COLORS[metric], METRIC_MARKERS[metric]
        for variant, style, filled, vlabel in variants:
            xs, ys = _series(rows, variant, metric)
            ax_g.plot(
                xs,
                ys,
                linestyle="none",
                marker=marker,
                markersize=5,
                color=color,
                markerfacecolor=color if filled else "none",
            )
            if metric in COMPOSED_METRICS:
                cx_, cy_ = _series(composed, variant, metric)
                ax_g.plot(
                    cx_,
                    cy_,
                    style,
                    marker=marker,
                    markersize=4,
                    color=color,
                    markerfacecolor=color if filled else "none",
                    linewidth=1.6,
                    label=f"{METRIC_LABELS[metric]}, {vlabel} (composed)",
                )
            elif variant in data["depth_fits"]:
                a3, a2, a1 = data["depth_fits"][variant]["coefficients"]
                ax_g.plot(
                    nn,
                    a3 * nn**3 + a2 * nn**2 + a1 * nn,
                    style,
                    color=color,
                    linewidth=1.4,
                    label=f"{METRIC_LABELS[metric]}, {vlabel} (cubic fit)",
                )
    _published_markers(ax_g, pub)
    ax_g.set_xscale("log")
    ax_g.set_yscale("log")
    ax_g.set_xlabel("Modulus size n (bits)")
    ax_g.set_ylabel("Count per order-finding run (logical)")
    sizes = sorted({int(r["n"]) for r in rows})
    ax_g.set_title(f"Gate counts: built n = {sizes[0]}…{sizes[-1]}, composed up to 2048")
    ax_g.legend(fontsize=7.3, loc="upper left")

    ns = np.array(sizes)
    ax_q.plot(nn, 4 * nn + 2, color=OURS_COLOR, label="This work, full register (4n + 2)")
    ax_q.plot(
        nn, 2 * nn + 3, color=OURS_COLOR, linestyle="--", label="This work, semiclassical (2n + 3)"
    )
    ax_q.plot(
        ns, 2 * ns + 3, linestyle="none", marker="s", color=OURS_COLOR, markerfacecolor="none"
    )
    ax_q.plot(
        nn,
        [ge2021_logical_qubits(float(x)) for x in nn],
        color=GE_COLOR,
        linestyle=":",
        linewidth=2,
        label="Gidney & Ekerå 2021 (3n + 0.002 n lg n)",
    )
    t5 = [(n, q) for n, (_, q) in GIDNEY2025_TABLE5.items() if n <= 2048]
    ax_q.plot(
        [n for n, _ in t5],
        [q for _, q in t5],
        marker="P",
        linestyle="none",
        markersize=10,
        color=G25_COLOR,
        label="Gidney 2025, Table 5",
    )
    ax_q.set_xscale("log")
    ax_q.set_yscale("log")
    ax_q.set_xlabel("Modulus size n (bits)")
    ax_q.set_ylabel("Logical qubits")
    ax_q.set_title("Space: logical qubits")
    ax_q.legend(fontsize=8, loc="upper left")
    fig.text(
        0.5,
        -0.05,
        "Markers alone: circuits built and counted in {cx, rz, sx, x} (level 0), never "
        "simulated. Lines with markers: counts composed from full-size blocks (sampled adder "
        "constants). Filled/solid: exact QFT; hollow/dashed: approx. QFT, degree ⌈log2 n⌉ + 2.\n"
        "T-count: Ross–Selinger 3·log2(1/ε) per rotation, "
        f"ε_total = {data['epsilon_total']:g}. Published points are Toffolis (a different "
        "gate) at n = 2048.",
        ha="center",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    save_figure(fig, paths, NAME)
    plt.close(fig)

    # Figure 2: the efficiency comparison, one log axis, counts only.
    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    bits = np.linspace(16, 2048, 300)
    for method, c in data["classical"].items():
        ax.plot(
            bits,
            c["log10_offset"] + c["rate"] * bits * math.log10(2),
            color=METHOD_COLORS[method],
            label=f"{METHOD_LABELS[method]}: operations (E1 fit)",
        )
    ax.plot(
        bits,
        log10_l_notation(bits, 1 / 3, GNFS_C),
        color=METHOD_COLORS["gnfs"],
        label="GNFS: L[1/3, 1.923], o(1) dropped",
    )
    for metric, style, label in (("t_count", "-", "T-count"), ("cx", "--", "CX gates")):
        xs, ys = _series(composed, "approx", metric)
        if xs:
            ax.plot(
                xs,
                np.log10(ys),
                color=OURS_COLOR,
                linestyle=style,
                marker="o",
                markersize=4,
                label=f"Shor, this circuit: {label} (approx. QFT, composed)",
            )
    _published_markers(ax, pub, log10=True)
    for b in TARGET_BITS:
        ax.axvline(b, color=TEXT_SECONDARY, linewidth=0.6, linestyle=":")
    ax.set_xlabel("Modulus size (bits)")
    ax.set_ylabel("log10(count)")
    ax.set_title("Exponential classical cost vs polynomial quantum gate count")
    ax.legend(fontsize=8, loc="upper left")
    fig.text(
        0.5,
        -0.05,
        "Counts only (PLAN.md rule 7). Units differ (divisions, f-evaluations, L-value, gates, "
        "Toffolis): compare growth, not absolute heights.",
        ha="center",
        fontsize=8,
        color=TEXT_SECONDARY,
    )
    save_figure(fig, paths, "e05_cost_comparison")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = base_parser(__doc__.splitlines()[0], DEFAULT_SEED).parse_args(argv)
    paths = ExperimentPaths.at(args.out_root)
    if args.plot_only:
        data = load_json(paths, NAME)["data"]
    else:
        config = QUICK if args.quick else FULL
        print(f"E5: resource counts ({'quick' if args.quick else 'full'})")
        rows = count_sizes(config)
        composed = composed_sizes(config, make_rng(args.seed))
        data = {
            "rows": rows,
            "composed": composed,
            "sampling_check": sampling_check(rows, composed),
            "local_exponents": local_exponents(composed),
            "depth_fits": depth_fits(rows),
            "fits": fit_and_extrapolate(rows),
            "published": published(),
            "classical": classical_curves(paths),
            "accuracy_check_n15": accuracy_check(config.check_degrees),
            "epsilon_total": EPSILON_TOTAL,
            "fit_min_n": FIT_MIN_N,
        }
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "data": data})
        save_csv(paths, NAME, rows)
        save_csv(paths, f"{NAME}_composed", composed)
        for variant, metrics in data["fits"].items():
            for metric, f in metrics.items():
                ext = ", ".join(f"{b}: {v:.3g}" for b, v in f["extrapolated"].items())
                print(f"  free fit {variant:6s} {metric:8s} n^{f['exponent']:.3f}  -> {ext}")
        for variant, f in data["depth_fits"].items():
            print(
                f"  depth cubic fit {variant}: holdout {f['holdout_relative_error']}, "
                f"-> {f['extrapolated']}"
            )
        for key, errs in data["sampling_check"].items():
            print(f"  sampling check {key}: {errs}")
    plot(data, paths)
    print(
        f"E5: wrote {paths.results / NAME}.json/.csv and figures e05_resources, "
        "e05_cost_comparison (.pdf/.png)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
