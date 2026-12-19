"""E1 — Classical factoring time vs bit size (PLAN.md A2).

For each bit size, draw ``samples`` random balanced semiprimes ``N = pq``
(both factors ≈ √N, the hard case). Every generic method factors the **same**
numbers. For each run we record wall-clock time and the method's operation
count (divisions, square tests or ``f``-evaluations). The figure shows median
time (with interquartile band) and median operation count against bit size,
with the theoretical operation counts overlaid:

* trial division: ``(p_min + 1)/2`` divisions (exact);
* Fermat: ``(p + q)/2 − ⌈√N⌉ + 1`` square tests (exact);
* Pollard rho: the *scale* ``√(πp_min/2)`` (times 3 for Floyd, which evaluates
  ``f`` three times per step). This is an order-of-magnitude reference, not
  an exact prediction. Measured separately (seeded, 600 trials of 20-bit
  primes): the rho length ``μ + λ`` of ``x² + c mod p`` matches the
  random-map value ``√(πp/2)`` to about 1 %. Floyd's detection index averages
  ``0.84·√(πp/2)`` (600 trials, median 0.77). Because
  the gcd fires when the cycle closes modulo *either* prime of ``N = pq``,
  the median over both primes is ``≈ 0.55·√(πp_min/2)``. That explains the
  ratio of about 0.5 seen for Floyd in the figure.

* quadratic sieve: the operation is one sieve position (the sieve works on
  blocks, so the count moves in block-sized steps), and the reference is the
  *scale* ``L_N[1/2, 1] = exp(√(ln N · ln ln N))`` (Pomerance 1985) with the
  ``o(1)`` dropped, so only the growth, not the level, is comparable. The QS
  starts at 24 bits: below that a factor is smaller than the smoothness bound
  and is found by trial division instead.

Pollard's ``p − 1`` is not included: its cost is set by the bound ``B``, not
by ``N``, and on random semiprimes it simply fails (see the tests).

References: Pollard (1975); Brent (1980); Flajolet & Odlyzko (1990); full entries in
``qcrypto.classical.attacks.pollard_rho``. Pomerance (1985) in
``qcrypto.classical.attacks.quadratic_sieve``. Trial division and Fermat costs are derived in
their modules.

Usage: ``python experiments/e01_factoring_times.py [--quick] [--seed S] [--plot-only]``.
Outputs: ``results/e01_factoring_times.{csv,json}``, ``figures/e01_factoring_times.{pdf,png}``.
"""

from __future__ import annotations

import statistics
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from qcrypto.classical.attacks.base import FactorResult
from qcrypto.classical.attacks.fermat import fermat, fermat_expected_steps
from qcrypto.classical.attacks.pollard_rho import (
    pollard_rho_brent,
    pollard_rho_floyd,
    rho_expected_steps,
)
from qcrypto.classical.attacks.quadratic_sieve import quadratic_sieve
from qcrypto.classical.attacks.trial_division import trial_division
from qcrypto.classical.complexity import log10_l_notation
from qcrypto.classical.primes import random_semiprime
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
from qcrypto.common.plotting import (
    METHOD_COLORS,
    METHOD_LABELS,
    METHOD_MARKERS,
    TEXT_SECONDARY,
    apply_style,
)
from qcrypto.common.rng import make_rng, spawn_rngs
from qcrypto.common.stats import median_iqr

NAME = "e01_factoring_times"
DEFAULT_SEED = 20261201
METHODS = ("trial_division", "fermat", "pollard_rho_floyd", "pollard_rho_brent", "quadratic_sieve")


@dataclass(frozen=True)
class E1Config:
    """Bit sizes per method and number of semiprimes per size."""

    sizes: dict[str, list[int]]
    samples: int


FULL = E1Config(
    sizes={
        "trial_division": list(range(16, 49, 4)),
        "fermat": list(range(16, 65, 4)),
        "pollard_rho_floyd": list(range(16, 73, 4)),
        "pollard_rho_brent": list(range(16, 85, 4)),
        "quadratic_sieve": list(range(24, 113, 8)),
    },
    samples=15,
)
QUICK = E1Config(
    sizes={
        "trial_division": list(range(16, 41, 4)),
        "fermat": list(range(16, 45, 4)),
        "pollard_rho_floyd": list(range(16, 57, 4)),
        "pollard_rho_brent": list(range(16, 61, 4)),
        "quadratic_sieve": list(range(24, 65, 8)),
    },
    samples=5,
)


def _runner(method: str, rng: np.random.Generator) -> Callable[[int], FactorResult]:
    """Return ``n -> FactorResult`` for ``method`` (rho variants draw from ``rng``)."""
    if method == "trial_division":
        return trial_division
    if method == "fermat":
        return fermat
    if method == "pollard_rho_floyd":
        return lambda n: pollard_rho_floyd(n, rng)
    if method == "pollard_rho_brent":
        return lambda n: pollard_rho_brent(n, rng)
    if method == "quadratic_sieve":
        return quadratic_sieve  # deterministic
    raise ValueError(f"unknown method {method}")


def theory_operations(method: str, p: int, q: int) -> float:
    """Theoretical operation count of ``method`` on ``N = pq`` (see module docstring)."""
    small = min(p, q)
    if method == "trial_division":
        return (small + 1) / 2
    if method == "fermat":
        return float(fermat_expected_steps(p, q))
    if method == "pollard_rho_floyd":
        return 3 * rho_expected_steps(small)  # scale only: three f-evaluations per step
    if method == "pollard_rho_brent":
        return rho_expected_steps(small)  # scale only (see module docstring)
    if method == "quadratic_sieve":
        return float(10.0 ** log10_l_notation(np.array([(p * q).bit_length()]), 0.5, 1.0)[0])
    raise ValueError(f"unknown method {method}")


def run(config: E1Config, seed: int) -> list[dict[str, object]]:
    """Time every method on shared random semiprimes; return one row per factorisation."""
    all_bits = sorted({b for sizes in config.sizes.values() for b in sizes})
    semiprime_rng, *method_rngs = spawn_rngs(make_rng(seed), 1 + len(METHODS))
    # Same inputs for every method: one list of semiprimes per bit size.
    inputs = {
        bits: [random_semiprime(bits, semiprime_rng) for _ in range(config.samples)]
        for bits in all_bits
    }
    rows: list[dict[str, object]] = []
    for method, rng in zip(METHODS, method_rngs, strict=True):
        factor = _runner(method, rng)
        for bits in config.sizes[method]:
            for i, (n, p, q) in enumerate(inputs[bits]):
                res, seconds = timed(lambda n=n, f=factor: f(n))
                if not res.success or set(res.factors or ()) != {p, q}:
                    raise RuntimeError(f"{method} failed on {n}")
                rows.append(
                    {
                        "method": method,
                        "bits": bits,
                        "sample": i,
                        "n": n,
                        "p": p,
                        "q": q,
                        "seconds": seconds,
                        "operations": res.operations,
                        "operation": res.operation,
                        "restarts": res.restarts,
                        "theory_operations": theory_operations(method, p, q),
                    }
                )
            print(f"  {method:18s} {bits:3d} bits done", flush=True)
    return rows


def summarise(rows: Sequence[dict[str, object]]) -> dict[str, dict[int, dict[str, float]]]:
    """Median/IQR of time and operations for each (method, bits)."""
    groups: dict[tuple[str, int], list[dict[str, object]]] = defaultdict(list)
    for r in rows:
        groups[(str(r["method"]), int(r["bits"]))].append(r)
    out: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for (method, bits), rs in sorted(groups.items()):
        t = median_iqr([float(r["seconds"]) for r in rs])
        ops = median_iqr([float(r["operations"]) for r in rs])
        out[method][bits] = {
            "time_median": t.median,
            "time_q1": t.q1,
            "time_q3": t.q3,
            "ops_median": ops.median,
            "ops_q1": ops.q1,
            "ops_q3": ops.q3,
            "theory_ops_median": statistics.median(float(r["theory_operations"]) for r in rs),
            "samples": t.n,
        }
    return dict(out)


def plot(summary: dict[str, dict[int, dict[str, float]]], paths: ExperimentPaths) -> None:
    """Two panels: median time and median operation count vs bit size (log scale)."""
    apply_style()
    import matplotlib.pyplot as plt

    fig, (ax_t, ax_o) = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    for method in METHODS:
        if method not in summary:
            continue
        s = summary[method]
        bits = np.array(sorted(s))
        color, label = METHOD_COLORS[method], METHOD_LABELS[method]
        tmed = np.array([s[b]["time_median"] for b in bits])
        ax_t.fill_between(
            bits,
            [s[b]["time_q1"] for b in bits],
            [s[b]["time_q3"] for b in bits],
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        marker = METHOD_MARKERS[method]
        ax_t.plot(bits, tmed, color=color, marker=marker, label=label)
        omed = np.array([s[b]["ops_median"] for b in bits])
        ax_o.plot(bits, omed, color=color, marker=marker, label=label)
        ax_o.plot(
            bits,
            [s[b]["theory_ops_median"] for b in bits],
            color=color,
            linestyle="--",
            linewidth=1.2,
        )
    for ax in (ax_t, ax_o):
        ax.set_yscale("log")
        ax.set_xlabel("Modulus size N (bits)")
    ax_t.set_ylabel("Wall-clock time per factorisation (s)")
    ax_t.set_title("Time to factor a balanced semiprime")
    ax_o.set_ylabel("Operations (method-specific unit, see caption)")
    ax_o.set_title("Operation count vs theory (dashed)")
    ax_t.legend(loc="upper left")
    fig.text(
        0.0,
        -0.04,
        "Median of the samples per size; band = interquartile range. Single core, pure Python. "
        "Legend applies to both panels.\nOperations: divisions (trial), square tests (Fermat), "
        "f-evaluations (rho; theory = √p scale), sieve positions (QS; theory = L[1/2, 1] scale).",
        color=TEXT_SECONDARY,
        fontsize=8.5,
    )
    save_figure(fig, paths, NAME)
    plt.close(fig)


def _rows_from_csv(paths: ExperimentPaths) -> list[dict[str, object]]:
    """Reload the raw rows written by :func:`run` (numbers back to int/float)."""
    rows: list[dict[str, object]] = []
    for r in load_csv(paths, NAME):
        rows.append(
            {
                **r,
                "bits": int(r["bits"]),
                "seconds": float(r["seconds"]),
                "operations": int(r["operations"]),
                "theory_operations": float(r["theory_operations"]),
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    args = base_parser(__doc__.splitlines()[0], DEFAULT_SEED).parse_args(argv)
    paths = ExperimentPaths.at(args.out_root)
    if args.plot_only:
        rows = _rows_from_csv(paths)
    else:
        config = QUICK if args.quick else FULL
        print(f"E1: factoring benchmark ({'quick' if args.quick else 'full'}, seed {args.seed})")
        rows = run(config, args.seed)
        save_csv(paths, NAME, rows)
        meta = run_metadata(NAME, args.seed, {"quick": args.quick, **asdict(config)})
        save_json(paths, NAME, {"metadata": meta, "summary": summarise(rows)})
    plot(summarise(rows), paths)
    print(f"E1: wrote {paths.results / NAME}.csv and {paths.figures / NAME}.pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
