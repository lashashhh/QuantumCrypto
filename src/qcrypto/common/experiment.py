"""Bookkeeping shared by all experiment scripts (PLAN.md rule 6).

Every experiment script:

* takes ``--seed``, ``--quick`` and ``--plot-only`` (see :func:`base_parser`);
* writes its raw data to ``results/<name>.csv`` and/or ``results/<name>.json``,
  with a metadata block (seed, parameters, versions, git commit, time);
* writes each figure as both ``figures/<name>.pdf`` and ``figures/<name>.png``.

``--plot-only`` re-draws figures from saved results without recomputing.
That is what ``make figures`` runs.

This module is infrastructure with no mathematical content, so PLAN.md rule 5's
"formula and reference" requirement does not apply to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "ExperimentPaths",
    "base_parser",
    "load_csv",
    "load_json",
    "project_root",
    "run_metadata",
    "save_csv",
    "save_figure",
    "save_json",
    "timed",
]

T = TypeVar("T")


def project_root() -> Path:
    """Return the repository root: the first ancestor of this file with a ``pyproject.toml``."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd()


@dataclass(frozen=True)
class ExperimentPaths:
    """Output folders for one run: ``<root>/results`` and ``<root>/figures``."""

    results: Path
    figures: Path

    @classmethod
    def at(cls, root: Path | None = None) -> ExperimentPaths:
        """Create (if needed) and return the output folders under ``root``."""
        base = project_root() if root is None else Path(root)
        paths = cls(base / "results", base / "figures")
        paths.results.mkdir(parents=True, exist_ok=True)
        paths.figures.mkdir(parents=True, exist_ok=True)
        return paths


def base_parser(description: str, default_seed: int) -> argparse.ArgumentParser:
    """Argument parser with the options every experiment script shares.

    Parameters
    ----------
    description
        Shown by ``--help``.
    default_seed
        Seed used when ``--seed`` is not given (fixed, so default runs are reproducible).

    Returns
    -------
    argparse.ArgumentParser
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=default_seed, help="master RNG seed")
    parser.add_argument("--quick", action="store_true", help="small sizes, finishes in < 1 min")
    parser.add_argument(
        "--plot-only", action="store_true", help="re-plot from saved results without recomputing"
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="folder that receives results/ and figures/ (default: repository root)",
    )
    return parser


def _git_commit(root: Path) -> str:
    """Return the current commit hash, or ``'unknown'`` (no repository or no commit yet)."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return out.stdout.strip() if out.returncode == 0 else "unknown"


def _version(package: str) -> str:
    """Installed version of ``package`` or ``'not installed'``."""
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def run_metadata(experiment: str, seed: int, params: Mapping[str, Any]) -> dict[str, Any]:
    """Describe a run well enough to reproduce it.

    Returns a JSON-serialisable dict with the experiment name, seed,
    parameters, UTC timestamp, git commit, platform and package versions.
    """
    return {
        "experiment": experiment,
        "seed": seed,
        "params": dict(params),
        "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(project_root()),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "packages": {
            pkg: _version(pkg) for pkg in ("qcrypto", "numpy", "scipy", "qiskit", "qiskit-aer")
        },
    }


def _to_jsonable(obj: Any) -> Any:  # noqa: ANN401 - json.dump hook handles arbitrary objects
    """Convert NumPy scalars/arrays and paths for :func:`json.dump`."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def save_json(paths: ExperimentPaths, name: str, payload: Mapping[str, Any]) -> Path:
    """Write ``payload`` to ``results/<name>.json`` (Python ints of any size are kept exactly)."""
    path = paths.results / f"{name}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=_to_jsonable)
        fh.write("\n")
    return path


def load_json(paths: ExperimentPaths, name: str) -> dict[str, Any]:
    """Read ``results/<name>.json``."""
    with (paths.results / f"{name}.json").open(encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(paths: ExperimentPaths, name: str, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Write a list of flat records to ``results/<name>.csv`` (columns in first-seen order)."""
    if not rows:
        raise ValueError("no rows to write")
    fields: list[str] = []
    for row in rows:
        fields.extend(k for k in row if k not in fields)
    path = paths.results / f"{name}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_csv(paths: ExperimentPaths, name: str) -> list[dict[str, str]]:
    """Read ``results/<name>.csv`` as a list of string dicts (convert types at the call site)."""
    with (paths.results / f"{name}.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save_figure(fig: Figure, paths: ExperimentPaths, name: str) -> tuple[Path, Path]:
    """Save ``fig`` as ``figures/<name>.pdf`` (vector, for the report) and ``.png`` (preview)."""
    pdf = paths.figures / f"{name}.pdf"
    png = paths.figures / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    return pdf, png


def timed(fn: Callable[[], T]) -> tuple[T, float]:
    """Run ``fn()`` once and return ``(result, elapsed seconds)`` (``time.perf_counter``)."""
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start
