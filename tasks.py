"""Cross-platform task runner (the Makefile delegates here).

Usage: ``python tasks.py <target> [--quick]``.

Targets
-------
lint         ruff check + ruff format --check
format       ruff format + ruff check --fix
test         pytest
cov          pytest with coverage report
check        lint, then test (the CI-style gate)
experiments  run every ``experiments/e*.py`` script (writes results/ and figures/)
figures      re-plot every experiment from saved results (``--plot-only``)
report       execute ``notebooks/report.ipynb`` to HTML
clean        remove caches and coverage artefacts

Conventions for experiment scripts (from PLAN.md, rule 6): each script accepts
``--seed``, ``--quick`` and ``--plot-only``; raw data goes to ``results/`` and
figures (PDF + PNG) to ``figures/``.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def _run(*args: str) -> int:
    """Run a command from the project root, echoing it first; return its exit code."""
    print("$", " ".join(args), flush=True)
    return subprocess.call(list(args), cwd=ROOT)


def _experiment_scripts() -> list[Path]:
    """Return experiment scripts ``experiments/e<NN>_*.py`` in numerical order."""
    return sorted((ROOT / "experiments").glob("e[0-9]*_*.py"))


def lint(_: list[str]) -> int:
    """Lint and check formatting without modifying files."""
    return _run(PY, "-m", "ruff", "check", ".") or _run(PY, "-m", "ruff", "format", "--check", ".")


def format_(_: list[str]) -> int:
    """Format the code base and apply safe lint fixes."""
    return _run(PY, "-m", "ruff", "format", ".") or _run(PY, "-m", "ruff", "check", "--fix", ".")


def test(extra: list[str]) -> int:
    """Run the full pytest suite."""
    return _run(PY, "-m", "pytest", *extra)


def cov(extra: list[str]) -> int:
    """Run pytest with branch coverage of the ``qcrypto`` package."""
    return _run(PY, "-m", "pytest", "--cov=qcrypto", "--cov-report=term-missing", *extra)


def check(extra: list[str]) -> int:
    """Lint, then test: the gate every phase must pass."""
    return lint(extra) or test(extra)


def experiments(extra: list[str]) -> int:
    """Run every experiment script (pass ``--quick`` for the fast variant)."""
    scripts = _experiment_scripts()
    if not scripts:
        print("No experiment scripts yet (experiments/e*.py).")
        return 0
    for script in scripts:
        if code := _run(PY, str(script.relative_to(ROOT)), *extra):
            return code
    return 0


def figures(extra: list[str]) -> int:
    """Re-plot every experiment from its saved results."""
    return experiments(["--plot-only", *extra])


def report(_: list[str]) -> int:
    """Execute the report notebook and export it to HTML."""
    nb = ROOT / "notebooks" / "report.ipynb"
    if not nb.exists():
        print("notebooks/report.ipynb does not exist yet (Phase 12).")
        return 0
    return _run(PY, "-m", "jupyter", "nbconvert", "--execute", "--to", "html", str(nb))


def clean(_: list[str]) -> int:
    """Delete caches and coverage files (never results/ or figures/)."""
    for pattern in ("**/__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis", "htmlcov"):
        for path in ROOT.glob(pattern):
            if ".venv" not in path.parts:
                shutil.rmtree(path, ignore_errors=True)
    (ROOT / ".coverage").unlink(missing_ok=True)
    return 0


TARGETS = {
    "lint": lint,
    "format": format_,
    "test": test,
    "cov": cov,
    "check": check,
    "experiments": experiments,
    "figures": figures,
    "report": report,
    "clean": clean,
}


def main(argv: list[str]) -> int:
    """Dispatch ``argv[0]`` to its target, forwarding remaining arguments."""
    if not argv or argv[0] not in TARGETS:
        print(__doc__)
        return 0 if argv[:1] == ["help"] else 2
    return TARGETS[argv[0]](argv[1:])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
