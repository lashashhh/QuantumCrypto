"""Wiring checks: toolchain versions, simulator availability and project rules.

The source-scanning tests enforce PLAN.md rules automatically:
rule 3 (no cryptography / factoring libraries in ``src/``),
rule 6 (no global RNG state: only explicitly passed ``Generator`` objects)
and rule 9 (QFT and arithmetic built by hand, no ``c_if``).
"""

import ast
import importlib
import sys
from pathlib import Path

import pytest

import qcrypto

SRC = Path(__file__).resolve().parents[1] / "src" / "qcrypto"
SOURCE_FILES = sorted(SRC.rglob("*.py"))


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_python_version():
    assert sys.version_info >= (3, 11)


@pytest.mark.parametrize(
    "module",
    ["qcrypto.common", "qcrypto.classical.attacks", "qcrypto.quantum", "qcrypto.qkd.attacks"],
)
def test_package_importable(module: str):
    assert qcrypto.__version__
    importlib.import_module(module)


def test_qiskit_version_and_aer_simulation():
    import qiskit
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    major = int(qiskit.__version__.split(".")[0])
    assert major >= 1, f"PLAN.md targets Qiskit >= 1.x, found {qiskit.__version__}"

    # Bell state: only correlated outcomes may appear.
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    sim = AerSimulator(seed_simulator=1)
    counts = sim.run(transpile(qc, sim, seed_transpiler=1), shots=2000).result().get_counts()
    assert set(counts) <= {"00", "11"}
    assert 800 < counts.get("00", 0) < 1200


def test_source_files_found():
    assert len(SOURCE_FILES) >= 5


FORBIDDEN_MODULES = {"cryptography", "Crypto", "Cryptodome", "gmpy2", "sympy", "random", "secrets"}


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_no_forbidden_imports(path: Path):
    """Rule 3 (no crypto/factoring libs) and rule 6 (no stdlib global RNG)."""
    for node in ast.walk(_parse(path)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module]
        else:
            continue
        for name in names:
            assert name.split(".")[0] not in FORBIDDEN_MODULES, (
                f"{path.name}:{node.lineno} imports {name}"
            )


ALLOWED_NP_RANDOM = {"Generator", "default_rng", "SeedSequence", "PCG64", "BitGenerator"}


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_no_global_numpy_rng(path: Path):
    """Rule 6: ``np.random.<legacy function>`` (global state) is not allowed in src/."""
    for node in ast.walk(_parse(path)):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Attribute)
            and node.value.attr == "random"
            and isinstance(node.value.value, ast.Name)
            and node.value.value.id in {"np", "numpy"}
        ):
            assert node.attr in ALLOWED_NP_RANDOM, (
                f"{path.name}:{node.lineno} uses np.random.{node.attr}"
            )


# Rule 9: the QFT and the arithmetic are built by hand. Ready-made Qiskit circuits
# for QFT, adders, multipliers or phase estimation must not be imported in src/.
FORBIDDEN_QISKIT_NAMES = {
    "QFT",
    "QFTGate",
    "PhaseEstimation",
    "DraperQFTAdder",
    "CDKMRippleCarryAdder",
    "VBERippleCarryAdder",
    "RGQFTMultiplier",
    "HRSCumulativeMultiplier",
    "ModularAdderGate",
    "MultiplierGate",
}


@pytest.mark.parametrize("path", SOURCE_FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_no_library_qft_or_arithmetic(path: Path):
    """Rule 9: no library QFT / adders / phase estimation; ``c_if`` is not used either."""
    tree = _parse(path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("qiskit"):
            for alias in node.names:
                assert alias.name not in FORBIDDEN_QISKIT_NAMES, (
                    f"{path.name}:{node.lineno} imports {alias.name} from {node.module}"
                )
        if isinstance(node, ast.Attribute):
            assert node.attr not in FORBIDDEN_QISKIT_NAMES | {"c_if"}, (
                f"{path.name}:{node.lineno} uses .{node.attr}"
            )
