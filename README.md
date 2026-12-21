# qcrypto — Breaking and Defending Key Exchange

Quantum attacks on RSA (gate-level Shor) and classical/quantum attacks on BB84 QKD.
Final project for MAT3401/COS3101 Quantum Cryptography. See `PLAN.md` for the full plan.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
python -m pip install -e ".[dev]"
```

## Commands

Every `make` target is implemented in `tasks.py`, so it also runs without GNU make:

| make              | without make                   | what it does                       |
|-------------------|--------------------------------|------------------------------------|
| `make check`      | `python tasks.py check`        | lint + full test suite (the gate)  |
| `make test`       | `python tasks.py test`         | pytest                             |
| `make cov`        | `python tasks.py cov`          | pytest with coverage               |
| `make lint`       | `python tasks.py lint`         | ruff check + format check          |
| `make format`     | `python tasks.py format`       | ruff format + safe fixes           |
| `make experiments`| `python tasks.py experiments`  | run all experiments (`--quick`)    |
| `make figures`    | `python tasks.py figures`      | re-plot from saved results         |
| `make report`     | `python tasks.py report`       | execute the report notebook        |

Tests marked `slow` (the 22-qubit N = 21 statevector, Shor on 21/33/35, the full N = 21
sweep) take a few minutes. They are part of `make check`; for a quick loop run
`python tasks.py test -m "not slow"`.

## Report

`notebooks/report.ipynb` loads the saved CSV/JSON from `results/` and the PNG
figures from `figures/` and walks through every experiment. It does **not**
rerun anything, so it opens in seconds. Execute it with `python tasks.py report`
(or `jupyter nbconvert --execute --to html notebooks/report.ipynb`).

## Experiments → figures

Each script takes `--quick` (under a minute), `--seed S`, `--plot-only` and `--out-root DIR`.

| ID | script | figure |
|----|--------|--------|
| E1 | `experiments/e01_factoring_times.py` (incl. quadratic sieve) | `figures/e01_factoring_times.{pdf,png}` |
| E2 | `experiments/e02_extrapolation.py` (reads E1) | `figures/e02_extrapolation.{pdf,png}` |
| E3 | `experiments/e03_qpe_histograms.py` | `figures/e03_qpe_histograms.{pdf,png}` |
| E4 | `experiments/e04_order_finding_success.py` | `figures/e04_order_finding_success.{pdf,png}` |
| E5 | `experiments/e05_resources.py` (reads E1) | `figures/e05_resources.{pdf,png}`, `figures/e05_cost_comparison.{pdf,png}` |
| E6 | `experiments/e06_noise.py` (about 15 min) | `figures/e06_noise.{pdf,png}` |
| E7 | `experiments/e07_bb84_accounting.py` (about 6 min) | `figures/e07_bb84_accounting.{pdf,png}` |
| E8 | `experiments/e08_keyrate_distance.py` (about 25 min) | `figures/e08_keyrate_distance.{pdf,png}` |
| E9 | `experiments/e09_intercept_resend.py` | `figures/e09_intercept_resend.{pdf,png}` |
| E10 | `experiments/e10_attack_comparison.py` | `figures/e10_attack_comparison.{pdf,png}` |
| E11 | `experiments/e11_pns_critical_distance.py` | `figures/e11_pns_critical_distance.{pdf,png}` |
| E12 | `experiments/e12_pns_vs_decoy.py` | `figures/e12_pns_vs_decoy.{pdf,png}` |
| E13 | `experiments/e13_finite_key.py` | `figures/e13_finite_key.{pdf,png}` |
| E14 | `experiments/e14_chsh.py` | `figures/e14_chsh.{pdf,png}` |

Raw data lands in `results/<id>.{csv,json}`; figures in `figures/<id>.{pdf,png}`.
The project has 14 experiments, covering Part A (RSA, E1–E6) and Part B (BB84,
E7–E14). See `PROGRESS_REPORT.md` for the trial-by-trial log and
`notebooks/report.ipynb` for a narrative tour.
