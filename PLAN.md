# PLAN.md — Breaking and Defending Key Exchange

**Quantum attacks on RSA, and classical/quantum attacks on BB84 quantum key distribution**

Final project for MAT3401/COS3101 Quantum Cryptography (AUBG, Fall 2026).
Textbook: Vidick & Wehner, *Introduction to Quantum Cryptography* (CUP 2023). Secondary: Grasselli, *Quantum Cryptography* (Springer 2021); Wolf, *Quantum Key Distribution* (Springer 2021).

---

## 0. Instructions for Claude Code (read first)

You are implementing a research-grade simulation framework for a university course project. Follow these rules throughout:

1. **Work phase by phase** (Section 6). After finishing each phase: run the full test suite, summarise what was built, list any deviations from this plan, and **stop and wait for my review** before starting the next phase.
2. **Tests come first.** For every module, write pytest tests with known-answer values *before* or alongside the implementation. Every acceptance criterion in Section 6 must be covered by a test.
3. **No cryptography libraries.** Do not use `cryptography`, `pycryptodome`, `sympy.ntheory` factoring, `gmpy2` factoring or similar for anything that the project is supposed to implement. Python's built-in `int`, `pow(a, b, m)` and `math.gcd`/`math.isqrt` are allowed. `sympy` may be used **only inside tests** to cross-check results.
4. **No hard-coded quantum oracles in the main path.** Shor's modular exponentiation must be built at gate level from QFT-based adders. A clearly labelled `reference` mode that uses a permutation-matrix unitary is allowed **only** to verify the gate-level circuit and for small-N benchmarking.
5. **Explain the mathematics in the code.** Every public function has a docstring that states what it computes, the formula or theorem it relies on, and a reference (book chapter or paper). Non-obvious lines get short comments. I must be able to defend every module orally, so clarity matters more than cleverness.
6. **Reproducibility.** All randomness goes through a seeded `numpy.random.Generator` passed in explicitly (no global RNG state). Every experiment script writes its raw data (CSV/JSON) to `results/` and its figures (PDF + PNG) to `figures/`, and records the seed and parameters.
7. **Correct about the limits of simulation.** Classically simulating a quantum circuit takes exponential time. Never compare wall-clock time of simulated Shor with classical factoring. Compare **resource counts** (qubits, gates, depth, T-count estimates) against classical **operation counts or running times**.
8. **Style.** Python 3.11 or 3.12, type hints everywhere, `ruff` for linting and formatting, small pure functions, dataclasses for configs and results. No notebooks inside `src/`.
9. **Qiskit version.** Target current Qiskit (≥ 1.x; check the installed version) and `qiskit-aer`. Avoid deprecated APIs: use `with qc.if_test(...)` for classical feed-forward (not `c_if`). Build the QFT yourself instead of depending on library classes, so that gate counts are transparent.
10. **If something in this plan is mathematically wrong or infeasible, say so** and propose a fix rather than silently changing it.

---

## 1. Project goal and research question

RSA's security rests on a **computational hardness assumption** (factoring), which Shor's algorithm breaks. BB84's security rests on **physical principles** (no-cloning, disturbance under measurement), but real implementations bring imperfections (loss, noise, multi-photon pulses) that attackers can exploit.

**Research question:** How do RSA and BB84 hold up against concrete, realistic attackers, and what resources (computational for RSA, physical for QKD) does each attack need?

Deliverables:
- a tested Python package `qcrypto`;
- a set of reproducible experiments with figures;
- a written report (Jupyter notebook and/or LaTeX) with a mathematical appendix.

---

## 2. Tech stack

- Python 3.11/3.12, managed with a project `venv` (or `uv`)
- `numpy`, `scipy`, `matplotlib`
- `qiskit`, `qiskit-aer` (circuits, transpilation, noisy simulation)
- `pytest`, `pytest-cov`, `hypothesis` (property-based tests for number theory and bit operations)
- `ruff`
- `jupyter` (report notebook only)
- optional: `tqdm` for progress bars in long experiments

`pyproject.toml` defines the package (src layout), dependencies and tool configuration. A `Makefile` provides `make test`, `make lint`, `make experiments`, `make figures`, `make report`.

---

## 3. Repository structure

```
quantum-crypto-attacks/
├── PLAN.md
├── README.md
├── pyproject.toml
├── Makefile
├── src/qcrypto/
│   ├── common/
│   │   ├── rng.py              # Generator factory, seeding helpers
│   │   ├── bits.py             # bit-array helpers, parity, Hamming distance
│   │   ├── entropy.py          # binary entropy h(p), mutual information helpers
│   │   └── stats.py            # confidence intervals, curve fitting helpers
│   ├── classical/
│   │   ├── numtheory.py        # egcd, modinv, CRT, integer k-th root, continued fractions
│   │   ├── primes.py           # Miller–Rabin, random prime generation
│   │   ├── rsa.py              # keygen, encrypt, decrypt (plain + CRT)
│   │   └── attacks/
│   │       ├── trial_division.py
│   │       ├── pollard_rho.py      # Floyd + Brent variants
│   │       ├── pollard_pm1.py
│   │       ├── quadratic_sieve.py  # stretch
│   │       ├── wiener.py
│   │       ├── common_modulus.py
│   │       └── hastad.py
│   ├── quantum/
│   │   ├── qft.py              # QFT / inverse QFT built from H + controlled phases
│   │   ├── arithmetic.py       # Draper adder, modular adder, controlled modular multiplier, controlled U_a
│   │   ├── order_finding.py    # full-register QPE and semiclassical (1 control qubit) QPE
│   │   ├── postprocess.py      # continued fractions → candidate orders → factors
│   │   ├── shor.py             # end-to-end Shor driver with classical pre-checks
│   │   ├── resources.py        # qubit/gate/depth/T-count estimation and scaling fits
│   │   └── noise.py            # depolarizing / readout noise models for Aer
│   └── qkd/
│       ├── encoding.py         # bases, states, measurement probabilities
│       ├── source.py           # single-photon source, weak coherent pulses (Poisson), decoys
│       ├── channel.py          # fibre loss, detector efficiency, dark counts, misalignment
│       ├── bb84.py             # protocol orchestration (Alice, Bob, optional Eve)
│       ├── sifting.py
│       ├── estimation.py       # QBER estimation on a random sample
│       ├── cascade.py          # Cascade error correction with leakage accounting
│       ├── privacy_amp.py      # Toeplitz universal hashing
│       ├── keyrate.py          # Shor–Preskill, GLLP, decoy-state (asymptotic) formulas
│       ├── finite_key.py       # stretch: finite-size corrections
│       ├── e91.py              # stretch: BBM92/E91 with CHSH test
│       └── attacks/
│           ├── intercept_resend.py
│           ├── breidbart.py
│           ├── cloning.py      # universal and phase-covariant cloner attacks
│           └── pns.py          # photon-number-splitting attack
├── experiments/                # one script per experiment (E1–E14), CLI with --seed, --quick
├── results/                    # raw data (git-ignored, except small summary files)
├── figures/                    # generated figures
├── tests/                      # mirrors src/ layout
├── notebooks/report.ipynb
└── report/                     # optional LaTeX report
```

---

## 4. Part A — RSA under classical and quantum attack

### A1. Number theory and RSA (core)
- `egcd(a, b)`, `modinv(a, m)`, `crt(residues, moduli)`, `iroot(n, k)` (exact integer k-th root using Newton's method), `continued_fraction(p, q)`, `convergents(cf)`.
- `is_probable_prime(n, rounds, rng)`: Miller–Rabin. Deterministic witness sets for n < 3.3·10^24 are a nice addition.
- `random_prime(bits, rng)`, `generate_keypair(bits, e=65537, rng)`: ensure gcd(e, φ(n)) = 1 and p ≠ q. Allow options for deliberately **weak** keys (small d, small e, close primes, smooth p−1) so attacks can be demonstrated.
- `encrypt`, `decrypt`, `decrypt_crt`.
- Textbook RSA only (no padding). The report must state that textbook RSA is not semantically secure. Implementing OAEP is optional.

### A2. Classical cryptanalysis
Generic factoring:
- trial division (baseline);
- Pollard's rho (Floyd and Brent cycle detection), expected cost O(√p);
- Pollard's p−1 with smoothness bound B; demonstrate on keys with smooth p−1;
- **quadratic sieve (stretch):** factor base, sieving with logarithms, Gaussian elimination over GF(2), square-root step. Target n up to about 60–80 bits in reasonable time.

Structural attacks (no factoring):
- **Wiener:** recovers d when d < N^{1/4}/3 using the continued-fraction convergents of e/N.
- **Common modulus:** the same message is encrypted under (N, e1) and (N, e2) with gcd(e1, e2) = 1.
- **Håstad broadcast:** e = 3, the same message under 3 coprime moduli; CRT, then an exact cube root.

Benchmarks:
- Time each factoring method over many random semiprimes per bit-size (for example 16–64 bits, more for rho). Record median and interquartile range.
- Fit empirical times to the theoretical models: exponential (trial division ~ √N), rho ~ N^{1/4}, QS ~ L_N[1/2, 1] with L_N[α, c] = exp(c (ln N)^α (ln ln N)^{1−α}).
- Extrapolate to 1024/2048 bits. Clearly mark this as extrapolation and add the GNFS complexity L_N[1/3, (64/9)^{1/3}] for comparison (theoretical curve only, not implemented).

### A3. Shor's algorithm at gate level (core)
Follow Beauregard (2003), *Circuit for Shor's algorithm using 2n+3 qubits*, and Draper (2000), *Addition on a quantum computer*.
- `qft(n)`, `iqft(n)`: built from H and controlled-phase gates, with an optional approximation degree (drop rotations smaller than π/2^k) for the resource study.
- `phi_add(a)`: Draper adder that adds a classical constant in the Fourier basis.
- `phi_add_mod_N(a, N)`: doubly controlled modular adder (Beauregard Fig. 5), using one ancilla.
- `cmult_mod_N(a, N)`: controlled multiplier (b → b + a·x mod N).
- `c_U_a(a, N)`: controlled in-place modular multiplication x → a·x mod N, using cmult, controlled swap, then the inverse cmult with a^{-1} mod N.
- **Order finding:**
  - *full-register QPE:* t = 2n counting qubits plus work registers (practical for N = 15, 21);
  - *semiclassical QPE* (Griffiths–Niu): one control qubit, mid-circuit measurement, reset and classically controlled phase corrections via `if_test`. Total 2n+3 qubits, which makes N = 35 and perhaps larger feasible.
- `postprocess`: continued fractions of measured/2^t → candidate r; verify a^r ≡ 1 (mod N); compute gcd(a^{r/2} ± 1, N).
- `shor(N)`: classical pre-checks (N even, perfect power, lucky gcd(a, N) > 1), random choice of a, repeat until a factor is found. Log every attempt.

Verification:
- Unit-test the arithmetic circuits on **computational basis states**: for all inputs x < N, `c_U_a` maps |1⟩|x⟩ → |1⟩|a·x mod N⟩, leaves |0⟩|x⟩ unchanged, and returns ancillas to |0⟩.
- Compare the measured distribution of the gate-level circuit with the `reference` permutation-unitary version (total variation distance below a sampling-noise threshold).
- Compare the empirical success probability of one order-finding run with the exact ideal distribution computed from the statevector.

### A4. Resources and noise
- `resources.py`: transpile the order-finding circuit to a fixed basis (for example `['cx', 'rz', 'sx', 'x']`) and record the number of qubits, the CX count, the 1-qubit gate count, depth and the number of arbitrary-angle rotations. Estimate T-count by assuming about 3·log2(1/ε) T gates per rotation (Ross–Selinger synthesis) and state this assumption.
- Do this analytically or by construction for n from 4 up to about 12–16 bits. Circuits can be built and counted without being simulated. Fit polynomial scaling and extrapolate to n = 1024, 2048.
- Compare the extrapolated **logical** resources with published estimates for RSA-2048 (Gidney & Ekerå 2019, and Gidney's 2025 update). Note: these estimates come from the literature; check them and cite them in the report rather than relying on this plan.
- `noise.py`: Aer depolarizing noise on 1- and 2-qubit gates plus readout error. Sweep the 2-qubit error rate (for example 10^-5 to 10^-2) for N = 15 and N = 21 and measure the success probability of order finding. Identify the error rate where the output becomes indistinguishable from random.

---

## 5. Part B — BB84 under realistic attack

### Simulation design
- **Main engine:** a vectorised NumPy simulation. For each pulse, sample bits/bases and photon numbers, and compute exact measurement probabilities with Born's rule (BB84 states are single-qubit states, so outcomes can be sampled analytically). This scales to 10^6–10^8 pulses.
- **Cross-check engine:** a small Qiskit implementation of the same protocol (a few thousand qubits) used **only in tests**, to confirm that the NumPy engine gives statistically matching QBER for the ideal and intercept-resend cases.
- Density-matrix calculations (NumPy) for the cloning attacks.

### B1. Protocol pipeline (core)
1. Alice: random bits and bases (Z/X), optional biased basis choice.
2. Source: ideal single photon **or** weak coherent pulse with Poisson photon number (mean μ), optionally with decoy intensities.
3. Channel and detection (`channel.py`): transmittance η = 10^{−αL/10} · η_det; dark-count probability Y0 per pulse; misalignment error e_det. Double clicks are assigned a random bit (squashing model).
4. Bob: random bases, measurement.
5. Sifting: keep matching bases.
6. Parameter estimation: reveal a random sample, estimate QBER with a confidence interval, abort above a threshold.
7. **Cascade** error correction (Brassard–Salvail 1993): 4 passes, initial block size about 0.73/QBER, block doubling, back-tracking. Count **every disclosed parity bit** as leakage. Report the efficiency f = leak / (n·h(Q)).
8. Error verification: compare a hash of both keys (universal hash) to confirm they match.
9. **Privacy amplification:** Toeplitz-matrix hashing over GF(2). The output length comes from the key-rate formula (asymptotic, or finite-key in B5).
10. Output: final keys for Alice and Bob, equality check, final length, and a full accounting table (raw → sifted → after estimation → after EC → final).

### B2. Key-rate theory (core)
- Binary entropy h(p) = −p log2 p − (1−p) log2(1−p).
- **Shor–Preskill (single photons):** r = 1 − 2h(Q); zero at Q ≈ 11.0%. Include the EC inefficiency f: r = 1 − f·h(Q) − h(Q).
- **GLLP without decoys** (weak coherent pulses, worst case where every multi-photon pulse is attacked):
  R = q·Q_μ·[ −f·h(E_μ) + (1−Δ)·(1 − h(E_μ/(1−Δ))) ], with Δ = P_multi/Q_μ and P_multi = 1 − (1+μ)e^{−μ}.
- **Decoy state (asymptotic, infinite decoys):** Lo, Ma & Chen (2005) and Ma, Qi, Zhao & Lo (2005):
  - Q_μ = Y0 + 1 − e^{−ημ}
  - E_μ·Q_μ = e0·Y0 + e_det·(1 − e^{−ημ}), with e0 = 1/2
  - Y1 = Y0 + η, e1 = (e0·Y0 + e_det·η)/Y1, Q1 = Y1·μ·e^{−μ}
  - R ≥ q·{ −Q_μ·f·h(E_μ) + Q1·[1 − h(e1)] }, q = 1/2 for symmetric BB84
- Also implement the **practical vacuum + weak decoy** lower bounds on Y1 and upper bound on e1 (Ma et al. 2005) and compare them with the infinite-decoy rate.
- Default parameters: use the standard "GYS" experimental values from the decoy-state papers (α ≈ 0.21 dB/km, η_det ≈ 4.5%, Y0 ≈ 1.7·10^-6, e_det ≈ 3.3%, f ≈ 1.22). Double-check these numbers against the cited paper and make them configurable.
- Optimise μ numerically for each distance (`scipy.optimize`).

### B3. Attacks (core)
For each attack, measure: the QBER induced on the sifted key, Eve's information about the sifted key (mutual information I(A:E) estimated from her guesses or computed exactly), and the final secret key length after error correction and privacy amplification. Plot QBER vs I(A:E) for all attacks on one figure.

1. **Intercept-resend (Z/X):** Eve attacks a fraction p of pulses. Expected QBER = p/4. Measure how sifted QBER scales with p and find the p at which the protocol aborts.
2. **Breidbart basis:** Eve measures in the basis halfway between Z and X. Compare QBER and I(A:E) with standard intercept-resend. Derive the expected values analytically in the appendix and check the simulation against them.
3. **Cloning attacks** (density matrices):
   - universal symmetric 1→2 cloner (Bužek–Hillery), fidelity 5/6, expected QBER ≈ 1/6;
   - **phase-covariant cloner** (optimal for BB84's equatorial states), fidelity (1 + 1/√2)/2 ≈ 0.854, expected QBER ≈ 14.6%.
   Eve stores her clone and measures it after basis reconciliation. Compute her information exactly. Link to the no-cloning theorem in the report.
4. **Optional, as a comparison curve:** the optimal individual-attack trade-off (Fuchs et al. 1997), plotted as I(A:E) vs QBER. Only include this if it can be derived or verified properly.

### B4. Photon-number-splitting attack and decoy defence (highlight)
- Source: weak coherent pulses with mean μ (for example 0.5).
- **PNS attack:** Eve performs a non-demolition measurement of photon number. She blocks some or all single-photon pulses, takes one photon from each multi-photon pulse and stores it, and forwards the rest over an ideal lossless channel so that Bob's detection rate matches what he expects for the real fibre. After basis reconciliation she measures her stored photons in the correct basis. Result: **zero extra QBER**, and full information on multi-photon pulses.
- Feasibility condition: the attack goes undetected when the expected number of multi-photon pulses is at least Bob's expected number of detections. Compute the critical distance as a function of μ and η_det.
- Show that, **without decoy states**, a naive key-rate calculation (which assumes all pulses are single photons) claims positive key past the critical distance, while Eve in fact knows the whole key.
- **Decoy defence:** Alice randomly uses signal (μ), weak decoy (ν) and vacuum intensities. A PNS attacker who cannot tell the intensities apart changes the yields of the decoys differently from an honest channel. Show that the decoy-state estimation of Y1 **detects** the attack (estimated Y1 ≈ 0 or inconsistent) and that the correct decoy key rate goes to zero or the protocol aborts.

### B5. Finite-key effects (stretch)
- Implement a simplified finite-key bound: statistical correction to the phase-error rate estimated from a sample of size k (for example a Serfling/Hoeffding-type bound), and a privacy-amplification penalty of about 2·log2(1/ε_PA). State the exact formula used and its source in the docstring (for example Tomamichel, Lim, Gisin & Renner 2012).
- Plot final key length per pulse against block size (10^4 to 10^10) for several distances, compared with the asymptotic rate.

### B6. Entanglement-based QKD: BBM92/E91 with CHSH (stretch)
- Source of |Φ+⟩ pairs (NumPy density matrices plus a small Qiskit cross-check).
- Measurement settings for the CHSH test; ideal S = 2√2.
- Show S under depolarizing noise (S = 2√2·(1−2Q) for Werner-state noise; verify) and under intercept-resend by Eve (S ≤ 2).
- Compare BB84 and BBM92 key rates and the relationship between S and QBER.

---

## 6. Phases and acceptance criteria

Stop after each phase for review.

**Phase 0 — Setup**
- `pyproject.toml`, src layout, Makefile, ruff, pytest, CI-style `make check` (lint + tests).
- `common/` modules with tests.
- ✅ `make check` passes on an empty-but-wired project.

**Phase 1 — Number theory and RSA (A1)**
- ✅ Property tests: `egcd` identity, `modinv` correctness, CRT reconstruction, `iroot` exactness.
- ✅ Miller–Rabin has no false negatives on known primes and catches Carmichael numbers (561, 1105, 1729, …).
- ✅ RSA round-trip encrypt/decrypt for random messages at 64–2048 bits; CRT decryption equals plain decryption.

**Phase 2 — Classical attacks and benchmarks (A2)**
- ✅ Each factoring method factors known semiprimes. Pollard p−1 succeeds on constructed smooth-p−1 keys and fails on safe-prime keys.
- ✅ Wiener recovers d on keys generated with d < N^{1/4}/3 and fails well above the bound (the bound is sufficient, not necessary: success drops off just above it). Common-modulus and Håstad recover m.
- ✅ Experiment E1 (factoring time vs bit size) and E2 (fit + extrapolation) produce figures.

**Phase 3 — Quantum arithmetic (A3, part 1)**
- ✅ QFT matches the DFT matrix for n ≤ 6.
- ✅ Basis-state tests pass for `phi_add`, the modular adder, `cmult` and `c_U_a` for N ∈ {15, 21} and all valid a, x. Ancillas return to |0⟩.

**Phase 4 — Order finding and Shor (A3, part 2)**
- ✅ Full-register and semiclassical QPE both find the order for N = 15 (all valid a) and N = 21.
- ✅ Gate-level and reference distributions agree within sampling error.
- ✅ `shor(N)` factors 15, 21, 33, 35 (35 via the semiclassical version), with logs of all attempts.
- ✅ Experiment E3 (QPE output histograms vs theory) and E4 (success probability per run vs theory).

**Phase 5 — Resources and noise (A4)**
- ✅ Experiment E5: resource counts vs n with fitted scaling and extrapolation, together with the classical curves from E2 (the core "efficiency comparison" figure).
- ✅ Experiment E6: success probability vs 2-qubit error rate.

**Phase 6 — Ideal BB84 pipeline (B1 without EC/PA)**
- ✅ With an ideal channel and no Eve, QBER = 0 and the sifted fraction ≈ 0.5.
- ✅ The NumPy and Qiskit engines agree statistically.

**Phase 7 — Cascade and privacy amplification**
- ✅ Cascade corrects all errors for QBER ≤ 10% in ≥ 99% of trials on 10^4–10^5-bit keys; leakage efficiency f is reported.
- ✅ Toeplitz hashing is tested for linearity and output length; Alice and Bob end with identical final keys.
- ✅ Experiment E7: the full accounting table for one representative run.

**Phase 8 — Channel model and key rates (B2)**
- ✅ Shor–Preskill threshold reproduced at ≈ 11%.
- ✅ Experiment E8: key rate vs distance for an ideal single-photon source, WCP + GLLP without decoys, and decoy state (infinite and vacuum+weak). Simulated points overlaid on the analytical curves.

**Phase 9 — Attacks (B3)**
- ✅ Intercept-resend QBER = p/4 within confidence intervals.
- ✅ Cloning attacks reproduce QBER ≈ 1/6 (universal) and ≈ 14.6% (phase-covariant).
- ✅ Experiment E9: QBER vs p for intercept-resend; E10: QBER vs I(A:E) for all attacks on one figure, with the 11% threshold marked.

**Phase 10 — PNS and decoys (B4)**
- ✅ The PNS attack produces no QBER increase while Eve knows all multi-photon bits.
- ✅ Experiment E11: critical distance vs μ; E12: naive vs correct key rate under PNS; decoy estimation detects the attack.

**Phase 11 — Stretch goals** (only after core is complete)
- Quadratic sieve (adds to E1/E2), finite-key analysis (E13), BBM92 with CHSH (E14).

**Phase 12 — Report**
- `notebooks/report.ipynb` loads the saved results (does not rerun heavy experiments) and explains each figure.
- README with installation, `make` commands and a table of experiments → figures.

---

## 7. Experiments and figures summary

| ID | Experiment | Main figure |
|----|-----------|-------------|
| E1 | Classical factoring time vs bit size | log-time vs bits, one line per method |
| E2 | Complexity fits and extrapolation to 2048 bits | fitted curves + GNFS theory |
| E3 | QPE output histograms (N = 15, 21) | measured vs ideal distribution |
| E4 | Order-finding success probability | empirical vs theoretical bars |
| E5 | **Quantum resources vs classical cost** | gates/depth/qubits vs bits, with classical curves |
| E6 | Shor under noise | success probability vs 2-qubit error rate |
| E7 | BB84 key accounting | table / Sankey-style bar |
| E8 | Key rate vs distance | log key rate vs km, 4 curves + simulated points |
| E9 | Partial intercept-resend | QBER vs attacked fraction |
| E10 | Attack comparison | QBER vs I(A:E), threshold line |
| E11 | PNS critical distance | critical km vs μ |
| E12 | PNS vs decoy | naive vs decoy key rate under attack |
| E13 | Finite key (stretch) | key per pulse vs block size |
| E14 | CHSH (stretch) | S vs QBER / noise |

Every experiment script supports `--quick` (small sizes for testing, < 1 min) and a full mode.

---

## 8. Mathematical appendix (to be written in the report)

Proofs or careful derivations of:
1. Correctness of RSA (Euler/Fermat + CRT).
2. Wiener's theorem: why d < N^{1/4}/3 makes k/d a convergent of e/N (Legendre's continued-fraction criterion).
3. Reduction from factoring to order finding, and the probability (≥ 1/2) that a random a gives a useful even order.
4. QFT as a unitary; phase estimation output distribution; why continued fractions recover r with good probability.
5. The no-cloning theorem.
6. Intercept-resend QBER = 1/4 (and p/4 for a fraction p); the Breidbart basis calculation.
7. Optimal cloner fidelities 5/6 and (1 + 1/√2)/2, and the QBER they induce.
8. Outline of the Shor–Preskill key rate and the 11% threshold.
9. PNS critical-distance condition and the decoy-state idea.
10. (Stretch) CHSH inequality and Tsirelson's bound 2√2.

---

## 9. References

- Vidick & Wehner, *Introduction to Quantum Cryptography*, CUP 2023.
- Nielsen & Chuang, *Quantum Computation and Quantum Information*, Ch. 5 (QFT, phase estimation, order finding).
- Shor, "Polynomial-time algorithms for prime factorization and discrete logarithms", SIAM J. Comput. 1997.
- Draper, "Addition on a quantum computer", arXiv:quant-ph/0008033.
- Beauregard, "Circuit for Shor's algorithm using 2n+3 qubits", arXiv:quant-ph/0205095.
- Griffiths & Niu, "Semiclassical Fourier transform for quantum computation", PRL 1996.
- Gidney & Ekerå, "How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits", Quantum 2021; and Gidney's 2025 follow-up.
- Wiener, "Cryptanalysis of short RSA secret exponents", IEEE Trans. Inf. Theory 1990.
- Boneh, "Twenty years of attacks on the RSA cryptosystem", Notices AMS 1999.
- Bennett & Brassard, "Quantum cryptography: public key distribution and coin tossing", 1984.
- Shor & Preskill, "Simple proof of security of the BB84 QKD protocol", PRL 2000.
- Gottesman, Lo, Lütkenhaus & Preskill (GLLP), "Security of QKD with imperfect devices", QIC 2004.
- Brassard, Lütkenhaus, Mor & Sanders, "Limitations on practical quantum cryptography", PRL 2000 (PNS).
- Hwang, "Quantum key distribution with high loss: toward global secure communication", PRL 2003.
- Lo, Ma & Chen, "Decoy state quantum key distribution", PRL 2005.
- Ma, Qi, Zhao & Lo, "Practical decoy state for quantum key distribution", PRA 2005.
- Brassard & Salvail, "Secret-key reconciliation by public discussion" (Cascade), EUROCRYPT 1993.
- Bužek & Hillery, "Quantum copying: beyond the no-cloning theorem", PRA 1996.
- Bruß, Cinchetti, D'Ariano & Macchiavello, "Phase-covariant quantum cloning", PRA 2000.
- Tomamichel, Lim, Gisin & Renner, "Tight finite-key analysis for quantum cryptography", Nat. Commun. 2012.
- Clauser, Horne, Shimony & Holt, PRL 1969; Ekert, PRL 1991; Bennett, Brassard & Mermin, PRL 1992.

Verify every reference and every numerical constant before using it in the report.
