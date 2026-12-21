# Progress report — Breaking and Defending Key Exchange

A running log of what has been built, what went wrong along the way and how it
was fixed, the deviations from `PLAN.md`, and the status of every reference.
Updated at the end of every phase. Dates are 2026-12-18 unless stated.

**Status:** Phases 0–12 complete. Phase 12 is the report: `notebooks/report.ipynb`
loads the saved results and walks through every experiment without rerunning
anything, and `README.md` carries the full experiments → figures table.
1044 tests pass (about 5 min; `-m "not slow"` skips the 15 slow ones), `ruff`
is clean, every `qkd/` module has 100 % branch coverage and the Phase 5 modules
99–100 %. Phases 0–10 are committed and pushed (`d676eef`), Phase 11 as `4454322`.

---

## Environment

| item | value |
|---|---|
| OS | Windows 11, Git Bash + PowerShell |
| Python | 3.12.3 (project `.venv`) |
| Qiskit / Aer | 2.6.3 / 0.18.4 |
| NumPy / SciPy / Matplotlib | 2.5.5 / 1.18.1 / 3.11.2 |
| Dev tools added | ruff 0.17.8, hypothesis 6.177.1, pytest-cov 7.1.0, sympy 1.14.0 (tests only) |
| Not available | GNU `make`, `uv` |

---

## Phase 0 — Setup

**Built**
- `pyproject.toml` (src layout, ruff with docstring + type-hint rules, pytest with
  `filterwarnings = error`, coverage), `.gitignore`, `README.md`, package skeleton.
- `Makefile` as a thin wrapper around a cross-platform `tasks.py`
  (`check`, `test`, `cov`, `lint`, `format`, `experiments`, `figures`, `report`, `clean`).
- `common/rng.py` (seeded generators, child streams, arbitrary-size random ints),
  `common/bits.py`, `common/entropy.py`, `common/stats.py`.
- Two tests that enforce the plan automatically: one scans `src/` for forbidden imports
  (rule 3: `cryptography`, `Crypto`, `gmpy2`, `sympy`, stdlib `random`), the other for
  global NumPy RNG calls (rule 6).

**Trials and errors**
1. `make` is not installed → every target lives in `tasks.py`; the Makefile only delegates.
2. Ruff found a real bug in a test (F823): `import qcrypto.x` inside the function shadowed
   the module name `qcrypto`. Rewritten with `importlib.import_module`.
3. Ruff flagged six too-broad `pytest.raises(ValueError)` (PT011) and a non-raw regex
   (RUF043). Fixed by adding `match=` patterns.
4. Hypothesis found a rounding error in `wilson_interval`: at `k = 0` the lower bound was
   `8.7e-19` instead of `0`. The endpoints are now set exactly at `k = 0` and `k = n`.
5. To make sure the rule-enforcement tests fire, I planted a file with `import random` and
   `np.random.rand`. Both tests failed as intended, and the file was removed.

**Result:** 113 tests, 99 % coverage.

---

## Phase 1 — Number theory and RSA (A1)

**Built**
- `classical/numtheory.py`: `egcd`, `modinv`, `crt`, exact `iroot`, `is_kth_power`,
  `perfect_power`, `continued_fraction`, `convergents`.
- `classical/primes.py`: sieve, Miller–Rabin (13 bases 2…41, exact below ψ₁₃ ≈ 3.3·10²⁴;
  random bases above), `random_prime` (top two bits set), safe primes, smooth primes,
  `next_prime`.
- `classical/rsa.py`: key dataclasses, key generation, encrypt, decrypt, CRT decryption,
  and weak-key generators (small e, small d with `wiener_bound`, close primes,
  smooth p − 1, safe primes).

**Trials and errors**
1. Timing check before writing tests: one 1024-bit `pow` takes about 2.4 ms, so a
   2048-bit key generation fits in the normal test run.
2. I needed large Carmichael numbers, so I searched Chernick numbers
   `(6k+1)(12k+1)(18k+1)` with sympy and found 71-, 101- and 191-bit examples
   (k = 1000051, 1073742435, 1152921504606847306).
3. I checked ψ₁₂ and ψ₁₃ computationally before relying on them. ψ₁₂ passes bases
   2…37 and fails base 41; ψ₁₃ passes all 13 bases. That is exactly why the
   deterministic range stops at ψ₁₃.
4. The first test run took 34 s. Two tests called `sympy.factorint` on 256-bit and
   191-bit numbers, i.e. full factoring inside a test. Replaced with trial division by
   small primes and with the known Chernick factors → 15 s.
5. Two docstrings were not in imperative mood (D401). Fixed.

**Result:** 250 tests. Open question raised: close-prime keys had no attack in A2 → you
chose to add Fermat.

---

## Phase 2 — Classical attacks and benchmarks (A2)

**Built**
- `attacks/base.py` (`FactorResult` with an operation count, for the Phase 5 comparison).
- `trial_division.py`, `fermat.py` (with an exact step-count formula), `pollard_rho.py`
  (Floyd; Brent with batched gcd and backtracking), `pollard_pm1.py` (stage 1).
- `wiener.py`, `common_modulus.py`, `hastad.py`.
- `common/experiment.py` (CLI options, metadata, CSV/JSON, PDF+PNG) and
  `common/plotting.py` (fixed colour **and** marker per method).
- `primes.random_semiprime`.
- `experiments/e01_factoring_times.py`, `experiments/e02_extrapolation.py`.

**Trials and errors**
1. **Wrong factorisation in a test.** I wrote from memory that the largest prime of
   q − 1 = 1000000008 is 333667. Sympy says 1000000008 = 2³·3²·7·109²·167. The
   replacement test is stronger: p − 1 must **fail at B = 11880 and succeed at
   B = 109² = 11881**, which checks the powersmooth condition exactly.
2. E1's quick mode first finished in 4 s with sizes too small. E2 then could not fit
   (fewer than 3 sizes above 1 ms). Quick sizes were enlarged, and E2 now falls back to
   the 3 largest sizes and records `fit_below_time_threshold: true`.
3. Ruff B023: the timing lambda captured the loop variable `factor` late. Bound as a
   default argument.
4. **Float overflow.** Extrapolating trial division to 2048 bits needs 2^(0.5·2048) =
   2^1024 seconds-scale values, beyond float64's maximum (~1.8·10³⁰⁸). E2 now works
   entirely in log₁₀ space (`extrapolated_log10_seconds`).
5. The Windows console (cp1252) could not print `→`, `±`, `≈`. Console output is now
   ASCII; figures and docstrings keep their Unicode.
6. Loading `experiments/*.py` from a test failed inside `@dataclass` because the module
   was not in `sys.modules` yet. It is now registered before `exec_module`.
7. **First full E1 run:** Fermat's fitted rate was 0.766 ± 0.152 because only 3 sizes
   (48–56 bits) were above 1 ms and Fermat's cost has a very wide spread. Extending to
   64 bits gave **0.513 ± 0.107**.
8. **Floyd's operation count was about 0.51 × the `3·√(πp/2)` estimate.**
   - *Hypothesis 1 (wrong):* `x² + c` is 2-to-1 mod p, so collisions come √2 sooner.
     Measured: the rho length is 0.99 × `√(πp/2)` (300 trials each at 16/20/24 bits).
     **Refuted.**
   - *Hypothesis 2 (confirmed):* Floyd's detection index averages `0.84·√(πp/2)`
     (median 0.77, 600 trials at 20 bits). The gcd also fires when the cycle closes
     modulo *either* prime of N, and the minimum over both has median 0.546, which
     matches the 0.51. The rho theory lines in E1 are therefore labelled as a scale,
     not an exact prediction.
9. Figure review: direct labels collided (E1) and reference-line labels sat on the GNFS
   curve (E2). Each method now has a distinct marker shape, colliding labels were
   dropped, and the reference labels moved. I also caught that GNFS and Brent shared the
   diamond marker → GNFS uses a star, and a check confirms markers are unique.
10. `common_modulus_attack` did not check `0 ≤ c < n`; added with a test.
11. Smaller items: one over-long line (E501), one skipped test turned into a parameter
    filter, the Brent `max_steps` documented as a soft cap.

**Results (full mode, 15 semiprimes per size, seed 20261201)**

| method | sizes | fitted rate r, t ∝ 2^(r·bits) | theory | 2048 bits (extrapolated) |
|---|---|---|---|---|
| Trial division | 16–48 | 0.500 ± 0.003 | 0.5 | ~10²⁹³ years |
| Fermat | 16–64 | 0.513 ± 0.107 | 0.5 | ~10²⁹¹ years |
| Pollard rho (Floyd) | 16–72 | 0.255 ± 0.016 | 0.25 | ~10¹⁴⁰ years |
| Pollard rho (Brent) | 16–84 | 0.266 ± 0.007 | 0.25 | ~10¹⁴⁰ years |
| GNFS (theory, anchored at RSA-250) | — | L[1/3, 1.923] | — | ~10¹⁵ core-years |

Figures: `figures/e01_factoring_times.{pdf,png}`, `figures/e02_extrapolation.{pdf,png}`.

**Result:** 390 tests, 98 % coverage.

---

## Plan-compliance audit (after Phase 2)

You asked whether I was following `PLAN.md`. Gaps found:

1. Citations in docstrings had been written from memory and not verified (the plan's
   last line requires it). → Fixed in the clean-up below.
2. Rule 5: some public functions lacked a reference. → Fixed, see the convention below.
3. Deviations not reported earlier:
   - **Wiener "fails above the bound" is not true just above it.** The bound is
     sufficient, not necessary. The tests check failure 16 bits above, and a separate
     test shows the success rate falling off.
   - Trial division in E1 stops at 48 bits (plan example: 16–64). Pure Python would need
     hours per number at 64 bits.
   - Modules not in the plan's layout: `attacks/base.py`, `attacks/fermat.py`,
     `common/experiment.py`, `common/plotting.py`, `tests/experiments/`.
4. Tests were written alongside the code rather than strictly first (the plan allows
   "before or alongside").

---

## Citation clean-up (before Phase 3)

Every citation in `src/` and `experiments/` was checked against a source found by web
search or by reading the document itself (PDFs extracted with `pdftotext`).

**Errors found and corrected**

| where | was | now |
|---|---|---|
| `wiener.py` | Boneh (1999) §4.1 | Boneh (1999) **§3, Theorem 2** (§4.1 is Coppersmith's theorem) |
| `entropy.py` | "Wehner & Widik (eds.), CUP 2024" | **Vidick & Wehner, CUP 2023** (co-authored) |
| `pollard_rho.py` | "Brent reports 24 % fewer f-evaluations" | Brent's abstract: the method is **about 24 % faster** than Pollard's |
| `pollard_rho.py` | Brent's 'Algorithm "P''"' | name removed (not verified) |
| E1 docstring | "consistent with the classical π²/12" | removed (attribution not verified); measured value kept |
| `e02` | "Planck 2018: 13.787 ± 0.020 Gyr" | "≈ 13.8 Gyr; 13.787 and 13.800 are both quoted, depending on the data combination" |

**Pinpoints removed because they could not be verified** (book cited at topic level):
Crandall & Pomerance algorithm and section numbers (the only full copy found was on an
unofficial mirror, which I did not use); Hardy & Wright theorem numbers 149/150/184 and
"Ch. X"; Knuth "Algorithm X"; Cover & Thomas eq. (2.5), (2.45), "Definition 2.1",
"§7.1.4"; Brown–Cai–DasGupta "§4.1.1" (PDF not retrievable); Hoeffding "Theorem 1"
(the only PDF found is a scanned image); Nielsen & Chuang "§5.3.2" (now "Ch. 5", as in
PLAN.md).

**Verified** (page numbers added to the code):

| reference | verified details | how |
|---|---|---|
| Rivest, Shamir & Adleman | CACM 21 (1978), 120–126 | MIT bibliography |
| Rabin | J. Number Theory 12 (1980), 128–138 | search |
| Miller | JCSS 13 (1976), 300–317 | author's page |
| Sorenson & Webster | Math. Comp. 86 (2017), 985–1003; **Theorem 1.1 states ψ₁₂ and ψ₁₃ exactly as used** | full text |
| Damgård, Landrock & Pomerance | Math. Comp. 61 (1993), 177–194 | AMS |
| Pollard (p − 1) | Proc. Camb. Phil. Soc. 76 (1974), 521–528 | Cambridge |
| Pollard (rho) | BIT 15 (1975), 331–334 | DOI record |
| Brent | BIT 20 (1980), 176–184; "about 24 % faster" | author's page |
| Wiener | IEEE TIT 36 (1990), 553–558 | IEEE record |
| Boneh | §2.1 common modulus, §3 Thm 2 Wiener, §4.2 Thm 6 Håstad | full text |
| Håstad | SIAM J. Comput. 17 (1988), 336–341 | SIAM |
| Simmons | Cryptologia 7 (1983), 180–182 | bibliographic index |
| Quisquater & Couvreur | Electronics Letters 18 (1982), 905–907 | IET record |
| Menezes et al. (HAC) | §14.5, Algorithm 14.71 (Garner), Note 14.75 (RSA decryption) | full text |
| Böck | IACR ePrint 2023/026 | ePrint |
| Hoeffding | JASA 58 (1963), 13–30 | search (theorem number **not** verified) |
| Wilson | JASA 22 (1927), 209–212 | search |
| Clopper & Pearson | Biometrika 26 (1934), 404–413 | search |
| Brown, Cai & DasGupta | Statist. Sci. 16 (2001), 101–133 | DOI record |
| Levin & Peres, 2nd ed. | Proposition 4.2 (TV distance as a sum) | full text |
| Hamming | Bell Syst. Tech. J. 29 (1950), 147–160 | IEEE / archive.org |
| Brassard & Salvail | EUROCRYPT '93, LNCS 765, 410–423 | DBLP / Crossref |
| Lo, Chau & Ardehali | J. Cryptology 18 (2005), 133–165 | Springer |
| O'Neill (PCG) | HMC-CS-2014-0905 (2014) | pcg-random.org |
| Flajolet & Odlyzko | EUROCRYPT '89, LNCS 434 (1990), 329–354 | Springer (bibliography only; the √(πn/2) result itself is backed by our own measurement) |
| Vidick & Wehner | CUP 2023, ISBN 9781316515655 | publisher |
| Cover & Thomas | 2nd ed. 2006; §2.4 "Relationship between entropy and mutual information" | Wiley TOC |
| RSA-250 record | 829 bits, Feb 2020, ≈ 2700 core-years (Xeon Gold 6130) | team announcement |
| GNFS constant | (64/9)^{1/3} ≈ 1.923 | several papers |

**Convention adopted (please confirm):** rule 5's "formula + reference" is applied to every
module with mathematical content. Pure infrastructure (`attacks/base.py`,
`common/experiment.py`, `common/plotting.py`) states in its module docstring that the
rule does not apply. Functions whose correctness argument is given in full in their own
docstring (e.g. `randbelow`'s rejection sampling, `fermat_expected_steps`) rely on that
argument.

---

## Issues in PLAN.md itself

Items 1 and 2 were corrected in PLAN.md on 2026-12-18 at your request (textbook line,
§9 reference entry, and the Phase 2 Wiener criterion).

1. **Textbook citation:** "Wehner & Widik (eds.), *Introduction to Quantum Cryptography*
   (CUP 2024)" should read **Vidick & Wehner, *Introduction to Quantum Cryptography*,
   CUP 2023**.
2. **Phase 2 criterion** "Wiener … fails above the bound": true only well above it
   (see the audit above).
3. The PLAN.md reference list (§9) has not been checked entry by entry yet; only
   references actually used in the code have been. I will check each one when it is
   first used (e.g. Beauregard and Draper in Phase 3, GYS parameters in Phase 8, and
   Gidney & Ekerå in Phase 5).

---

## Phase 3 — Quantum arithmetic (A3, part 1)

**Sources read first.** Beauregard (2003) and Draper (2000) were downloaded from arXiv and
read in full (text extracted locally) before any circuit was written. Verified: Beauregard,
Quantum Inf. Comput. 3(2) (2003) 175–185 (§2.1 adder Fig. 3, §2.2 modular adder Fig. 5 and
eq. (1), §2.3 multiplier Fig. 6 and C-U_a Fig. 7 / eq. (3), §3 complexity, 2n + 3 qubits);
Draper arXiv:quant-ph/0008033 (§5 "Quantum Addition"); Coppersmith, IBM RC 19642 (1994),
arXiv:quant-ph/0201067 (approximate QFT, about L·m two-qubit gates).

**Built**
- `quantum/qft.py`: `qft`/`iqft` from `h` + `cp` (+ optional bit-reversal swaps), with an
  `approximation_degree` d that drops rotations smaller than π/2^d; `qft_rotation_count`
  (exact formula d·m − d(d+1)/2) and `dft_matrix` (the known answer).
- `quantum/arithmetic.py`: `phi_add` (one phase gate per qubit, angles reduced mod 2^{j+1}
  in exact integer arithmetic, 0–k controls), `phi_add_mod_n` (Fig. 5, only the ADD(a)
  gates doubly controlled), `cmult_mod_n` (Fig. 6), `c_u_a` (Fig. 7, 2n + 3 qubits),
  `cua_num_qubits`. Arithmetic works in the **unswapped** Fourier layout (Beauregard Fig. 9),
  where qubit j holds phase 2π·b/2^{j+1}; a test pins that convention down.
- `quantum/simulate.py`: exact basis-state checks (see trial 3) and register helpers.
- Rule-9 guard in `test_environment.py`: `src/` may not import Qiskit's QFT, adders,
  multipliers or phase estimation, and may not use `c_if`.

**Acceptance criteria**
- QFT equals the DFT matrix **exactly** (no global-phase slack) for n = 1…6; the unswapped
  version equals bit-reversal · DFT; the inverse is the adjoint.
- Exhaustive basis-state tests with amplitude exactly 1 (so no input-dependent phase) and
  `b`, `anc` back in |0⟩:
  - `phi_add`: every a in [−2^m, 2^{m+1}) for m = 1…5, as full operators; 1 and 2 controls.
  - modular adder: N ∈ {15, 21}, every a < N, b < N, all four control states.
  - multiplier: N ∈ {15, 21}, every a < N, x < N, c ∈ {0, 1}, b ∈ {0, N−1}; plus every
    b < N for one seeded a.
  - `c_u_a`: N ∈ {15, 21}, every unit a, every x < N, c ∈ {0, 1}; and U_a·U_a = U_{a²}.

**Trials and errors**
1. I wrote "Nielsen & Chuang §5.1" into the QFT docstring out of habit — the very kind of
   unverified pinpoint removed in the clean-up. Caught on re-reading; now "Ch. 5".
2. The extracted PDF files came back with swapped names (the "Beauregard" file was Draper's
   paper). Identified from the first lines before quoting either.
3. **Simulation speed.** One Aer statevector run per input took about 40 ms for the
   13-qubit N = 21 circuit (≈ 1 min for the exhaustive suite). Batching with
   `max_parallel_experiments` helped only ~20 %. Replaced by a **label-register** method:
   prepare K^{-1/2} Σ_k |k⟩_label|i_k⟩, apply U to the work qubits, and read U|i_k⟩ exactly
   from the label-k slice (orthogonal labels make this exact, not a sampling estimate).
   42 inputs: 1.7 s → 0.33 s. Cross-checked against single-input `Statevector` runs.
4. **Do the tests bite?** Two deliberate bugs were planted and each was caught at once:
   dropping the X gates around the ancilla uncompute (modular-adder test fails), and
   swapping only n − 1 qubits in C-U_a (C-U_a test fails). Source restored byte-identical.
5. Ruff RUF007 (use `itertools.pairwise`). Fixed.
6. The circuits themselves passed every test on the first run.

**Gate counts (untranspiled / transpiled to `cx, rz, sx, x`, optimisation level 0)**

| N | qubits (2n+3) | cp | mcphase | h | transpiled CX | depth |
|---|---|---|---|---|---|---|
| 15 | 11 | 400 | 114 | 180 | 1 532 | 2 580 |
| 21 | 13 | 720 | 132 | 264 | 2 292 | 3 316 |
| 35 | 15 | 1 176 | 174 | 364 | 3 468 | 4 500 |
| 143 | 19 | 2 592 | 276 | 612 | 6 936 | 7 422 |

These are for one C-U_a. Order finding needs 2n of them, so Phase 5 will count the full
circuit. The doubly controlled phases are emitted as Qiskit `mcphase` gates and decomposed
by the transpiler; Beauregard decomposes them by hand, so counts will differ by a constant
factor — to be stated in Phase 5.

**Result:** 515 tests (125 new), `quantum/` at 100 % branch coverage.

---

## Phase 4 — Order finding and Shor (A3, part 2)

**Sources checked first.** Griffiths & Niu, PRL 76 (1996) 3228–3231, arXiv:quant-ph/9511007;
McDiarmid, LMS Lecture Note Series 141 (1989) 148–188 (bounded differences, used for the
TVD threshold); Shor, SIAM J. Comput. 26 (1997), from p. 1484, doi:10.1137/S0097539795293172
(the end page and issue number could not be confirmed, so they are not cited).

**Built**
- `quantum/postprocess.py`: `candidate_orders` (convergent denominators q < N of y/2^t),
  `find_order` (first q with a^q ≡ 1; optional multiples), `factor_from_order`
  (gcd(a^{r/2} ± 1, N)), `multiplicative_order` (brute force, tests and theory only).
- `quantum/order_finding.py`:
  - `order_finding_circuit`: full register, t = 2n counting qubits, 4n + 2 qubits in all;
  - `semiclassical_order_finding_circuit`: Griffiths–Niu, 2n + 3 qubits; one control qubit
    with reset, mid-circuit measurement and `if_test` phase corrections P(−π/2^{k−i});
  - `reference_order_finding_circuit`: explicit controlled permutation matrices, used only
    for cross-checks (rule 4);
  - `ideal_distribution`: exact closed form P(y) = (1/r) Σ_s F(s/r − y/2^t);
  - `success_probability`: exact Σ_y P(y)·[find_order(y) = r].
- `quantum/shor.py`: `shor(N, rng)` with the pre-checks (even, perfect power, prime →
  error, lucky gcd), one quantum run per base, and an `attempts` log (`describe`/`log_lines`,
  also sent to the `qcrypto.quantum.shor` logger). `skip_non_units=True` forces the factor
  to come from the quantum step.
- `simulate.py`: `sample_counts` (seeded from the caller's Generator) and
  `exact_probabilities`. `stats.py`: `tvd_sampling_threshold` (Jensen bound on the mean
  + McDiarmid tail; Monte Carlo test confirms the false-alarm rate is ≤ δ).
- E3 (`e03_qpe_histograms.py`) and E4 (`e04_order_finding_success.py`).

**Acceptance criteria**
- Full register: the gate-level **exact** statevector distribution equals the closed form
  (to 1e-9) for N = 15, all 7 bases, and for N = 21, a = 2 (22 qubits, slow test).
  Semiclassical: for N = 15 (all bases) and N = 21 (all 11 bases, slow test), samples lie
  within the TVD threshold of theory and the order is recovered. E4 repeats this for all
  bases with both circuits.
- Gate level vs reference: sampled full-register histogram within the TVD threshold of the
  reference circuit's exact distribution (test), and in E3 for both N.
- `shor()` factors 15 (both circuits), 21, 33 and 35 (semiclassical) through the quantum
  step, with complete attempt logs. Example for N = 35: a = 24 has order 6 and 24³ ≡ −1,
  logged as `trivial_root`; then a = 17 (order 12) gives 7.
- E3 and E4 produced (full mode results below).

**Results (full mode)**
- E3 (TVD vs closed form, threshold at δ = 10⁻³ in brackets):

  | case | full register | semiclassical |
  |---|---|---|
  | N = 15, a = 7 (r = 4) | 0.009 (< 0.030), 8192 shots | 0.022 (< 0.061), 2000 shots |
  | N = 21, a = 2 (r = 6) | 0.029 (< 0.060), 8192 shots | 0.071 (< 0.173), 1000 shots |

  Reference circuit vs closed form: max difference 1e-16 (N = 15), 3e-14 (N = 21).
- E4: theory lies inside the 99.9 % Wilson interval in **36 of 36** (N, a, circuit) runs.
  The one-run success probability is exactly 1/2 for every base mod 15 (r ∈ {2, 4} divides
  2^8, so it equals φ(r)/r). For N = 21 it is 0.331 (r = 6), 0.500 (r = 2) and 0.665
  (r = 3; slightly below φ(3)/3 because 3 does not divide 2^10).

**Trials and errors**
1. **Interrupted timing run.** The first timing script simulated the 22-qubit N = 21 full
   register together with everything else, and you stopped it while it ran. I checked that
   the simulate.py edit had landed and that no Python process was left over, then timed
   each circuit separately: N = 15 full 1.4 s, N = 21 full 28 s, semiclassical
   ≈ 3 / 20 / 370 ms per shot for N = 15 / 21 / 33–35. Consequence: the N = 21 full
   register is a `slow` test and runs only in full-mode experiments.
2. **Lucky gcds hide the quantum step.** For N = 15, 6 of the 13 bases share a factor with
   N, so a correct `shor()` often never runs a circuit. Added `skip_non_units` (default off,
   as in Shor) so that tests and demos can require a quantum-derived factor.
3. An outcome label was too narrow: "trivial_root" first meant a^{r/2} ≡ −1 only, but a
   multiple of r can also give a^{r/2} ≡ +1. The label now covers ±1.
4. Two citations would have gone in unverified: N&C section numbers (kept at chapter
   level) and Shor's end page / issue number (trimmed to what the DOI record confirms).
5. A `sed` that fixed the Shor citation also matched two `.pyc` cache files (docstrings
   are stored in bytecode). Python would have recompiled them anyway; I deleted the two
   files so they are regenerated cleanly.
6. E3 figure, first version: the ideal bars disappeared under dotted peak lines, the
   legend put the theory last, and the interesting leakage for N = 21 was invisible at full
   scale. Removed the lines, widened the bars, reordered the legend, and added a zoom
   panel on the s = 1 peak (2^t/r = 170.67, split between 170 and 171).
7. Ruff PT018 (compound assertions) in the Shor tests; split automatically.
8. The circuits passed every test on the first run; the `ideal_distribution` formula was
   checked against a term-by-term amplitude sum before any circuit was compared with it.

**Result:** 674 tests (159 new); 15 are marked `slow`.

---

## Phase 5 — Resources and noise (A4)

**Sources checked first** (PDFs read as text; every number below was found in the paper):
- Ross & Selinger, "Optimal ancilla-free Clifford+T approximation of z-rotations",
  QIC 16(11–12) (2016) 901–953, arXiv:1403.2975. Abstract: "In the typical case… T-count
  3log_2(1/ε) + O(log(log(1/ε)))". That typical case assumes a factoring oracle; without
  one the algorithm is near-optimal under a stated number-theoretic hypothesis. **We use
  3·log2(1/ε) per rotation as an assumption and drop the O(log log) term.**
- Gidney & Ekerå, "How to factor 2048 bit RSA integers in 8 hours using 20 million noisy
  qubits", Quantum 5 (2021) 433, arXiv:1905.09749. Abstract (abstract circuit model):
  3n + 0.002·n·lg n logical qubits, 0.3n³ + 0.0005·n³·lg n Toffolis,
  500n² + n²·lg n measurement depth. Physical assumptions: gate error 10⁻³, 1 µs
  surface-code cycle, 10 µs reaction time. "8 hours / 20 million" appear only in the title.
  At n = 2048: 6189 logical qubits and 2.62·10⁹ Toffolis (computed from the formulas).
- Gidney, "How to factor 2048 bit RSA integers with less than a million noisy qubits",
  arXiv:2505.15917 (2025). Abstract: less than a million noisy qubits and less than a
  week, at a uniform gate error of 0.1 %, 1 µs cycle, 10 µs reaction. Table 5:
  n = 2048 → 6.5·10⁹ Toffolis (expected per factoring) and 1399 logical qubits (all seven
  rows copied into `GIDNEY2025_TABLE5`).
- Nielsen, "A simple formula for the average gate fidelity of a quantum dynamical
  operation", Phys. Lett. A 303(4) (2002) 249–252, arXiv:quant-ph/0205035. For Aer's
  `depolarizing_error(λ, k)` (E(ρ) = (1 − λ)ρ + λ·Tr(ρ)·I/d, confirmed from the Aer docstring),
  this gives an average infidelity of λ(d − 1)/d. A test confirms this with
  `qiskit.quantum_info.average_gate_fidelity`.
- A Toffoli → T conversion (e.g. Jones 2013) was **not** used: no source was verified in
  this phase, so published Toffoli counts are compared with our T/CX counts *as different
  gates*, never converted.

**Built**
- `classical/complexity.py`: `log10_l_notation` and `GNFS_C`, moved out of E2 (E2 imports
  them; its names still work).
- `quantum/resources.py`:
  - `count_circuit`: transpile to {cx, rz, sx, x} at level 0; classify each rz as Clifford
    (multiple of π/2), T (odd multiple of π/4) or arbitrary.
  - `order_finding_resources`: counts the circuit block by block (H layer, 2n C-U_a, IQFT).
    Counts add exactly; depth is the sum of block depths, an upper bound.
  - `t_count_estimate`: T + R·3·log2(R/ε_total), with ε_total = 10⁻² split evenly.
  - `composed_gate_counts`: exact composition from full-size blocks, with an optional mode
    that samples the adder constants (below).
  - `qft_gate_counts`, the GE2021 formulas, `GIDNEY2025_TABLE5`, `default_approximation_degree`
    (d = ⌈log2 n⌉ + 2, an assumption).
- `quantum/noise.py`:
  - `depolarizing_noise_model(p2, p1 = p2/10, readout = p2)`: depolarizing noise on cx (2q)
    and sx, x (1q); rz noiseless (virtual); symmetric readout flips. The defaults are
    assumptions.
  - `noisy_counts`, `average_gate_infidelity`, and the no-error-event heuristic
    `no_error_probability` / `model_success_probability`.
- `order_finding.random_guess_success_probability`: the success rate of a uniformly random
  outcome (the "random" baseline; exactly 44/256 for N = 15, a = 7).
- E5 (`e05_resources.py`, two figures) and E6 (`e06_noise.py`).

**Acceptance criteria**
- **E5:** resource counts vs n, with scaling and 1024/2048 values, against published
  estimates and classical curves → `figures/e05_resources`, `figures/e05_cost_comparison`.
- **E6:** success probability vs 2-qubit error rate for N = 15 and 21, with the point where
  the output becomes indistinguishable from random → `figures/e06_noise`.

**Results — E5 (full mode, seed 20261205)**
- Built and counted, never simulated, for n = 4…16 (balanced semiprimes, a = 2). For example,
  n = 16: 1.47·10⁶ CX, depth ≤ 1.10·10⁶, T-count ≈ 1.6·10⁸ with the exact QFT. Block sums
  equal the whole-circuit counts exactly; summed depth overshoots the true depth by 0.1–0.2 %.
- Composed counts at n = 16…2048 (every block built at full size; 8 sampled adder constants
  per size; error vs the built circuits at n = 16: +1.3 % exact, +2.4 % approximate):

  | n = 2048 (one order-finding run) | exact QFT | approx. QFT (d = 13) |
  |---|---|---|
  | CX | 2.8·10¹⁴ | 4.3·10¹² |
  | T-count estimate | 7.0·10¹⁶ | 8.5·10¹⁴ |
  | depth (cubic fit, ± ~10 %) | 3.1·10¹² | 2.9·10¹² |
  | logical qubits | 8194 (4n + 2) / 4099 semiclassical (2n + 3) | same |

  For comparison: Gidney & Ekerå 2021 give 2.6·10⁹ Toffolis and 6189 logical qubits;
  Gidney 2025 gives 6.5·10⁹ Toffolis and 1399 logical qubits. Our textbook Beauregard
  circuit needs about **10⁵× more non-Clifford gates** (T vs Toffoli, a different gate,
  not converted). The gap comes from the windowed arithmetic, coset representation and
  measurement-based uncomputation in the published constructions. Their counts include the
  expected number of repetitions; ours are for one run (about 2 runs are expected,
  E4 success ≈ ½).
- Scaling: local log-log slopes of the composed counts approach the asymptotics.
  Exact QFT, CX: 3.76 (n = 32) → 4.00 (n = 2048), i.e. O(n⁴). Approximate QFT, CX: 3.10 at
  2048, close to 3 + 1/ln n = 3.13 for n³·log n. T-count slopes are about 0.1 higher (the
  log factor of synthesis).
- The approximate QFT at small N: one-run success for N = 15 is 0.344 / 0.399 / 0.489 for
  d = 1 / 2 / 3 vs 0.5 exact (exact simulation). The default d = ⌈log2 n⌉ + 2 = 4 for n = 4
  is exact there.
- Cost comparison (`e05_cost_comparison`): log10 counts at 2048 bits are about 308 (trial
  division divisions, E1 fit), 154 (Pollard rho), 35 (GNFS L-value) and 15 (our T-count).
  This is a comparison of growth rates in different units, as the caption states.

**Results — E6 (full mode, seed 20261206)**
- Semiclassical circuits: N = 15, a = 7: 10,996 CX, 300 shots per point;
  N = 21, a = 2: 22,920 CX, 150 shots per point. p2 grid 10⁻⁵ … 10⁻².
- Indistinguishable from random (first p2 whose 99 % Wilson interval reaches P_random):
  **p2 ≈ 5·10⁻⁴ for N = 15** and **2·10⁻⁴ for N = 21**. Both lie well below the 10⁻³
  physical error rate that the published estimates assume, which shows why those
  estimates need error correction. The threshold depends on the number of shots (more
  shots resolve a smaller signal); the p2 · #CX scale is what transfers.
- No-error-event model F·P_ideal + (1 − F)·P_random: F = 1/2 at 6.6·10⁻⁵ (N = 15) and
  3.2·10⁻⁵ (N = 21). It is **pessimistic**. At p2 = 10⁻⁴ for N = 15 the measured rate is
  0.42 vs 0.29 from the model. Fitting F̂ = exp(−κ·p2·15/16·#CX) to the intermediate
  points gives κ ≈ 0.12–0.49, typically ~0.4: only about 30–50 % of CX Pauli error events
  ruin a run.

**Trials and errors**
1. **Pre-asymptotic extrapolation (flagged as mathematically wrong, then replaced).**
   The first E5 fitted free power laws on n = 8…16 and extrapolated to 2048. The exponents
   (CX ~ n^3.63 exact, n^3.21 approximate) lie below the true asymptotics, and a holdout
   showed −9 to −13 % error already at n = 16. At 2048 the free fit would have understated
   the exact-QFT CX count 4.3× (6.5·10¹³ vs 2.8·10¹⁴) and overstated the approximate T-count
   3× (2.65·10¹⁵ vs 8.5·10¹⁴).
   - A theory-shaped polynomial fit was better for the exact QFT, but for the approximate
     QFT its leading coefficient came out negative: n³·log n and n³ are nearly collinear on
     n ≤ 16, and d(n) is a step function.
   - Replaced by **composition**: counts at 1024/2048 are sums of full-size block counts,
     exact by construction. This was verified to equal the built circuits for N = 15, 21, 55
     and 253, for both QFT variants. The free fit is kept in the JSON as a check.
2. **Float overflow in `phi_add_phases`** for registers above 1024 qubits:
   `2π·(a mod 2^{j+1})` converted a huge integer to float. Fixed by dividing the integers
   first (correctly rounded); a regression test was added. Results for n ≤ 16 were unaffected.
3. **Float underflow in the exact QFT at n ≥ ~1075**: π/2^k becomes 0.0, so a circuit
   actually built at that size would count those gates as Clifford. The composed counter
   classifies every cp(π/2^k), k ≥ 2, as an arbitrary rotation, which is correct.
   (Physically, rotations far below the synthesis accuracy should be dropped: that is the
   approximate QFT.)
4. **`no_error_probability` crashed at the maximal depolarizing parameter**
   (`log1p(−1)`). Rewritten as a clamped product; validation added. The first test of
   that edge case also had its own bug: the default readout = p2 exceeded 1.
5. **Suspicious E6 point:** N = 15 at p2 = 10⁻² gave 35/300 = 0.117, 2.6σ *below* the
   random baseline 0.172. A rerun with 2000 shots gave 0.1745 (99 % CI 0.154–0.197), and a
   χ² test against uniform over 256 outcomes gave p = 0.43. It was a fluctuation, not a
   bias (one 2.6σ point among 20 is plausible).
6. E5's first figure put three panels in one row and was hard to read. It was split into
   a resources figure and a separate cost-comparison figure. The colours now follow the
   entity: ours in the Shor colour, GE2021 green, Gidney 2025 red.
7. The background run's "failure" status came from my `tail` call with two files at the
   end of the command; both experiments had completed successfully.
8. Timing before the sweep: noisy shots cost about 50 ms (N = 15) and 270–500 ms (N = 21);
   the full E6 sweep took 14 min, E5 about 10 min.

**Result:** 758 tests (84 new); `tasks.py check` passes (ruff, format, pytest) in about 4 min.

---

## Phase 6 — Ideal BB84 pipeline (B1 steps 1–6, no EC/PA)

**Sources checked first** (abstract pages and PDFs read as text):
- Bennett & Brassard, "Quantum cryptography: Public key distribution and coin tossing",
  Proc. IEEE ICCSSP, Bangalore (1984); reprint Theor. Comput. Sci. 560 (2014) 7–11,
  doi:10.1016/j.tcs.2014.05.025 (arXiv:2003.06557).
- Lo, Ma & Chen, PRL 94 (2005) 230504, arXiv:quant-ph/0411004. Photon numbers are Poisson
  for a phase-randomised source. Eq. 6: Yₙ = ηₙ + p_dark − ηₙ·p_dark. Eq. 7:
  ηₙ = 1 − (1 − η)ⁿ. Eq. 8: eₙ = (e_detector·ηₙ + ½p_dark)/Yₙ, with e₀ = ½.
- Ma, Qi, Zhao & Lo, PRA 72 (2005) 012326, arXiv:quant-ph/0503005 (vacuum + weak decoy;
  cited for the decoy source, used in Phases 8 and 10).
- Beaudry, Moroder & Lütkenhaus, "Squashing models for optical measurements in quantum
  communication", PRL 101 (2008) 093601, arXiv:0804.3082 (journal reference from the arXiv
  API). It confirms: "we can choose to map double clicks … randomly to the single-click event
  of one of the two detectors".
- Gisin, Ribordy, Tittel & Zbinden, "Quantum cryptography", RMP 74 (2002), from p. 145,
  arXiv:quant-ph/0101098. §II.C.3 and the "Simple individual attacks" section: intercept-resend
  gives "an induced QBER of 25%". The end page was not confirmed, so it is not cited.

**Built** (`src/qcrypto/qkd/`)
- `encoding.py`: BB84 states as angles on the x–z circle, θ = π·b + (π/2)·β.
  Born rule P(0) = ½ + (1 − 2e_det)·cos(θ − φ_β)/2 (misalignment shrinks the Bloch vector).
- `source.py`: ideal single photons, Poisson weak coherent pulses, and decoy sources (per-pulse
  intensity labels), with `poisson_probabilities` and `multi_photon_probability`.
- `channel.py`:
  - per photon: transmittance η = 10^{−αL/10}·η_det, Born routing to Bob's two threshold
    detectors;
  - per detector: dark counts p_d = 1 − √(1 − Y0), so the vacuum yield is exactly Y0;
  - double clicks give a random bit;
  - exact click-pattern probabilities for Fock and Poisson inputs (Poisson thinning makes the
    two detectors independent).
  - **The default channel is ideal.** The GYS parameter values are left to Phase 8, after
    verification.
- `sifting.py` and `estimation.py`: reveal a random ⌈f·n⌉ sample, Q̂ with a Clopper–Pearson
  interval, abort if Q̂ > 0.11 (the Shor–Preskill value, to be checked in Phase 8).
- `bb84.py`: `run_bb84(config, rng, source, channel, eve)` → `BB84Result` (per-pulse data,
  sifted indices, estimate, key after estimation, `accounting()`, `qber_by_basis()`).
  Eve is any callable `(photons, θ, rng) → (photons, θ, record)` acting before the fibre.
- `attacks/intercept_resend.py`: Z/X intercept-resend on a fraction p of the pulses, pulled
  forward from Phase 9 because PLAN.md's cross-check needs it.
- Qiskit cross-check engine, **in the tests only** (`tests/qkd/test_qiskit_crosscheck.py`):
  X/H preparation; Eve as H–measure–H, so the post-measurement state is what she resends;
  Bob's H and measurement. 4000–16000 qubits on Aer, one shot per pulse.

**Acceptance criteria**
- Ideal channel, no Eve: QBER = 0 exactly (sifted and estimated), Alice's and Bob's keys
  identical, sifted fraction 0.5 within a 99.9 % Wilson interval (200,000 pulses).
- NumPy vs Qiskit:
  - ideal: QBER 0 in both, sift fraction ≈ ½;
  - intercept-resend with p = 1 and p = 0.5: both engines contain p/4 in their 99.9 %
    intervals, and a two-proportion z-test gives |z| < 3.3;
  - all 8 conditional distributions P(Bob = 0 | state, Bob's basis) under full attack
    match the Born-rule prediction.

**Further checks**
- Born-rule closed form vs explicit state vectors for all 8 (state, basis) pairs.
- Exact Fock yields equal Lo–Ma–Chen's Yₙ for n = 0…3. The Poisson closed form equals the
  Fock mixture to 1e-12, with gain Q_μ = 1 − (1 − Y0)e^{−ημ}. Sampled click patterns match
  the exact probabilities.
- Lossy WCP (25 km, 0.2 dB/km, η_det = 0.2, Y0 = 10⁻⁴, e_det = 2 %, μ = 0.5, 2·10⁶ pulses):
  gain inside its 99.99 % interval and QBER within 0.004 of Lo–Ma–Chen eq. 8.
- Misalignment e_det = 4 % gives a 4 % QBER in each basis. A biased basis choice (p_z = 0.9)
  sifts 0.82. Vacuum decoys are detected only through dark counts.
- Speed: about 0.15 s per 10⁶ single-photon pulses and 1.5 s per 10⁷ WCP pulses.

**Trials and errors**
1. **`poisson_probabilities(0, n)`** computed 0·(−∞) = NaN before reaching its μ = 0 branch.
   The test suite's warnings-as-errors setting turned the RuntimeWarning into a failure.
   Fixed by handling μ = 0 first; validation added.
2. **Unverified citations caught before use.** A GLLP reference (QIC 4, 2004) slipped into
   `source.py` from memory; it was removed (it belongs to Phase 8 and gets verified there).
   Gisin et al.'s end page was trimmed.
3. **A shell command hung:** a stray `python -` with no input waited on stdin, and none of
   the later commands in it ran. I stopped that task, checked that no file was half-written,
   and rewrote `channel.py` with the file tool.
4. **A fragile test:** at p = 0.4 the true QBER is 0.10, 1.8σ below the 0.11 abort
   threshold, so whether it aborts depends on the sample. The test now asserts abort only at
   p = 0 and p = 1.
5. **Mutation check:** moving the X basis to Bloch angle π, i.e. making the bases identical,
   leaves the engine self-consistent (the ideal QBER stays 0) but is caught by the Qiskit
   cross-check and the p/4 tests (5 failures). Source restored byte-identical.

**Result:** 830 tests (72 new); `tasks.py check` passes in about 4 min.

---

## Phase 7 — Error correction, verification, privacy amplification (B1 steps 7–10)

**Sources checked before use** (full text read where marked)
- Martinez-Mateo, Pacher, Peev, Ciurana & Martin, "Demystifying the information
  reconciliation protocol Cascade", QIC 15(5–6), 453–477 (2015), arXiv:1407.3257
  (full text). Used: §3.1 (k1 = 0.73/Q, doubling, no shuffle in pass 1, 4 passes,
  last-block parity redundant from pass 2, cascade "from the first pass onward"), eq. (2)
  f = (1 − R)/h(Q), note 28 (only Alice's parities count for BB84, citing Lo 2003), and
  the FER discussion (non-zero; 100 frames are not enough to measure it).
- Brassard & Salvail, EUROCRYPT '93, LNCS 765, 410–423 (already cited in Phase 1).
- Shor & Preskill, PRL 85, 441–444 (2000), arXiv:quant-ph/0003004 (abstract and text:
  rate 1 − 2H(δ), zero at about 11 %).
- Fung, Ma & Chau, PRA 81, 012318 (2010), arXiv:0910.0312 (Toeplitz matrices for PA and
  verification). No section pinpoint is cited (not checked).
- Bennett, Brassard, Crépeau & Maurer, IEEE TIT 41(6), 1915–1923 (1995) and Krawczyk,
  CRYPTO '94, LNCS 839, 129–139: bibliographic records checked; full text not read, so
  they are cited only for the general method.
- Carter & Wegman, J. Comput. Syst. Sci. 18, 143–154 (1979), doi:10.1016/0022-0000(79)90044-8
  (record checked).

**Built**
- `qkd/cascade.py`: original Cascade with backtracking. Each pass keeps its permutation,
  Alice's disclosed block parities and Bob's current parities; every flip updates Bob's
  parity in all passes and queues the blocks that now disagree, which are searched
  smallest pass first. Leakage counts every disclosed parity: n_blocks in pass 1,
  n_blocks − 1 later, plus every dichotomic-search step. `CascadeResult` records the
  leak per pass, flips, residual errors and f = leak/(n·h(Q_frame)).
- `qkd/privacy_amp.py`: Toeplitz hashing by FFT convolution mod 2, with the universality
  proof in the docstring; `verify_keys` (t-bit hash, collision 2⁻ᵗ);
  `secret_key_length` ℓ = ⌊n(1 − h(Q_ph)) − leak_EC − t⌋, with Q_ph the upper end of
  the QBER interval (asymptotic; finite-key is B5).
- `bb84.py`: `finish_bb84` (Cascade → verification → PA) and `BB84Final`, which holds the
  final keys, `keys_match` and the stage-by-stage `accounting()` table.
- E7 (`experiments/e07_bb84_accounting.py`): one 10⁶-pulse run (single photons,
  e_det = 3 %, illustrative) and a Cascade sweep over Q ∈ {1, 2, 3, 5, 7, 10 %} with
  1000 frames at n = 10⁴ and 300 at n = 10⁵. Seed 20261207.

**Acceptance**
- Cascade corrects all errors in ≥ 99 % of trials for Q ≤ 10 %: in E7, 7800/7800 frames
  (Wilson 95 % lower bound 0.996 per n = 10⁴ point). A separate 10⁴-frame run at
  n = 10⁴ gave FER 6/10 000 = 6·10⁻⁴ (95 % CI 2.8·10⁻⁴–1.3·10⁻³) at Q = 1 % and
  0/10 000 (upper bound 3.8·10⁻⁴) at Q = 2 %. Every failure left exactly 2 errors (a
  pair hidden in every pass). So the FER is non-zero, as Martinez-Mateo et al. report, and
  verification is what catches it.
- Leakage is checked exactly. With one error, n = 1024 and k1 = 8, the parities per pass
  are (128 + 3, 63, 31, 15) = 240. Error-free keys leak only block parities. Two errors
  in one pass-1 block are found by backtracking.
- Toeplitz: the FFT hash equals the explicit matrix product (up to 5000 × 64). It is
  linear and has the right output length. Universality is checked exhaustively for
  (n, m) = (3, 2), (4, 2), (4, 3): every x ≠ 0 maps to 0 under exactly 2⁻ᵐ of all seeds.
- Pipeline: the final keys are identical; ℓ equals the formula. An aborted run or a
  failed verification gives an empty key, and a QBER near 10 % gives ℓ = 0.

**Results (E7, full mode)**

| Stage | Bits | Disclosed |
|---|---:|---:|
| Pulses sent | 1,000,000 | 0 |
| Detected | 1,000,000 | 0 |
| Sifted | 500,237 | 0 |
| After estimation (10 % sample; QBER 0.0296, upper 0.0312) | 450,213 | 50,024 |
| After Cascade (13,672 errors, 0 left, f = 1.149) | 450,213 | 101,542 |
| After verification | 450,213 | 64 |
| Final key | 258,463 | 0 |

The final rate is 0.258 bits per pulse. Cascade efficiency is f = 1.12 (1 %), 1.14
(2 %), 1.15 (3 %), 1.16 (5 %) and 1.19 (7 %, 10 %), the same at n = 10⁴ and 10⁵. The
flat step from 7 % to 10 % is the k1 jump (⌈0.73/Q⌉ = 11 → 8). This fits Martinez-Mateo
Fig. 1, which plots original Cascade between 1.0 and 1.3 and marks the k1 = 8 and
k1 = 16 steps. I could not read exact curve values from the text dump, so no tighter
agreement is claimed. Speed is about 6–16 ms per 10⁴-bit frame and 0.1–0.16 s per 10⁵;
the whole 10⁶-pulse protocol takes about 0.7 s.

**Trials and errors**
1. **A citation claim taken out of context.** I first wrote "f ≈ 1.09 for original
   Cascade" into the docstring. On re-reading, the 1.090/1.095 values in Martinez-Mateo
   come from the 100-frame example about the *modified* protocols. Replaced with the
   eq. (2) definition and note 28.
2. **Efficiency gap investigated.** My first queue was a LIFO stack. To test whether
   order explained the gap to 1.09, I switched to "smallest pass first", as the paper
   describes. The efficiency did not change (1.138 vs 1.138 at 2 %). I kept the new order
   because it follows the text, and re-ran E7 with it: the leak went from 101,502 to
   101,542 and the final key from 258,503 to 258,463 bits.
3. **The FER showed up only at scale.** 200 frames per point showed no failures. With
   the new ordering, one Q = 1 % frame in 300 failed, so I ran 10⁴ frames to measure the
   rate properly (above).
4. **An unverified pinpoint** ("§V" for Fung et al.) was removed before it was used.
5. **Mutation check:** limiting backtracking to the current pass, i.e. no cascade, made
   3 Cascade tests fail. Source restored byte-identical (`cmp`).
6. **The figure needed a fix:** the disclosed-bit labels collided with the bars, and the
   legend sat on the data. Labels moved beside the bars and the legend moved to the
   lower right.
7. Lint: RUF015, RUF007 and three E501 long lines fixed.

**Result:** 866 tests (36 new); `tasks.py check` passes.

---

## Phase 8 — Channel model and key rates (B2)

**Sources checked before use** (full text read from arXiv, extracted as text)
- Lo, Ma & Chen, "Decoy state quantum key distribution", PRL 94, 230504 (2005),
  arXiv:quant-ph/0411004. Used: eqs. 2–13 (Yₙ, eₙ, Q_μ, E_μ, decoy rate eq. 11, GLLP
  eq. 12, 1 − Ω = p_multi/Q_μ eq. 13), "q = 1/2 for BB84", μ_opt "roughly 0.5", Fig. 1
  caption (">140 km" with decoys; e1 = 1/4 at 208 km; "prior art" about 30 km).
- Ma, Qi, Zhao & Lo, "Practical decoy state for quantum key distribution", PRA 72,
  012326 (2005), arXiv:quant-ph/0503005, doi:10.1103/PhysRevA.72.012326. Used: model
  eqs. 5–11, μ_opt eq. 12 (0.54 / 0.48), **Table 1 (GYS)**, Vacuum+Weak eqs. 34, 35, 37,
  42, Fig. 2 (142.05 km and 140.55 km) and the sentence giving f = 1.22.
- Gottesman, Lo, Lütkenhaus & Preskill, "Security of quantum key distribution with
  imperfect devices", **Quantum Inf. Comput. 4(5), 325–360 (2004)**,
  doi:10.26421/QIC4.5-1, arXiv:quant-ph/0212066. Used: Theorem 6 / eq. 50 (tagged-signal
  rate) and eq. 51 (Δ = p_M/p_D). The arXiv journal_ref gives volume "5"; the DOI shows
  volume 4, issue 5.
- Gobby, Yuan & Shields, "Quantum key distribution over 122 km of standard telecom
  fiber", Appl. Phys. Lett. 84(19), 3762–3764 (2004). Record taken from Ma et al.'s
  reference list; the paper itself was not read. The GYS values are cited *as tabulated
  by Ma et al.*

**PLAN.md constants checked.** α = 0.21 dB/km, η_Bob = 4.5 %, Y0 = 1.7·10⁻⁶ and
e_det = 3.3 % match Ma et al.'s Table 1. f = 1.22 is **not** in that table (its "f"
column is the 2 MHz repetition rate); it comes from Ma et al.'s text ("the upper bound of
f(e) in secure distance for this experiment", citing Cascade). PLAN.md's formulas match
the papers, with one note: LMC take q = 1 "for simplicity", while Ma et al. use
q = 1/2. I use q = 1/2 (PLAN.md). q does not move any zero crossing.

**Built**
- `qkd/keyrate.py`:
  - `gys_channel`; `theory_gain_qber`;
  - `shor_preskill_rate` / `_threshold`; `single_photon_rate`;
  - `gllp_rate` (+ `_from_observed`); `decoy_infinite_rate` / `decoy_rate_from_observed`;
  - `vacuum_weak_bounds` / `vacuum_weak_rate` (+ `_from_observed`);
  - `optimal_mu_ma_eq12`; `optimal_mu` (log-grid, then bounded Brent); `max_distance`;
  - `IntensityCounts` / `intensity_counts` / `simulate_counts` (batched NumPy engine,
    tallies per intensity, plus photon-resolved single-photon counts).
  - Rates are signed per-pulse bounds; the zero crossing is the maximal distance.
- E8 (`experiments/e08_keyrate_distance.py`), seed 20261208:
  - analytical curves with μ optimised at every km;
  - simulated points (4 repetitions, target 40k detections, at most 3·10⁸ pulses each)
    that put *measured* gains and QBERs into the same formulas. For the infinite-decoy
    limit, the simulation's photon-number record supplies Y1 and e1.

**Acceptance**
- Shor–Preskill threshold: Q = 0.110028 (h(Q) = 1/2) ✓; with f = 1.22 it is 0.0942.
- Published checkpoints reproduced:

| Quantity | Paper | Here |
|---|---|---|
| μ_opt eq. 12, f = 1 / 1.22 | 0.54 / 0.48 | 0.544 / 0.479 |
| Max distance, infinite decoys, μ = 0.48 (Ma Fig. 2) | 142.05 km | 142.01 km |
| Max distance, Vacuum+Weak μ = 0.48, ν = 0.05 (Ma Fig. 2) | 140.55 km | 140.62 km |
| e1 = 1/4 (LMC Fig. 1 caption) | ≈ 208 km | 207.7 km |
| Decoy μ_opt (LMC) | O(1), ≈ 0.5 | 0.486 at 0 km |

- E8 maximal distances (μ optimised): single photons 171.5 km, infinite decoys 142.2 km,
  Vacuum+Weak (ν = 0.1) 139.8 km, GLLP without decoys 40.2 km.
- Simulation vs theory: 24 simulated points. 22 have |z| ≤ 2.2 and relative error
  ≤ 6 %. Two looked significant (125 km infinite decoy, z = 4.1, +21 %; 0 km GLLP,
  z = −3.0, −6 %). Re-running them with 10⁹ / 2·10⁸ pulses and fresh seeds put every input
  (Q_μ, E_μ, Y1, e1) within |z| < 0.3 of the model, with rate ratios of 1.009 and 1.004.
  They were fluctuations, made to look significant by standard errors estimated from only
  4 repetitions.
- Tests check the Vacuum+Weak bounds: Y1ᴸ ≤ Y1 and e1ᵁ ≥ e1, and the gap shrinks
  monotonically to < 1 % as ν → 0. Decoys never do worse than GLLP at the same μ.

**Trials and errors**
1. **GLLP distance vs "about 30 km".** LMC's Fig. 1 caption says the prior-art (no-decoy)
   method reaches about 30 km with GYS. My GLLP curve reaches 40.2 km (f = 1.22, q = 1/2,
   μ optimised); with f = 1 and q = 1 it reaches 43.8 km. The caption does not state the
   parameters behind "about 30 km", and Ma et al. give no GLLP distance. I did not tune
   anything to hit 30 km. This stays an open discrepancy, listed below.
2. **E_μ at 75 km looked 2.5σ high** in an early 5·10⁷-pulse test. A 2·10⁸-pulse rerun
   gave z = −0.33, so it was a fluctuation.
3. **Windows console:** `print` of "μ" crashed with cp1252 when output was redirected.
   Console output now uses ASCII ("mu", "+-", "x"); figures keep the Greek letters.
4. **A slow `max_distance`** evaluated the whole 0–400 km grid, each point a μ
   optimisation. It now stops at the first sign change: the E8 smoke test went from 18 s
   to 9 s, `test_distance_ordering` from 4.7 s to 1.4 s.
5. **Small API clean-up:** the first E8 draft imported a private helper and re-derived
   the decoy formula inline. Both "from observed" forms are now public in `keyrate.py`.
6. **Figure fixes:** the μ-panel legend covered the GLLP line (moved, axis fixed to
   10⁻³–1.5), and quick mode's coarse grid made the curve ends jagged (full mode uses 1 km).
7. Lint: D401 and E501 fixes.

**Result:** 889 tests (23 new); `tasks.py check` passes (5 min 47 s); `keyrate.py` has 100 % branch
coverage.

---

## Phase 9 — Attacks (B3)

**PLAN.md claims checked first (rule 10).** All hold, with one clarification each:
- Z/X intercept-resend QBER = p/4 ✓. Eve's information depends on what she may use:
  with the announced bases it is p/2 bit per sifted bit (her raw guesses are right 75 %
  of the time).
- Breidbart: the QBER is also 1/4 (2·cos²(π/8)·sin²(π/8)), her guess probability is
  cos²(π/8) ≈ 0.854, and her information is lower, 1 − h(sin²(π/8)) ≈ 0.399 bit.
- Cloners: QBER = 1 − F, so 1/6 for the universal cloner and 1/2 − 1/√8 ≈ 0.146 for the
  phase-covariant one ✓.
- Fuchs et al.: implemented, since it could be verified from the paper (eq. 65).

**Sources checked before use** (full text read where marked)
- Fuchs, Gisin, Griffiths, Niu & Peres, "Optimal eavesdropping in quantum cryptography.
  I. Information bound and optimal strategy", PRA 56, 1163–1172 (1997),
  doi:10.1103/PhysRevA.56.1163, arXiv:quant-ph/9701039 (full text). Used: eq. 65
  (I ≤ ½φ(2√(D(1−D))) in nats, i.e. 1 − h(½ + √(D(1−D))) in bits) and eqs. 74–76
  (I_AB = I_AE at D = ½ − 1/(2√2) ≈ 0.146447). The journal record came from a search,
  since arXiv has no journal_ref.
- Bužek & Hillery, "Quantum copying: beyond the no-cloning theorem", PRA 54, 1844 (1996),
  doi:10.1103/PhysRevA.54.1844, arXiv:quant-ph/9607018 (full text). Used: eqs. 3.23
  (Bloch vector × 2/3) and 3.25–3.26 (machine states), and F = 5/6 for all inputs.
- Bruß, Cinchetti, D'Ariano & Macchiavello, "Phase-covariant quantum cloning", PRA 62,
  012302 (2000), arXiv:quant-ph/9909046 (full text). Used: §IV, eqs. 33–35 (explicit
  cloner for the BB84 states, F = ½ + 1/√8) and the remark linking it to optimal
  eavesdropping.
- Bennett, Bessette, Brassard, Salvail & Smolin, "Experimental quantum cryptography",
  J. Cryptology 5, 3–28 (1992), doi:10.1007/BF00191318 (full text). Used: the Breidbart
  basis, Eve's error (2 − √2)/4, Bob's 1/4, a priori information ≈ 0.399 bit, and ½ bit
  a posteriori for the rectilinear basis. No section number is cited (not checked).
- Helstrom (1976) is cited for the minimum-error measurement (textbook, not re-read).

**Built**
- `attacks/intercept_resend.py`: `BreidbartInterceptResend` (Bloch angle π/4, resends the
  outcome state). The module docstring now gives both attacks' exact QBER and information.
- `attacks/cloning.py`:
  - `Cloner` (8 × 2 isometry, checked V†V = 1), `universal_cloner`, `phase_covariant_cloner`;
  - `reduced_bob` / `reduced_eve`;
  - `joint_table` P(Bob outcome, Eve guess | Alice state), with Eve measuring her copy
    (`"clone"`) or making a Helstrom measurement on copy + ancilla;
  - `bob_error_rate`, `eve_information`, `bob_eve_information`;
  - `CloningAttack`, a callable Eve for the NumPy engine.
  - Sampling: Bob's reduced state is diagonal in Alice's basis (checked to 1e-12), so
    the engine receives |θ⟩ or |θ+π⟩ sampled *jointly* with Eve's outcome from the exact
    distribution. Loss, misalignment and dark counts still apply afterwards. The cloner
    acts on single-photon pulses only.
- `attacks/information.py`:
  - `eve_information(run)`: plug-in I(A ; Eve's record + public bases) on the sifted key;
  - `fuchs_bound`, `fuchs_threshold`, `intercept_resend_theory`, `breidbart_theory`.
- E9 (`experiments/e09_intercept_resend.py`, seed 20261209): Z/X and Breidbart attacks at
  p = 0, 0.05, …, 1, 40 runs of 2·10⁵ pulses each, through the whole pipeline
  (estimation/abort, Cascade, verification, PA).
- E10 (`experiments/e10_attack_comparison.py`, seed 20261210): QBER vs I(A:E) for all
  four attacks (exact lines plus simulated points at p = 0.25–1, 8 × 4·10⁵ pulses), with
  the Fuchs curve, I(A:B) = 1 − h(Q) and the 11 % threshold.

**Acceptance**
- Intercept-resend QBER = p/4 within its confidence interval: a test checks the
  99.9 % Clopper–Pearson interval at six values of p. In E9, all 42 points lie inside
  their 95 % Clopper–Pearson intervals; |QBER_sim − p/4| ≤ 3.2·10⁻⁴.
- Cloners reproduce QBER 1/6 and 14.6 %: exactly in the density-matrix calculation
  (1/6 and 0.1464466), and in simulation 0.1666 and 0.1465 (E10, p = 1).
- E9 and E10 produced (figures and CSV/JSON in `figures/`, `results/`).

**Results**

| Attack (p = 1) | QBER exact / sim | I(A:E) exact / sim | Eve's guess prob. |
|---|---|---|---|
| Z/X intercept-resend | 0.25 / 0.2505 | 0.500 / 0.4995 | 0.75 |
| Breidbart | 0.25 / 0.2498 | 0.399 / 0.3985 | 0.854 |
| Universal cloner | 0.1667 / 0.1666 | 0.350 / 0.3500 | 0.833 |
| Phase-covariant cloner | 0.1464 / 0.1465 | 0.399 / 0.3979 | 0.854 |

- **The phase-covariant cloner sits exactly on the Fuchs bound** (I = 0.399124 at
  D = 0.146447, equal to 10⁻¹²), and that is also where the Fuchs curve crosses I(A:B).
  The universal cloner (0.350 at D = 1/6) lies below its Fuchs value of 0.450. A
  Helstrom measurement on copy + ancilla gives the same 0.350, so the ancilla doesn't help.
- **The key dies before the abort test trips.** In E9 the final key per sifted bit falls
  from 0.895 (p = 0) to 0.037 (p = 0.35) and to 0 at p = 0.40 (QBER 0.10). Aborts begin
  only at p = 0.45 (31/40 runs; the binomial-tail theory gives 0.785) and reach 40/40
  from p = 0.50. Cascade's leakage (f ≈ 1.15) plus 1 − h(Q_upper) runs out at
  Q ≈ 0.095, below the 11 % threshold.
- Bob–Eve correlation: with the universal cloner, Bob and Eve are never both wrong.
  Exact I(B:E) = 0.0817 bit; it would be 0.148 if their errors were independent. The
  simulation reproduces it.

**Trials and errors**
1. **The phase-covariant cloner was wrongly rotated.** I first read Bruß et al.'s
   cloner as acting on the x–y equator and conjugated it with R_x(−π/2) to move it onto
   the BB84 x–z circle. The check gave F = 0.75 for Z states and 0.854 for X states. Their
   §IV actually says "we choose the equator in the xz plane", and eq. 35 is written for
   the BB84 states as they are. Removing the rotation gives F = 0.853553 on the whole x–z
   circle (tested on 13 angles).
2. **Marginal-only tests could not catch decorrelated sampling.** I added an I(B:E) test
   (universal cloner: 0.0817 vs 0.148 if independent). A mutation that shuffled Eve's
   outcomes across pulses then failed 4 tests; source restored byte-identical. For the
   phase-covariant cloner the exact joint distribution happens to factorise, so only the
   universal cloner can catch this.
3. **An unverified pinpoint** ("§6" for Bennett et al. 1992) was removed.
4. **E9 crashed while saving:** `qber_in_ci` was a NumPy `bool_`, which the JSON helper
   rejected (the quick-mode test happened to produce a Python bool). Fixed in both
   places (`_to_jsonable` now handles `np.bool_`, and the roundtrip test covers it). E9
   was re-run; the crash had left a truncated JSON file, which the re-run overwrote.
5. Figure fixes: the E10 caption hard-coded the simulated fractions and said "touching"
   (the Fuchs curve *crosses* I(A:B)); the threshold label crowded the legend; E9's
   abort-panel legend covered the points around p = 0.4. In the full E9 figure the two attacks' points
   coincide exactly (same QBER, aborts and key), so Z/X is now drawn as open circles
   around the Breidbart squares (re-plotted from the saved JSON).
6. Lint: RUF046 and D401.

**Result:** 929 tests (40 new); `tasks.py check` passes (4 min 51 s); `qkd/` 100 %
branch coverage. The E9 re-run after the fix reproduced the first run exactly (same seed).

---

## Phase 10 — PNS attack and decoy defence (B4)

**Sources checked before use** (full text read)
- Brassard, Lütkenhaus, Mor & Sanders, "Limitations on practical quantum cryptography",
  PRL 85, 1330–1333 (2000), doi:10.1103/PhysRevLett.85.1330, arXiv:quant-ph/9911054.
  The arXiv version is titled "Security aspects of practical quantum cryptography"; the
  published title (checked on Crossref) matches PLAN.md. Used:
  - the attack description;
  - eq. 1, fibre transmittance;
  - eq. 2, p_exp;
  - eq. 5, the necessary condition p_exp^signal > p_multi, stated under their
    assumption that "Eve has control on η_B";
  - eq. 6, the combined criterion;
  - the coherent-state expressions after eq. 6;
  - the weak-pulse example (η_B = 0.11, d_B = 10⁻⁵, 5 dB + 0.38 dB/km → F > 0.041
    at μ ≈ 4.5·10⁻³, about 24 km; with μ = 0.1 no distance is secure).
- Hwang, "Quantum key distribution with high loss: toward global secure communication",
  PRL 91, 057901 (2003), doi:10.1103/PhysRevLett.91.057901, arXiv:quant-ph/0211153.
  Used: the decoy-state idea (check the decoys' yield; abort if it is abnormal). Hwang
  uses a *strong* decoy (μ′ ≈ 1); we use Ma et al.'s vacuum + weak decoys (Phase 8).

**Built**
- `attacks/pns.py`:
  - `PNSAttack(mu, channel)`, a callable Eve. She measures the photon number, keeps
    one photon of every n ≥ 2 pulse, and forwards n − 1 photons over a lossless line.
    Forwarding fractions for multi-photon pulses, then single photons, are chosen so
    that Bob's signal click probability equals the honest 1 − e^{−μT} exactly. She
    reads her photon in the announced basis.
  - Theory functions:
    - `split_forward_capacity` C(μ, η) = 1 − e^{−μ} − (e^{−μη} − e^{−μ})/(1 − η);
    - `critical_transmittance` T_c = 1 − ln(1 + μ)/μ (closed form of BLMS eq. 5);
    - `critical_fibre_transmittance` and `critical_distance` (trusted / untrusted
      detector);
    - `blms_margin` (eq. 6);
    - `pns_gain_qber`;
    - `eve_known_fraction`;
    - `naive_rate`.
- Engine: `detect` takes an optional `bypass_fibre` mask, and `run_bb84` passes it
  from Eve's record. Masked pulses meet only η_det. Without a mask nothing changes.
- E11 (`experiments/e11_pns_critical_distance.py`, seed 20261211):
  - critical distance vs μ: trusted detector, untrusted detector (BLMS), perfect
    detector, and GLLP's key range;
  - simulated attack at μ = 0.5, 8 distances, 4 × 5·10⁶ pulses, with and without Eve.
- E12 (`experiments/e12_pns_vs_decoy.py`, seed 20261212):
  - μ = 0.5, ν = 0.1 and vacuum (0.5/0.4/0.1), GYS channel, f = 1.22;
  - naive vs Vacuum+Weak rate under attack, and the attacked/honest ratios of Q_μ,
    Q_ν and Y1ᴸ;
  - 8 distances × 5·10⁷ pulses.

**Acceptance**
- *No QBER increase while Eve knows all multi-photon bits.*
  - E11: at every distance the attacked sifted QBER's 95 % interval contains the
    honest model QBER (8/8), and the attacked gain is within 0.6 % of honest.
  - Eve's recorded bit equals Alice's on every multi-photon pulse (test).
  - I(A:E) per sifted bit matches the exact known fraction to 3·10⁻³ at all 8
    distances: 0.27 at 5 km, 0.90 at 30 km, 0.9994 at 40 km.
- *E11.* Critical distance for GYS (η_B = 4.5 %) at μ = 0.5 is **32.1 km** with a
  trusted detector and **0 km** if Eve controls η_B; in the latter case every μ ≥ 0.1
  is broken at zero distance.
- *E12.* Bob's signal statistics are unchanged (Q_μ ratio 0.997–1.004 up to 80 km), so
  the naive rate is the same with or without Eve. The weak-decoy gain drops to
  0.22–0.26 of its honest value beyond the critical distance, Y1ᴸ = 0 from 40 km on,
  and the decoy rate is ≤ 0 (abort) at every simulated distance from 30 km.

**Findings**
- **Reproduces BLMS's worked example:** F_min = 0.0406 (paper: 0.041) at
  μ = 4.49·10⁻³ (paper: 4.5·10⁻³), which is 23.5 km against their "24 km", within
  their "could differ slightly". At μ = 0.1 the margin is negative at 0 km.
- **A trusted detector efficiency barely matters to Eve at small μ.** Her click
  probability and Bob's both scale with η_B, so F_c → μ/2, the same as for a perfect
  detector (panel (a)). Giving Eve control of η_B costs Alice and Bob
  10·log₁₀(1/η_B) = 13.5 dB, about 64 km at GYS.
- **Consistency check:** GLLP's key range (no decoys, f = 1.22) lies below the
  untrusted PNS critical distance at every μ (test), as it must: GLLP assumes Eve can
  attack every multi-photon pulse.
- **Short distances (≲ 12 km):** Eve must also forward single photons over her
  lossless line. The decoy statistics then look *better* than honest, so the decoy
  rate is positive, and above the honest rate. This is correct: those bits are
  unknown to Eve, and a test checks that the decoy rate never exceeds the fraction of
  bits she does not know. Below about 1 km she cannot match Bob's count rate at all
  (`matched = False`).

**Trials and errors**
1. **arXiv title ≠ PLAN.md title** for BLMS. I checked Crossref: the PRL title is
   "Limitations on practical quantum cryptography", so PLAN.md is right.
2. **Which "condition" PLAN.md means.** BLMS eq. 5 assumes Eve controls η_B (they call
   it "reasonable … but somewhat conservative"). The simulator can only do the
   physical attack with Bob's η_B in place, so both conditions are implemented and
   plotted, and the simulation is checked against the trusted one.
3. **f mismatch:** E11's first GLLP range used f = 1 and peaked at 44 km against E8's
   40.2 km. Switched to f = 1.22 to match E8. The test keeps f = 1, which is the
   stronger check.
4. **Figure fixes:**
   - the E12 caption was a single line so long it stretched the figure, then
     overlapped the axis labels;
   - the label "Eve knows ≥ 99 %" was wrong far out, where dark counts dominate (the
     minimum is 86.6 % at 160 km). It now says she knows every bit that is not a dark
     count, which is exact;
   - the pulse count printed as "2e+06".
5. **Mutation check:** dropping `bypass_fibre` from Eve's record (so the fibre loss
   applies twice) fails 2 tests; source restored byte-identical.

**Result:** 958 tests (29 new); `tasks.py check` passes (4 min 34 s); `qkd/` 100 %
branch coverage.

---

## Phase 11 — Stretch goals: quadratic sieve, finite-key analysis, BBM92/CHSH

Dates: 2026-12-19.

### What was built

**Quadratic sieve** (`classical/attacks/quadratic_sieve.py`, 38 tests, 100 % branch
coverage). This is the textbook single-polynomial QS:

- factor base of −1, 2 and the odd primes `p ≤ B` with `(N/p) = 1`;
- log-sieving with NumPy on blocks alternating above and below √N;
- trial division of the candidates;
- Gaussian elimination over GF(2) with Python-int bit masks;
- the square-root step and the gcd.

The default bound is `B = ⌈2·L^{1/2}⌉` with a floor of 200. There are no multiple
polynomials and no large primes.

`numtheory.py` gained `legendre` (Euler's criterion) and `sqrt_mod_prime`
(Tonelli–Shanks), at 100 % coverage. They are tested against brute force over every
residue for 11 primes (several with `p ≡ 1 mod 8`) and against `2^61 − 1`.

The QS tests cover:

- random semiprimes from 24 to 80 bits and an unbalanced 92-bit `(2^31−1)(2^61−1)`;
- every dependency gives `X² ≡ Y² (mod N)`;
- the sieve finds every smooth value except those whose prime-power excess exceeds the
  slack, which is checked explicitly;
- a restart when all gcds are trivial (forced with a monkeypatch);
- block clipping at x = 1 and the trivial inputs.

**Finite-key BB84** (`qkd/finite_key.py`, 16 tests, 100 %). This implements TLGR
eq. 2 (key length), `p_x = 1/(1 + √(k/n))`, `M = (√n + √k)²` and eq. 3,
`r = (1 − ε_rob)ℓ/M`. Robustness is either the exact binomial tail or Hoeffding's
bound. Two optimisers are provided: one for fixed `ε_sec, ε_cor`, and one at a fixed
security rate `ε/ℓ` (TLGR's Table II setting, solved as a fixed point in `ε`).
`single_photon_finite_rate` covers a lossy channel.

**BBM92 with a CHSH test** (`qkd/e91.py`, 18 tests, 100 %). The simulation uses
NumPy density matrices:

- states: `|Φ⁺⟩`, Werner noise, and Eve's intercept-resend source (a separable
  product-state mixture);
- correlators `E(a, b)`, the CHSH value `S` and the key-basis QBER;
- outcome sampling with Born's rule and a standard error for `Ŝ`;
- rates: BBM92 `1 − (1+f)h(Q)` and the device-independent rate of Acín et al.

A Qiskit cross-check builds a Bell circuit plus an `RY` on one qubit (non-symmetric).
Its density matrix and all correlators (via `SparsePauliOp`) match the NumPy model.

**Experiments**

- **E1** now includes the QS, from 24 to 112 bits (step 8). The operation is one sieve
  position; the reference curve is the `L_N[1/2, 1]` scale.
- **E2** fits the QS with the shape `t = A·L_N[1/2, 1]` (only `A` free) and extrapolates
  it.
- **E13** (`e13_finite_key.py`) and **E14** (`e14_chsh.py`) are new, with smoke tests
  in `tests/experiments/test_e13_e14.py`. E1/E2 gained 2 tests.

### Results

**E1/E2 (full run, seed 20261201).** The QS has a fixed cost of about 10 ms (24–48 bits)
and then grows sub-exponentially: 0.11 s at 72 bits, 0.28 s at 80 bits and 10.9 s at
112 bits (medians of 15). It overtakes Brent's rho between 72 and 80 bits: 0.11 s vs 0.086 s
at 72 bits, then 0.28 s vs 0.44 s at 80 bits. The `L_N[1/2, 1]`-shaped fit over
72–112 bits has a log10 residual standard deviation of 0.11. It extrapolates to about
10^5.3 years at 512 bits, 10^15.1 at 1024 and 10^29.6 at 2048 (pure Python, one core).
For comparison, Pollard rho reaches 10^140 and the anchored GNFS 10^14.8 years at
2048 bits. Over its range, the local exponential slope of the QS is 0.165 bit⁻¹, against
0.25 for rho. **These are extrapolations, not measurements.**

**TLGR Table II.** TLGR bound the robustness only by an unspecified quantity that
"decays exponentially in `Q_tol − Q`". I therefore optimised twice:

- with the exact binomial robustness (the true abort probability);
- with Hoeffding's bound (a valid but loose upper bound).

For all six rows of Table II the published rate lies between the two. For example, at
`n = 10⁴, Q = 1 %` the rates are 14.3 % (binomial) ≥ 11.7 % (TLGR) ≥ 9.2 %
(Hoeffding); at `n = 10⁶` they are 48.7 % ≥ 47.8 % ≥ 42.4 %. The Hoeffding variant
reproduces TLGR's `Q_tol` to within 0.07 percentage points in every row: 2.45 vs
2.48 %, 3.72 vs 3.78 %, 2.13 vs 2.14 %, 3.51 vs 3.58 %, 1.77 vs 1.73 %, 3.20 vs 3.21 %.
The tests assert both the bracket and the `Q_tol` agreement.

**E13 (seed 20261213).**

- At `n = 10¹⁰` the rate per detected signal reaches 94–95 % of the asymptote
  `1 − 2.1h(Q)` for Q = 1, 2.5 and 5 %.
- On the GYS channel (single photons, `ε_sec = ε_cor = 10⁻¹⁰`, f = 1.22), the key per
  pulse is 52 %, 81 % and 93 % of the efficient-BB84 asymptote for `n = 10⁶, 10⁸,
  10¹⁰`, almost independent of distance up to the cutoff near 170 km.
- At `n = 10⁶` the finite key falls below the asymptotic *symmetric* BB84 rate
  (`q = 1/2`): the finite-size penalty outweighs the factor 2 from asymmetric bases.
- Simulated protocol (BB84 engine, `n = 10⁴`, TLGR's `p_x`, 400 runs per distance):
  - abort frequency 18/400 at 0 km (95 % CI 2.7–7.0 %, `ε_rob = 5.2 %`) and 13/400 at
    25 km (1.7–5.5 %, `ε_rob = 4.5 %`);
  - mean `δ` 0.0331 vs `e1` 0.0330; standard deviation 0.00213 and 0.00209 vs
    `√(e1(1−e1)/k)` = 0.00224 and 0.00223;
  - no run short of `n` key or `k` test bits.

**E14 (seed 20261214, 10⁶ pairs per point).**

- All 27 simulated `Ŝ` lie within 1.5 σ of theory.
- `|Φ⁺⟩` gives `Ŝ = 2.826` (2√2 = 2.828); full intercept-resend gives `Ŝ = 1.408`
  (√2) with `Q = 24.9 %`.
- Werner noise and partial intercept-resend fall on the same line `S = 2√2(1 − 2Q)`,
  so S alone cannot tell them apart. What separates them is the DI rate, which drops
  to zero at Q = 7.15 % (Acín: 7.1 %), against 11.0 % for BBM92. The violation
  disappears at 14.6 %.
- With 4,000 pairs per run (500 runs), honest sources at Q = 2 % and 10 % give
  `Ŝ = 2.71 ± 0.07` and `2.26 ± 0.07`; the 10 % source's lowest run is 2.03.
  Intercept-resend gives about 1.41 ± 0.1. The distributions do not overlap.

### Sources (verified this phase)

| reference | verified | how |
|---|---|---|
| Tomamichel, Lim, Gisin & Renner, Nat. Commun. 3, 634 (2012), doi:10.1038/ncomms1631, arXiv:1103.4130 | Table I protocol, eq. 2 (key length, `μ`), eq. 3 (rate), `ξ = 1.1`, `ε/ℓ = 10⁻¹⁴`, Table II (all six rows), robustness description, asymptote `1 − 2h(Q)` | arXiv PDF, read as text |
| Acín, Brunner, Gisin, Massar, Pironio & Scarani, PRL 98, 230501 (2007), doi:10.1103/PhysRevLett.98.230501, arXiv:quant-ph/0702152 | eqs. 2–3; DI rate zero at 7.1 % vs about 11 % (Fig. 1) | arXiv PDF |
| Clauser, Horne, Shimony & Holt, PRL 23, 880–884 (1969) | metadata | Crossref |
| Ekert, PRL 67, 661–663 (1991) | metadata | Crossref |
| Bennett, Brassard & Mermin, "Quantum cryptography without Bell's theorem", PRL 68, 557–559 (1992) | metadata | Crossref |
| Cirel'son, Lett. Math. Phys. 4, 93–100 (1980), doi:10.1007/BF00417500 | metadata | Crossref |
| Pomerance, "The quadratic sieve factoring algorithm", in Beth, Cot & Ingemarsson (eds.), *Advances in Cryptology*, LNCS, Springer (1985), 169–182, doi:10.1007/3-540-39757-4_17 | title, pages, editors, year, DOI (no volume number in Crossref, so none is quoted) | Crossref |

**Not verified:**

- Pomerance, "A tale of two sieves": the AMS URLs returned HTML, and a Dartmouth PDF
  turned out to be a different paper, so it is not cited.
- The QS algorithm details and the Tonelli–Shanks steps are cited to Crandall &
  Pomerance at topic level, without pinpoints (as before).
- Shanks's 1973 paper was considered as a citation and dropped, because I could not
  check it.

### Trials and errors

1. **QS failed at 24 bits.** With `B = 60` the factor base had 8 primes, and smooth
   values thinned out faster than relations accumulated: no factor after 10⁸ sieve
   positions. Raising the floor of `B` to 200 fixed it.
2. **A test assumed the log sieve finds every smooth value.** It does not: prime powers
   are not sieved, and one value out of 60 lost 16.5 nats against a slack of 14.3.
   The test now checks that every missed value has a prime-power excess above the
   slack.
3. **Two test constants were my own slips:** √N of a 34-bit number is 1.04·10⁵, not
   below 5·10⁴; and `μ(10⁴, 3000, 10⁻¹⁰) = 0.1029`, not 0.1015. Both now come from the
   formula.
4. **Finite-key exploration:** `scipy.stats.binom` with a non-integer `k` returns NaN,
   which silently made every rate 0. `k` is now rounded.
5. **Expected CHSH standard error was wrong in a test.** It was 0.008 by guess; the
   derivation gives √(4(1 − 0.88²/2)/50 000) = 0.0070. The test now uses the derived
   value.
6. **DI-rate bug.** Acín's χ takes arguments in [1/2, 1], but `_h` clipped to [0, 1/2],
   giving χ = 1 at `S = 2√2`; the root finder then failed. It now uses the symmetric
   binary entropy.
7. **E13 simulation was too short.** Sending exactly the expected number of pulses left
   fewer than `n` or `k` sifted bits in 297 of 400 runs, so `δ` was sometimes estimated
   on fewer than `k` bits. A 4 % margin, which I first described as "more than 15 σ",
   still left one short run per distance. The sifted counts have σ ≈ √n ≈ 100, so
   4 % is only 3–4 σ; my estimate was wrong. With a 10 % margin (about 8 σ) no run is
   short.
8. **E2's QS fit included the overhead regime** (24–64 bits, roughly flat at 10 ms),
   which bent the local slope to 0.127. A per-method threshold of 50 ms now fits
   72–112 bits only.
9. **Figure fixes:**
   - the E1 operation-panel label collided with its title;
   - the E13(c) histogram had float-bin artefacts and now bins integer error counts;
   - the E13(b) curves now use a log floor of 10⁻⁷;
   - the E14 threshold label sat on the x-ticks;
   - the E14(b) title was too long.
10. **Citation:** I had written "LNCS 209" for Pomerance (1985) from memory. Crossref
    does not list the volume number, so it was removed.
11. **E1 rerun and E5.** Adding a fifth method changes the number of spawned RNG
    streams. `SeedSequence.spawn` keeps the first children identical, and the 825 old
    operation counts were checked equal to the committed CSV, so E5 (which reads them)
    is unaffected. Timings changed (new wall-clock run).

**Result:** 1044 tests (86 new); `tasks.py check` passes (ruff clean, 5 min 6 s); the
new modules `quadratic_sieve.py`, `numtheory.py`, `finite_key.py` and `e91.py` have
100 % branch coverage.

---

## Phase 12 — Report

Date: 2026-12-21.

### What was built

- `notebooks/report.ipynb`: a 33-cell notebook that loads every saved
  `results/*.json`/`*.csv`, displays each `figures/*.png`, and explains every
  experiment in prose. It introduces the research question, groups experiments
  by part (RSA then BB84), ends with a list of what the project did not do, and
  states how to reproduce it.
- No third-party notebook deps: tables are rendered from `csv` and `json` via a
  small `show_table` helper (Markdown output). `pandas` is not installed in the
  project venv.
- `README.md`: a "Report" section pointing at the notebook and a trimmed
  experiments → figures table that covers all 14 experiments.
- `tasks.py report` executes `notebooks/report.ipynb` to HTML; it was already
  wired in Phase 0 and now finds the notebook.

### Verification

- `jupyter nbconvert --execute --to html notebooks/report.ipynb` runs end to end
  with the current `results/` and `figures/` directories and writes
  `notebooks/report.html` (≈ 4.8 MB, 15 embedded PNGs).
- The notebook does not re-run any experiment; the cells only read CSV/JSON and
  display PNGs, so the execution time is a few seconds.

### Trials and errors

1. **No pandas in the venv.** The first draft used `pd.DataFrame` and
   `pd.read_csv` for tables. `nbconvert` failed with `ModuleNotFoundError`.
   Replaced with a stdlib helper (`show_table`) that formats a list of dicts as
   a Markdown table, keeping the dependency footprint unchanged.
2. **Default Windows codec vs the utf-8 notebook.** `json.load(open(...))` in a
   smoke-test cmd failed with `UnicodeDecodeError` on cp1252. Not a notebook
   bug (the harness Python is Python 3.10, not the project venv); the venv
   Python reads it fine.

### Result

Phases 0–12 complete. The report notebook renders end to end from the saved
artefacts, and the README's experiments → figures table is final.

---

## Cumulative deviations from PLAN.md

1. Repository folder is `QuantumCryptoSim` (plan: `quantum-crypto-attacks`).
2. `make` targets are implemented in `tasks.py` (no GNU make on this machine).
3. `generate_keypair(bits, rng, e)` instead of `(bits, e, rng)`; weak keys are separate
   functions rather than flags.
4. `d` is taken mod φ(n), not λ(n), to match Wiener's analysis.
5. Additions not in the plan: large-integer RNG helpers, TVD and fit helpers, Fermat's
   method, `FactorResult`, experiment and plotting modules, `random_semiprime`.
6. E1 excludes Pollard p − 1 (cost set by B, not N; it simply fails on random semiprimes).
7. E2 extrapolates with the theory-shaped fit and reports the free fit as a check. The
   GNFS curve is anchored at the RSA-250 record.
8. Trial division in E1 stops at 48 bits.
9. Phase 3 adds `quantum/simulate.py` (exact basis-state checker), not in the plan layout.
10. The multiplier is tested for every a and x but for two accumulator values b per a
    (plus all b for one a), to keep the suite under a minute.
11. Doubly controlled phases use Qiskit's `mcphase` gate rather than a hand decomposition.
12. `shor()` rejects prime N up front, and has an opt-in `skip_non_units` flag.
13. The N = 21 full-register and the N = 21/33/35 Shor tests are marked `slow`; they still
    run in `make check`.
14. E5's 1024/2048-bit counts come from exact block composition (sampled adder constants),
    not from a fitted extrapolation. The fit is reported only as a check; depth alone is
    extrapolated (cubic fit, holdout error ≈ 7–9 %).
15. E5's classical curves are E1 operation counts with E2's theory-shaped rates, plus the
    unanchored GNFS L-value (counts, not E2's seconds), so the figure stays count-only (rule 7).
16. Noise defaults p1 = p2/10 and readout = p2, with rz noiseless, are modelling choices.
    E6 uses the semiclassical circuits only (the 22-qubit full register is too slow to sweep).
17. Published Toffoli counts are not converted to T gates (no verified conversion source).
18. Phase 6 implements a minimal intercept-resend attack early (needed for the cross-check);
    Phase 9 extends it. For multi-photon pulses Eve measures the common polarisation once.
19. The Qiskit cross-check groups pulses with the same (bit, basis, Eve basis, Bob basis) into
    one circuit run with one shot per pulse, rather than building one circuit per qubit.
20. Dark counts are per detector with p_d = 1 − √(1 − Y0), so the vacuum yield is exactly Y0.
    The resulting yields are exact versions of Lo–Ma–Chen eqs. 6–8, which drop the
    O(Y0·η) cross terms.
21. The channel defaults are ideal; GYS values (checked in Phase 8) come from `gys_channel`.
22. The Cascade leakage counts Alice's parities only (Martinez-Mateo note 28, citing Lo 2003)
    and drops the redundant last-block parity from pass 2 on.
23. The phase-error bound Q_ph is the upper end of the QBER interval estimated from both
    bases together (symmetric BB84). Per-basis estimation is left to B5/finite-key.
24. The key length uses the actual Cascade leakage instead of f·h(Q). It is asymptotic, with
    no finite-size or ε terms (those are B5).
25. Disagreeing blocks are searched smallest pass first (a priority queue), following
    "begins always from the first pass onward".
26. The analytical rates use the papers' approximate model (cross terms O(Y0·η) dropped).
    The simulation is exact; the difference is far below the statistical resolution.
27. E8's Vacuum+Weak curve uses ν = 0.1 (Ma et al.'s Fig. 2 uses 0.05, reproduced as a
    test), because the bound amplifies statistical noise by about μ/(μν − ν²).
    Decoy probabilities are (0.5, 0.4, 0.1); rates are per signal pulse, as in Ma eq. 42.
28. The infinite-decoy simulated points take Y1 and e1 from the simulation's photon-number
    record, standing in for perfect decoy estimation.
29. Cloning attacks act on single-photon pulses only (multi-photon pulses pass untouched;
    PNS is Phase 10). Intercept-resend still measures multi-photon pulses once.
30. Eve's information is the plug-in mutual information between Alice's sifted bit and
    everything Eve holds (attack flag, outcome, and for Z/X whether her basis matched).
    For cloners Eve measures *after* basis reconciliation, as in PLAN.md. A Helstrom
    option is added as a stronger measurement on copy + ancilla.
31. E10 also draws I(A:B) = 1 − h(Q) next to the Fuchs curve (not requested), to show where
    I(A:E) overtakes I(A:B).
32. Two PNS critical distances are given: BLMS eq. 5 (Eve controls Bob's η_B) and a
    trusted-detector version. The simulation implements the trusted one, because
    forwarded photons physically meet Bob's η_B.
33. Eve's PNS strategy forwards some single-photon pulses when the multi-photon pulses
    cannot supply Bob's count rate, so the attack is matched (undetectable by the
    signal gain) from about 1 km on. PLAN.md mentions only blocking "some or all"
    single photons.
34. The engine gained an opt-in `bypass_fibre` mask, Eve's lossless line. No existing
    behaviour changes.
35. The decoy defence uses Ma et al.'s vacuum + weak decoys rather than Hwang's strong
    decoy; "abort" means the Vacuum+Weak rate from observed counts is ≤ 0.
36. The quadratic sieve is the single-polynomial textbook version (no MPQS, no large
    primes). Its E1 operation is one sieve position, counted per block, and E1 runs it
    from 24 to 112 bits (the other methods start at 16).
37. E2 fits the QS with the `L_N[1/2, 1]` shape, with the `o(1)` dropped, and a 50 ms
    threshold instead of 1 ms, to skip its fixed-cost regime.
38. Finite-key robustness: TLGR do not specify their `ε_rob` bound. This project uses
    the exact binomial tail (and Hoeffding as a check), so Table II is reproduced as a
    bracket rather than digit for digit.
39. E13 uses a single-photon source over the GYS channel with TLGR eq. 2, not a
    finite-key decoy-state analysis (which needs a different bound).
40. BBM92/CHSH uses NumPy density matrices with Born-rule sampling; Qiskit is used only
    as a cross-check in the tests. CHSH settings are Alice {Z, X}, Bob {Z, X, ±π/4}, and
    the DI rate is Acín et al.'s collective-attack bound evaluated on the measured
    (Q, S).

## Open items for later phases

- Phase 5 (done): Ross–Selinger, Gidney & Ekerå 2021, Gidney 2025 and Nielsen 2002 verified.
- Report: if Toffoli ↔ T conversion is wanted, verify a source first (e.g. Jones 2013).
- Report: Martinez-Mateo Fig. 1/Fig. 4 curve values could not be read from the text; if exact
  numbers are needed, read them off the published figure.
- Phase 8 (done): GLLP verified (QIC 4(5), 2004) and GYS values checked against Ma et al.
  Table 1.
- Report: LMC's "about 30 km" for the no-decoy method vs this project's 40.2 km
  (parameters behind the 30 km are not stated); do not quote 30 km as reproduced.
