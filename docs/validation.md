# Validation report (measured, not intended, values)

Software: Python 3.9.25, NumPy 2.0.2, SciPy 1.13.1 (SuperLU via `scipy.sparse.linalg.splu`),
Matplotlib 3.9.4, mpmath 1.3.0 (exact versions in each run's `versions.json`).
Deterministic validation run: `results/validation_20261128T223111Z_27b45f4e/`
(`validation.json` = every record; `validation_table.csv`; `convergence.csv`).
Unit tests: `pytest` → 24 passed in 1.4 s (login node, 2026-11-28).

**Result: 558 of 558 deterministic checks passed.** One earlier run is superseded
(`results/SUPERSEDED.md`): a single componentwise error-bound check failed there by a factor
1 + 5e-13 at a component whose exact value is 2.9e-40. This led to the bound safety factor 2
(`solver.BOUND_SAFETY`); all solves were rerun afterwards.

## 1. Error metric

For a computed solution û we report the componentwise forward-error bound
e = 2 (−Q_T)⁻¹[ |r| + γ(|Q_T||û| + b_fix) ], with γ = 16 ε and r = Q_T û + b_fix,
obtained with one extra solve reusing the LU factors.
- **The bound is safe.** Against 50-digit mpmath solves (N = 6 and 10; ν = 1e−3, 1, 1e3, 1e5; both
  models) the actual error never exceeded the bound.
- **The bound is conservative.** It exceeded the actual error by a factor of 131 to 1100.
- **Typical size.** The maximum bound on p_stat is about 2e−13 at the smoke point and grows with ν:
  in the main curve, max |Δp| bound = 2.6e−10 over ν ≤ 1e3. This growth reflects the O(ν)
  diagonal entries.

## 2. Deterministic checks (max measured value over all cases)

| Check | Cases | Max measured | Criterion |
|---|---|---|---|
| True neutrality u(i,a) = i/N (N = 2,3,10,100,300; ν = 1e−3,1,1e3) | 30 | 4.8e−12 | ≤ 1e−11 and ≤ bound |
| Constant selection u = φ_i(s) (s = ±0.3, ±0.05, ±1e−8; N = 10,100,300) | 108 | 3.7e−12 | ≤ 1e−11 and ≤ bound |
| Constant selection: Δp = 0 | 54 | 2.1e−13 | ≤ bound |
| N = 2 phase-conditioned closed form (any c, m) | 30 | 1.1e−14 | ≤ 1e−13 |
| N = 2 stationary (B₊ + B₋)/2 | 30 | 1.8e−14 | ≤ 1e−13 |
| Production rates at N = 2: b + d = 1 | 9 | 2.2e−16 | ≤ 4ε |
| Sparse Q_T vs loop-assembled dense Q_T (relative; N = 2,3,5,10) | 32 | 0 (exact) | ≤ 1e−14 |
| Row sums = −(absorption rates), incl. N = 2 | 32 | 2.1e−16 | ≤ 1e−14 |
| Off-diagonal entries ≥ 0 | 32 | — | all pass |
| Environment read back from assembled Q_T: sign pattern, exit times [1/ν, 1/(2ν), 1/ν, 1/(2ν)], fresh-episode mean 1/ν and variance 1/(kν²), uniform π, occupancy ½ | 36 | 3.3e−16 | ≤ 1e−12 |
| Sign autocorrelation C(t) from the read-back generator vs closed forms (t = π/ν, π/(2ν), 0.21/ν) | 18 | 2.2e−16 | ≤ 1e−12 |
| Mutant↔resident relabeling | 12 | 2.9e−14 | ≤ bounds |
| Sign swap with half-cycle phase shift | 12 | 5.6e−14 | ≤ bounds |
| u nondecreasing in i | 12 | — | all pass |
| φ_i(s) vs 60-digit mpmath (s down to 1e−12, |s|N up to 15000) | 52 | 1.7e−14 rel | ≤ 1e−12 |
| p_fast (log-space) vs mpmath | 4 | 2.2e−16 rel | ≤ 1e−12 |
| Symmetric s: N p_fast = 1 at N = 2; > 1 for N = 3–40; ρ_jρ_{N−j} = 1 | 9 | — | all pass |

## 3. Limits: convergence orders (log-log slopes fitted to the asymptotic range)

| Quantity | N = 30 | N = 100 | N = 300 | Expected |
|---|---|---|---|---|
| \|p − p_slow\|, exp / Erl (ν = 1e−6…1e−4) | 1.000 / 1.000 | 0.999 / 1.000 | 0.999 / 1.000 | +1 |
| phase-conditioned max \|u(1,a) − φ₁(s_E)\| | 1.000 / 1.000 | 0.999 / 0.999 | 0.999 / 0.999 | +1 |
| \|p − p_fast\|, exp / Erl (points with deviation > 10 × bound) | −1.001 / −1.000 | −0.996 / −0.998 | −1.001 / −1.001 | −1 |
| \|Δp\| at the slow end | 1.999 | 1.998 | 1.998 | +2 (renewal argument) |
| \|Δp\| at the fast end | −1.001 | −0.994 | −1.002 | −1 |

**Endpoint deviations in the production grids.**
- **Main curve, N = 100.** At ν = 1e−4 both models lie 0.19% below p_slow; at ν = 1e3 they lie
  6.7e−5 (exp) and 3.3e−5 (Erl) relative below p_fast.
- **N sweep, ν = 1e−3.** The slow end lies 0.58% (N = 20) to 2.5% (N = 300) below p_slow.
- **N sweep, ν = 1e3.** All N are within 5e−6 (absolute) of p_fast.
- Exact values are in the `exp_minus_slow`, `exp_minus_fast`, … columns of each `contrast.csv`.

**Observed fast-end ratio.** (p_Erl − p_fast)/(p_exp − p_fast) = 0.500 to within 3e−3 at ν = 1e3
for all eight N and for symmetric s = ±0.25 (`figures/diagnostics/diag_fast_ratio.pdf`). This is
a numerical observation; no derivation of the ratio is claimed here.

## 4. Production solve diagnostics

| Run | Solves | All u in [−1e−12, 1+1e−12] | Max residual | Max p_stat bound | Δp resolved (> 10 × bound) |
|---|---|---|---|---|---|
| main_curve_20261128T223603Z_1ef0c915 | 150 | yes | see summary | 2.6e−10 (grid) | 71/71 grid points |
| nsweep_20261128T223603Z_e4962c05 | 496 | yes | see summary | — | 248/248 |
| alt_selection_20261128T223603Z_43944a66 | 366 | yes | see summary | — | 183/183 |

Zeros of Δp(ν) located by brentq (log ν, xtol 1e−12):
- **Main curve:** ν* = 0.30198 (τ* = 3.311).
- **N sweep:** ν* = 5.866, 0.4811, 0.3020, 0.2045, 0.1691, 0.1378 for N = 50, 75, 100, 150, 200, 300.
- **N = 20 and 30:** no sign change in the sampled range.
- **Symmetric s = ±0.25:** no sign change for N = 30, 100, 300.

## 5. Independent stochastic checks (Gillespie)

**Implementation (`simulate.py`).**
- **Independent of the solver.** The simulator imports nothing from the solver modules; this is
  asserted by a unit test that parses its imports.
- **Rates recomputed from the microscopic rule.** Count-changing rates come from the Moran
  definition: fitness-weighted reproducer, uniformly chosen dying individual, N attempts per
  generation.
- **Environment events.** All phase advances are simulated, including same-sign Erlang advances.
- **Initialization.** Stratified stationary start: n/m trajectories per phase.
- **Seeds.** Independent PCG64 streams from `SeedSequence(root_seed, spawn_key=(point, model, phase))`.
- **Event cap and censoring.** Each trajectory is capped at 1e7 events. No trajectory reached the
  cap (0 censored in every run).

**Sample sizes (fixed before production).**
- The pilot `mc_pilot_20261128T223420Z_b7bb9260` was used for timing only.
- 1e5 trajectories per (point, model) for the checks.
- For the two Δp-resolving points, n = max(1e5, ⌈25[p₁(1−p₁)+p₂(1−p₂)]/Δp²⌉).

**Pre-declared statistics.**
- Per-phase z uses the solver value as the null.
- The global χ² is taken over cells with n u(1−u) ≥ 10.
- A cell is flagged if |z| > 3.5.
- Wilson 95% intervals are used for plotting only.

| point | mode | model | N | ν | n | fixed | p̂ [Wilson 95%] | solver p_stat | z |
|---|---|---|---|---|---|---|---|---|---|
| 1 | rates | exp | 30 | 0.01 | 100000 | 11874 | 0.11874 [0.11675, 0.12076] | 0.11975 | −1.04 |
| 1 | rates | erl2 | 30 | 0.01 | 100000 | 11894 | 0.11894 [0.11695, 0.12096] | 0.11836 | +0.61 |
| 2 | rates | exp | 30 | 0.1 | 100000 | 8983 | 0.08983 [0.08807, 0.09162] | 0.08910 | +0.82 |
| 2 | rates | erl2 | 30 | 0.1 | 100000 | 8321 | 0.08321 [0.08151, 0.08494] | 0.08253 | +0.79 |
| 3 | rates | exp | 30 | 1 | 100000 | 7114 | 0.07114 [0.06956, 0.07275] | 0.07325 | −2.57 |
| 3 | rates | erl2 | 30 | 1 | 100000 | 7294 | 0.07294 [0.07134, 0.07457] | 0.07221 | +0.89 |
| 4 | rates | exp | 30 | 10 | 100000 | 7252 | 0.07252 [0.07093, 0.07414] | 0.07141 | +1.36 |
| 4 | rates | erl2 | 30 | 10 | 100000 | 7124 | 0.07124 [0.06966, 0.07285] | 0.07131 | −0.09 |
| 5 | rates | exp | 100 | 0.01 | 100000 | 11390 | 0.11390 [0.11195, 0.11588] | 0.11096 | +3.14 |
| 5 | rates | erl2 | 100 | 0.01 | 100000 | 10785 | 0.10785 [0.10594, 0.10979] | 0.10752 | +0.36 |
| 6 | rates | exp | 100 | 0.1 | 100000 | 6976 | 0.06976 [0.06820, 0.07136] | 0.07095 | −1.49 |
| 6 | rates | erl2 | 100 | 0.1 | 100000 | 6508 | 0.06508 [0.06357, 0.06663] | 0.06499 | +0.12 |
| 7 | rates | exp | 100 | 1 | 100000 | 6585 | 0.06585 [0.06433, 0.06740] | 0.06507 | +1.00 |
| 7 | rates | erl2 | 100 | 1 | 100000 | 6790 | 0.06790 [0.06636, 0.06948] | 0.06633 | +1.99 |
| 8 | rates | exp | 100 | 10 | 100000 | 6850 | 0.06850 [0.06695, 0.07008] | 0.06787 | +0.80 |
| 8 | rates | erl2 | 100 | 10 | 100000 | 6761 | 0.06761 [0.06607, 0.06918] | 0.06808 | −0.59 |
| 9 | attempts | exp | 30 | 0.1 | 100000 | 8805 | 0.08805 [0.08631, 0.08982] | 0.08910 | −1.19 |
| 9 | attempts | erl2 | 30 | 0.1 | 100000 | 8283 | 0.08283 [0.08114, 0.08455] | 0.08253 | +0.35 |
| 21 | rates | exp | 100 | 10^−1.4 | 100000 | 8542 | 0.08542 [0.08370, 0.08717] | 0.08594 | −0.60 |
| 21 | rates | erl2 | 100 | 10^−1.4 | 100000 | 7621 | 0.07621 [0.07458, 0.07787] | 0.07673 | −0.63 |
| 22 | rates | exp | 100 | 10^−0.1 | 1752648 | 113179 | 0.06458 [0.06421, 0.06494] | 0.06460 | −0.12 |
| 22 | rates | erl2 | 100 | 10^−0.1 | 1752648 | 116049 | 0.06621 [0.06585, 0.06658] | 0.06592 | +1.58 |
| 31 (follow-up) | rates | exp | 100 | 0.01 | 400000 | 44225 | 0.11056 [0.10959, 0.11154] | 0.11096 | −0.84 |
| 31 (follow-up) | rates | erl2 | 100 | 0.01 | 400000 | 43006 | 0.10751 [0.10656, 0.10848] | 0.10752 | −0.01 |

Runs: points 1–9 in `mc_selected_20261128T223750Z_9c479375`; points 21–22 in
`mc_dp_20261128T223750Z_0a50de15`; point 31 in `mc_followup_20261128T223925Z_e44e9db0`.
The per-phase cells (n, k, z, exact binomial p) are in each run's `mc_cells.csv`.

**Summary statistics.**
- **Checks (mc_selected).** χ² = 60.1 on 54 phase cells (p = 0.26). Maximum |z_cell| = 3.25
  (point 5, exp, phase +; exact binomial p = 0.0012). No cell exceeded the |z| > 3.5 flag. With 66
  cells across both runs, Bonferroni at 5% would require p < 7.6e−4.
- **Δp-resolving points (mc_dp).** χ² = 11.6 on 12 cells (p = 0.48).
  - At ν = 10^−1.4: Δ̂ = −9.21e−3 ± 1.19e−3 (SE), vs solver −9.208e−3; z_dp = −0.001; the observed
    contrast lies 7.8 SE below zero.
  - At ν = 10^−0.1: Δ̂ = +1.64e−3 ± 0.26e−3, vs solver +1.319e−3; z_dp = +1.21; 6.2 SE above zero.
  - Both signs of Δp are therefore reproduced by a code path independent of the solver.
- **Attempt-level mode (point 9).** Agrees with the solver (z = −1.19, +0.35). This checks the
  "N attempts per generation" time unit and the rate derivation.
- **Follow-up of the z = 3.25 cell.** Pre-declared rule: replicate |z| < 3 is read as sampling
  fluctuation. An independent replicate with n = 4e5 and a new root seed gave z = −0.72 for the same
  cell (pooled z = −0.84). The cell is therefore attributed to sampling fluctuation. Both results are
  kept.
- **Erlang fresh-minus-stationary check (Fig. 3b).** Estimated from the stratified per-phase counts
  at N = 100, it agrees with the solver within the plotted 95% intervals at all six points.

**Runtime.** Each production Slurm job took 1–45 s of wall time on one CPU, with maximum RSS
≤ 127 MB (per-job `logs/*.time`). Total production compute was under 3 CPU-minutes, far below the
2 CPU-hour budget.

## 6. Not done / limitations
- **No validation at N > 300**, and no validation of extreme |s| beyond the benchmark checks listed above.
- **Parameter scope.** Stochastic checks cover N = 30 and 100 with s₊ = 0.3, s₋ = −0.2 only.
- **What the error bound does and does not cover.** It concerns floating-point error in solving
  the finite linear system. It does not concern model error, which is not a meaningful notion here
  because the backward equation is exact for the finite model.

## 7. Reproducibility check with the final code tree
- **Why it was needed.** After the production runs, only `plotting.py` (new) and `cli.py`
  (status display, error messages) changed. The `src_sha256` stored in earlier runs therefore
  differs from the final tree.
- **What was done.** The main curve was rerun through Slurm (job 7590268,
  `results/main_curve_20261128T225853Z_1ef0c915`, `--force-new` with the reason recorded).
- **Result.** `contrast.csv`, `limits.csv` and `crossings.csv` are byte-identical to
  `main_curve_20261128T223603Z_1ef0c915`, and all arrays in `full_u_N100.npz` are identical.
  Figures continue to reference the original run.
