# Numerical methods

## Linear solve (`generator.py`, `solver.py`)
- **Ordering and matrix.** Transient states are flattened as k = (i−1)m + a. Q_T is assembled as a
  sparse CSC matrix (row = starting state) with entries b, d (neighbors in i), c (next phase) and
  diagonal −(b + d + c). The entries pointing to i = 0 and i = N are omitted, but the diagonal still
  includes them, so boundary-adjacent rows do not sum to zero. b_fix[k] = b_{E(a)}(N−1) for i = N−1.
- **Solve.** `scipy.sparse.linalg.splu` (SuperLU) factorizes Q_T once and solves Q_T u = −b_fix. No
  matrix inverse is ever formed.
- **Error bound.** e = 2 (−Q_T)⁻¹[|r| + γ(|Q_T||û| + b_fix)], where r = Q_T û + b_fix and
  γ = 16 ε. The factor (−Q_T)⁻¹ ≥ 0 because −Q_T is a nonsingular M-matrix. Computing e costs one
  extra solve with the same factors. The factor 2 guards against rounding in the bound computation
  itself (see `results/SUPERSEDED.md`). Reported bounds: `p_stat_bound`, `p_fresh_bound`,
  `dp_bound`, `erl2_fms_bound`.
- **Probability range.** u ∈ [−1e−12, 1 + 1e−12] is checked for every solve (`range_ok`). Values are
  never clipped.
- **Resolution.** |Δp| is called resolved if it is at least 10 × `dp_bound`. All grid points in all
  production runs are resolved; the minimum ratio is 718.
- **Zeros of Δp(ν).** Where Δp changes sign between adjacent grid points, the zero ν* is found with
  `scipy.optimize.brentq` in log₁₀ν (xtol = 1e−12), solving both models at each trial point. The zero
  is recorded in `crossings.csv`. Points near a zero are never described as "no effect".
- **Cost.** One solve at N = 300 with m = 4 (1196 unknowns) takes about 1 ms. A full production
  sweep takes 2–3 s.

## Closed forms (`rates.py`)
- **φ_i(s).** Uses `expm1`. For s < 0 it is evaluated as e^{−|s|(N−i)} expm1(−|s|i)/expm1(−|s|N),
  which avoids overflow (tested up to |s|N = 15000) and cancellation (tested down to s = 1e−12).
- **p_fast.** Uses log-space cumulative products and a scaled sum
  (`birth_death_fixation_profile`).

## Stochastic simulation (`simulate.py`, `mc.py`)
- **Algorithm.** Direct Gillespie simulation with rates b, d, c recomputed inside `simulate.py` from
  the microscopic Moran rule. The module imports nothing from the solver.
- **Vectorization.** Trajectories advance in lockstep (one event per active trajectory per NumPy
  iteration), which keeps trajectories independent.
- **Attempt mode.** `mode="attempts"` simulates every attempt, including null ones, at total rate
  N + c. It is used once, to check the time unit.
- **Initialization.** Stratified stationary start: n/m trajectories per phase, so p̂_stat = K/n.
- **Seeds.** `SeedSequence(root_seed, spawn_key=(point_id, model_id, phase))` gives one PCG64
  stream per stratum. The seeds are stored in every `mc_cells.csv` row and in `point_*.json`.
- **Censoring.** Trajectories reaching 1e7 events are counted as censored, never as extinct. A
  point containing censored trajectories is not finalized and can be resumed (`--resume`).
- **Statistics.**
  - Per-phase z uses the solver value as the null.
  - The global χ² is taken over cells with n u(1−u) ≥ 10, and an exact binomial p-value is given
    for every cell.
  - Δp checks use z_dp = (Δ̂ − Δp_solver)/SE₀ and the observed Δ̂/SE.
  - Wilson intervals are used for plotting only.

## Reproducibility (`runio.py`)
- **Run directories.** Each production command writes `results/.partial_<run_id>/`. The files are
  `config.toml` (copy), `params.json`, `versions.json` (package versions, host, Slurm job,
  src SHA256), `run_meta.json`, data, `runtime.json`, and finally `COMPLETE.json` with the SHA256 of
  every file. The directory is then renamed to `results/<run_id>/`.
- **No silent recomputation.** A second run with an identical config hash is refused unless
  `--force-new --reason` is given.
- **Plotting.** Figures read only complete runs named in `configs/figures.toml`. Each figure writes a
  manifest with input hashes.
