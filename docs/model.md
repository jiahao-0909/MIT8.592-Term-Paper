# Model contract (as implemented)

This file states exactly what the code computes. The contract was checked against the
authors' derivation notes and the report draft (not included in this repository).

## Population
- **State and fitness.** Fixed size N ≥ 2; mutant count i ∈ {0, …, N}. Residents have fitness 1;
  mutants have relative fitness exp(s_E) in environmental sign E ∈ {+, −}, where s_E is the log
  relative fitness.
- **Not included.** No recurrent mutation, no spatial structure, no change in N, and no feedback
  from the population to the environment.
- **Time unit.** Generations, with N attempted Moran replacements per generation. In one attempt
  the reproducer is chosen with probability proportional to fitness and the dying individual is
  chosen uniformly among all N (the reproducer may be chosen).
- **Rates.** Null attempts are thinned out, leaving the count-changing rates
  b_E(i) = i e^{s_E}(N−i)/(i e^{s_E}+N−i) and d_E(i) = i(N−i)/(i e^{s_E}+N−i).
  These are rates per generation, not per-attempt probabilities.
- **Absorbing states.** i = 0 (extinction) and i = N (fixation).

## Environment (code: `environment.py`)
A directed cycle of m = 2k phases. Phases 0…k−1 have sign +, phases k…2k−1 have sign −, and every
phase advances to the next at rate c = kν.

| model key | k | phases | c | sign-episode duration D | mean | variance | stationary phase weight |
|---|---|---|---|---|---|---|---|
| `exp` | 1 | +, − | ν | Exp(ν) | 1/ν | 1/ν² | 1/2 |
| `erl2` | 2 | +1, +2, −1, −2 | 2ν | Erlang(2, 2ν) | 1/ν | 1/(2ν²) | 1/4 |

- **What is matched.** Both models give each sign stationary occupancy 1/2 and mean episode
  duration τ = 1/ν. Matching N, s±, the mean duration and the occupancy does *not* match the sign
  autocorrelation: C_exp(t) = e^{−2νt}, while C_Erl(t) = e^{−2νt}cos(2νt).
- **Interpretation.** The comparison is between residence-time distributions. It does not isolate
  the variance.
- **Optional extension.** `erlK` (2K phases at rate Kν) is available in the code (k = 1, 2 reproduce
  the core models) but is not used in the core results.

## Observables (code: `solver.Solution`)
- u(i, a): fixation probability starting from count i in phase a.
- **Primary observable**, stationary introduction (one mutant at a random time independent of the
  environment): p_stat = Σ_a π_a u(1, a).
- **Fresh introduction** at the start of an episode with sign weights ½/½:
  p_fresh = [u(1, 0) + u(1, k)]/2. For `exp` this equals p_stat exactly. For `erl2` it is
  [u(1,+1) + u(1,−1)]/2.
- **Contrast:** Δp = p_stat(erl2) − p_stat(exp) at equal (N, s₊, s₋, ν).
- **Protocol diagnostic:** p_fresh − p_stat for `erl2` = (u₊₁ − u₊₂)/4 + (u₋₁ − u₋₂)/4.

## Backward equation and benchmarks
- **Equation.** 0 = b(u(i+1,a) − u(i,a)) + d(u(i−1,a) − u(i,a)) + c(u(i,a+1) − u(i,a)) on transient
  states, with u(0,a) = 0 and u(N,a) = 1.
- **Benchmarks used as tests:**
  - neutrality (u = i/N);
  - constant selection (φ_i(s));
  - slow limit p_slow = [φ₁(s₊) + φ₁(s₋)]/2;
  - fast limit p_fast from the sign-averaged rates;
  - the N = 2 closed forms (`reference.n2_closed_form`).

## Main parameters
- **Main curve:** s₊ = 0.3, s₋ = −0.2, N = 100, ν ∈ [1e−4, 1e3].
- **Robustness:** N ∈ {20, 30, 50, 75, 100, 150, 200, 300} with ν ∈ [1e−3, 1e3].
- **Report only:** symmetric s = ±0.25. This case is **not** neutral.
