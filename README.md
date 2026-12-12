# Environmental memory and the fate of a new allele — code

Code, configurations and run outputs for the MIT 8.592 term paper
*Environmental memory and the fate of a new allele* (N. Crombie and J. Hu, 2026).

A Moran population of N individuals contains one new mutant whose fitness is e^{s₊} or e^{s₋},
depending on the sign of a switching environment. Two environments are compared at the same
stationary occupancy (½ each), the same mean episode duration τ = 1/ν and the same selection:

* **exponential** episodes (memoryless; 2 phases);
* **Erlang-2** episodes (more regular; 4 phases, +1 → +2 → −1 → −2).

The fixation probability is computed exactly by solving the backward equation for the finite model
(sparse LU with a componentwise forward-error bound). An independent Gillespie simulator, which
shares no code with the solver, checks selected points.

## Install
Tested with Python 3.9 (versions in `requirements-lock.txt`).
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .
```

## Quick start
```bash
pytest                                                    # unit tests (24)
python -m allele_memory solve --N 30 --s-plus 0.3 --s-minus -0.2 --nu 0.1
```
Expected output of the second command (abridged):
```
  limits: p_slow = 0.129881967567   p_fast = 0.071216258129
  [exp] p_stat = 0.089103065095 (bound 2.4e-13)   p_fresh = 0.089103065095
  [erl2] p_stat = 0.082532766548 (bound 2.5e-13)   p_fresh = 0.088099174739
          u(1,a): +1: 0.1448263807  +2: 0.0902061926  -1: 0.0313719688  -2: 0.0637265241
  Delta p = p_erl2 - p_exp = -6.570299e-03  (error bound 4.9e-13)
```
`p_stat` is the fixation probability for a mutant arising at a random time (the paper's p_fix);
`u(1,a)` conditions on the initial environmental phase a; `bound` is the forward-error bound.

## Commands
| Purpose | Command |
|---|---|
| one point (writes nothing) | `python -m allele_memory solve --N .. --s-plus .. --s-minus .. --nu .. [--model exp\|erl2\|both]` |
| validation suite | `python -m allele_memory validate --config configs/validation.toml` |
| parameter sweep | `python -m allele_memory sweep --config configs/<name>.toml` |
| Gillespie checks | `python -m allele_memory simulate --config configs/<name>.toml` |
| re-plot figures from saved runs | `python -m allele_memory plot --figure fig1\|fig2\|fig3\|diagnostics\|all` |
| list runs | `python -m allele_memory status` |

Each run writes an immutable directory `results/<name>_<UTC time>_<config hash>/` and refuses to
overwrite a complete run with the same configuration (`--force-new --reason "..."` overrides).
`jobs/run_config.sbatch` is the Slurm wrapper used for the production runs; adjust the partition
for your cluster.

## Reproducing the paper's figures
`configs/figures.toml` maps every figure to the saved runs it reads:

| Run | Used for |
|---|---|
| `main_curve` | Fig. 2: N = 100, s₊ = 0.3, s₋ = −0.2, ν ∈ [10⁻⁴, 10³] |
| `nsweep` | Fig. 3(a): N = 20–300 |
| `alt_selection` | symmetric selection s± = ±0.25 at N = 30, 100, 300 |
| `mc_selected`, `mc_dp`, `mc_followup` | Gillespie checks |
| `validation` | analytic and structural checks |

`python -m allele_memory plot --figure all` redraws `figures/main/` and `figures/diagnostics/` from
these runs without recomputing anything. Runs replaced during development are listed with reasons
in `results/SUPERSEDED.md`.

## Documentation
* `docs/model.md`: the model exactly as implemented.
* `docs/numerical_methods.md`: linear solve, error bound, closed forms, simulator, run bookkeeping.
* `docs/validation.md`: measured validation results (558/558 deterministic checks; Gillespie checks).

## Layout
| Path | Contents |
|---|---|
| `src/allele_memory/` | `environment.py` (phase cycles), `rates.py` (Moran rates, closed forms), `generator.py` (sparse generator), `solver.py` (sparse LU + error bound), `simulate.py` and `mc.py` (Gillespie simulator and statistics), `sweep.py`, `validation.py`, `reference.py` (independent dense assembly), `runio.py`, `plotting.py`, `cli.py` |
| `tests/` | pytest suite |
| `configs/` | one TOML file per run |
| `results/` | saved run outputs (CSV, NPZ, metadata) |
| `figures/` | figures as PDF/SVG/PNG with `*.manifest.json` (inputs, hashes, versions) |

## Authors and license
Model and derivations: N. Crombie. Code, simulations and figures: J. Hu, written with the help of
Claude Code (Anthropic). Released under the MIT License (see `LICENSE`).
