"""Parameter sweeps over (N, nu) for both residence-time models.

Outputs (inside the run directory):
  points.csv    one row per (model, N, nu): p_stat, p_fresh, u(1, a), bounds, diagnostics
  contrast.csv  one row per (N, nu): Delta p = p_erl2 - p_exp, its bound, resolution flag,
                Erlang fresh-minus-stationary diagnostic and its two sign components,
                deviations from the slow/fast limits
  limits.csv    p_slow and p_fast for each N
  crossings.csv zeros of Delta p(nu) located by brentq between sign-changing grid points
  full_u_N*.npz full phase-conditioned solutions u(i, a) (if save_full_u)
  summary.json  validity flags and extremes
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import brentq

from .rates import p_fast, p_slow
from .solver import solve

RESOLVE_FACTOR = 10.0   # |Delta p| must exceed 10x its error bound to count as resolved


def nu_grid(spec: dict) -> np.ndarray:
    if "values" in spec:
        return np.array(sorted(float(v) for v in spec["values"]))
    return np.logspace(spec["log10_min"], spec["log10_max"], int(spec["num"]))


def _u1_cols(sol, prefix):
    out = {}
    for a in range(4):
        out[f"{prefix}{a}"] = float(sol.u[1, a]) if a < sol.env.m else ""
    return out


def run_sweep(cfg: dict, run, log=print) -> dict:
    mp = cfg["model"]
    s_plus, s_minus = float(mp["s_plus"]), float(mp["s_minus"])
    Ns = [int(n) for n in mp["N"]]
    models = list(mp.get("models", ["exp", "erl2"]))
    grid = nu_grid(cfg["nu"])
    extra = np.array(sorted(float(v) for v in cfg["nu"].get("extra", [])))
    out_cfg = cfg.get("output", {})
    save_full = bool(out_cfg.get("save_full_u", False))
    find_cross = bool(out_cfg.get("find_crossings", True))

    points, contrast, limits, crossings = [], [], [], []
    t_start = time.perf_counter()
    for N in Ns:
        ps, pf = p_slow(N, s_plus, s_minus), p_fast(N, s_plus, s_minus)
        limits.append({"N": N, "s_plus": s_plus, "s_minus": s_minus, "p_slow": ps, "p_fast": pf})
        full = {m: [] for m in models}
        fullb = {m: [] for m in models}
        all_nu = [(nu, "grid") for nu in grid] + [(nu, "limit_ext") for nu in extra]
        for nu, tag in all_nu:
            sols = {}
            for model in models:
                sol = solve(N, s_plus, s_minus, nu, model)
                sols[model] = sol
                row = {"model": model, "N": N, "s_plus": s_plus, "s_minus": s_minus,
                       "nu": nu, "tau": 1.0 / nu, "grid": tag,
                       "p_stat": sol.p_stat, "p_stat_bound": sol.p_stat_bound,
                       "p_fresh": sol.p_fresh, "p_fresh_bound": sol.p_fresh_bound}
                row.update(_u1_cols(sol, "u1_"))
                row.update({"residual_inf": sol.residual_inf, "u_min": float(sol.u.min()),
                            "u_max": float(sol.u.max()), "max_bound": float(sol.err_bound.max()),
                            "range_ok": sol.range_ok, "solve_seconds": sol.solve_seconds})
                points.append(row)
                if save_full and tag == "grid":
                    full[model].append(sol.u)
                    fullb[model].append(sol.err_bound)
            if "exp" in sols and "erl2" in sols:
                e, E = sols["exp"], sols["erl2"]
                dp = E.p_stat - e.p_stat
                dpb = E.p_stat_bound + e.p_stat_bound
                comp_plus = 0.25 * (E.u[1, 0] - E.u[1, 1])
                comp_minus = 0.25 * (E.u[1, 2] - E.u[1, 3])
                contrast.append({
                    "N": N, "nu": nu, "tau": 1.0 / nu, "grid": tag,
                    "p_exp": e.p_stat, "p_erl2": E.p_stat, "dp": dp, "dp_bound": dpb,
                    "dp_resolved": bool(abs(dp) >= RESOLVE_FACTOR * dpb),
                    "rel_dp_exp": dp / e.p_stat,
                    "erl2_fresh_minus_stat": E.p_fresh - E.p_stat,
                    "erl2_fms_bound": E.p_fresh_bound + E.p_stat_bound,
                    "erl2_comp_plus": comp_plus, "erl2_comp_minus": comp_minus,
                    "exp_fresh_minus_stat": e.p_fresh - e.p_stat,
                    "p_slow": ps, "p_fast": pf,
                    "exp_minus_slow": e.p_stat - ps, "erl2_minus_slow": E.p_stat - ps,
                    "exp_minus_fast": e.p_stat - pf, "erl2_minus_fast": E.p_stat - pf,
                })
        if save_full:
            arrays = {"nu": grid}
            for model in models:
                arrays[f"u_{model}"] = np.array(full[model])
                arrays[f"bound_{model}"] = np.array(fullb[model])
            run.write_npz(f"full_u_N{N}.npz", **arrays)
        if find_cross and "exp" in models and "erl2" in models:
            crossings += _find_crossings(N, s_plus, s_minus,
                                         [c for c in contrast if c["N"] == N and c["grid"] == "grid"])
        log(f"  N={N}: {len(all_nu)} nu values x {len(models)} models done "
            f"({time.perf_counter() - t_start:.1f} s elapsed)")

    run.write_csv("points.csv", points)
    run.write_csv("limits.csv", limits)
    if contrast:
        run.write_csv("contrast.csv", contrast)
    if crossings:
        run.write_csv("crossings.csv", crossings)
    elif contrast:
        run.write_csv("crossings.csv", [{"N": "", "nu_lo": "", "nu_hi": "", "nu_star": "",
                                          "tau_star": "", "dp_at_star": "", "note": "no sign change on grid"}])

    grid_rows = [c for c in contrast if c["grid"] == "grid"]
    summary = {
        "n_solves": len(points),
        "all_range_ok": all(p["range_ok"] for p in points),
        "max_residual_inf": max(p["residual_inf"] for p in points),
        "max_p_stat_bound": max(p["p_stat_bound"] for p in points),
        "max_u_bound_grid": max(p["max_bound"] for p in points if p["grid"] == "grid"),
        "n_crossings": len(crossings),
    }
    if grid_rows:
        imin = min(grid_rows, key=lambda c: c["dp"])
        imax = max(grid_rows, key=lambda c: c["dp"])
        summary.update({"dp_min": imin["dp"], "dp_min_at": {"N": imin["N"], "nu": imin["nu"]},
                        "dp_max": imax["dp"], "dp_max_at": {"N": imax["N"], "nu": imax["nu"]},
                        "n_unresolved_grid": sum(not c["dp_resolved"] for c in grid_rows)})
    return summary


def _find_crossings(N, s_plus, s_minus, rows):
    out = []
    rows = sorted(rows, key=lambda c: c["nu"])

    def dp_of_lognu(x):
        nu = 10.0 ** x
        return solve(N, s_plus, s_minus, nu, "erl2").p_stat - solve(N, s_plus, s_minus, nu, "exp").p_stat

    for lo, hi in zip(rows[:-1], rows[1:]):
        if lo["dp"] == 0.0 or hi["dp"] == 0.0 or np.sign(lo["dp"]) == np.sign(hi["dp"]):
            continue
        if not (lo["dp_resolved"] and hi["dp_resolved"]):
            # sign of an unresolved value is not trustworthy; record the bracket only
            out.append({"N": N, "nu_lo": lo["nu"], "nu_hi": hi["nu"], "nu_star": "",
                        "tau_star": "", "dp_at_star": "", "note": "bracket endpoint unresolved"})
            continue
        x, r = brentq(dp_of_lognu, math.log10(lo["nu"]), math.log10(hi["nu"]),
                      xtol=1e-12, full_output=True)
        nu_star = 10.0 ** x
        out.append({"N": N, "nu_lo": lo["nu"], "nu_hi": hi["nu"], "nu_star": nu_star,
                    "tau_star": 1.0 / nu_star, "dp_at_star": dp_of_lognu(x),
                    "note": f"brentq converged={r.converged} iterations={r.iterations}"})
    return out
