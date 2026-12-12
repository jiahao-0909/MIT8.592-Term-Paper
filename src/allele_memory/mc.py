"""Orchestration of the stochastic checks: seeds, strata, statistics, resumable output.

The simulator core (simulate.py) is independent of the solver; this module
compares its counts with the solver's predictions.

Design (fixed before production; see configs/mc_*.toml):
* Stratified stationary initialization: exactly n/m trajectories start in each
  phase a (pi_a = 1/m), so p_stat_hat = sum_a pi_a k_a/n_a = K/n.
* Independent RNG stream per (point, model, phase):
  SeedSequence(root_seed, spawn_key=(point_id, model_id, phase)).
* Per-phase z = (k_a/n_a - u_a) / sqrt(u_a (1-u_a)/n_a), using the solver value u_a
  as the null. Cells with n u (1-u) >= 10 enter a global chi-square test
  (sum of z^2, dof = number of cells); every cell also gets an exact two-sided
  binomial p-value. |z| > 3.5 is flagged (Bonferroni-style).
* Delta p check: z_dp = (Dhat - Dp_solver) / SE0, plus Dhat/SEhat as the
  number of standard errors separating the observed contrast from zero.
* Wilson 95% intervals are reported for plotting only.
* Each finished point is written atomically to point_<id>.json; rerunning with
  --resume skips finished points. Any censored trajectory leaves the point
  incomplete and the run is not finalized.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import stats

from .simulate import simulate_from_phase, wilson_interval
from .solver import solve

MODEL_ID = {"exp": 1, "erl2": 2}
STAGES = {"exp": 1, "erl2": 2}
CHI2_MIN_VAR = 10.0
FLAG_Z = 3.5


def _rng(root_seed, point_id, model, phase):
    ss = np.random.SeedSequence(entropy=int(root_seed),
                                spawn_key=(int(point_id), MODEL_ID[model], int(phase)))
    return np.random.Generator(np.random.PCG64(ss)), {"entropy": int(root_seed),
                                                      "spawn_key": [int(point_id), MODEL_ID[model], int(phase)]}


def _run_point(pt, cfg, log):
    N, sp_, sm_, nu = int(pt["N"]), float(pt["s_plus"]), float(pt["s_minus"]), float(pt["nu"])
    mode = pt.get("mode", "rates")
    chunk = int(cfg.get("chunk", 200_000))
    max_events = int(cfg.get("max_events", 10_000_000))
    out = {"point": dict(pt), "models": {}, "complete": True}
    for model in pt["models"]:
        k = STAGES[model]
        m = 2 * k
        n_model = int(pt["n_per_model"])
        if n_model % m:
            raise ValueError(f"n_per_model={n_model} not divisible by m={m}")
        n_a = n_model // m
        sol = solve(N, sp_, sm_, nu, model)
        labels = sol.env.labels
        phases = []
        t0 = time.perf_counter()
        for a in range(m):
            rng, seedinfo = _rng(cfg["root_seed"], pt["id"], model, a)
            agg = {"n": 0, "fixed": 0, "extinct": 0, "censored": 0, "events_total": 0, "events_max": 0}
            tf, te = [], []
            done = 0
            while done < n_a:
                nb = min(chunk, n_a - done)
                r = simulate_from_phase(N, sp_, sm_, nu, k, a, nb, rng, mode=mode, max_events=max_events)
                for key in ("n", "fixed", "extinct", "censored", "events_total"):
                    agg[key] += r[key]
                agg["events_max"] = max(agg["events_max"], r["events_max"])
                tf.append((r["fixed"], r["mean_time_fixed"]))
                te.append((r["extinct"], r["mean_time_extinct"]))
                done += nb
            u = float(sol.u1[a])
            phat = agg["fixed"] / agg["n"]
            var0 = u * (1 - u) / agg["n"]
            z = (phat - u) / math.sqrt(var0) if var0 > 0 else float("nan")
            pbin = float(stats.binomtest(agg["fixed"], agg["n"], u).pvalue) if 0 < u < 1 else float("nan")
            lo, hi = wilson_interval(agg["fixed"], agg["n"])
            mtf = (sum(c * x for c, x in tf if c) / agg["fixed"]) if agg["fixed"] else float("nan")
            mte = (sum(c * x for c, x in te if c) / agg["extinct"]) if agg["extinct"] else float("nan")
            phases.append({"phase": a, "label": labels[a], **agg, "u_solver": u, "phat": phat,
                           "z": z, "binom_p": pbin, "wilson_lo": lo, "wilson_hi": hi,
                           "in_chi2": bool(agg["n"] * u * (1 - u) >= CHI2_MIN_VAR),
                           "mean_time_fixed": mtf, "mean_time_extinct": mte, "seed": seedinfo})
            if agg["censored"]:
                out["complete"] = False
        secs = time.perf_counter() - t0
        n = sum(p["n"] for p in phases)
        K = sum(p["fixed"] for p in phases)
        w = 1.0 / m
        se0 = math.sqrt(sum((w ** 2) * p["u_solver"] * (1 - p["u_solver"]) / p["n"] for p in phases))
        sehat = math.sqrt(sum((w ** 2) * p["phat"] * (1 - p["phat"]) / p["n"] for p in phases))
        phat = sum(w * p["phat"] for p in phases)
        fresh_idx = [0, k]
        pf_hat = 0.5 * sum(phases[j]["phat"] for j in fresh_idx)
        se0_f = math.sqrt(sum(0.25 * phases[j]["u_solver"] * (1 - phases[j]["u_solver"]) / phases[j]["n"]
                              for j in fresh_idx))
        lo, hi = wilson_interval(K, n)
        out["models"][model] = {
            "n": n, "fixed": K, "censored": sum(p["censored"] for p in phases),
            "p_stat_hat": phat, "p_stat_solver": sol.p_stat, "se0": se0, "se_hat": sehat,
            "z_stat": (phat - sol.p_stat) / se0, "wilson_lo": lo, "wilson_hi": hi,
            "p_fresh_hat": pf_hat, "p_fresh_solver": sol.p_fresh, "z_fresh": (pf_hat - sol.p_fresh) / se0_f,
            "seconds": secs, "trajectories_per_second": n / secs if secs > 0 else float("nan"),
            "mean_events_per_trajectory": sum(p["events_total"] for p in phases) / n,
            "phases": phases,
        }
        log(f"    point {pt['id']} {model}: n={n} K={K} p_hat={phat:.5f} solver={sol.p_stat:.5f} "
            f"z={out['models'][model]['z_stat']:+.2f} ({secs:.1f} s)")
    if "exp" in out["models"] and "erl2" in out["models"]:
        e, E = out["models"]["exp"], out["models"]["erl2"]
        dhat = E["p_stat_hat"] - e["p_stat_hat"]
        dsol = E["p_stat_solver"] - e["p_stat_solver"]
        se0 = math.hypot(e["se0"], E["se0"])
        sehat = math.hypot(e["se_hat"], E["se_hat"])
        out["dp"] = {"dp_hat": dhat, "dp_solver": dsol, "se0": se0, "se_hat": sehat,
                     "z_dp": (dhat - dsol) / se0, "dp_hat_over_se": dhat / sehat,
                     "ci95": [dhat - 1.959963984540054 * sehat, dhat + 1.959963984540054 * sehat]}
    return out


def run_mc(cfg: dict, run, log=print) -> dict:
    import json
    results = []
    t0 = time.perf_counter()
    for pt in cfg["points"]:
        fname = f"point_{int(pt['id']):03d}.json"
        if run.path(fname).exists():
            res = json.loads(run.path(fname).read_text())
            log(f"  point {pt['id']}: already finished (resume)")
        else:
            log(f"  point {pt['id']}: N={pt['N']} nu={pt['nu']} n/model={pt['n_per_model']} "
                f"mode={pt.get('mode', 'rates')} role={pt.get('role', '')}")
            res = _run_point(pt, cfg, log)
            if res["complete"]:
                run.write_json(fname, res)
            else:
                run.write_json(fname.replace(".json", "_INCOMPLETE.json"), res)
        results.append(res)

    cell_rows, model_rows, dp_rows = [], [], []
    for res in results:
        pt = res["point"]
        for model, mres in res["models"].items():
            model_rows.append({"point": pt["id"], "role": pt.get("role", ""), "mode": pt.get("mode", "rates"),
                               "model": model, "N": pt["N"], "nu": pt["nu"], "tau": 1 / pt["nu"],
                               "n": mres["n"], "fixed": mres["fixed"], "censored": mres["censored"],
                               "p_stat_hat": mres["p_stat_hat"], "wilson_lo": mres["wilson_lo"],
                               "wilson_hi": mres["wilson_hi"], "p_stat_solver": mres["p_stat_solver"],
                               "z_stat": mres["z_stat"], "p_fresh_hat": mres["p_fresh_hat"],
                               "p_fresh_solver": mres["p_fresh_solver"], "z_fresh": mres["z_fresh"],
                               "seconds": mres["seconds"],
                               "mean_events_per_trajectory": mres["mean_events_per_trajectory"]})
            for p in mres["phases"]:
                cell_rows.append({"point": pt["id"], "role": pt.get("role", ""), "mode": pt.get("mode", "rates"),
                                  "model": model, "N": pt["N"], "nu": pt["nu"], "phase": p["label"],
                                  "n": p["n"], "fixed": p["fixed"], "extinct": p["extinct"],
                                  "censored": p["censored"], "phat": p["phat"], "u_solver": p["u_solver"],
                                  "z": p["z"], "binom_p": p["binom_p"], "in_chi2": p["in_chi2"],
                                  "wilson_lo": p["wilson_lo"], "wilson_hi": p["wilson_hi"],
                                  "seed_spawn_key": "-".join(map(str, p["seed"]["spawn_key"]))})
        if "dp" in res:
            d = res["dp"]
            dp_rows.append({"point": pt["id"], "role": pt.get("role", ""), "N": pt["N"], "nu": pt["nu"],
                            **{k: (v if not isinstance(v, list) else f"{v[0]!r};{v[1]!r}")
                               for k, v in d.items()}})
    run.write_csv("mc_cells.csv", cell_rows)
    run.write_csv("mc_models.csv", model_rows)
    if dp_rows:
        run.write_csv("mc_dp.csv", dp_rows)
    zs = np.array([r["z"] for r in cell_rows if r["in_chi2"]])
    chi2 = float(np.sum(zs ** 2))
    dof = int(zs.size)
    summary = {
        "n_points": len(results),
        "n_cells": len(cell_rows),
        "chi2_cells": dof,
        "chi2": chi2,
        "chi2_pvalue": float(stats.chi2.sf(chi2, dof)) if dof else float("nan"),
        "max_abs_z_cell": float(np.max(np.abs([r["z"] for r in cell_rows]))),
        "flagged_cells_abs_z_gt_3.5": [(r["point"], r["model"], r["phase"], r["z"])
                                       for r in cell_rows if abs(r["z"]) > FLAG_Z],
        "min_binom_p": float(np.nanmin([r["binom_p"] for r in cell_rows])),
        "total_censored": int(sum(r["censored"] for r in cell_rows)),
        "incomplete_points": [res["point"]["id"] for res in results if not res["complete"]],
        "wall_seconds": time.perf_counter() - t0,
        "dp_checks": [(r["point"], r["nu"], r["dp_hat"], r["dp_solver"], r["z_dp"], r["dp_hat_over_se"])
                      for r in dp_rows],
    }
    return summary
