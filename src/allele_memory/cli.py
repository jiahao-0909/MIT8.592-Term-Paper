"""Command-line interface:  python -m allele_memory <command> [options]

Commands
  solve     solve one parameter point and print the result (no files written)
  sweep     run a parameter sweep from a TOML config into results/<run_id>/
  validate  run the validation suite from a TOML config into results/<run_id>/
  simulate  run Gillespie checks from a TOML config into results/<run_id>/
  plot      re-plot figures from saved results (never recomputes)
  status    list complete and unfinished runs
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from .runio import Run, complete_runs, load_toml, partial_runs


def cmd_solve(args):
    from .rates import p_fast, p_slow
    from .solver import solve
    models = ["exp", "erl2"] if args.model == "both" else [args.model]
    print(f"N={args.N}  s_plus={args.s_plus}  s_minus={args.s_minus}  nu={args.nu}  "
          f"(mean episode duration tau = 1/nu = {1 / args.nu:g} generations)")
    print(f"  limits: p_slow = {p_slow(args.N, args.s_plus, args.s_minus):.12f}   "
          f"p_fast = {p_fast(args.N, args.s_plus, args.s_minus):.12f}")
    res = {}
    for model in models:
        sol = solve(args.N, args.s_plus, args.s_minus, args.nu, model)
        res[model] = sol
        labels = sol.env.labels
        print(f"  [{model}] p_stat = {sol.p_stat:.12f} (bound {sol.p_stat_bound:.1e})   "
              f"p_fresh = {sol.p_fresh:.12f}")
        print("          u(1,a): " + "  ".join(f"{lab}: {v:.10f}" for lab, v in zip(labels, sol.u1)))
        print(f"          matrix size {sol.info['n']}x{sol.info['n']}, residual {sol.residual_inf:.1e}, "
              f"u in [0,1]: {sol.range_ok}, solve time {sol.solve_seconds * 1e3:.2f} ms")
    if len(res) == 2:
        dp = res["erl2"].p_stat - res["exp"].p_stat
        b = res["erl2"].p_stat_bound + res["exp"].p_stat_bound
        print(f"  Delta p = p_erl2 - p_exp = {dp:+.6e}  (error bound {b:.1e})")


def cmd_sweep(args):
    from .sweep import run_sweep
    cfg = load_toml(args.config)
    run = Run(cfg["name"], cfg, config_path=args.config, force_new=args.force_new, reason=args.reason)
    print(f"run {run.run_id}: writing to {run.dir}")
    t0 = time.perf_counter()
    summary = run_sweep(cfg, run)
    final = run.finalize(summary, time.perf_counter() - t0)
    print(json.dumps(summary, indent=2, default=str))
    print(f"COMPLETE: {final}")
    if not summary["all_range_ok"]:
        print("WARNING: some probabilities outside [0,1] tolerance; run marked complete but INVALID")
        sys.exit(2)


def cmd_validate(args):
    from . import validation as V
    cfg = load_toml(args.config)
    run = Run(cfg["name"], cfg, config_path=args.config, force_new=args.force_new, reason=args.reason)
    print(f"run {run.run_id}: writing to {run.dir}")
    t0 = time.perf_counter()
    m = cfg["models"]
    sp_, sm_ = cfg["main"]["s_plus"], cfg["main"]["s_minus"]
    records = []
    steps = [
        ("rates/benchmarks", lambda: V.check_rates_and_benchmarks(
            cfg["rates"]["phi_s"], cfg["rates"]["phi_N"], cfg["rates"]["pfast_N"], sp_, sm_)),
        ("neutral", lambda: V.check_neutral(cfg["neutral"]["N"], cfg["neutral"]["nu"], m)),
        ("constant", lambda: V.check_constant(cfg["constant"]["N"], cfg["constant"]["nu"],
                                              cfg["constant"]["s"], m)),
        ("N=2", lambda: V.check_n2([tuple(p) for p in cfg["n2"]["s_pairs"]], cfg["n2"]["nu"], m)),
        ("structure", lambda: V.check_structure(cfg["structure"]["N"], m,
                                                [tuple(p) for p in cfg["structure"]["s_pairs"]],
                                                cfg["structure"]["nu"])),
        ("environment", lambda: V.check_environment_objects(m, cfg["environment"]["nu"], sp_, sm_)),
        ("symmetries", lambda: V.check_symmetries(cfg["symmetry"]["N"], cfg["symmetry"]["nu"], m,
                                                  sp_, sm_)),
        ("bound-vs-mpmath", lambda: V.check_bound_vs_mpmath(cfg["bound"]["N"], cfg["bound"]["nu"],
                                                            m, sp_, sm_)),
    ]
    for label, fn in steps:
        t = time.perf_counter()
        recs = fn()
        records += recs
        nfail = sum(not r["passed"] for r in recs)
        print(f"  {label:18s} {len(recs):4d} checks, {nfail} failed  ({time.perf_counter() - t:.1f} s)")
    t = time.perf_counter()
    lim_recs, conv_rows = V.check_limits(cfg["limits"]["N"], cfg["limits"]["nu_slow"],
                                         cfg["limits"]["nu_fast"], m, sp_, sm_,
                                         fit_slow_max=cfg["limits"]["fit_slow_max"])
    records += lim_recs
    nfail = sum(not r["passed"] for r in lim_recs)
    print(f"  {'limits':18s} {len(lim_recs):4d} checks, {nfail} failed  ({time.perf_counter() - t:.1f} s)")
    run.write_json("validation.json", records)
    run.write_csv("validation_table.csv", [{k: r.get(k, "") for k in
                                            ("check", "case", "measured", "tolerance", "passed")}
                                           for r in records])
    run.write_csv("convergence.csv", conv_rows)
    failed = [r for r in records if not r["passed"]]
    summary = {"n_checks": len(records), "n_failed": len(failed), "all_passed": not failed,
               "failed": [(r["check"], r["case"], r["measured"]) for r in failed]}
    by_check = {}
    for r in records:
        d = by_check.setdefault(r["check"], {"n": 0, "n_failed": 0, "max_measured": 0.0})
        d["n"] += 1
        d["n_failed"] += (not r["passed"])
        if r["measured"] == r["measured"]:
            d["max_measured"] = max(d["max_measured"], abs(r["measured"]))
    summary["by_check"] = by_check
    final = run.finalize(summary, time.perf_counter() - t0)
    print(f"{len(records)} checks, {len(failed)} failed")
    for f in failed:
        print("  FAILED:", f)
    print(f"COMPLETE: {final}")
    if failed:
        sys.exit(1)


def cmd_simulate(args):
    from .mc import run_mc
    cfg = load_toml(args.config)
    run = Run(cfg["name"], cfg, config_path=args.config, force_new=args.force_new,
              reason=args.reason, resume_dir=args.resume)
    print(f"run {run.run_id}: writing to {run.dir}")
    t0 = time.perf_counter()
    summary = run_mc(cfg, run)
    if summary.get("incomplete_points"):
        print("Some points are INCOMPLETE (censored trajectories); run left as .partial_ for --resume")
        print(json.dumps(summary, indent=2, default=str))
        sys.exit(3)
    final = run.finalize(summary, time.perf_counter() - t0)
    print(json.dumps(summary, indent=2, default=str))
    print(f"COMPLETE: {final}")


def cmd_plot(args):
    from .plotting import make_figures
    make_figures(args.figure, args.manifest)


def cmd_status(args):
    from .runio import RESULTS_DIR
    sup_file = RESULTS_DIR / "SUPERSEDED.md"
    superseded = sup_file.read_text() if sup_file.exists() else ""
    runs = complete_runs()
    print(f"complete runs ({len(runs)}):")
    for r in runs:
        s = r.get("summary", {})
        flag = ""
        if "all_passed" in s:
            flag = "all checks passed" if s["all_passed"] else f"{s['n_failed']} CHECKS FAILED"
        elif "all_range_ok" in s:
            flag = "range ok" if s["all_range_ok"] else "RANGE VIOLATION"
        elif "chi2_pvalue" in s:
            flag = f"chi2 p={s['chi2_pvalue']:.2f}, censored={s['total_censored']}"
        if any(line.startswith(f"| {r['run_id']} |") for line in superseded.splitlines()):
            flag += "  (SUPERSEDED - see results/SUPERSEDED.md)"
        print(f"  {r['run_id']:55s} {flag}")
    parts = partial_runs()
    print(f"unfinished runs ({len(parts)}):" + ("" if parts else " none"))
    for p in parts:
        print(f"  {p.name}   (incomplete: do not use for figures; resume or delete after checking)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m allele_memory", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("solve", help="solve one point (prints only)")
    s.add_argument("--N", type=int, required=True, help="population size (integer >= 2)")
    s.add_argument("--s-plus", type=float, required=True, help="log relative fitness in + sign")
    s.add_argument("--s-minus", type=float, required=True, help="log relative fitness in - sign")
    s.add_argument("--nu", type=float, required=True,
                   help="switching parameter; mean sign-episode duration is 1/nu generations")
    s.add_argument("--model", choices=["exp", "erl2", "both"], default="both")
    s.set_defaults(fn=cmd_solve)

    for name, fn, hlp in (("sweep", cmd_sweep, "parameter sweep"),
                          ("validate", cmd_validate, "validation suite"),
                          ("simulate", cmd_simulate, "Gillespie checks")):
        q = sub.add_parser(name, help=hlp)
        q.add_argument("--config", required=True)
        q.add_argument("--force-new", action="store_true",
                       help="recompute even if an identical complete run exists")
        q.add_argument("--reason", default=None, help="why --force-new was needed (recorded)")
        if name == "simulate":
            q.add_argument("--resume", default=None, help="path of a results/.partial_<run_id> dir")
        q.set_defaults(fn=fn)

    q = sub.add_parser("plot", help="re-plot figures from saved results")
    q.add_argument("--figure", default="all",
                   choices=["fig1", "fig2", "fig3", "diagnostics", "all"])
    q.add_argument("--manifest", default="configs/figures.toml")
    q.set_defaults(fn=cmd_plot)

    q = sub.add_parser("status", help="list runs")
    q.set_defaults(fn=cmd_status)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except RuntimeError as exc:   # expected user-facing refusals (duplicate run, unfinished input)
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(4)
