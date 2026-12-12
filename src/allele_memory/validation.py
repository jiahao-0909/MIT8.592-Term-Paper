"""Validation suite for the backward-equation solver.

Each check returns records {check, case, measured, tolerance, passed, ...}.
The pytest suite asserts these checks on small parameter sets; the `validate`
CLI runs them on the full validation config and saves the measured numbers.

Componentwise comparisons allow 4 eps |exact| for rounding in the reference
value itself, in addition to the solver's error bound.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

from .environment import make_environment
from .generator import build_system, state_index
from .rates import birth_death_rates, fast_limit_profile, p_fast, p_slow, phi
from .reference import dense_system, n2_closed_form
from .solver import EPS, solve

STAGES = {"exp": 1, "erl2": 2}


def _rec(check, case, measured, tolerance, passed, **extra):
    r = {"check": check, "case": case, "measured": float(measured),
         "tolerance": tolerance if isinstance(tolerance, str) else float(tolerance),
         "passed": bool(passed)}
    r.update(extra)
    return r


def _within_bound(err, bound, exact):
    """Componentwise err <= bound + 4 eps |exact|; returns (ok, max ratio err/allowed)."""
    allowed = bound + 4 * EPS * np.abs(exact) + 1e-300
    return bool(np.all(err <= allowed)), float(np.max(err / allowed))


# --------------------------------------------------------------------------- analytic
def check_neutral(Ns, nus, models, tol=1e-11):
    out = []
    for model in models:
        for N in Ns:
            for nu in nus:
                sol = solve(N, 0.0, 0.0, nu, model)
                exact = (np.arange(N + 1) / N)[:, None] * np.ones(sol.env.m)
                err = np.abs(sol.u - exact)
                ok_b, ratio = _within_bound(err, sol.err_bound, exact)
                out.append(_rec("neutral u=i/N", f"{model} N={N} nu={nu:g}", err.max(), tol,
                                err.max() <= tol and ok_b and sol.range_ok,
                                max_bound=float(sol.err_bound.max()), err_over_allowed=ratio))
    return out


def check_constant(Ns, nus, svals, models, tol=1e-11):
    out = []
    for s in svals:
        for N in Ns:
            exact1 = phi(np.arange(N + 1), N, s)
            for nu in nus:
                p = {}
                for model in models:
                    sol = solve(N, s, s, nu, model)
                    exact = exact1[:, None] * np.ones(sol.env.m)
                    err = np.abs(sol.u - exact)
                    ok_b, ratio = _within_bound(err, sol.err_bound, exact)
                    out.append(_rec("constant selection u=phi_i(s)",
                                    f"{model} N={N} s={s:g} nu={nu:g}", err.max(), tol,
                                    err.max() <= tol and ok_b and sol.range_ok,
                                    max_bound=float(sol.err_bound.max()), err_over_allowed=ratio))
                    p[model] = (sol.p_stat, sol.p_stat_bound)
                if "exp" in p and "erl2" in p:
                    dp = abs(p["erl2"][0] - p["exp"][0])
                    bnd = p["erl2"][1] + p["exp"][1]
                    out.append(_rec("constant selection Delta p = 0", f"N={N} s={s:g} nu={nu:g}",
                                    dp, "<= bound", dp <= bnd + 1e-300, bound=bnd))
    return out


def check_n2(spairs, nus, models, tol=1e-13):
    out = []
    for s in sorted({x for pair in spairs for x in pair} | {0.0, 2.0, -3.0}):
        b, d = birth_death_rates(1, 2, s)
        out.append(_rec("N=2 production rates b+d=1", f"s={s:g}", abs(b + d - 1), 4 * EPS,
                        abs(b + d - 1) <= 4 * EPS))
    for model in models:
        k = STAGES[model]
        for sp_, sm_ in spairs:
            for nu in nus:
                sol = solve(2, sp_, sm_, nu, model)
                cf = n2_closed_form(sp_, sm_, k, nu)
                err = np.abs(sol.u1 - cf).max()
                Bp, Bm = math.exp(sp_) / (1 + math.exp(sp_)), math.exp(sm_) / (1 + math.exp(sm_))
                err_stat = abs(sol.p_stat - 0.5 * (Bp + Bm))
                out.append(_rec("N=2 phase-conditioned closed form",
                                f"{model} s=({sp_:g},{sm_:g}) nu={nu:g}", err, tol, err <= tol))
                out.append(_rec("N=2 stationary (B+ + B-)/2 (environment-insensitive)",
                                f"{model} s=({sp_:g},{sm_:g}) nu={nu:g}", err_stat, tol,
                                err_stat <= tol))
    return out


# --------------------------------------------------------------------------- structure
def check_structure(Ns, models, spairs, nus, tol=1e-14):
    out = []
    for model in models:
        k = STAGES[model]
        for N in Ns:
            for sp_, sm_ in spairs:
                for nu in nus:
                    env = make_environment(model, nu)
                    Q, bfix = build_system(N, sp_, sm_, env)
                    Qd, bd = dense_system(N, sp_, sm_, k, nu)
                    case = f"{model} N={N} s=({sp_:g},{sm_:g}) nu={nu:g}"
                    Qa = Q.toarray()
                    size_ok = Qa.shape == (2 * k * (N - 1),) * 2
                    scale = max(np.abs(Qd).max(), 1e-300)
                    dQ = np.abs(Qa - Qd).max() / scale
                    db = np.abs(bfix - bd).max() / max(np.abs(bd).max(), 1e-300)
                    off = Qa - np.diag(np.diag(Qa))
                    out.append(_rec("sparse Q_T == loop-assembled dense Q_T (rel)", case,
                                    max(dQ, db), tol, size_ok and dQ <= tol and db <= tol,
                                    shape=list(Qa.shape)))
                    out.append(_rec("off-diagonal entries >= 0", case, -min(off.min(), 0.0), 0.0,
                                    off.min() >= 0))
                    # row sums: 0 inside; -d(1) at i=1; -b(N-1) at i=N-1; -(b+d) if N=2
                    m = env.m
                    rs = Qa.sum(axis=1)
                    expect = np.zeros_like(rs)
                    for i in range(1, N):
                        for a in range(m):
                            s = sp_ if env.signs[a] > 0 else sm_
                            b, d = birth_death_rates(i, N, s)
                            idx = state_index(i, a, m)
                            expect[idx] = -(d if i == 1 else 0.0) - (b if i == N - 1 else 0.0)
                    err = np.abs(rs - expect).max() / scale
                    out.append(_rec("row sums = -(absorption rates)", case, err, 1e-14, err <= 1e-14))
    return out


def check_environment_objects(models, nus, s_plus=0.3, s_minus=-0.2, N=10, i=5, tol=1e-12):
    """Check A: environment structure read back from the ASSEMBLED solver matrix."""
    out = []
    for model in models:
        for nu in nus:
            env = make_environment(model, nu)
            m = env.m
            Q, _ = build_system(N, s_plus, s_minus, env)
            Q = Q.toarray()
            rows = [state_index(i, a, m) for a in range(m)]
            block = Q[np.ix_(rows, rows)]
            G = block - np.diag(np.diag(block))
            G = G - np.diag(G.sum(axis=1))
            # sign pattern from the gain/loss rate ratio log(b/d) = s_E(a)
            logratio = np.array([math.log(Q[rows[a], state_index(i + 1, a, m)] /
                                          Q[rows[a], state_index(i - 1, a, m)]) for a in range(m)])
            sign = np.where(np.abs(logratio - s_plus) < 1e-12, 1,
                            np.where(np.abs(logratio - s_minus) < 1e-12, -1, 0))
            case = f"{model} nu={nu:g}"
            out.append(_rec("sign pattern from matrix == env.signs", case,
                            int(np.any(sign != env.signs)), 0, np.array_equal(sign, env.signs),
                            pattern=sign.tolist()))
            k = m // 2
            # per-phase mean time to leave the current sign: (k - j)/(k nu)
            t_exit = np.zeros(m)
            var_fresh = {}
            for E in (1, -1):
                S = np.where(sign == E)[0]
                GS = G[np.ix_(S, S)]
                t = np.linalg.solve(-GS, np.ones(len(S)))
                t_exit[S] = t
                # entry phase of this sign: receives flow from the other sign
                other = np.where(sign != E)[0]
                entry = [a for a in S if np.any(G[other, a] > 0)]
                alpha = np.zeros(len(S))
                alpha[list(S).index(entry[0])] = 1.0
                mean = alpha @ t
                second = 2 * alpha @ np.linalg.solve(-GS, t)
                var_fresh[E] = (mean, second - mean ** 2)
            expect_exit = np.array([(k - (a % k)) / (k * nu) for a in range(m)])
            err = np.abs(t_exit - expect_exit).max() * nu
            out.append(_rec("per-phase mean time to leave sign (x nu)", case, err, tol, err <= tol,
                            values_times_nu=(t_exit * nu).tolist()))
            for E, (mean, var) in var_fresh.items():
                e1 = abs(mean * nu - 1)
                e2 = abs(var * nu ** 2 - 1.0 / k)
                out.append(_rec(f"fresh episode mean=1/nu, var=1/(k nu^2), sign {E:+d}", case,
                                max(e1, e2), tol, max(e1, e2) <= tol,
                                mean_times_nu=mean * nu, var_times_nu2=var * nu ** 2))
            ns = sla.null_space(G.T)[:, 0]
            pi = ns / ns.sum()
            e_pi = np.abs(pi - 1.0 / m).max()
            e_occ = abs(pi[sign == 1].sum() - 0.5)
            out.append(_rec("stationary phases uniform, sign occupancy 1/2", case,
                            max(e_pi, e_occ), tol, max(e_pi, e_occ) <= tol))
            # sign autocorrelation C(t) = sum_a pi_a xi_a [exp(G t) xi]_a
            xi = sign.astype(float)
            for tn, label in ((math.pi, "pi/nu"), (0.5 * math.pi, "pi/(2nu)"), (0.21, "0.21/nu")):
                t = tn / nu
                C = float(pi @ (xi * (sla.expm(G * t) @ xi)))
                Cexp = math.exp(-2 * nu * t)
                Cth = Cexp if k == 1 else Cexp * math.cos(2 * nu * t)
                out.append(_rec(f"C(t) at t={label} matches closed form", case, abs(C - Cth), tol,
                                abs(C - Cth) <= tol, C=C, C_exp_formula=Cexp))
    return out


def check_symmetries(Ns, nus, models, s_plus=0.3, s_minus=-0.2):
    out = []
    for model in models:
        for N in Ns:
            for nu in nus:
                a = solve(N, s_plus, s_minus, nu, model)
                case = f"{model} N={N} nu={nu:g}"
                # mutant <-> resident: u_{i,a}(s) = 1 - u_{N-i,a}(-s)
                b = solve(N, -s_plus, -s_minus, nu, model)
                target = 1 - b.u[::-1]
                err = np.abs(a.u - target)
                ok, ratio = _within_bound(err, a.err_bound + b.err_bound[::-1], target)
                out.append(_rec("mutant<->resident relabeling", case, err.max(), "<= bounds", ok,
                                err_over_allowed=ratio))
                # sign swap with half-cycle phase shift
                c = solve(N, s_minus, s_plus, nu, model)
                h = a.env.m // 2
                target = np.roll(c.u, -h, axis=1)
                err = np.abs(a.u - target)
                ok, ratio = _within_bound(err, a.err_bound + np.roll(c.err_bound, -h, axis=1), target)
                out.append(_rec("sign swap + half-cycle shift", case, err.max(), "<= bounds", ok,
                                err_over_allowed=ratio))
                # monotone in i at fixed phase
                du = np.diff(a.u, axis=0)
                slack = a.err_bound[:-1] + a.err_bound[1:]
                worst = float(np.max(-du - slack))
                out.append(_rec("u nondecreasing in i", case, max(worst, 0.0), 0.0, worst <= 0))
    return out


# --------------------------------------------------------------------------- limits
def _slope(x, y):
    x, y = np.log10(np.asarray(x)), np.log10(np.asarray(y))
    return float(np.polyfit(x, y, 1)[0])


def check_limits(Ns, nus_slow, nus_fast, models, s_plus, s_minus, fit_slow_max=1e-4,
                 slope_tol=0.2, dp_slope_tol=0.2):
    """Slow/fast convergence of p and Delta p; returns (records, convergence rows)."""
    out, rows = [], []
    for N in Ns:
        ps, pf = p_slow(N, s_plus, s_minus), p_fast(N, s_plus, s_minus)
        w1 = fast_limit_profile(N, s_plus, s_minus)[1]
        phi1 = {1: float(phi(1, N, s_plus)), -1: float(phi(1, N, s_minus))}
        sols = {(model, nu): solve(N, s_plus, s_minus, nu, model)
                for model in models for nu in list(nus_slow) + list(nus_fast)}
        for model in models:
            for regime, nus, lim in (("slow", nus_slow, ps), ("fast", nus_fast, pf)):
                devs, pdevs, bnds = [], [], []
                for nu in nus:
                    sol = sols[(model, nu)]
                    if regime == "slow":
                        ph = np.array([phi1[e] for e in sol.env.signs])
                    else:
                        ph = np.full(sol.env.m, w1)
                    dev = abs(sol.p_stat - lim)
                    pdev = float(np.abs(sol.u1 - ph).max())
                    devs.append(dev)
                    pdevs.append(pdev)
                    bnds.append(sol.p_stat_bound)
                    rows.append({"N": N, "model": model, "regime": regime, "nu": nu,
                                 "p_stat": sol.p_stat, "limit": lim, "abs_dev": dev,
                                 "phase_max_dev": pdev, "p_bound": sol.p_stat_bound})
                devs, pdevs, bnds = map(np.array, (devs, pdevs, bnds))
                nus = np.array(nus)
                if regime == "slow":
                    sel = nus <= fit_slow_max
                    expect = 1.0
                else:
                    sel = devs > 10 * bnds
                    expect = -1.0
                if sel.sum() >= 3:
                    sl, slp = _slope(nus[sel], devs[sel]), _slope(nus[sel], pdevs[sel])
                    ok = abs(sl - expect) <= slope_tol and abs(slp - expect) <= slope_tol
                else:
                    sl = slp = float("nan")
                    ok = False
                out.append(_rec(f"{regime} limit convergence slope (p_stat and phase-conditioned)",
                                f"{model} N={N}", sl, f"{expect:+.0f}+-{slope_tol}", ok,
                                phase_slope=slp, n_fit=int(sel.sum()),
                                dev_at_extreme=float(devs[np.argmin(nus) if regime == 'slow' else np.argmax(nus)])))
        if "exp" in models and "erl2" in models:
            for regime, nus, expect in (("slow", nus_slow, 2.0), ("fast", nus_fast, -1.0)):
                dps, bnds = [], []
                for nu in nus:
                    e, E = sols[("exp", nu)], sols[("erl2", nu)]
                    dps.append(abs(E.p_stat - e.p_stat))
                    bnds.append(e.p_stat_bound + E.p_stat_bound)
                    rows.append({"N": N, "model": "dp", "regime": regime, "nu": nu,
                                 "p_stat": E.p_stat - e.p_stat, "limit": 0.0, "abs_dev": dps[-1],
                                 "phase_max_dev": float("nan"), "p_bound": bnds[-1]})
                dps, bnds, nus = map(np.array, (dps, bnds, nus))
                sel = dps > 10 * bnds
                if regime == "slow":
                    sel &= nus <= fit_slow_max
                if sel.sum() >= 3:
                    sl = _slope(nus[sel], dps[sel])
                    ok = abs(sl - expect) <= dp_slope_tol
                else:
                    sl, ok = float("nan"), False
                out.append(_rec(f"Delta p {regime}-end order", f"N={N}", sl,
                                f"{expect:+.0f}+-{dp_slope_tol}", ok, n_fit=int(sel.sum())))
    return out, rows


# --------------------------------------------------------------------------- error bound
def check_bound_vs_mpmath(Ns, nus, models, s_plus=0.3, s_minus=-0.2, dps=50):
    """Validate the componentwise error bound against a high-precision solve."""
    import mpmath as mp
    out = []
    with mp.workdps(dps):
        for model in models:
            k = STAGES[model]
            m = 2 * k
            for N in Ns:
                for nu in nus:
                    c = mp.mpf(k) * mp.mpf(nu)
                    n = m * (N - 1)
                    A = mp.zeros(n, n)
                    rhs = mp.zeros(n, 1)
                    for i in range(1, N):
                        for a in range(m):
                            s = mp.mpf(s_plus) if a < k else mp.mpf(s_minus)
                            r = mp.e ** s
                            den = i * r + (N - i)
                            b, d = i * r * (N - i) / den, i * (N - i) / den
                            row = (i - 1) * m + a
                            A[row, row] = -(b + d + c)
                            if i < N - 1:
                                A[row, row + m] = b
                            else:
                                rhs[row] = -b
                            if i > 1:
                                A[row, row - m] = d
                            A[row, (i - 1) * m + (a + 1) % m] += c
                    x = mp.lu_solve(A, rhs)
                    exact = np.array([float(v) for v in x]).reshape(N - 1, m)
                    sol = solve(N, s_plus, s_minus, nu, model)
                    err = np.abs(sol.u[1:N] - exact)
                    bound = sol.err_bound[1:N]
                    ok = bool(np.all(err <= bound + 1e-300))
                    ratio = float(np.max(bound) / max(np.max(err), 1e-300))
                    out.append(_rec("float error <= componentwise bound (mpmath 50 digits)",
                                    f"{model} N={N} nu={nu:g}", err.max(), "<= bound", ok,
                                    max_bound=float(bound.max()), bound_over_error=ratio))
    return out


# --------------------------------------------------------------------------- rates
def check_rates_and_benchmarks(phi_svals, phi_Ns, pfast_Ns, s_plus, s_minus):
    import mpmath as mp
    out = []
    for N in (2, 7, 100):
        for s in (0.3, -0.2, 0.0):
            b, d = birth_death_rates(np.array([0, N]), N, s)
            out.append(_rec("b, d vanish at i=0, N", f"N={N} s={s:g}", np.abs(np.r_[b, d]).max(),
                            0.0, np.all(np.r_[b, d] == 0)))
            i = np.arange(1, N)
            b, d = birth_death_rates(i, N, s)
            e = np.abs(b / d - math.exp(s)).max() / math.exp(s)
            out.append(_rec("b/d = e^s (rel)", f"N={N} s={s:g}", e, 4 * EPS, e <= 4 * EPS))
    with mp.workdps(60):
        for s in phi_svals:
            for N in phi_Ns:
                ii = np.unique(np.r_[1, 2, N // 2, N - 1, N]).astype(int)
                val = phi(ii, N, s)
                ref = np.array([float((1 - mp.e ** (-mp.mpf(s) * int(i))) /
                                      (1 - mp.e ** (-mp.mpf(s) * N))) if s != 0 else int(i) / N
                                for i in ii])
                fin = bool(np.all(np.isfinite(val)))
                big = ref > 1e-290
                rel = float(np.max(np.abs(val[big] - ref[big]) / ref[big])) if big.any() else 0.0
                out.append(_rec("phi_i(s) vs mpmath (rel)", f"s={s:g} N={N}", rel, 1e-12,
                                fin and rel <= 1e-12))
        for N in pfast_Ns:
            sp_, sm_ = mp.mpf(s_plus), mp.mpf(s_minus)
            tot, prod = mp.mpf(1), mp.mpf(1)
            for j in range(1, N):
                def bd(s):
                    r = mp.e ** s
                    den = j * r + (N - j)
                    return j * r * (N - j) / den, j * (N - j) / den
                (bp, dp_), (bm, dm) = bd(sp_), bd(sm_)
                prod *= (dp_ + dm) / (bp + bm)
                tot += prod
            ref = float(1 / tot)
            rel = abs(p_fast(N, s_plus, s_minus) - ref) / ref
            out.append(_rec("p_fast vs mpmath (rel)", f"N={N}", rel, 1e-12, rel <= 1e-12))
    # correction 4: symmetric s: N p_fast = 1 at N=2, > 1 for N >= 3; rho_j rho_{N-j} = 1
    for s in (0.05, 0.25, 1.0):
        v2 = 2 * p_fast(2, s, -s)
        out.append(_rec("symmetric s: N p_fast = 1 at N=2", f"s={s:g}", abs(v2 - 1), 4 * EPS,
                        abs(v2 - 1) <= 4 * EPS))
        vals = np.array([N * p_fast(N, s, -s) for N in range(3, 41)])
        out.append(_rec("symmetric s: N p_fast > 1 for N=3..40", f"s={s:g}", float(vals.min() - 1),
                        "> 0", bool(np.all(vals > 1)), min_N_pfast=float(vals.min()),
                        N100_pfast=100 * p_fast(100, s, -s)))
        N = 50
        j = np.arange(1, N)
        bp, dp_ = birth_death_rates(j, N, s)
        bm, dm = birth_death_rates(j, N, -s)
        rho = (dp_ + dm) / (bp + bm)
        e = np.abs(rho * rho[::-1] - 1).max()
        out.append(_rec("symmetric s: rho_j rho_{N-j} = 1", f"s={s:g} N=50", e, 1e-14, e <= 1e-14))
    return out
