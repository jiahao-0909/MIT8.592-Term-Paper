"""Direct stochastic simulation (Gillespie) of the Moran population in a switching environment.

This module is deliberately independent of the solver: it imports nothing from
environment.py, rates.py, generator.py or solver.py. The count-changing rates
are recomputed here from the microscopic Moran rule (reproducer chosen with
probability proportional to fitness, dying individual chosen uniformly among
all N, N attempts per generation), and the environment is a directed cycle of
2k phases (phases 0..k-1 have sign +, phases k..2k-1 sign -), each advancing at
rate k*nu.

Trajectories are advanced in lockstep with NumPy: in each iteration every
still-active trajectory executes exactly one event of its own Gillespie
process, so trajectories remain statistically independent.

mode = "rates":    events with rates b, d (thinned: null attempts removed) and c.
mode = "attempts": every Moran attempt is simulated, including null attempts, at
                   total rate N + c; this checks the rate derivation and the
                   "N attempts per generation" time unit.

A trajectory that reaches max_events without absorption is CENSORED: it is
counted separately and never as an extinction.
"""
from __future__ import annotations

import numpy as np


def simulate_from_phase(N, s_plus, s_minus, nu, k, phase0, n, rng, mode="rates",
                        max_events=10_000_000):
    """Simulate n trajectories started at i = 1 in phase `phase0`.

    Returns a dict with counts of fixations, extinctions and censored trajectories,
    total events, and mean absorption times (generations) for fixed/extinct paths.
    """
    if mode not in ("rates", "attempts"):
        raise ValueError("mode must be 'rates' or 'attempts'")
    m = 2 * k
    c = k * nu
    r_plus, r_minus = np.exp(s_plus), np.exp(s_minus)
    i = np.ones(n, dtype=np.int64)
    a = np.full(n, int(phase0), dtype=np.int64)
    t = np.zeros(n)
    ev = np.zeros(n, dtype=np.int64)
    active = np.arange(n)
    while active.size:
        ia = i[active]
        aa = a[active]
        r = np.where(aa < k, r_plus, r_minus)
        p_rep_mut = ia * r / (ia * r + (N - ia))   # reproducer is a mutant
        p_die_mut = ia / N                         # dying individual is a mutant
        size = active.size
        if mode == "rates":
            b = N * p_rep_mut * (1.0 - p_die_mut)  # mutant reproduces, resident dies
            d = N * (1.0 - p_rep_mut) * p_die_mut  # resident reproduces, mutant dies
            R = b + d + c
            U = rng.random(size) * R
            up = U < b
            down = (~up) & (U < b + d)
            env = ~(up | down)
        else:
            R = np.full(size, N + c)
            U = rng.random(size) * R
            attempt = U < N
            rep_mut = rng.random(size) < p_rep_mut
            die_mut = rng.random(size) < p_die_mut
            up = attempt & rep_mut & ~die_mut
            down = attempt & ~rep_mut & die_mut
            env = ~attempt
        t[active] += rng.exponential(1.0, size) / R
        i[active] = ia + up.astype(np.int64) - down.astype(np.int64)
        a[active] = np.where(env, (aa + 1) % m, aa)
        ev[active] += 1
        ia = i[active]
        keep = (ia > 0) & (ia < N) & (ev[active] < max_events)
        active = active[keep]
    fixed = i == N
    extinct = i == 0
    censored = ~(fixed | extinct)
    return {
        "n": int(n),
        "fixed": int(fixed.sum()),
        "extinct": int(extinct.sum()),
        "censored": int(censored.sum()),
        "events_total": int(ev.sum()),
        "events_max": int(ev.max()) if n else 0,
        "mean_time_fixed": float(t[fixed].mean()) if fixed.any() else float("nan"),
        "mean_time_extinct": float(t[extinct].mean()) if extinct.any() else float("nan"),
    }


def wilson_interval(k, n, z=1.959963984540054):
    """Wilson score interval for a binomial proportion (valid for k = 0 or k = n)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(centre - half), float(centre + half))
