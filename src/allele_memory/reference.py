"""Independent reference implementations used ONLY for validation.

`dense_system` assembles the transient generator with explicit Python loops
over states and events, written separately from generator.py (no shared
indexing helpers), so that indexing or boundary mistakes in the vectorized
sparse assembly show up as a mismatch. `n2_closed_form` gives the exact
phase-conditioned N = 2 solution for any directed-cycle environment.
"""
from __future__ import annotations

import math

import numpy as np


def _rates(i, N, s):
    r = math.exp(s)
    den = i * r + (N - i)
    return i * r * (N - i) / den, i * (N - i) / den


def dense_system(N, s_plus, s_minus, k, nu):
    """Loop-assembled dense (Q_T, b_fix) for the 2k-phase cycle with advance rate k*nu."""
    m = 2 * k
    c = k * nu
    states = [(i, a) for i in range(1, N) for a in range(m)]
    index = {st: n for n, st in enumerate(states)}
    Q = np.zeros((len(states), len(states)))
    bfix = np.zeros(len(states))
    for (i, a), row in index.items():
        s = s_plus if a < k else s_minus
        b, d = _rates(i, N, s)
        # mutant gain
        if (i + 1, a) in index:
            Q[row, index[(i + 1, a)]] += b
        else:  # i + 1 == N: absorbed by fixation
            bfix[row] += b
        # mutant loss (to i = 0 is absorbed by extinction: no column, no RHS)
        if (i - 1, a) in index:
            Q[row, index[(i - 1, a)]] += d
        # environment advance
        Q[row, index[(i, (a + 1) % m)]] += c
        Q[row, row] -= b + d + c
    return Q, bfix


def dense_solve(N, s_plus, s_minus, k, nu):
    """Dense LAPACK solve of the loop-assembled system; returns u with shape (N+1, 2k)."""
    Q, bfix = dense_system(N, s_plus, s_minus, k, nu)
    x = np.linalg.solve(Q, -bfix)
    m = 2 * k
    return np.vstack([np.zeros(m), x.reshape(N - 1, m), np.ones(m)])


def n2_closed_form(s_plus, s_minus, k, nu):
    """Exact u(1, a) at N = 2 for the 2k-phase cycle.

    At N = 2, i = 1: b + d = 1 in every sign, B_E = b_E(1) = e^{s_E}/(1+e^{s_E}).
    u_a (1 + c) = B_{E(a)} + c u_{a+1}  =>
    u_a = sum_{j=0}^{m-1} q^j B_{E(a+j)} / [(1+c)(1-q^m)],  q = c/(1+c).
    """
    m = 2 * k
    c = k * nu
    B = [math.exp(s) / (1 + math.exp(s)) for s in ([s_plus] * k + [s_minus] * k)]
    q = c / (1 + c)
    return np.array([sum(q ** j * B[(a + j) % m] for j in range(m)) / ((1 + c) * (1 - q ** m))
                     for a in range(m)])
