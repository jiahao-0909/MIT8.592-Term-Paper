"""Transient block of the joint (mutant count, phase) generator.

Row-generator convention: row = starting state. Transient states are (i, a) with
i = 1..N-1 and phase a = 0..m-1, flattened as k = (i-1)*m + a.

    Q_T[k, k]            = -(b + d + c)   (keeps escape rates to BOTH boundaries)
    Q_T[k, (i+1, a)]     = b              (omitted when i = N-1: goes to i = N)
    Q_T[k, (i-1, a)]     = d              (omitted when i = 1:   goes to i = 0)
    Q_T[k, (i, a+1)]     = c
    b_fix[k]             = b_{E(a)}(N-1) if i = N-1 else 0

The fixation probabilities on transient states solve Q_T u = -b_fix
(here "T" means transient, not transpose).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .environment import Environment
from .rates import birth_death_rates


def state_index(i, a, m: int):
    """Flat index of transient state (i, a); i in 1..N-1, a in 0..m-1."""
    return (np.asarray(i) - 1) * m + np.asarray(a)


def transient_states(N: int, env: Environment):
    """Arrays (i, a) of all transient states in flat-index order."""
    i = np.repeat(np.arange(1, N), env.m)
    a = np.tile(np.arange(env.m), N - 1)
    return i, a


def build_system(N: int, s_plus: float, s_minus: float, env: Environment):
    """Return (Q_T as CSC sparse matrix, b_fix vector) for population size N >= 2."""
    if N < 2:
        raise ValueError("N must be >= 2")
    m, c = env.m, env.rate
    i, a = transient_states(N, env)
    s = np.where(env.signs[a] > 0, s_plus, s_minus)
    b, d = birth_death_rates(i, N, s)
    k = state_index(i, a, m)

    up = i < N - 1
    down = i > 1
    rows = np.concatenate([k, k[up], k[down], k])
    cols = np.concatenate([k, k[up] + m, k[down] - m, state_index(i, env.next_phase(a), m)])
    vals = np.concatenate([-(b + d + c), b[up], d[down], np.full(k.size, c)])
    n = m * (N - 1)
    Q = sp.csc_matrix((vals, (rows, cols)), shape=(n, n))
    b_fix = np.where(i == N - 1, b, 0.0)
    return Q, b_fix
