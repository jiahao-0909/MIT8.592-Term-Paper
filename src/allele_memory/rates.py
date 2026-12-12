"""Moran count-changing rates and closed-form benchmarks.

Time is measured in generations, with N attempted Moran replacements per
generation. In environmental sign E the mutant has relative fitness exp(s_E):

    b_E(i) = i e^{s_E} (N - i) / (i e^{s_E} + N - i)   (rate i -> i+1)
    d_E(i) = i (N - i)         / (i e^{s_E} + N - i)   (rate i -> i-1)

These are rates (not per-attempt probabilities); null attempts are thinned out.
"""
from __future__ import annotations

import numpy as np


def birth_death_rates(i, N: int, s):
    """Return (b, d) for mutant count(s) i, population size N and log fitness s."""
    i = np.asarray(i, dtype=float)
    s = np.asarray(s, dtype=float)
    r = np.exp(s)
    den = i * r + (N - i)
    return i * r * (N - i) / den, i * (N - i) / den


def phi(i, N: int, s: float):
    """Constant-selection fixation probability phi_i(s) = (1-e^{-s i})/(1-e^{-s N}).

    Evaluated without cancellation (expm1) and without overflow: for s < 0 the
    expression is rewritten as e^{-|s|(N-i)} (1-e^{-|s| i})/(1-e^{-|s| N}).
    phi_i(0) = i/N.
    """
    i = np.asarray(i, dtype=float)
    s = float(s)
    if s == 0.0:
        return i / N
    if s > 0:
        return np.expm1(-s * i) / np.expm1(-s * N)
    a = -s
    return np.exp(-a * (N - i)) * np.expm1(-a * i) / np.expm1(-a * N)


def p_slow(N: int, s_plus: float, s_minus: float) -> float:
    """Slow-switching stationary-start limit [phi_1(s+) + phi_1(s-)]/2 (fixed finite N)."""
    return 0.5 * (float(phi(1, N, s_plus)) + float(phi(1, N, s_minus)))


def birth_death_fixation_profile(b, d) -> np.ndarray:
    """Fixation probabilities w_0..w_N of a 1D birth-death chain with absorbing ends.

    b[j-1], d[j-1] are the rates out of state j = 1..N-1. With rho_j = d_j/b_j and
    P_k = prod_{j<=k} rho_j (P_0 = 1), w_i = sum_{k<i} P_k / sum_{k<N} P_k.
    Products and sums are formed in log space to avoid overflow/underflow.
    """
    b = np.asarray(b, dtype=float)
    d = np.asarray(d, dtype=float)
    logP = np.concatenate([[0.0], np.cumsum(np.log(d) - np.log(b))])  # log P_0..P_{N-1}
    shift = logP.max()
    terms = np.exp(logP - shift)
    cum = np.concatenate([[0.0], np.cumsum(terms)])  # sum_{k<i} P_k (scaled), i = 0..N
    return cum / cum[-1]


def p_fast(N: int, s_plus: float, s_minus: float) -> float:
    """Fast-switching limit: fixation of one mutant with sign-averaged rates.

    bbar_j = [b_+(j) + b_-(j)]/2, dbar_j = [d_+(j) + d_-(j)]/2, and
    p_fast = [1 + sum_{k=1}^{N-1} prod_{j=1}^k dbar_j/bbar_j]^{-1}.
    (Averaging s first and using phi is generally NOT equivalent.)
    """
    j = np.arange(1, N)
    bp, dp = birth_death_rates(j, N, s_plus)
    bm, dm = birth_death_rates(j, N, s_minus)
    return float(birth_death_fixation_profile(0.5 * (bp + bm), 0.5 * (dp + dm))[1])


def fast_limit_profile(N: int, s_plus: float, s_minus: float) -> np.ndarray:
    """Phase-independent fast-limit profile w_0..w_N (u(i,a) -> w_i as nu -> infinity)."""
    j = np.arange(1, N)
    bp, dp = birth_death_rates(j, N, s_plus)
    bm, dm = birth_death_rates(j, N, s_minus)
    return birth_death_fixation_profile(0.5 * (bp + bm), 0.5 * (dp + dm))
