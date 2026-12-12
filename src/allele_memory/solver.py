"""Sparse solve of the backward equation with a componentwise forward-error bound.

We solve Q_T u = -b_fix by sparse LU (SuperLU via scipy.sparse.linalg.splu);
the matrix is never inverted explicitly.

Error bound. Because -Q_T is a nonsingular M-matrix, (-Q_T)^{-1} >= 0
elementwise. For a computed solution x with computed residual r = Q_T x + b_fix,

    |x - u| <= (-Q_T)^{-1} [ |r| + gamma (|Q_T| |x| + b_fix) ]

to first order, where the gamma term covers rounding in forming the residual
and the O(eps) relative errors of the stored rate entries. The bound costs one
extra solve with the same LU factorization. It is an estimate in floating point,
not a proof, and is validated against high-precision solves at small N.

The reported bound is multiplied by BOUND_SAFETY = 2 because the bound itself
is computed in floating point: in components whose exact value is far below
eps (e.g. u(1,-) ~ 1e-40 for strong deleterious selection at N = 300) the
first-order estimate was found to be tight to within ~1e-12 relative and could
be undershot by the rounding of its own computation (validation run
validation_20261128T223011Z_27b45f4e, documented in docs/validation.md).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from .environment import Environment, make_environment
from .generator import build_system

EPS = np.finfo(float).eps
GAMMA = 16 * EPS          # residual rounding (<= 4 nonzeros/row) + rate-entry rounding
BOUND_SAFETY = 2.0        # safeguard for rounding in the bound computation itself
RANGE_TOL = 1e-12         # documented floating tolerance for u in [0, 1]


@dataclass
class Solution:
    """Fixation probabilities u[i, a] for i = 0..N (boundaries included)."""

    model: str
    N: int
    s_plus: float
    s_minus: float
    nu: float
    env: Environment
    u: np.ndarray            # shape (N+1, m)
    err_bound: np.ndarray    # shape (N+1, m), zero on boundaries
    residual_inf: float
    solve_seconds: float
    info: dict = field(default_factory=dict)

    @property
    def u1(self) -> np.ndarray:
        return self.u[1]

    @property
    def p_stat(self) -> float:
        """Stationary introduction: sum_a pi_a u(1, a)."""
        return float(self.env.stationary_weights @ self.u[1])

    @property
    def p_stat_bound(self) -> float:
        return float(self.env.stationary_weights @ self.err_bound[1])

    @property
    def p_fresh(self) -> float:
        """Fresh-episode introduction with sign weights 1/2: [u(1,+1) + u(1,-1)]/2."""
        return float(self.env.fresh_weights @ self.u[1])

    @property
    def p_fresh_bound(self) -> float:
        return float(self.env.fresh_weights @ self.err_bound[1])

    @property
    def range_ok(self) -> bool:
        return bool(self.u.min() >= -RANGE_TOL and self.u.max() <= 1 + RANGE_TOL)


def solve(N: int, s_plus: float, s_minus: float, nu: float, model: str = "exp") -> Solution:
    """Solve the backward equation for one parameter point and model ('exp' or 'erl2')."""
    env = make_environment(model, nu)
    t0 = time.perf_counter()
    Q, b_fix = build_system(N, s_plus, s_minus, env)
    lu = spla.splu(Q)
    x = lu.solve(-b_fix)
    r = Q @ x + b_fix
    absQ = abs(Q)
    rhs = np.abs(r) + GAMMA * (absQ @ np.abs(x) + np.abs(b_fix))
    e = -lu.solve(rhs)            # (-Q)^{-1} rhs >= 0
    seconds = time.perf_counter() - t0
    m = env.m
    u = np.vstack([np.zeros(m), x.reshape(N - 1, m), np.ones(m)])
    eb = np.vstack([np.zeros(m), BOUND_SAFETY * np.abs(e).reshape(N - 1, m), np.zeros(m)])
    info = {"min_raw_bound": float(e.min()), "nnz": int(Q.nnz), "n": int(Q.shape[0])}
    return Solution(model, N, float(s_plus), float(s_minus), float(nu), env, u, eb,
                    float(np.abs(r).max()), seconds, info)
