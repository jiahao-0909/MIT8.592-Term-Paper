"""Environmental phase processes.

The environment is a directed cycle of m = 2k phases. Phases 0..k-1 carry the
favorable sign (+) and phases k..2k-1 carry the unfavorable sign (-). Every
phase advances to the next one at the same rate c = k * nu, so a sign episode
is a sum of k independent Exp(k nu) stages:

* k = 1: exponential residence times (phases "+", "-"), c = nu;
* k = 2: Erlang-2 residence times (phases "+1", "+2", "-1", "-2"), c = 2 nu.

In both cases the mean sign-episode duration is 1/nu, each sign occupies half
of the stationary time, and the stationary phase distribution is uniform.
The environment evolves independently of the mutant count.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Short model names used in configs, tables and the CLI.
MODEL_STAGES = {"exp": 1, "erl2": 2}
MODEL_LABELS = {"exp": "exponential", "erl2": "Erlang-2"}


@dataclass(frozen=True)
class Environment:
    """Directed-cycle environment with k phases per sign and switching parameter nu."""

    k: int
    nu: float

    def __post_init__(self):
        if self.k < 1:
            raise ValueError("k must be >= 1")
        if not (self.nu > 0 and np.isfinite(self.nu)):
            raise ValueError("nu must be positive and finite")

    @property
    def m(self) -> int:
        """Number of phases."""
        return 2 * self.k

    @property
    def rate(self) -> float:
        """Rate c of every phase advance a -> a+1 (mod m)."""
        return self.k * self.nu

    @property
    def signs(self) -> np.ndarray:
        """Sign of each phase: +1 for phases 0..k-1, -1 for phases k..2k-1."""
        return np.array([1] * self.k + [-1] * self.k, dtype=int)

    @property
    def labels(self) -> list[str]:
        if self.k == 1:
            return ["+", "-"]
        return [f"+{j + 1}" for j in range(self.k)] + [f"-{j + 1}" for j in range(self.k)]

    def next_phase(self, a):
        return (np.asarray(a) + 1) % self.m

    @property
    def stationary_weights(self) -> np.ndarray:
        """Stationary phase distribution (uniform for a directed cycle with equal rates)."""
        return np.full(self.m, 1.0 / self.m)

    @property
    def fresh_weights(self) -> np.ndarray:
        """Introduction at the start of a fresh episode, with sign weights 1/2 each."""
        w = np.zeros(self.m)
        w[0] = 0.5
        w[self.k] = 0.5
        return w

    def generator(self) -> np.ndarray:
        """Dense m x m environment generator G (row = current phase)."""
        m, c = self.m, self.rate
        G = np.zeros((m, m))
        for a in range(m):
            G[a, a] = -c
            G[a, (a + 1) % m] += c
        return G


def make_environment(model: str, nu: float) -> Environment:
    """Build the environment for a short model name ('exp' or 'erl2') or 'erlK'."""
    if model in MODEL_STAGES:
        return Environment(MODEL_STAGES[model], float(nu))
    if model.startswith("erl") and model[3:].isdigit():
        return Environment(int(model[3:]), float(nu))
    raise ValueError(f"unknown model {model!r}; use 'exp', 'erl2' or 'erlK'")
