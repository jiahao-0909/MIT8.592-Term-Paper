"""Gillespie simulator: independent statistical checks against closed forms (fixed seeds)."""
import ast
import inspect
import math

import numpy as np
import pytest

import allele_memory.simulate as simmod
from allele_memory.reference import n2_closed_form
from allele_memory.simulate import simulate_from_phase, wilson_interval


def _z(k, n, p):
    return (k / n - p) / math.sqrt(p * (1 - p) / n)


def test_simulator_imports_nothing_from_solver():
    tree = ast.parse(inspect.getsource(simmod))
    names = {a.name for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
             for a in node.names}
    mods = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert names <= {"annotations", "numpy"} and mods <= {"__future__", None}


@pytest.mark.parametrize("mode", ["rates", "attempts"])
@pytest.mark.parametrize("k", [1, 2])
def test_n2_phase_conditioned_against_closed_form(mode, k):
    """N = 2 is sensitive to the time unit (rates per generation) and to the phase cycle."""
    sp, sm, nu, n = 0.3, -0.2, 0.7, 40_000
    cf = n2_closed_form(sp, sm, k, nu)
    for a in range(2 * k):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(12345, spawn_key=(k, a))))
        r = simulate_from_phase(2, sp, sm, nu, k, a, n, rng, mode=mode)
        assert r["censored"] == 0 and r["fixed"] + r["extinct"] == n
        assert abs(_z(r["fixed"], n, cf[a])) < 4.0


@pytest.mark.parametrize("mode", ["rates", "attempts"])
def test_true_neutrality(mode):
    N, n = 10, 40_000
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(777)))
    r = simulate_from_phase(N, 0.0, 0.0, 0.3, 2, 1, n, rng, mode=mode)
    assert abs(_z(r["fixed"], n, 1 / N)) < 4.0


def test_reproducible_with_fixed_seed():
    def run():
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(2026, spawn_key=(1, 2, 3))))
        return simulate_from_phase(20, 0.3, -0.2, 0.1, 2, 0, 3000, rng)
    assert run() == run()


def test_censoring_is_never_counted_as_extinction():
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(5)))
    r = simulate_from_phase(50, 0.3, -0.2, 1.0, 1, 0, 2000, rng, max_events=3)
    assert r["censored"] > 0
    assert r["fixed"] + r["extinct"] + r["censored"] == 2000
    assert r["fixed"] == 0  # cannot reach N=50 in 3 events


def test_wilson_interval_edge_cases():
    lo, hi = wilson_interval(0, 100)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0 < hi < 0.05
    lo, hi = wilson_interval(100, 100)
    assert hi == pytest.approx(1.0, abs=1e-12) and 0.95 < lo < 1
