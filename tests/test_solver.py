"""Analytic benchmarks, symmetries and the componentwise error bound."""
from allele_memory.solver import solve
from allele_memory.validation import (check_bound_vs_mpmath, check_constant, check_n2,
                                      check_neutral, check_symmetries)
from conftest import MODELS, S_MINUS, S_PLUS, assert_all_passed


def test_true_neutrality():
    assert_all_passed(check_neutral([2, 3, 10, 100], [1e-3, 1.0, 1e3], MODELS))


def test_constant_selection():
    assert_all_passed(check_constant([10, 100, 300], [1e-3, 1.0, 1e3],
                                     [0.3, -0.3, 1e-8, -1e-8], MODELS))


def test_n2_closed_forms():
    assert_all_passed(check_n2([(0.3, -0.2), (1.0, -2.0)], [1e-3, 0.1, 1.0, 1e3], MODELS))


def test_symmetries_and_monotonicity():
    assert_all_passed(check_symmetries([10, 50], [0.01, 1.0, 100.0], MODELS, S_PLUS, S_MINUS))


def test_error_bound_against_mpmath():
    assert_all_passed(check_bound_vs_mpmath([6], [1e-3, 1.0, 1e3], MODELS, S_PLUS, S_MINUS))


def test_smoke_values_in_range():
    for model in MODELS:
        sol = solve(30, S_PLUS, S_MINUS, 0.1, model)
        assert sol.range_ok and sol.u.shape == (31, sol.env.m)
        assert 0 < sol.p_stat < 1 and sol.p_stat_bound < 1e-11
