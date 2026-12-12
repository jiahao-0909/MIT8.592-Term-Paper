"""Environment process: stationary weights, sign occupancy, dwell moments, C(t)."""
import numpy as np
import pytest

from allele_memory.environment import Environment, make_environment
from allele_memory.validation import check_environment_objects
from conftest import MODELS, S_MINUS, S_PLUS, assert_all_passed


@pytest.mark.parametrize("model,k", [("exp", 1), ("erl2", 2)])
def test_basic_structure(model, k):
    env = make_environment(model, 0.7)
    assert env.k == k and env.m == 2 * k and env.rate == pytest.approx(k * 0.7)
    assert env.signs.tolist() == [1] * k + [-1] * k
    G = env.generator()
    assert np.allclose(G.sum(axis=1), 0) and np.allclose(G.sum(axis=0), 0)
    assert env.stationary_weights.sum() == pytest.approx(1.0)
    assert env.fresh_weights[0] == 0.5 and env.fresh_weights[k] == 0.5


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Environment(1, 0.0)
    with pytest.raises(ValueError):
        make_environment("weibull", 1.0)


def test_environment_read_back_from_solver_matrix():
    """Check A: exit times, fresh-episode variance, occupancy and C(t) from the assembled Q_T."""
    assert_all_passed(check_environment_objects(MODELS, [1e-3, 0.37, 1e3], S_PLUS, S_MINUS))
