"""Convergence to the slow/fast limits and the orders of Delta p at both ends."""
from allele_memory.validation import check_limits
from conftest import MODELS, S_MINUS, S_PLUS, assert_all_passed


def test_limit_convergence_orders():
    recs, rows = check_limits([30], [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6], [1e1, 1e2, 1e3, 1e4],
                              MODELS, S_PLUS, S_MINUS)
    assert_all_passed(recs)
    assert rows
