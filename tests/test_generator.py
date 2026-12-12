"""Sparse transient generator vs an independent loop-assembled dense matrix."""
from allele_memory.validation import check_structure
from conftest import MODELS, assert_all_passed


def test_structure_matches_dense_reference():
    assert_all_passed(check_structure([2, 3, 5, 10], MODELS, [(0.3, -0.2), (0.7, -1.1)], [0.37, 25.0]))
