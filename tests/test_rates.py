"""Rates, stable phi, log-space p_fast and the symmetric-selection identities."""
import numpy as np

from allele_memory.rates import phi
from allele_memory.validation import check_rates_and_benchmarks
from conftest import S_MINUS, S_PLUS, assert_all_passed


def test_rates_and_benchmarks_against_mpmath():
    recs = check_rates_and_benchmarks([1e-8, -1e-8, 0.3, -0.3, -5.0, 0.0], [2, 300, 3000],
                                      [2, 10, 100], S_PLUS, S_MINUS)
    assert_all_passed(recs)


def test_phi_limits_and_no_overflow():
    N = 3000
    i = np.arange(N + 1)
    for s in (5.0, -5.0, 1e-14, -1e-14):
        v = phi(i, N, s)
        assert np.all(np.isfinite(v)) and v[0] == 0.0 and abs(v[-1] - 1.0) < 1e-15
        assert np.all(np.diff(v) >= 0)
    assert np.allclose(phi(i, N, 1e-14), i / N, rtol=1e-9, atol=0)
