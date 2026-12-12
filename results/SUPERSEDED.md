# Superseded runs (kept for the record; do not use for figures or text)

| run_id | superseded by | reason |
|---|---|---|
| validation_20261128T223011Z_27b45f4e | validation_20261128T223111Z_27b45f4e | 1 of 558 checks failed: componentwise error bound undershot the actual error by 5e-13 (relative) at a component with exact value 2.9e-40 (constant selection, exp, N=300, s=-0.3, nu=1e-3; absolute error 1.6e-16). Fix: bound safety factor 2 (solver.BOUND_SAFETY). |
| smoke_20261128T223155Z_9caea54c | (rerun below) | CSV formatting bug: numpy floats written as `np.float64(...)`. Numbers themselves were correct. Fix: runio._fmt. |
