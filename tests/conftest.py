import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

MODELS = ["exp", "erl2"]
S_PLUS, S_MINUS = 0.3, -0.2


def assert_all_passed(records):
    failed = [r for r in records if not r["passed"]]
    assert records, "no checks were run"
    assert not failed, "\n".join(f"{r['check']} | {r['case']} | measured={r['measured']}" for r in failed)
