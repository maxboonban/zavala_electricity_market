"""Offline test of the failure handling added after job 9862345.

Exercises, without Gurobi or a licence:
  1. gurobi_guard.licence_is_the_problem: healthy / recovered / lost;
  2. GurobiLicenceLost and RunAborted pass straight through `except Exception`;
  3. tail_model._solve: a licence loss mid-ladder is retried cold after a
     recovery, a numerical failure is NOT retried, and a status return never
     triggers the licence probe;
  4. the circuit breaker aborts after MAX_CONSECUTIVE_FAILURES in a row and a
     success resets the count;
  5. run_tail_experiments.main on an abort: writes a PARTIAL JSON that keeps
     the experiments already completed, marks it ABORTED, exits non-zero.

    python tests/smoke_guard.py
"""
import json
import os
import sys
import tempfile

import cvxpy as cp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import gurobi_guard as G           # noqa: E402
import tail_model as TM            # noqa: E402
import tail_experiments as X       # noqa: E402

fails = 0


def check(label, ok):
    global fails
    fails += 0 if ok else 1
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


quiet = lambda *a, **k: None       # noqa: E731
nosleep = lambda s: None           # noqa: E731

print("1. licence_is_the_problem")
check("healthy Gurobi -> False (the LP failed on its own)",
      G.licence_is_the_problem(log=quiet, sleep=nosleep, _probe=lambda: None) is False)
seq = iter(["GurobiError 10030: overage", "still dead", None])
check("dead, then back on the 2nd wait -> True (retry the solve)",
      G.licence_is_the_problem(log=quiet, sleep=nosleep, _probe=lambda: next(seq)) is True)
try:
    G.licence_is_the_problem(log=quiet, sleep=nosleep, waits=(1, 1, 1),
                             _probe=lambda: "GurobiError 10030: overage")
    check("stays dead -> GurobiLicenceLost", False)
except G.GurobiLicenceLost as exc:
    check("stays dead -> GurobiLicenceLost", "licence was lost" in str(exc))

print("2. the aborts cannot be swallowed by a skip handler")
for cls in (G.GurobiLicenceLost, X.RunAborted):
    try:
        try:
            raise cls("boom")
        except Exception:          # noqa: BLE001 -- the skip handlers' clause
            check(f"{cls.__name__} escaped `except Exception`", False)
    except SystemExit:
        check(f"{cls.__name__} escaped `except Exception`", True)


class FakeProb:
    """Raises SolverError for the first `n_raise` solves, then is optimal."""
    def __init__(self, n_raise, status_after="optimal"):
        self.n_raise, self.calls, self.status = n_raise, [], None
        self.status_after = status_after

    def solve(self, **kw):
        self.calls.append(dict(kw))
        if len(self.calls) <= self.n_raise:
            raise cp.error.SolverError("Solver 'GUROBI' failed.")
        self.status = self.status_after


print("3. tail_model._solve")
calls = []
TM.licence_is_the_problem = lambda log=None: calls.append("probe") or True
p = FakeProb(n_raise=3)            # the whole first ladder dies, as in 9862345
TM._solve(p, cp.GUROBI)
check("licence lost on all 3 rungs -> probed once, recovered, solved",
      calls == ["probe"] and p.status == "optimal")
check("first pass kept cvxpy's warm_start=True; the retry ran cold",
      [c["warm_start"] for c in p.calls] == [True, True, True, False])
check("the rung records that a recovery happened",
      "licence recovery" in p._solve_rung)

calls.clear()
TM.licence_is_the_problem = lambda log=None: calls.append("probe") or False
p = FakeProb(n_raise=99)
try:
    TM._solve(p, cp.GUROBI)
    check("numerical failure (licence healthy) -> RuntimeError, no retry", False)
except RuntimeError:
    check("numerical failure (licence healthy) -> RuntimeError, no retry",
          calls == ["probe"] and len(p.calls) == 3)

calls.clear()
p = FakeProb(n_raise=0, status_after="infeasible")
try:
    TM._solve(p, cp.GUROBI)
    check("a returned status never triggers the licence probe", False)
except RuntimeError:
    check("a returned status never triggers the licence probe",
          calls == [] and len(p.calls) == 1)

calls.clear()
p = FakeProb(n_raise=1)            # rung 1 raises, rung 2 solves: as before
TM._solve(p, cp.GUROBI)
check("rung 1 raises, rung 2 solves -> no probe, rung 2 recorded",
      calls == [] and p._solve_rung == "barrier/1e-9")

print("4. circuit breaker")
X.run_instance = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("solve failed"))
n = 0
try:
    for n in range(1, X.MAX_CONSECUTIVE_FAILURES + 1):
        X._attempt(quiet, f"  [skip] seed={n}")
    check(f"aborts at {X.MAX_CONSECUTIVE_FAILURES} consecutive", False)
except X.RunAborted:
    check(f"aborts at {X.MAX_CONSECUTIVE_FAILURES} consecutive",
          n == X.MAX_CONSECUTIVE_FAILURES)

X._FAILS.update(consecutive=0, failed=0, attempted=0, failed_instances=[])
outcomes = iter([True] * 3 + [False] + [True] * (X.MAX_CONSECUTIVE_FAILURES - 1))


def flaky(*a, **k):
    if next(outcomes):
        raise RuntimeError("solve failed")
    return {"ok": 1}


X.run_instance = flaky
try:
    for _ in range(3 + 1 + X.MAX_CONSECUTIVE_FAILURES - 1):
        X._attempt(quiet, "  [skip] x")
    check("a success resets the count (3 fail, 1 ok, 24 fail: no abort)", True)
except X.RunAborted:
    check("a success resets the count (3 fail, 1 ok, 24 fail: no abort)", False)
s = X.failure_summary()
check("failure_summary counts attempts and failures",
      s["attempted"] == 28 and s["failed"] == 27)

print("5. run_tail_experiments.main on an abort")
import run_tail_experiments as R   # noqa: E402

X._FAILS.update(consecutive=0, failed=0, attempted=0, failed_instances=[])
R.X.W0_structural_ceiling = lambda *a, **k: {"rows": [1, 2, 3]}


def w1_dies(*a, **k):
    raise G.GurobiLicenceLost("FATAL: the Gurobi licence was lost (test)")


R.X.W1_headline = w1_dies
tmp = tempfile.mkdtemp()
cwd = os.getcwd()
os.chdir(tmp)
sys.argv = ["run_tail_experiments.py", "--experiments", "W0", "W1", "W2",
            "--solver", "CLARABEL", "--out", tmp, "--tag", "guardtest"]
try:
    R.main()
    check("main() re-raises the abort (non-zero exit)", False)
except SystemExit as exc:
    check("main() re-raises the abort (non-zero exit)",
          isinstance(exc, G.GurobiLicenceLost))
finally:
    os.chdir(cwd)
with open(os.path.join(tmp, "tail_guardtest.json")) as f:
    out = json.load(f)
check("partial JSON keeps W0, has no W1/W2",
      out["results"] == {"W0": {"rows": [1, 2, 3]}})
check("partial JSON is marked ABORTED during W1",
      out["status"].startswith("ABORTED during W1"))
check("partial JSON carries the failure summary", "failures" in out)

print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
