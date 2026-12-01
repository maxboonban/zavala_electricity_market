"""Tell a dead Gurobi licence apart from a hard LP, and never skip past one.

Why this exists: job 9862345 (2026-12-01)
-----------------------------------------
The Gurobi licence used on OSCAR is an academic WLS (Web License Service)
licence. It allows TWO concurrent sessions, and a session's token outlives its
process by 5 minutes (WLSTokenDuration cannot go lower). On 2026-12-01 three
Gurobi jobs were submitted at once (tail 9862345, im3 9862348, incomplete
9862318). Once the WLS server's overage grace ran out it refused the tail
job's session, and from then on every `model.optimize()` in that process
raised a GurobiError.

Nothing reported it. cvxpy's Gurobi interface wraps `model.optimize()` in
`except Exception: pass` (cvxpy/reductions/solvers/conic_solvers/
gurobi_conif.py), so the model stayed in status LOADED, which cvxpy maps to
SOLVER_ERROR and reports as the generic "Solver 'GUROBI' failed". The tail
experiments treat a failed solve as one numerically hard instance and skip
it. 734 instances were skipped in a row, W1-W7 were computed on one seed or
none, and the job exited 0. The same instance that solved in W1 (seed 2025,
base configuration) then failed in W2, which is what proves the failures were
process state and not the model.

What this module does
---------------------
`probe()` solves a one-variable LP in the same default environment cvxpy
uses. If that fails too, the failure is the licence, not the LP. Then
`licence_is_the_problem()` disposes of the default environment (which drops
the dead session and makes the next model request a fresh token), waits, and
probes again. If the licence does not come back it raises GurobiLicenceLost,
which derives from SystemExit ON PURPOSE: the experiment loops catch
`Exception` to skip hard instances, and a dead licence must never be mistaken
for one.

Operational rule this cannot replace: run ONE Gurobi job at a time
(`./submit_chain.sh`).
"""
from __future__ import annotations

import gc
import time

# Waits between recovery attempts, in seconds: 31 minutes in total. A token
# outlives its process by 5 minutes, so an overage caused by a job that has
# just ended clears within about 10. If it has not cleared after half an hour,
# something is still holding sessions and waiting longer will not help.
RECOVERY_WAITS_S = (60, 120, 240, 480, 960)


class GurobiLicenceLost(SystemExit):
    """Gurobi stopped working mid-run: a property of the licence, not the model.

    Derives from SystemExit so that no `except Exception` skip handler can
    swallow it. Uncaught, it ends the process with exit status 1 and prints
    its message.
    """


def probe():
    """None if Gurobi solves a trivial LP in the default environment, else why not."""
    try:
        import gurobipy as gp
    except ImportError as exc:
        return f"gurobipy not importable: {exc}"
    try:
        m = gp.Model()
        try:
            m.Params.OutputFlag = 0
            x = m.addVar(ub=1.0)
            m.setObjective(x, gp.GRB.MAXIMIZE)
            m.optimize()
            status = int(m.Status)
        finally:
            m.dispose()
    except gp.GurobiError as exc:
        return f"GurobiError {getattr(exc, 'errno', '?')}: {exc}"
    if status != gp.GRB.OPTIMAL:
        return f"a 1-variable LP returned Gurobi status {status}"
    return None


def _drop_default_env():
    """Release the (possibly dead) default environment and its WLS session."""
    try:
        import gurobipy as gp
        gc.collect()
        gp.disposeDefaultEnv()
    except Exception:                                          # noqa: BLE001
        pass   # best effort: the next probe decides whether it worked


def licence_is_the_problem(log=print, waits=RECOVERY_WAITS_S, sleep=time.sleep,
                           _probe=None):
    """Call after a Gurobi solve failed with a solver error.

    Returns False when Gurobi itself is healthy: the LP failed on its own
    merits and the caller should treat it exactly as before. Returns True when
    the licence had died and has now RECOVERED: the caller should retry the
    solve. Raises GurobiLicenceLost when it stays dead.

    `sleep` and `_probe` exist for the offline test in tests/smoke_guard.py.
    """
    _probe = probe if _probe is None else _probe
    err = _probe()
    if err is None:
        return False
    log(f"  [LICENCE] Gurobi cannot solve a 1-variable LP: {err}")
    log("  [LICENCE] so the failure is the licence, not the model. Releasing "
        "the session and waiting for it to come back.")
    waited = 0
    for w in waits:
        _drop_default_env()
        sleep(w)
        waited += w
        err = _probe()
        if err is None:
            log(f"  [LICENCE] recovered after {waited}s; retrying the failed solve.")
            return True
        log(f"  [LICENCE] still dead after {waited}s: {err}")
    raise GurobiLicenceLost(
        f"FATAL: the Gurobi licence was lost mid-run and did not recover in "
        f"{waited}s (last error: {err}). Results saved before this point are "
        f"valid; nothing after it was computed. On an academic WLS licence "
        f"(2 concurrent sessions) this means more than one Gurobi job, or an "
        f"interactive Gurobi session, was running at the same time. Run one "
        f"job at a time: ./submit_chain.sh")


def solver_error_types():
    """Exception types that mean 'Gurobi did not solve it', for except clauses."""
    import cvxpy as cp
    types_ = [cp.error.SolverError]
    try:
        from gurobipy import GurobiError
        types_.append(GurobiError)
    except ImportError:
        pass
    return tuple(types_)
