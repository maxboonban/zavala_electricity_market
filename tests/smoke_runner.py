"""End-to-end smoke test of run_incomplete_experiments.py on a toy planner.

im3_data / im3_experiments pull in pandas and jax, so they are stubbed; the
experiment functions I0-I5 and I7 then run unmodified on a toy cleared market.
I6 and I8 re-clear IM3 instances and can only run on OSCAR.
"""
import sys
import json
import types
import argparse
import numpy as np
import cvxpy as cp

import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.modules["im3_data"] = types.ModuleType("im3_data")
sys.modules["im3_experiments"] = types.ModuleType("im3_experiments")
import run_incomplete_experiments as R

SOLVER = "CLARABEL"
rng = np.random.default_rng(11)
S, eps, beta = 60, 0.3, 0.95
z = rng.standard_normal(S)
cf = 1 / (1 + np.exp(-(0.9 * z[:, None] + 0.5 * rng.standard_normal((S, 4)))))
gbar = np.column_stack([cf * np.array([30.0, 25.0, 40.0, 35.0]),
                        np.full(S, 60.0), np.full(S, 50.0), np.full(S, 40.0)])
dbar = (110 + 18 * (-z) + 6 * rng.standard_normal(S)).clip(60, 160).reshape(S, 1)
mc = np.array([0.5, 0.6, 1.4, 1.5, 22.0, 35.0, 60.0])
mv = np.array([1000.0])
tech = ["solar", "solar", "wind", "wind", "NUC (Nuclear)", "NG (Natural Gas)", "NG (Natural Gas)"]
probs = np.full(S, 1.0 / S)
mcd, mvd = 0.1 * mc, 0.1 * mv
ng, nd = mc.size, 1


def toy_clear(e, b):
    """The toy planner at risk weight e, mirroring zavala_cvar's formulation."""
    g = cp.Variable(ng); d = cp.Variable(nd)
    G = cp.Variable((S, ng)); D = cp.Variable((S, nd))
    oneS = np.ones((S, 1))
    gm = oneS @ cp.reshape(g, (1, ng), order="C")
    dm = oneS @ cp.reshape(d, (1, nd), order="C")
    ell = G @ mc + cp.abs(G - gm) @ mcd - D @ mv + cp.abs(D - dm) @ mvd
    alpha = cp.Variable(); s = cp.Variable(S, nonneg=True)
    link = s >= ell - alpha
    da = cp.sum(d) == cp.sum(g)
    rt = cp.sum(D - dm, axis=1) == cp.sum(G - gm, axis=1)
    cp.Problem(cp.Minimize((1 - e) * (probs @ ell) + e * (alpha + (probs @ s) / (1 - b))),
               [da, rt, G >= 0, G <= gbar, D >= 0, D <= dbar, link]).solve(solver=SOLVER)
    gamma = np.clip(np.asarray(link.dual_value, float), 0.0, None) if e > 0 else np.zeros(S)
    rho_t = (1 - e) * probs + gamma
    return dict(probs=probs, mc=mc, mv=mv, gbar=gbar, dbar=dbar, g=np.asarray(g.value),
                d=np.asarray(d.value), G=np.asarray(G.value), D=np.asarray(D.value),
                p0=float(np.asarray(da.dual_value).ravel()[0]),
                Pi=np.asarray(rt.dual_value, float) / rho_t, gamma=gamma, eps=e, beta=b,
                mc_delta=mcd, mv_delta=mvd, meta=dict(tech=tech))


P = toy_clear(eps, beta)
# I9 re-clears (risk-neutral, and other eps): route the runner's IM3 clearing
# to the toy planner instead.
R.clear_instance = lambda a, r, eps=None, beta=None, season=None, hour=None: (
    None, toy_clear(a.eps if eps is None else eps, a.beta if beta is None else beta))

args = argparse.Namespace(
    solver=SOLVER, seed=5, tol_rel=1e-6, payout_mult=10.0,
    ad_sizes=[0, 1, 3, 5, 10, 20, 40, 60], uplift_sizes=[0, 3, 10, 60],
    random_draws=3, uplift_random_draws=1, greedy_steps=6, with_e1=False,
    eps=eps, beta=beta, i9_eps=[0.1, 0.3, 0.6])
rep = R.Reporter(None)
C = R.Ctx(P, args, rep)
print(f"library: {len(C.lib)} instruments; families: {list(C.families)}")

res = {}
res["I0"] = R.exp_I0(C, None, args, rep)
res["I1"] = R.exp_I1(C, args, rep)
res["I2"] = R.exp_I2(C, args, rep, res["I1"])
res["I3"] = R.exp_I3(C, args, rep)
res["I4"] = R.exp_I4(C, args, rep)
res["I5"] = R.exp_I5(C, args, rep, res["I4"])
res["I7"] = R.exp_I7(C, args, rep)
res["I9"] = R.exp_I9(C, args, rep, res["I0"], res["I4"])
blob = json.dumps(R._json_safe(res))
print(f"\nJSON serialisable: {len(blob):,} bytes;  failed checks: {rep.fails}")
