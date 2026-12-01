"""Local smoke test for incomplete_markets.py on a toy instance (S=40).

Mirrors zavala_cvar's formulation exactly (same constraint orientation, so the
same dual sign conventions), then checks every identity the theory guarantees.
Not an experiment: a correctness test of the code before it costs OSCAR time.
"""
import sys
import numpy as np
import cvxpy as cp

import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import incomplete_markets as IM
from zavala_decentralized import solve_agent       # the repo's verified agent LP

SOLVER = "CLARABEL"
rng = np.random.default_rng(7)
S, eps, beta = 40, 0.3, 0.9

# ---- toy fleet: 3 renewables, 2 thermal, 1 load --------------------------
z = rng.standard_normal(S)                         # weather factor
ren_np = np.array([40.0, 35.0, 30.0])
cf = 1 / (1 + np.exp(-(0.8 * z[:, None] + 0.6 * rng.standard_normal((S, 3)))))
gbar = np.column_stack([cf * ren_np, np.full(S, 60.0), np.full(S, 50.0)])
dbar = (100 + 15 * (-z) + 5 * rng.standard_normal(S)).clip(60, 140).reshape(S, 1)
mc = np.array([0.5, 1.0, 1.5, 30.0, 60.0])
mv = np.array([1000.0])
probs = np.full(S, 1.0 / S)
mcd, mvd = 0.1 * mc, 0.1 * mv
ng, nd = mc.size, mv.size

# ---- planner, mirroring zavala_cvar ---------------------------------------
g = cp.Variable(ng); d = cp.Variable(nd)
G = cp.Variable((S, ng)); D = cp.Variable((S, nd))
oneS = np.ones((S, 1))
gm = oneS @ cp.reshape(g, (1, ng), order="C")
dm = oneS @ cp.reshape(d, (1, nd), order="C")
ell = G @ mc + cp.abs(G - gm) @ mcd - D @ mv + cp.abs(D - dm) @ mvd
alpha = cp.Variable(); s = cp.Variable(S, nonneg=True)
cvar_link = s >= ell - alpha
obj = (1 - eps) * (probs @ ell) + eps * (alpha + (probs @ s) / (1 - beta))
da = cp.sum(d) == cp.sum(g)
rt = cp.sum(D - dm, axis=1) == cp.sum(G - gm, axis=1)
prob = cp.Problem(cp.Minimize(obj), [da, rt, G >= 0, G <= gbar, D >= 0, D <= dbar, cvar_link])
prob.solve(solver=SOLVER)
assert prob.status == "optimal", prob.status

gamma = np.asarray(cvar_link.dual_value, float)
rho_t = (1 - eps) * probs + gamma
p0 = float(np.asarray(da.dual_value).ravel()[0])
Pi = np.asarray(rt.dual_value, float) / rho_t
P = dict(probs=probs, mc=mc, mv=mv, gbar=gbar, dbar=dbar,
         g=np.asarray(g.value), d=np.asarray(d.value),
         G=np.asarray(G.value), D=np.asarray(D.value), p0=p0, Pi=Pi, gamma=gamma,
         eps=eps, beta=beta, mc_delta=mcd, mv_delta=mvd,
         meta=dict(tech=["solar", "wind", "wind", "NG", "NG"]))
print(f"planner: p0 = {p0:.4f}  E[Pi] = {probs @ Pi:.4f}  E_rt[Pi] = {rho_t @ Pi:.4f}"
      f"  sum(rho_t) = {rho_t.sum():.10f}  min DA = {min(P['g'].min(), P['d'].min()):.3e}")

FAILS = []
def check(label, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}  {detail}")
    if not ok:
        FAILS.append(label)

T = IM.agent_table(P)
scale = max(1.0, abs(IM.rho_ra(T["ell"], probs, eps, beta)))
tol = 1e-5 * scale
print(f"scale = {scale:.1f}  tol = {tol:.3e}")

check("Eq.(110)  sum_k L_k = ell", np.abs(T["L"].sum(0) - T["ell"]).max() < 1e-6 * scale,
      f"{np.abs(T['L'].sum(0) - T['ell']).max():.2e}")
check("dual consistency  E_rt[ell] = rho_RA[ell]",
      abs(T["rho_tilde"] @ T["ell"] - IM.rho_ra(T["ell"], probs, eps, beta)) < 1e-6 * scale,
      f"{abs(T['rho_tilde'] @ T['ell'] - IM.rho_ra(T['ell'], probs, eps, beta)):.2e}")

tails = IM.tail_sets(T["ell"], probs, beta)
print(f"tails: |T+|={tails['n_plus']} |T0|={tails['n_zero']} |T-|={tails['n_minus']}"
      f"  gamma>0: {(gamma > 1e-9 * gamma.max()).sum()}")

ones = np.ones(S)
def A_of(vecs):
    return IM.build_matrix(vecs)
bond = A_of([ones])
complete = A_of([ones] + [np.eye(S)[w] for w in range(S)])
swaps = A_of([ones] + [T["L"][k] for k in range(T["N"])])
swaps_nc = A_of([ones] + [T["L"][k] for k in range(T["N"]) if not T["is_const"][k]])
PB = 10 * float(np.abs(T["ell"]).max())

g_none = IM.risk_sharing_gap(T, None, solver=SOLVER)
g_bond = IM.risk_sharing_gap(T, bond, solver=SOLVER, payout_bound=PB)
g_comp = IM.risk_sharing_gap(T, complete, solver=SOLVER, payout_bound=PB)
g_swap = IM.risk_sharing_gap(T, swaps, solver=SOLVER, payout_bound=PB)
g_swnc = IM.risk_sharing_gap(T, swaps_nc, solver=SOLVER, payout_bound=PB)
print(f"Delta: none {g_none['Delta']:.4f}  bond {g_bond['Delta']:.4f}  complete {g_comp['Delta']:.2e}"
      f"  swaps {g_swap['Delta']:.2e}  swaps_nc {g_swnc['Delta']:.2e}")
check("Delta(none) >= 0", g_none["Delta"] >= -tol)
check("bond neutrality  Delta(bond) = Delta(none)", abs(g_bond["Delta"] - g_none["Delta"]) < tol)
check("Thm: Delta(complete) = 0", abs(g_comp["Delta"]) < tol)
check("Prop D: Delta(agent swaps) = 0", abs(g_swap["Delta"]) < tol)
check("Prop D: Delta(non-constant agent swaps) = 0", abs(g_swnc["Delta"]) < tol)

# ---- U(A) and cross-check against the repo's verified solve_agent ---------
u_comp = IM.uplift(T, complete, solver=SOLVER, payout_bound=PB, gap=g_comp)
u_none = IM.uplift(T, None, solver=SOLVER, gap=g_none)
u_bond = IM.uplift(T, bond, solver=SOLVER, payout_bound=PB, gap=g_bond)
print(f"U: complete {u_comp['U']:.2e}  none {u_none['U']:.4f}  bond {u_bond['U']:.4f}")
check("Thm 6 on toy: U(complete) = 0", abs(u_comp["U"]) < tol, f"{u_comp['U']:.3e}")
check("0 <= U(none) <= Delta(none)", -tol <= u_none["U"] <= g_none["Delta"] + tol)
check("bond neutrality  U(bond) = U(none)", abs(u_bond["U"] - u_none["U"]) < tol)
check("g_k <= 0 for every agent (none)", (u_none["g_k"] <= tol).all(),
      f"max g = {u_none['g_k'].max():.3e}")
check("regret_k = misalign_k + g_k (none)",
      np.abs(u_none["regret_k"] - (u_none["misalign_k"] + u_none["g_k"])).max() < tol)

# repo's solve_agent, uninsured and fully insured, must give the same V
for k in range(T["N"]):
    kind = "producer" if T["sign"][k] > 0 else "consumer"
    ref0 = solve_agent(kind, probs, p0, Pi, T["c"][k], T["delta"][k], np.zeros(S),
                       T["cap"][:, k], eps, beta, insurance=False, solver=SOLVER)
    ref1 = solve_agent(kind, probs, p0, Pi, T["c"][k], T["delta"][k], np.zeros(S),
                       T["cap"][:, k], eps, beta, q=T["rho_tilde"], solver=SOLVER,
                       r_bound=PB)
    d0 = abs(ref0["objective"] - u_none["V_br"][k])
    d1 = abs(ref1["objective"] - u_comp["V_br"][k])
    check(f"agent {k} ({T['labels'][k]}) BR matches solve_agent", max(d0, d1) < tol,
          f"uninsured diff {d0:.2e}, insured diff {d1:.2e}")

# ---- monotonicity along nested AD sets, and Prop E closed form vs LP -------
order = np.argsort(-T["ell"])
prev, agree, tested = np.inf, 0, 0
for msize in [0, 2, 4, 6, 10, 20, 30, 40]:
    M = np.zeros(S, bool); M[order[:msize]] = True
    A = A_of([ones] + [np.eye(S)[w] for w in np.flatnonzero(M)])
    gm_ = IM.risk_sharing_gap(T, A, solver=SOLVER, payout_bound=PB)
    cf_ = IM.ad_subset_closed_form(T["L"], T["ell"], tails, M)
    if cf_ is not None:
        tested += 1
        agree += int(cf_["aligned"] == (abs(gm_["Delta"]) < tol))
    check(f"monotone Delta at m={msize}", gm_["Delta"] <= prev + tol, f"{gm_['Delta']:.4f}")
    prev = gm_["Delta"]
rng2 = np.random.default_rng(3)
for _ in range(12):
    M = rng2.random(S) < rng2.uniform(0.2, 0.95)
    M |= tails["T0"]
    A = A_of([ones] + [np.eye(S)[w] for w in np.flatnonzero(M)])
    gm_ = IM.risk_sharing_gap(T, A, solver=SOLVER, payout_bound=PB)
    cf_ = IM.ad_subset_closed_form(T["L"], T["ell"], tails, M)
    tested += 1
    agree += int(cf_["aligned"] == (abs(gm_["Delta"]) < tol))
check("Prop E closed form agrees with the LP", agree == tested, f"{agree}/{tested}")

# ---- Konig cover ----------------------------------------------------------
adj, Uidx, Vidx = IM.violation_graph(T["L"], tails)
cU, cV, msz = IM.koenig_min_vertex_cover(adj)
M = np.zeros(S, bool); M[Uidx[cU]] = True; M[Vidx[cV]] = True; M |= tails["T0"]
A = A_of([ones] + [np.eye(S)[w] for w in np.flatnonzero(M)])
gm_ = IM.risk_sharing_gap(T, A, solver=SOLVER, payout_bound=PB)
cf_ = IM.ad_subset_closed_form(T["L"], T["ell"], tails, M)
print(f"violation graph: {adj.sum()} edges, Konig cover {len(cU)}+{len(cV)} = {msz}"
      f"  closed form aligned={cf_['aligned']} (a={cf_['cond_a']}, b={cf_['cond_b']})"
      f"  LP Delta = {gm_['Delta']:.4f}")
check("cover satisfies condition (a) by construction", cf_["cond_a"])

# ---- Prop F: one tail certificate -----------------------------------------
diag = IM.alignment_diagnostics(T["L"], tails)
sum_c = sum(dk["c"] for dk in diag)
cert = A_of([ones, tails["Tp"].astype(float)])
gc = IM.risk_sharing_gap(T, cert, solver=SOLVER, payout_bound=PB)
if tails["n_zero"] == 0:
    check("Prop F: Delta(cert)=0  <=>  sum_k c_k >= 0",
          (abs(gc["Delta"]) < tol) == (sum_c >= -tol), f"sum c = {sum_c:.3f}, Delta = {gc['Delta']:.4f}")

# ---- ISO counterparty -----------------------------------------------------
u_cert = IM.uplift(T, cert, solver=SOLVER, payout_bound=PB, gap=gc)
iso = IM.iso_counterparty(T, cert, u_cert["V_br"], solver=SOLVER, payout_bound=PB)
print(f"cert: Delta {gc['Delta']:.4f}  U {u_cert['U']:.4f}  U_noclear {iso['U_noclear']:.4f}"
      f"  ISO risk {iso['iso_risk_cost']:.4f}")
check("U_noclear <= U", iso["U_noclear"] <= u_cert["U"] + tol)
check("ISO risk cost >= 0", iso["iso_risk_cost"] >= -tol)

print(f"\n{'ALL PASS' if not FAILS else 'FAILURES: ' + ', '.join(FAILS)}")
