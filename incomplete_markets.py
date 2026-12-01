#!/usr/bin/env python
"""Incomplete insurance markets for risk-aware clearing (extends paper Section 8).

Section 8.3 completes the market with one Arrow-Debreu security per scenario,
and the Conclusions call that NECESSARY. This module asks what survives when
only a restricted set of risk instruments trades -- a subset of scenarios, or
a handful of standardised contracts -- and measures it two ways.

  Delta(A)  RISK-SHARING GAP.  With instrument payoff matrix A (S x J),

                Delta(A) = min_{theta : sum_k theta_k = 0}
                               sum_k rho_RA[ L_k - A theta_k ]  -  rho_RA[ ell* ].

            Delta >= 0, is monotone non-increasing in span(A), needs no prices,
            and is a single LP. Delta(A) = 0 exactly when every agent's insured
            loss ranks the planner's CVaR tail above every other scenario
            ("tail alignment"); then the planner's allocation is an equilibrium
            with these instruments priced at A' rho_tilde (Theorem A in
            docs/INCOMPLETE_MARKETS.md). Complete markets give Delta = 0.

  U(A)      RISK UPLIFT.  The smallest total make-whole payment that sustains
            the planner's schedule as an equilibrium with instruments A:

                U(A) = sum_k V_k^BR(A)  -  max_{theta clears} sum_k f_k(x*, theta_k),

            V_k^BR = agent k's best value over (day-ahead, real-time, theta) at
            prices (107) and pi = A' rho_tilde. U = 0 iff Definition 3 (UM)
            holds with instruments A. It is the lost-opportunity-cost uplift
            familiar from non-convex pricing, here caused by missing risk
            markets rather than by integrality.

  The two satisfy  0 <= U(A) <= Delta(A)  (Proposition G of the note): an
  agent's best response with fewer instruments can never beat its complete-
  market value -E_rho_tilde[L_k*]. So the cheap, price-free Delta bounds the
  equilibrium cost of incompleteness, and Delta - U measures how much the
  missing instruments ALSO limit the agents' outside options.

Conventions follow zavala_decentralized.py and im3_experiments.py exactly:
agents are producers then consumers; utilities are Eq. (3)/(4) with symmetric
deviation prices delta_k; L_k = -u_k; day-ahead quantities a_k >= 0 as in
solve_agent; prices are Eq. (107). This module deliberately does NOT import
zavala_funcs (and hence jax), so the machinery can be unit-tested anywhere
cvxpy runs; the planner is solved by the caller.
"""
from __future__ import annotations

import numpy as np
import cvxpy as cp
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# risk measures on discrete distributions (exact, numpy)
# ---------------------------------------------------------------------------

def cvar(x, probs, beta):
    """beta-CVaR of a discrete loss (Rockafellar-Uryasev), as in im3_experiments."""
    x = np.asarray(x, float).reshape(-1)
    probs = np.asarray(probs, float).reshape(-1)
    order = np.argsort(x)
    xs, ps = x[order], probs[order]
    i = min(int(np.searchsorted(np.cumsum(ps), beta, side="left")), xs.size - 1)
    var = xs[i]
    return float(var + (ps @ np.maximum(xs - var, 0.0)) / (1.0 - beta))


def rho_ra(x, probs, eps, beta):
    """The planner's risk measure (1 - eps) E[x] + eps CVaR_beta[x]."""
    x = np.asarray(x, float).reshape(-1)
    return float((1.0 - eps) * (np.asarray(probs, float) @ x) + eps * cvar(x, probs, beta))


def weighted_quantile(x, probs, q):
    """Smallest x with cumulative probability >= q (the lower q-quantile)."""
    x = np.asarray(x, float).reshape(-1)
    order = np.argsort(x)
    cum = np.cumsum(np.asarray(probs, float).reshape(-1)[order])
    i = min(int(np.searchsorted(cum, q, side="left")), x.size - 1)
    return float(x[order][i])


# ---------------------------------------------------------------------------
# agents at the planner's solution
# ---------------------------------------------------------------------------

def utilities(sign, c, delta, a, X, p0, Pi):
    """u_k(w) for every agent, Eq. (3)/(4), vectorised.  Shape (S, N).

        producer (sign=+1): (p0 - c) a + (Pi - c)(X - a) - delta |X - a|
        consumer (sign=-1): (v - p0) a + (v - Pi)(X - a) - delta |X - a|

    identical to zavala_decentralized.producer_utility / consumer_utility.
    """
    dev = X - a[None, :]
    return (sign[None, :] * ((p0 - c)[None, :] * a[None, :]
                             + (Pi[:, None] - c[None, :]) * dev)
            - delta[None, :] * np.abs(dev))


def agent_table(P, agent_eps=None, agent_beta=None):
    """Everything the LPs need, one column per agent, in the E2 order.

    P is the dict returned by im3_experiments.clear (or anything with the same
    keys). Losses are recomputed from primitives with P's OWN deviation prices,
    so this is correct for any delta_scale.

    The AGENTS' risk preferences (eps, beta) default to the planner's, as in
    Section 8. `agent_eps` / `agent_beta` override them, which is what lets I9
    score the risk-NEUTRAL planner's allocation through the eyes of the same
    risk-averse agents. The pricing measure rho_tilde always uses the
    PLANNER's eps and gamma, because that is what the posted prices are.
    """
    probs = np.asarray(P["probs"], float).reshape(-1)
    mc = np.asarray(P["mc"], float).reshape(-1)
    mv = np.asarray(P["mv"], float).reshape(-1)
    m, n = mc.size, mv.size
    sign = np.r_[np.ones(m), -np.ones(n)]
    c = np.r_[mc, mv]
    delta = np.r_[np.asarray(P["mc_delta"], float).reshape(-1),
                  np.asarray(P["mv_delta"], float).reshape(-1)]
    cap = np.hstack([np.asarray(P["gbar"], float), np.asarray(P["dbar"], float)])
    a = np.r_[np.asarray(P["g"], float).reshape(-1), np.asarray(P["d"], float).reshape(-1)]
    X = np.hstack([np.asarray(P["G"], float), np.asarray(P["D"], float)])
    p0 = float(P["p0"])
    Pi = np.asarray(P["Pi"], float).reshape(-1)

    u = utilities(sign, c, delta, a, X, p0, Pi)          # (S, N)
    L = -u.T                                             # (N, S)

    dG = np.asarray(P["G"], float) - np.asarray(P["g"], float).reshape(-1)[None, :]
    dD = np.asarray(P["D"], float) - np.asarray(P["d"], float).reshape(-1)[None, :]
    ell = (np.asarray(P["G"], float) @ mc + np.abs(dG) @ P["mc_delta"]
           - np.asarray(P["D"], float) @ mv + np.abs(dD) @ P["mv_delta"])

    meta = P.get("meta") or {}
    tech_g = list(meta.get("tech", ["gen"] * m))
    tech = [str(t) for t in tech_g] + ["LOAD"] * n
    labels = [f"{tech[k]}#{k}" for k in range(m)] + [f"LOAD#{i}" for i in range(n)]

    planner_eps = float(P["eps"])
    gamma = np.asarray(P["gamma"], float).reshape(-1)
    rt = (1.0 - planner_eps) * probs + gamma
    rt_sum = float(rt.sum())
    eps = planner_eps if agent_eps is None else float(agent_eps)
    beta = float(P["beta"]) if agent_beta is None else float(agent_beta)
    return dict(probs=probs, S=probs.size, N=m + n, m=m, n=n, sign=sign, c=c,
                delta=delta, cap=cap, a=a, X=X, p0=p0, Pi=Pi, L=L, ell=ell,
                tech=tech, labels=labels, eps=eps, beta=beta,
                planner_eps=planner_eps, planner_beta=float(P["beta"]),
                gamma=gamma, rho_tilde=rt / rt_sum, rho_tilde_sum=rt_sum,
                is_const=np.ptp(L, axis=1) <= 1e-9 * max(1.0, float(np.abs(L).max())))


# ---------------------------------------------------------------------------
# the planner's tail, robust to ties at the VaR level
# ---------------------------------------------------------------------------

def tail_sets(ell, probs, beta, tie_rel_tol=1e-8):
    """Partition scenarios by how EVERY worst-case measure of ell treats them.

    Fill mass rho_w/(1-beta) from the largest loss down until it reaches 1.
    Scenarios strictly above the fill level v get full weight in every
    maximiser (T+), strictly below get zero (T-). Scenarios AT v form T0 only
    when they share the last unit of mass -- then the maximiser is not unique
    and tail alignment needs EQUALITY there. If the tied scenarios are all
    needed in full (the usual case when (1-beta) S is an integer and there is
    no tie), they belong to T+.

    This is a property of ell alone, so it does not inherit the solver's
    choice of dual on a degenerate face. The solver's gamma is cross-checked
    against it in the caller.
    """
    ell = np.asarray(ell, float).reshape(-1)
    probs = np.asarray(probs, float).reshape(-1)
    w = probs / (1.0 - beta)
    tol = tie_rel_tol * max(1.0, float(np.abs(ell).max()))
    order = np.argsort(-ell, kind="stable")
    cum = np.cumsum(w[order])
    i = min(int(np.searchsorted(cum, 1.0 - 1e-12, side="left")), ell.size - 1)
    v = float(ell[order][i])
    above = ell > v + tol
    at = np.abs(ell - v) <= tol
    below = ell < v - tol
    mass_above, mass_at = float(w[above].sum()), float(w[at].sum())
    if abs(mass_above + mass_at - 1.0) <= 1e-9:      # every tied scenario needed in full
        Tp, T0 = above | at, np.zeros_like(at)
    else:
        Tp, T0 = above, at
    Tm = below
    gap_up = float(ell[above].min() - v) if above.any() else np.inf
    gap_dn = float(v - ell[below].max()) if below.any() else np.inf
    return dict(Tp=Tp, T0=T0, Tm=Tm, level=v, tol=tol,
                n_plus=int(Tp.sum()), n_zero=int(T0.sum()), n_minus=int(Tm.sum()),
                nearest_gap_above=gap_up, nearest_gap_below=gap_dn)


# ---------------------------------------------------------------------------
# tail-alignment diagnostics (closed forms; no solver)
# ---------------------------------------------------------------------------

def alignment_diagnostics(L, tails, rel_tol=1e-9):
    """Per-agent check of the alignment condition for the UNINSURED losses.

    c_k = min_{T+} L_k - max_{T-} L_k is the agent's alignment margin: >= 0
    means its own loss already ranks the planner's tail first. n_viol counts
    the (tail, non-tail) pairs the agent orders the wrong way round.
    """
    Tp, Tm, T0 = tails["Tp"], tails["Tm"], tails["T0"]
    L = np.asarray(L, float)
    tol = rel_tol * max(1.0, float(np.abs(L).max()))
    out = []
    for k in range(L.shape[0]):
        lk = L[k]
        lo = float(lk[Tm].max()) if Tm.any() else -np.inf
        hi = float(lk[Tp].min()) if Tp.any() else np.inf
        nv = int((lk[Tp][:, None] < lk[Tm][None, :] - tol).sum()) if (Tp.any() and Tm.any()) else 0
        t0_spread = float(np.ptp(lk[T0])) if T0.sum() > 1 else 0.0
        aligned = (hi >= lo - tol) and (t0_spread <= tol)
        if T0.any():
            t0 = float(lk[T0].mean())
            aligned = aligned and (hi >= t0 - tol) and (t0 >= lo - tol)
        out.append(dict(c=hi - lo, n_viol=nv, t0_spread=t0_spread, aligned=bool(aligned)))
    return out


def violation_graph(L, tails, rel_tol=1e-9):
    """Bipartite graph on (T+, T-): an edge where SOME agent mis-orders the pair.

    Any Arrow-Debreu subset M that decentralises must cover every edge
    (Proposition E): a pair whose two scenarios are both uninsured keeps its
    order for every portfolio, because the bond shifts both by the same amount.
    """
    Tp, Tm = tails["Tp"], tails["Tm"]
    L = np.asarray(L, float)
    tol = rel_tol * max(1.0, float(np.abs(L).max()))
    adj = np.zeros((int(Tp.sum()), int(Tm.sum())), dtype=bool)
    for k in range(L.shape[0]):
        adj |= L[k][Tp][:, None] < L[k][Tm][None, :] - tol
    return adj, np.flatnonzero(Tp), np.flatnonzero(Tm)


def koenig_min_vertex_cover(adj):
    """Minimum vertex cover of a bipartite graph via maximum matching (Konig).

    adj : bool (nU, nV). Returns (cover_U, cover_V, matching_size); the cover
    size equals the matching size, which is Konig's theorem and is asserted.
    """
    nU, nV = adj.shape
    nbrs = [np.flatnonzero(adj[u]).tolist() for u in range(nU)]
    matchU, matchV = [-1] * nU, [-1] * nV

    def augment(u, seen):
        for v in nbrs[u]:
            if not seen[v]:
                seen[v] = True
                if matchV[v] == -1 or augment(matchV[v], seen):
                    matchU[u], matchV[v] = v, u
                    return True
        return False

    for u in range(nU):
        augment(u, [False] * nV)
    msize = sum(1 for u in range(nU) if matchU[u] != -1)

    # Konig: Z = vertices reachable from unmatched U by alternating paths.
    visU, visV = [False] * nU, [False] * nV
    stack = [u for u in range(nU) if matchU[u] == -1]
    for u in stack:
        visU[u] = True
    while stack:
        u = stack.pop()
        for v in nbrs[u]:
            if v != matchU[u] and not visV[v]:
                visV[v] = True
                w = matchV[v]
                if w != -1 and not visU[w]:
                    visU[w] = True
                    stack.append(w)
    cover_U = [u for u in range(nU) if not visU[u]]
    cover_V = [v for v in range(nV) if visV[v]]
    assert len(cover_U) + len(cover_V) == msize, "Konig cover size != matching size"
    return cover_U, cover_V, msize


def ad_subset_closed_form(L, ell, tails, M_mask, rel_tol=1e-9):
    """Proposition E: does bond + Arrow-Debreu on M achieve Delta = 0?

    Requires T0 subset of M (else returns None: not covered by the closed form).
    Condition (a): every agent's loss is aligned on the UNINSURED scenarios.
    Condition (b): [sum_k lo_k, sum_k hi_k] meets [max_{M n T-} ell, min_{M n T+} ell]
    (collapsing to {v} when T0 is non-empty).
    """
    Tp, Tm, T0 = tails["Tp"], tails["Tm"], tails["T0"]
    M = np.asarray(M_mask, bool)
    if (T0 & ~M).any():
        return None
    L = np.asarray(L, float)
    tol = rel_tol * max(1.0, float(np.abs(L).max()), float(np.abs(ell).max()))
    lo = np.array([L[k][Tm & ~M].max() if (Tm & ~M).any() else -np.inf for k in range(L.shape[0])])
    hi = np.array([L[k][Tp & ~M].min() if (Tp & ~M).any() else np.inf for k in range(L.shape[0])])
    cond_a = bool(np.all(hi >= lo - tol))
    tgt_lo = float(ell[M & Tm].max()) if (M & Tm).any() else -np.inf
    tgt_hi = float(ell[M & Tp].min()) if (M & Tp).any() else np.inf
    if T0.any():
        tgt_lo = max(tgt_lo, tails["level"] - tails["tol"])
        tgt_hi = min(tgt_hi, tails["level"] + tails["tol"])
    s_lo, s_hi = float(lo.sum()), float(hi.sum())
    cond_b = bool(max(s_lo, tgt_lo) <= min(s_hi, tgt_hi) + tol)
    return dict(cond_a=cond_a, cond_b=cond_b, aligned=cond_a and cond_b,
                sum_lo=s_lo, sum_hi=s_hi, target_lo=tgt_lo, target_hi=tgt_hi)


# ---------------------------------------------------------------------------
# instruments
# ---------------------------------------------------------------------------

def build_matrix(vectors):
    """Stack payoff vectors (each length S) as a sparse S x J matrix."""
    if not vectors:
        return None
    return sp.csc_matrix(np.column_stack([np.asarray(v, float).reshape(-1) for v in vectors]))


def theta_bounds(A, payout_bound):
    """Per-instrument position bound so that no single instrument pays more than
    `payout_bound` in any scenario.

    At pi = A' rho_tilde the agent LP is flat along some portfolio directions
    (Eq. 108 is an identity there, not a pin), so dual noise can make a flat
    ray very slightly improving. The box keeps the LP well posed; its effect on
    the objective is at most (dual noise) x (bound), and activity is reported.
    """
    colmax = np.asarray(abs(A).max(axis=0).todense()).reshape(-1)
    colmax = np.maximum(colmax, 1e-12)
    return payout_bound / colmax


# ---------------------------------------------------------------------------
# solver
# ---------------------------------------------------------------------------

_GRB_LADDER = (
    ("barrier-tight", dict(Method=2, BarConvTol=1e-10, FeasibilityTol=1e-9,
                           OptimalityTol=1e-9, Crossover=0)),
    ("barrier-crossover", dict(Method=2, BarConvTol=1e-8, Crossover=-1)),
    ("gurobi-default", dict()),
)


def _solve(prob, solver):
    """Solve an LP; Gurobi gets a tolerance ladder (cf. tail_model._solve).

    Returns the rung used. Accepts optimal_inaccurate only as a last resort and
    says so in the rung name, so a caller can refuse to report it.
    """
    name = "GUROBI" if solver is None else str(solver).upper()
    if name == "GUROBI":
        from gurobi_guard import licence_is_the_problem, solver_error_types
        errors = solver_error_types()
        last, raised = None, False
        # Up to two licence recoveries per LP; see gurobi_guard.py (job 9862345:
        # cvxpy reports a dead licence as "Solver 'GUROBI' failed", and the
        # per-row skip handlers in run_incomplete_experiments would have
        # swallowed it). The rung names returned are unchanged.
        for attempt in range(3):
            for rung, kw in _GRB_LADDER:
                try:
                    # Cold start after a recovery: cvxpy's cached model on
                    # `prob` belongs to the disposed Gurobi environment.
                    prob.solve(solver=cp.GUROBI, warm_start=(attempt == 0), **kw)
                except errors as exc:                       # noqa: PERF203
                    last, raised = f"{rung}: {type(exc).__name__} {exc}", True
                    continue
                if prob.status == "optimal":
                    return rung
                if prob.status == "optimal_inaccurate":
                    last, raised = f"{rung}: optimal_inaccurate", False
                    continue
                last, raised = f"{rung}: status={prob.status}", False
                if prob.status not in ("user_limit", "solver_error"):
                    break
            if prob.status == "optimal_inaccurate":
                return "INACCURATE"
            if not raised or not licence_is_the_problem():
                break
        raise RuntimeError(f"LP failed: {last}")
    # Open-source path (local testing only): the requested solver, then HiGHS
    # through scipy, then CLARABEL. Interior-point codes occasionally stall on
    # these degenerate LPs; HiGHS's simplex does not.
    last = None
    for nm, kw in ((name, {}), ("SCIPY", dict(scipy_options={"method": "highs"})),
                   ("CLARABEL", {})):
        try:
            prob.solve(solver=getattr(cp, nm), **kw)
        except (cp.error.SolverError, AttributeError) as exc:          # noqa: PERF203
            last = f"{nm}: {exc}"
            continue
        if prob.status == "optimal":
            return nm
        last = f"{nm}: status={prob.status}"
    if prob.status == "optimal_inaccurate":
        return "INACCURATE"
    raise RuntimeError(f"LP failed: {last}")


# ---------------------------------------------------------------------------
# Delta(A): the risk-sharing gap
# ---------------------------------------------------------------------------

def risk_sharing_gap(T, A, solver=None, payout_bound=None, clear=True):
    """Delta(A) and the clearing portfolio that attains it.

    Minimises sum_k rho_RA[L_k - A theta_k] over theta with sum_k theta_k = 0.
    Premiums are absent: under clearing they sum to pi' sum_k theta_k = 0 for
    ANY instrument prices, which is why Delta is price-free. Per-agent terms
    are re-evaluated with the exact numpy CVaR, not read off the LP epigraph.
    """
    probs, eps, beta = T["probs"], T["eps"], T["beta"]
    S, N = T["S"], T["N"]
    rho_ell = rho_ra(T["ell"], probs, eps, beta)

    if A is None or A.shape[1] == 0:
        Y = T["L"].copy()
        theta = np.zeros((0, N))
        rung = "closed-form"
    else:
        J = A.shape[1]
        Lmat = T["L"].T                                  # (S, N)
        Th = cp.Variable((J, N))
        t = cp.Variable(N)
        Z = cp.Variable((S, N), nonneg=True)
        Y_expr = Lmat - A @ Th
        t_mat = np.ones((S, 1)) @ cp.reshape(t, (1, N), order="C")
        cons = [Z >= Y_expr - t_mat]
        if clear:
            cons.append(cp.sum(Th, axis=1) == 0)
        if payout_bound is not None:
            tb = theta_bounds(A, payout_bound)
            tb_mat = np.repeat(tb[:, None], N, axis=1)
            cons += [Th <= tb_mat, Th >= -tb_mat]
        risk = (1.0 - eps) * (probs @ Y_expr) + eps * (t + (probs @ Z) / (1.0 - beta))
        prob = cp.Problem(cp.Minimize(cp.sum(risk)), cons)
        rung = _solve(prob, solver)
        theta = np.asarray(Th.value, float)
        Y = T["L"] - (A @ theta).T

    risk_k = np.array([rho_ra(Y[k], probs, eps, beta) for k in range(N)])
    rt = T["rho_tilde"]
    misalign = risk_k - Y @ rt                           # delta_k >= 0
    total = float(risk_k.sum())
    return dict(Delta=total - rho_ell, risk_k=risk_k, misalign_k=misalign,
                theta=theta, Y=Y, rho_ell=rho_ell, rung=rung,
                clearing_residual=(float(np.abs(theta.sum(axis=1)).max()) if theta.size else 0.0))


# ---------------------------------------------------------------------------
# agent objectives and best responses
# ---------------------------------------------------------------------------

def agent_objective(T, k, a, X, theta, A, pi):
    """f_k = (1-eps) E[u + A theta] - pi' theta - eps CVaR_beta[-(u + A theta)].

    Exact numpy evaluation; the same function scores the schedule and the best
    response, so their difference is not polluted by LP epigraph slack.
    """
    probs, eps, beta = T["probs"], T["eps"], T["beta"]
    u = utilities(T["sign"][k:k + 1], T["c"][k:k + 1], T["delta"][k:k + 1],
                  np.array([a], float), np.asarray(X, float).reshape(-1, 1),
                  T["p0"], T["Pi"])[:, 0]
    if A is not None and A.shape[1] > 0:
        th = np.asarray(theta, float).reshape(-1)
        payoff = u + A @ th
        premium = float(np.asarray(pi, float) @ th)
    else:
        payoff, premium = u, 0.0
    return float((1.0 - eps) * (probs @ payoff) - premium - eps * cvar(-payoff, probs, beta))


def best_response(T, k, A, pi, solver=None, payout_bound=None):
    """Agent k's optimal value over (day-ahead a >= 0, real-time X, theta).

    Same feasible set as zavala_decentralized.solve_agent (0 <= X <= cap,
    a >= 0, deviations penalised at delta_k), with r restricted to span(A).
    """
    probs, eps, beta = T["probs"], T["eps"], T["beta"]
    S = T["S"]
    s, c, dl = float(T["sign"][k]), float(T["c"][k]), float(T["delta"][k])
    cap = T["cap"][:, k]
    Pi, p0 = T["Pi"], T["p0"]

    a = cp.Variable(nonneg=True)
    up = cp.Variable(S, nonneg=True)
    un = cp.Variable(S, nonneg=True)
    t = cp.Variable()
    z = cp.Variable(S, nonneg=True)
    dev = up - un
    X = a + dev
    u = s * ((p0 - c) * a + cp.multiply(Pi - c, dev)) - dl * (up + un)
    cons = [X >= 0, X <= cap]
    J = 0 if A is None else A.shape[1]
    th = None
    if J:
        th = cp.Variable(J)
        payoff = u + A @ th
        premium = np.asarray(pi, float) @ th
        if payout_bound is not None:
            tb = theta_bounds(A, payout_bound)
            cons += [th <= tb, th >= -tb]
    else:
        payoff, premium = u, 0.0
    cons.append(z >= -payoff - t)
    obj = (1.0 - eps) * (probs @ payoff) - premium - eps * (t + (probs @ z) / (1.0 - beta))
    prob = cp.Problem(cp.Maximize(obj), cons)
    rung = _solve(prob, solver)

    a_v = float(a.value)
    X_v = np.clip(a_v + np.asarray(up.value - un.value, float).reshape(-1), 0.0, cap)
    th_v = np.asarray(th.value, float).reshape(-1) if J else np.zeros(0)
    V = agent_objective(T, k, a_v, X_v, th_v, A, pi)
    bound_active = False
    if J and payout_bound is not None:
        bound_active = bool(np.any(np.abs(th_v) > 0.999 * theta_bounds(A, payout_bound)))
    return dict(V=V, V_lp=float(prob.value), a=a_v, theta=th_v, rung=rung,
                bound_active=bound_active)


# ---------------------------------------------------------------------------
# U(A): risk uplift
# ---------------------------------------------------------------------------

def uplift(T, A, solver=None, payout_bound=None, gap=None):
    """U(A) with its per-agent decomposition  regret_k = delta_k + g_k.

        delta_k = rho_RA[Y_k] - E_rho_tilde[Y_k] >= 0  misalignment at the schedule
        g_k     = V_k^BR + E_rho_tilde[L_k*]      <= 0  best response vs complete market

    sum_k regret_k = U and sum_k delta_k = Delta (up to the dual-consistency
    residual), giving 0 <= U <= Delta. The per-agent split depends on which
    optimal clearing portfolio the gap LP returned; only the totals are unique.
    """
    if gap is None:
        gap = risk_sharing_gap(T, A, solver=solver, payout_bound=payout_bound)
    N = T["N"]
    rt = T["rho_tilde"]
    pi = (A.T @ rt) if (A is not None and A.shape[1] > 0) else np.zeros(0)
    V, f_sched, a_br, active, rungs = (np.zeros(N), np.zeros(N), np.zeros(N),
                                       np.zeros(N, bool), [])
    for k in range(N):
        br = best_response(T, k, A, pi, solver=solver, payout_bound=payout_bound)
        V[k], a_br[k], active[k] = br["V"], br["a"], br["bound_active"]
        rungs.append(br["rung"])
        th_k = gap["theta"][:, k] if gap["theta"].size else np.zeros(0)
        f_sched[k] = agent_objective(T, k, T["a"][k], T["X"][:, k], th_k, A, pi)
    regret = V - f_sched
    complete_value = -(T["L"] @ rt)                      # -E_rho_tilde[L_k*]
    g = V - complete_value
    return dict(U=float(regret.sum()), regret_k=regret, V_br=V, f_sched=f_sched,
                g_k=g, a_br=a_br, a_sched=T["a"].copy(), bound_active=active,
                rungs=rungs, Delta=gap["Delta"], misalign_k=gap["misalign_k"],
                gap=gap)


def iso_counterparty(T, A, V_br, solver=None, payout_bound=None, slack_rel=1e-7,
                     slack_abs=0.0):
    """Ben's 'risk-adjustment agent': the ISO takes the other side of any
    instrument imbalance, so the clearing constraint is dropped.

    Step 1: each agent's best portfolio at the schedule, unconstrained
            (block-separable LP). With best_k = min_theta rho_RA[L_k - A theta]
            + pi' theta  =  -max_theta f_k(x*, theta),
                U_noclear = sum_k (V_k^BR + best_k)  <=  U(A).
    Step 2: among portfolios within `slack_rel` of each agent's optimum, pick
            the ones minimising the ISO's residual risk
            rho_RA[A sum_k theta_k] - pi' sum_k theta_k  (>= 0).
    The pair (U_noclear, ISO risk cost) prices the trade Ben's comment
    proposes: a counterparty of last resort buys down the make-whole payment
    by taking risk onto its own book.
    """
    probs, eps, beta = T["probs"], T["eps"], T["beta"]
    S, N = T["S"], T["N"]
    rt = T["rho_tilde"]
    J = A.shape[1]
    pi = A.T @ rt
    Lmat = T["L"].T

    def _build():
        Th = cp.Variable((J, N))
        t = cp.Variable(N)
        Z = cp.Variable((S, N), nonneg=True)
        Y = Lmat - A @ Th
        cons = [Z >= Y - np.ones((S, 1)) @ cp.reshape(t, (1, N), order="C")]
        if payout_bound is not None:
            tb = np.repeat(theta_bounds(A, payout_bound)[:, None], N, axis=1)
            cons += [Th <= tb, Th >= -tb]
        cost = (1.0 - eps) * (probs @ Y) + eps * (t + (probs @ Z) / (1.0 - beta)) + pi @ Th
        return Th, cost, cons

    Th, cost, cons = _build()
    p1 = cp.Problem(cp.Minimize(cp.sum(cost)), cons)
    _solve(p1, solver)
    best = np.array([rho_ra(T["L"][k] - A @ Th.value[:, k], probs, eps, beta)
                     + float(pi @ Th.value[:, k]) for k in range(N)])

    Th2, cost2, cons2 = _build()
    # Each agent may sit anywhere within its optimality slack. The slack must
    # be at least the LP's own noise: with a purely relative slack, a small
    # agent's slack (1e-7 x ~1e3 $/h) is below solver precision, the clearing
    # portfolio gets excluded even when it is optimal, and the "ISO risk" is
    # then an artefact (seen in the toy: 65k $/h of ISO risk at U ~ 0).
    scale = np.maximum(1.0, np.abs(best))
    cons2.append(cost2 <= best + np.maximum(slack_rel * scale, slack_abs))
    net = A @ cp.sum(Th2, axis=1)                        # ISO pays this
    tI = cp.Variable()
    zI = cp.Variable(S, nonneg=True)
    cons2.append(zI >= net - tI)
    iso_risk = ((1.0 - eps) * (probs @ net) + eps * (tI + (probs @ zI) / (1.0 - beta))
                - pi @ cp.sum(Th2, axis=1))
    p2 = cp.Problem(cp.Minimize(iso_risk), cons2)
    _solve(p2, solver)
    net_v = A @ np.asarray(Th2.value, float).sum(axis=1)
    iso_cost = rho_ra(net_v, probs, eps, beta) - float(pi @ np.asarray(Th2.value, float).sum(axis=1))
    V_br = np.asarray(V_br, float).reshape(-1)
    return dict(U_noclear=float((V_br + best).sum()), best_sched_cost=best,
                regret_noclear_k=V_br + best, iso_risk_cost=float(iso_cost),
                iso_net_payout_max=float(np.abs(net_v).max()))
