#!/usr/bin/env python
"""Incomplete-insurance-market experiments I0-I8 on IM3 GO-WEST.

Extends paper Section 8: what happens to decentralisation when insurance is
available for only SOME scenarios, or only through a few standard contracts,
and which instruments restore it. Same instance as E1/E2 (summer, hour 18,
S=500, seed 2025, eps=0.3, beta=0.95) so every number is comparable.

Metrics (definitions and proofs: docs/INCOMPLETE_MARKETS.md)
  Delta(A)  risk-sharing gap: min_{theta clears} sum_k rho_RA[L_k - A theta_k]
            - rho_RA[ell*]. Price-free, monotone in the instrument span, zero
            iff every agent's insured loss is tail-aligned with the planner.
  U(A)      risk uplift: least total make-whole payment that sustains the
            planner's schedule as an equilibrium with instruments A at the
            paper's prices (107) and pi = A' rho_tilde. 0 <= U <= Delta.

Experiments
  I0  Validation on IM3: Eq. (110), dual consistency, Theorem 6 (U(complete)=0),
      Proposition D (agent swaps close the gap), bond neutrality; headline gap
      and uplift of the energy-only market, beside E1's value of insurance.
  I1  Coverage curves: Arrow-Debreu securities for m of the 500 scenarios,
      chosen tail-first, cover-first, non-tail-first, and at random.
  I2  The theory, checked: per-agent tail alignment, the violation graph and
      its Konig cover, Proposition E's closed form against the LP, and
      Proposition F (one tail certificate).
  I3  Instrument families: ISO tail certificates, options on the system loss,
      RT-price swaps/options, weather and load indices, proxy revenue swaps by
      technology and by agent, complete markets.
  I4  Greedy market design: from the market-instrument library, add whichever
      instrument most reduces Delta; report U along the path.
  I5  Who is left exposed: misalignment and regret by technology.
  I6  Risk aversion: Delta and U across eps and beta.
  I7  The ISO as counterparty of last resort (the "risk-adjustment agent").
  I8  Season / delivery-hour robustness on the four seasonal instances.
  I9  Is risk-aware clearing still worth it when insurance is incomplete?
      The same risk-averse agents score the risk-aware and risk-neutral
      allocations under each instrument set; with complete sharing the
      difference is E1's value of insurance, so I9 shows how much of E1
      survives with only the contracts a real market could offer.

Usage
    python run_incomplete_experiments.py --experiments I0 I1 I2 I3 I4 I5 I6 I7 I8 \
        --scenarios 500 --eps 0.3 --beta 0.95 --seed 2025 --solver GUROBI \
        --hour-of-day 18 --season summer --tag incomplete_S500
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np

import im3_data as D
import im3_experiments as X
import incomplete_markets as IM


class Reporter:
    def __init__(self, logfile=None):
        self.logfile, self.fails = logfile, 0

    def __call__(self, msg=""):
        print(msg, flush=True)
        if self.logfile:
            with open(self.logfile, "a", encoding="utf-8") as f:
                f.write(str(msg) + "\n")

    def check(self, label, ok, detail=""):
        ok = bool(ok)
        self.fails += 0 if ok else 1
        self(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"   {detail}" if detail else ""))
        return ok


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return _json_safe(o.tolist())
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ---------------------------------------------------------------------------
# the instrument library
# ---------------------------------------------------------------------------

QS_UP = (0.5, 0.75, 0.9, 0.95, 0.975, 0.99)
QS_PRICE_CALL = (0.5, 0.75, 0.9, 0.95, 0.99)
QS_PRICE_PUT = (0.01, 0.05, 0.1, 0.25, 0.5)
QS_IDX_PUT = (0.05, 0.25, 0.5)
QS_IDX_CALL = (0.5, 0.75, 0.95)


def build_library(P, T, tails):
    """Every candidate instrument as a payoff vector over the S scenarios.

    Families mirror what exists or could exist:
      ISO   instruments the operator can issue because it computes them while
            clearing: the tail certificate 1{w in T+}, the tilt density
            gamma/rho, digitals and calls on the system loss ell*.
      EXCH  exchange-style contracts on observables: RT-price swap/calls/puts,
            swaps and options on renewable, solar, wind and load indices.
      PRS   proxy revenue swaps: by technology (real products since 2016) and
            per agent (the spanning construction of Proposition D).
    A constant payoff is an ALIAS of the bond, and a payoff identical to one
    already in the library is an alias of that one. Aliases are kept, not
    dropped: a technology with a single agent has prs_<tech> == agent_swap:k,
    and dropping the duplicate silently removed that agent from every family
    that names it (caught by the Proposition D gate in the smoke test).
    """
    probs = T["probs"]
    S = T["S"]
    lib, fam, alias = {}, {}, {}

    def add(name, v, family):
        v = np.asarray(v, float).reshape(-1)
        if name != "bond" and np.ptp(v) <= 1e-9 * max(1.0, float(np.abs(v).max())):
            alias[name] = "bond"
            return
        for k2, v2 in lib.items():
            if np.allclose(v, v2, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(v).max()))):
                alias[name] = k2
                return
        lib[name], fam[name] = v, family

    add("bond", np.ones(S), "base")

    ell, Pi = T["ell"], T["Pi"]
    meta = P.get("meta") or {}
    tech = T["tech"]
    m = T["m"]
    gbar = np.asarray(P["gbar"], float)
    dbar = np.asarray(P["dbar"], float)
    is_solar = np.array([tech[j] == "solar" for j in range(m)])
    is_wind = np.array([tech[j] == "wind" for j in range(m)])
    idx = dict(ren=gbar[:, is_solar | is_wind].sum(1), solar=gbar[:, is_solar].sum(1),
               wind=gbar[:, is_wind].sum(1), load=dbar.sum(1))

    # ISO-issued
    add("tail_cert", tails["Tp"].astype(float), "ISO")
    gam = np.asarray(P["gamma"], float).reshape(-1)
    if gam.max() > 0:
        add("tilt", gam / probs / max(float((gam / probs).max()), 1e-300), "ISO")
    add("swap_ell", ell, "ISO")
    for q in QS_UP:
        K = IM.weighted_quantile(ell, probs, q)
        add(f"dig_ell@{q}", (ell >= K).astype(float), "ISO")
        add(f"call_ell@{q}", np.maximum(ell - K, 0.0), "ISO")

    # exchange-style: RT price
    add("swap_price", Pi, "EXCH-price")
    for q in QS_PRICE_CALL:
        add(f"call_price@{q}", np.maximum(Pi - IM.weighted_quantile(Pi, probs, q), 0.0), "EXCH-price")
    for q in QS_PRICE_PUT:
        add(f"put_price@{q}", np.maximum(IM.weighted_quantile(Pi, probs, q) - Pi, 0.0), "EXCH-price")

    # exchange-style: weather and load indices
    for nm in ("ren", "solar", "wind", "load"):
        v = idx[nm]
        famname = "EXCH-load" if nm == "load" else "EXCH-weather"
        add(f"swap_{nm}", v, famname)
        for q in QS_IDX_PUT:
            add(f"put_{nm}@{q}", np.maximum(IM.weighted_quantile(v, probs, q) - v, 0.0), famname)
        for q in QS_IDX_CALL:
            add(f"call_{nm}@{q}", np.maximum(v - IM.weighted_quantile(v, probs, q), 0.0), famname)

    # proxy revenue swaps
    for t in dict.fromkeys(tech):
        add(f"prs_{t}", T["L"][[k for k in range(T["N"]) if tech[k] == t]].sum(0), "PRS-tech")
    for k in range(T["N"]):
        add(f"agent_swap:{k}", T["L"][k], "PRS-agent")
    return lib, fam, alias


def build_families(lib, fam, alias, T, tails):
    """Named instrument sets. Names may be aliases; Ctx.matrix resolves them."""
    names_all = list(lib) + list(alias)
    fam_of = lambda n: fam[alias.get(n, n)] if alias.get(n, n) in fam else "base"
    have = lambda prefix: [n for n in names_all if n.startswith(prefix)]
    known = lambda *ns: [n for n in ns if n in names_all]
    iso_ladder = ["bond"] + have("dig_ell@")
    iso_opts = ["bond"] + known("swap_ell") + have("call_ell@")
    iso_all = list(dict.fromkeys(["bond"] + known("tail_cert", "tilt") + iso_ladder + iso_opts))
    price_swap = ["bond"] + known("swap_price")
    price_opts = list(dict.fromkeys(price_swap + have("call_price@") + have("put_price@")))
    weather = ["bond"] + [n for n in names_all if fam_of(n) == "EXCH-weather"
                          and not n.startswith(("prs_", "agent_swap:"))]
    load_idx = ["bond"] + [n for n in names_all if fam_of(n) == "EXCH-load"
                           and not n.startswith(("prs_", "agent_swap:"))]
    exch_all = list(dict.fromkeys(price_opts + weather + load_idx))
    tech_prs = ["bond"] + have("prs_")
    agent_nc = ["bond"] + [f"agent_swap:{k}" for k in range(T["N"]) if not T["is_const"][k]]
    agent_all = ["bond"] + [f"agent_swap:{k}" for k in range(T["N"])]
    complete = ["bond"] + [f"AD:{w}" for w in range(T["S"])]
    F = {
        "energy_only": [],
        "bond": ["bond"],
        "tail_cert": ["bond"] + known("tail_cert"),
        "tilt": ["bond"] + known("tilt"),
        "iso_ladder": iso_ladder,
        "iso_options": iso_opts,
        "iso_all": iso_all,
        "price_swap": price_swap,
        "price_options": price_opts,
        "weather_index": weather,
        "load_index": load_idx,
        "exchange_all": exch_all,
        "tech_PRS": tech_prs,
        "tech_PRS+tail_cert": list(dict.fromkeys(tech_prs + ["tail_cert"])),
        "exchange_all+iso_all": list(dict.fromkeys(exch_all + iso_all)),
        "agent_PRS_nonconst": agent_nc,
        "agent_PRS": agent_all,
        "complete": complete,
    }
    if tails["n_zero"] > 0:
        tie = [f"AD:{w}" for w in np.flatnonzero(tails["T0"])]
        for nm in ("tail_cert", "iso_all", "exchange_all", "tech_PRS"):
            F[f"{nm}+tieAD"] = list(dict.fromkeys(F[nm] + tie))
    return F


# ---------------------------------------------------------------------------
# context: one cleared instance and everything derived from it
# ---------------------------------------------------------------------------

class Ctx:
    def __init__(self, P, args, rep, label="headline", agent_eps=None, agent_beta=None):
        self.P, self.args, self.rep, self.label = P, args, rep, label
        self.T = IM.agent_table(P, agent_eps=agent_eps, agent_beta=agent_beta)
        T = self.T
        self.rho_ell = IM.rho_ra(T["ell"], T["probs"], T["eps"], T["beta"])
        self.scale = max(1.0, abs(self.rho_ell))
        self.tol = args.tol_rel * self.scale
        self.PB = args.payout_mult * float(np.abs(T["ell"]).max())
        self.tails = IM.tail_sets(T["ell"], T["probs"], T["beta"])
        self.lib, self.fam, self.alias = build_library(P, T, self.tails)
        self.families = build_families(self.lib, self.fam, self.alias, T, self.tails)
        self._gap, self._up = {}, {}

    def resolve(self, names):
        """Distinct underlying instruments, in order, with aliases resolved."""
        return list(dict.fromkeys(self.alias.get(n, n) for n in names))

    def vec(self, name):
        name = self.alias.get(name, name)
        if name.startswith("AD:"):
            e = np.zeros(self.T["S"])
            e[int(name[3:])] = 1.0
            return e
        return self.lib[name]

    def matrix(self, names):
        names = self.resolve(names)
        return IM.build_matrix([self.vec(n) for n in names]) if names else None

    def gap(self, names):
        names = self.resolve(names)
        key = tuple(names)
        if key not in self._gap:
            self._gap[key] = IM.risk_sharing_gap(self.T, self.matrix(names),
                                                 solver=self.args.solver,
                                                 payout_bound=self.PB)
        return self._gap[key]

    def up(self, names):
        names = self.resolve(names)
        key = tuple(names)
        if key not in self._up:
            A = self.matrix(names)
            self._up[key] = IM.uplift(self.T, A, solver=self.args.solver,
                                      payout_bound=self.PB, gap=self.gap(names))
        return self._up[key]

    def rank(self, names):
        if not names:
            return 0
        A = self.matrix(names)
        return int(np.linalg.matrix_rank(A.toarray()))

    def by_tech(self, vec):
        out = {}
        for k, t in enumerate(self.T["tech"]):
            out[t] = out.get(t, 0.0) + float(vec[k])
        return out

    def row(self, name, names, uplift=True):
        g = self.gap(names)
        r = dict(set=name, J=len(self.resolve(names)), rank=self.rank(names), Delta=g["Delta"],
                 Delta_rel=g["Delta"] / self.scale, gap_rung=g["rung"],
                 clearing_residual=g["clearing_residual"],
                 misalign_by_tech=self.by_tech(g["misalign_k"]))
        if uplift:
            u = self.up(names)
            r.update(U=u["U"], regret_by_tech=self.by_tech(u["regret_k"]),
                     g_by_tech=self.by_tech(u["g_k"]),
                     n_agents_regret=int((u["regret_k"] > self.tol).sum()),
                     bound_active=int(np.sum(u["bound_active"])),
                     inaccurate=int(sum(1 for x in u["rungs"] if x == "INACCURATE")),
                     da_shift_max=float(np.max(np.abs(u["a_br"] - u["a_sched"]))))
        return r


_CLEARED = {}


def clear_instance(args, rep, eps=None, beta=None, season=None, hour=None):
    """Build and clear one IM3 instance. Cached: I6 and I9 share planner solves."""
    eps = args.eps if eps is None else eps
    beta = args.beta if beta is None else beta
    key = (float(eps), float(beta), season or args.season,
           args.hour_of_day if hour is None else hour, args.scenarios, args.seed)
    if key in _CLEARED:
        return _CLEARED[key]
    inst = D.build_instance(
        n_scenarios=args.scenarios, num_solar=args.num_solar, num_wind=args.num_wind,
        num_thermal=args.num_thermal,
        hour_of_day=args.hour_of_day if hour is None else hour,
        season=(None if (season or args.season) == "all" else (season or args.season)),
        sampling="conditional", renewable_scale=1.0, seed=args.seed)
    t0 = time.time()
    P = X.clear(inst, eps, beta, args.solver)
    rep(f"  planner cleared in {time.time() - t0:.1f}s  (eps={eps}, beta={beta},"
        f" season={season or args.season}, hour={args.hour_of_day if hour is None else hour})")
    _CLEARED[key] = (inst, P)
    return inst, P


def _fmt(x, w=12, p=2):
    return f"{x:>{w},.{p}f}" if np.isfinite(x) else f"{'n/a':>{w}}"


# ---------------------------------------------------------------------------
# I0 : validation and headline
# ---------------------------------------------------------------------------

def exp_I0(C, inst, args, rep):
    rep("\n" + "=" * 78)
    rep("I0  Validation on IM3, and the headline gap")
    rep("=" * 78)
    T, P = C.T, C.P
    probs = T["probs"]
    res = {}

    d110 = float(np.abs(T["L"].sum(0) - T["ell"]).max())
    rep.check("Eq.(110)  sum_k L_k(w) = ell*(w)", d110 < 1e-7 * C.scale, f"max|diff| = {d110:.3e}")
    dual = abs(float(T["rho_tilde"] @ T["ell"]) - C.rho_ell)
    rep.check("dual consistency  E_rho_tilde[ell*] = rho_RA[ell*]  (planner KKT 77)",
              dual < 1e-6 * C.scale, f"|diff| = {dual:.3e} on {C.scale:,.0f}")
    rep(f"  [info] sum(rho_tilde) before normalisation = {T['rho_tilde_sum']:.12f}")
    neg = int((T["a"] < -1e-6).sum())
    rep.check("planner day-ahead quantities are >= 0 (agents' feasible set)", neg == 0,
              f"{neg} negative")
    tl = C.tails
    ng = int((P["gamma"] > 1e-9 * max(P["gamma"].max(), 1e-300)).sum())
    rep(f"\n  planner tail (from ell*, robust to the solver's dual choice):")
    rep(f"    |T+| = {tl['n_plus']}   |T0| (tied at VaR, need equality) = {tl['n_zero']}"
        f"   |T-| = {tl['n_minus']}")
    rep(f"    nearest loss gaps around the VaR level: above {tl['nearest_gap_above']:,.2f}"
        f"   below {tl['nearest_gap_below']:,.2f} $/h")
    rep(f"    solver's gamma > 0 on {ng} scenarios (cf. E1's '26 of 500')")
    res["tails"] = dict(n_plus=tl["n_plus"], n_zero=tl["n_zero"], n_minus=tl["n_minus"],
                        level=tl["level"], gap_above=tl["nearest_gap_above"],
                        gap_below=tl["nearest_gap_below"], gamma_positive=ng,
                        T0=np.flatnonzero(tl["T0"]).tolist())

    tech_counts = ", ".join("%s:%d" % (t, T["tech"].count(t)) for t in dict.fromkeys(T["tech"]))
    rep(f"\n  agents: {T['N']}  ({tech_counts})")
    rep(f"  agents with a CONSTANT loss across scenarios (trivially aligned): "
        f"{int(T['is_const'].sum())}  -> {[T['labels'][k] for k in np.flatnonzero(T['is_const'])]}")
    rep(f"  instrument library: {len(C.lib)} distinct payoffs after dropping constants/duplicates")

    rep("\n  identities the theory guarantees (abort if the Delta machinery breaks):")
    rows = {}
    for nm in ("energy_only", "bond", "complete", "agent_PRS", "agent_PRS_nonconst"):
        rows[nm] = C.gap(C.families[nm])
        rep(f"    Delta[{nm:<20}] = {rows[nm]['Delta']:16,.4f} $/h   ({rows[nm]['rung']})")
    ok = rep.check("bond neutrality  Delta(bond) = Delta(energy only)",
                   abs(rows["bond"]["Delta"] - rows["energy_only"]["Delta"]) < C.tol)
    ok &= rep.check("Theorem: Delta(complete AD market) = 0",
                    abs(rows["complete"]["Delta"]) < C.tol, f"{rows['complete']['Delta']:.3e}")
    ok &= rep.check("Proposition D: Delta(per-agent proxy revenue swaps) = 0",
                    abs(rows["agent_PRS"]["Delta"]) < C.tol, f"{rows['agent_PRS']['Delta']:.3e}")
    n_nc = len(C.resolve(C.families["agent_PRS_nonconst"])) - 1
    ok &= rep.check("Proposition D: non-constant agents' swaps suffice",
                    abs(rows["agent_PRS_nonconst"]["Delta"]) < C.tol,
                    f"{rows['agent_PRS_nonconst']['Delta']:.3e} with {n_nc} instruments"
                    f" (vs {T['S']} Arrow-Debreu securities)")
    if not ok:
        raise RuntimeError("Delta identities failed -- the gap LP is wrong; stopping")

    rep("\n  equilibrium test, Theorem 6 on IM3 (never run on real data before):")
    u_c = C.up(C.families["complete"])
    rep.check("U(complete) = 0   (planner schedule is an R-SCER with full insurance)",
              abs(u_c["U"]) < C.tol, f"U = {u_c['U']:.4e} $/h, "
              f"max agent regret {float(np.max(np.abs(u_c['regret_k']))):.3e}")
    u_e = C.up(C.families["energy_only"])
    u_b = C.up(C.families["bond"])
    rep.check("bond neutrality  U(bond) = U(energy only)", abs(u_b["U"] - u_e["U"]) < C.tol)
    rep.check("0 <= U <= Delta  (Proposition G)", -C.tol <= u_e["U"] <= rows["energy_only"]["Delta"] + C.tol)
    rep.check("every g_k <= 0  (no agent beats its complete-market value)",
              float(u_e["g_k"].max()) <= C.tol, f"max g_k = {float(u_e['g_k'].max()):.3e}")

    rep("\n  HEADLINE -- the energy-only market at the risk-aware schedule:")
    rep(f"    risk-sharing gap  Delta(energy only) = {rows['energy_only']['Delta']:14,.2f} $/h")
    rep(f"    risk uplift       U(energy only)     = {u_e['U']:14,.2f} $/h")
    rep(f"    agents with positive regret            : {int((u_e['regret_k'] > C.tol).sum())} of {T['N']}")
    res.update(Delta_energy_only=rows["energy_only"]["Delta"], U_energy_only=u_e["U"],
               U_complete=u_c["U"], Delta_complete=rows["complete"]["Delta"],
               Delta_agent_PRS=rows["agent_PRS"]["Delta"],
               Delta_agent_PRS_nonconst=rows["agent_PRS_nonconst"]["Delta"],
               n_agent_PRS_nonconst=n_nc,
               eq110=d110, dual_consistency=dual, scale=C.scale, tol=C.tol,
               regret_energy_only=u_e["regret_k"], misalign_energy_only=u_e["misalign_k"],
               g_energy_only=u_e["g_k"], labels=T["labels"])

    # Eq. (94) is sufficient, not necessary: agents whose own tail disagrees
    # with the planner's can still have zero regret.
    diag = IM.alignment_diagnostics(T["L"], C.tails)
    misaligned_zero_regret = [T["labels"][k] for k in range(T["N"])
                              if not diag[k]["aligned"] and u_e["regret_k"][k] <= C.tol]
    rep(f"\n  agents whose own loss is NOT tail-aligned but whose regret is 0:"
        f" {len(misaligned_zero_regret)}")
    if misaligned_zero_regret:
        rep(f"    {misaligned_zero_regret}")
        rep("    -> Eq. (94) (gamma_k = gamma for all k) is sufficient, not necessary.")
    res["misaligned_but_zero_regret"] = misaligned_zero_regret

    if args.with_e1:
        rep("\n  E1's value of the insurance market, recomputed in this run for comparison:")
        v = X.insurance_value(inst, T["eps"], T["beta"], args.solver)
        rep(f"    rho_RA[RN commitment] - rho_RA[RA commitment] = {v['gap']:14,.2f} $/h")
        rep("    (E1 compares two ALLOCATIONS under the planner's measure; Delta and U")
        rep("     price the SAME allocation under the agents' own measures. Different")
        rep("     questions, same units.)")
        res["E1_gap"] = v["gap"]
    return res


# ---------------------------------------------------------------------------
# I1 : coverage curves for Arrow-Debreu subsets
# ---------------------------------------------------------------------------

def _orderings(C, args):
    T, tl = C.T, C.tails
    S = T["S"]
    ell = T["ell"]
    rng = np.random.default_rng(args.seed + 17)
    orders = {}
    tail_first = np.lexsort((-ell, -(tl["Tp"] | tl["T0"]).astype(int)))
    orders["tail_first"] = tail_first
    adj, Uidx, Vidx = IM.violation_graph(T["L"], tl)
    cU, cV, _ = IM.koenig_min_vertex_cover(adj)
    cover = list(np.flatnonzero(tl["T0"])) + list(Uidx[cU]) + list(Vidx[cV])
    deg = np.zeros(S)
    deg[Uidx] += adj.sum(1)
    deg[Vidx] += adj.sum(0)
    rest = [w for w in np.argsort(-deg, kind="stable") if w not in set(cover)]
    orders["cover_first"] = np.array(list(dict.fromkeys(cover + rest)))
    orders["nontail_first"] = np.argsort(ell, kind="stable")
    for r in range(args.random_draws):
        orders[f"random{r}"] = rng.permutation(S)
    return orders, len(cover)


def exp_I1(C, args, rep):
    rep("\n" + "=" * 78)
    rep("I1  How many Arrow-Debreu securities, and WHICH ones?")
    rep("=" * 78)
    rep("Bond + AD securities on the first m scenarios of each ordering. Delta is")
    rep("price-free and monotone in m; U is computed at a subset of sizes.")
    S = C.T["S"]
    orders, ncover = _orderings(C, args)
    sizes = sorted(set([m for m in args.ad_sizes if m <= S] + [ncover, S]))
    usizes = sorted(set([m for m in args.uplift_sizes if m <= S] + [ncover]))
    out = dict(sizes=sizes, uplift_sizes=usizes, cover_size=ncover, curves={})
    for oname, order in orders.items():
        is_rand = oname.startswith("random")
        do_u = (not is_rand) or int(oname[6:]) < args.uplift_random_draws
        curve = []
        for m in sizes:
            names = ["bond"] + [f"AD:{w}" for w in order[:m]]
            g = C.gap(names)
            M = np.zeros(S, bool)
            M[order[:m]] = True
            cf = IM.ad_subset_closed_form(C.T["L"], C.T["ell"], C.tails, M)
            row = dict(m=m, Delta=g["Delta"], closed_form=(None if cf is None else cf["aligned"]),
                       cond_a=(None if cf is None else cf["cond_a"]),
                       cond_b=(None if cf is None else cf["cond_b"]))
            if do_u and m in usizes:
                row["U"] = C.up(names)["U"]
            curve.append(row)
        out["curves"][oname] = curve
        mz = next((r["m"] for r in curve if r["Delta"] <= C.tol), None)
        rep(f"\n  {oname:<14} smallest m with Delta = 0: {mz}")
        for r in curve:
            rep(f"    m={r['m']:>4}  Delta {_fmt(r['Delta'], 14)}"
                + (f"  U {_fmt(r['U'], 14)}" if "U" in r else "")
                + (f"  closed-form aligned={r['closed_form']} (a={r['cond_a']}, b={r['cond_b']})"
                   if r["closed_form"] is not None else ""))
        out["curves"][oname + "_mzero"] = mz
    for oname in orders:
        d = [r["Delta"] for r in out["curves"][oname]]
        mono = all(d[i + 1] <= d[i] + C.tol for i in range(len(d) - 1))
        rep.check(f"Delta monotone in m along '{oname}'", mono)
    return out


# ---------------------------------------------------------------------------
# I2 : the theory, checked
# ---------------------------------------------------------------------------

def exp_I2(C, args, rep, i1=None):
    rep("\n" + "=" * 78)
    rep("I2  Tail alignment, the violation graph, and the closed forms")
    rep("=" * 78)
    T, tl = C.T, C.tails
    diag = IM.alignment_diagnostics(T["L"], tl)
    rep(f"\n  per-agent alignment margin c_k = min_T+ L_k - max_T- L_k  (>= 0: aligned)")
    rep(f"  {'agent':<26}{'c_k $/h':>16}{'mis-ordered pairs':>20}{'aligned':>10}")
    for k in range(T["N"]):
        rep(f"  {T['labels'][k]:<26}{diag[k]['c']:>16,.2f}{diag[k]['n_viol']:>20,}"
            f"{str(diag[k]['aligned']):>10}")
    npairs = int(tl["Tp"].sum() * tl["Tm"].sum())
    rep(f"  ({npairs:,} (tail, non-tail) pairs per agent)")
    sum_c = float(sum(d["c"] for d in diag))
    out = dict(per_agent=[dict(label=T["labels"][k], **diag[k]) for k in range(T["N"])],
               sum_c=sum_c, pairs_per_agent=npairs)

    rep("\n  Proposition F -- ONE tail certificate 1{w in T+} plus the bond:")
    rep(f"    Delta = 0  iff  sum_k c_k >= 0  (needs T0 empty)."
        f"   sum_k c_k = {sum_c:,.2f} $/h")
    if "tail_cert" in C.families:
        gc = C.gap(C.families["tail_cert"])
        rep(f"    LP: Delta(tail certificate) = {gc['Delta']:,.2f} $/h")
        if tl["n_zero"] == 0:
            rep.check("Proposition F closed form agrees with the LP",
                      (gc["Delta"] <= C.tol) == (sum_c >= -C.tol))
        else:
            rep(f"    (T0 has {tl['n_zero']} scenarios, so F's closed form does not apply;"
                f" see the '+tieAD' rows in I3)")
        out["Delta_tail_cert"] = gc["Delta"]

    adj, Uidx, Vidx = IM.violation_graph(T["L"], tl)
    cU, cV, msz = IM.koenig_min_vertex_cover(adj)
    M = np.zeros(T["S"], bool)
    M[Uidx[cU]] = True
    M[Vidx[cV]] = True
    M |= tl["T0"]
    cf = IM.ad_subset_closed_form(T["L"], T["ell"], tl, M)
    gcov = C.gap(["bond"] + [f"AD:{w}" for w in np.flatnonzero(M)])
    rep("\n  Proposition E -- the violation graph on (T+, T-):")
    rep(f"    edges (pairs some agent mis-orders): {int(adj.sum()):,} of {adj.size:,}")
    rep(f"    maximum matching = minimum vertex cover (Konig) = {msz}"
        f"   ({len(cU)} tail + {len(cV)} non-tail scenarios)")
    rep(f"    => ANY Arrow-Debreu subset that decentralises has >= {msz} securities")
    rep(f"    the cover (+T0) satisfies (a); aggregate condition (b): {cf['cond_b']}")
    rep(f"      sum_k lo_k = {cf['sum_lo']:,.2f}   sum_k hi_k = {cf['sum_hi']:,.2f}"
        f"   target [{cf['target_lo']:,.2f}, {cf['target_hi']:,.2f}]")
    rep(f"    LP: Delta(bond + AD on the cover) = {gcov['Delta']:,.2f} $/h")
    out.update(violation_edges=int(adj.sum()), violation_pairs=int(adj.size),
               koenig_cover=msz, cover_tail=len(cU), cover_nontail=len(cV),
               cover_cond_b=cf["cond_b"], Delta_cover=gcov["Delta"])
    if i1 is not None:
        agree = tested = 0
        for oname, curve in i1["curves"].items():
            if not isinstance(curve, list):
                continue
            for r in curve:
                if r.get("closed_form") is None:
                    continue
                tested += 1
                agree += int(r["closed_form"] == (r["Delta"] <= C.tol))
        rep.check("Proposition E closed form agrees with the LP on every I1 set",
                  agree == tested, f"{agree}/{tested}")
        out["closed_form_agree"], out["closed_form_tested"] = agree, tested
    return out


# ---------------------------------------------------------------------------
# I3 : instrument families
# ---------------------------------------------------------------------------

def exp_I3(C, args, rep):
    rep("\n" + "=" * 78)
    rep("I3  Which standard contracts restore decentralisation?")
    rep("=" * 78)
    rep(f"  {'instrument set':<26}{'J':>5}{'rank':>6}{'Delta $/h':>16}{'U $/h':>16}"
        f"{'agents>0':>10}{'Delta closed':>14}")
    rows = []
    d0 = C.gap(C.families["energy_only"])["Delta"]
    for nm, names in C.families.items():
        if nm in ("bond",):
            continue
        try:
            r = C.row(nm, names, uplift=True)
        except Exception as exc:                                    # noqa: BLE001
            rep(f"  {nm:<26} [skip] {type(exc).__name__}: {exc}")
            continue
        r["share_closed"] = (1.0 - r["Delta"] / d0) if d0 > C.tol else float("nan")
        rows.append(r)
        rep(f"  {nm:<26}{r['J']:>5}{r['rank']:>6}{_fmt(r['Delta'], 16)}{_fmt(r['U'], 16)}"
            f"{r['n_agents_regret']:>10}{100 * r['share_closed']:>13.1f}%"
            + ("  [bound active]" if r["bound_active"] else "")
            + ("  [inaccurate]" if r["inaccurate"] else ""))
    rep("\n  rank = dimension of the payoff span, the number that actually matters.")
    for r in rows:
        if r["U"] > r["Delta"] + C.tol:
            rep.check(f"U <= Delta for {r['set']}", False, f"U {r['U']:.3f} > Delta {r['Delta']:.3f}")
    return dict(rows=rows)


# ---------------------------------------------------------------------------
# I4 : greedy market design
# ---------------------------------------------------------------------------

def exp_I4(C, args, rep):
    rep("\n" + "=" * 78)
    rep("I4  Greedy market design: which few contracts close the most gap?")
    rep("=" * 78)
    cands = [n for n in C.lib if n != "bond" and not n.startswith("agent_swap:")]
    rep(f"  candidates: {len(cands)} market instruments (ISO, exchange, technology PRS);"
        f" per-agent swaps and AD securities excluded")
    chosen, path = ["bond"], []
    d_prev = C.gap(chosen)["Delta"]
    path.append(dict(step=0, added=None, Delta=d_prev, U=C.up(chosen)["U"]))
    rep(f"    step  0  {'(bond only)':<24}  Delta {_fmt(d_prev, 14)}  U {_fmt(path[0]['U'], 14)}")
    for step in range(1, args.greedy_steps + 1):
        best, best_d = None, d_prev
        for nm in cands:
            if nm in chosen:
                continue
            try:
                dg = C.gap(chosen + [nm])["Delta"]
            except Exception as exc:                                # noqa: BLE001
                rep(f"      [skip candidate] {nm}: {type(exc).__name__}: {exc}")
                continue
            if dg < best_d - C.tol:
                best, best_d = nm, dg
        if best is None:
            rep("    no remaining instrument reduces Delta; stopping")
            break
        chosen.append(best)
        u = C.up(chosen)["U"]
        path.append(dict(step=step, added=best, family=C.fam[best], Delta=best_d, U=u))
        rep(f"    step {step:>2}  +{best:<24} Delta {_fmt(best_d, 14)}  U {_fmt(u, 14)}"
            f"   [{C.fam[best]}]")
        d_prev = best_d
        if best_d <= C.tol:
            rep("    Delta = 0 reached")
            break
    return dict(path=path, chosen=chosen, n_candidates=len(cands))


# ---------------------------------------------------------------------------
# I5 : incidence
# ---------------------------------------------------------------------------

def exp_I5(C, args, rep, i4=None):
    rep("\n" + "=" * 78)
    rep("I5  Who is left exposed?  (per-technology misalignment and regret)")
    rep("=" * 78)
    sets = ["energy_only", "tail_cert", "price_options", "exchange_all", "tech_PRS", "iso_all"]
    sets = [s for s in sets if s in C.families]
    if i4 and len(i4["chosen"]) > 1:
        C.families["greedy_best"] = i4["chosen"]
        sets.append("greedy_best")
    techs = list(dict.fromkeys(C.T["tech"]))
    out = {}
    for nm in sets:
        try:
            u = C.up(C.families[nm])
        except Exception as exc:                                    # noqa: BLE001
            rep(f"\n  {nm}: [skip] {type(exc).__name__}: {exc}")
            continue
        mis, reg = C.by_tech(u["misalign_k"]), C.by_tech(u["regret_k"])
        out[nm] = dict(misalign=mis, regret=reg, g=C.by_tech(u["g_k"]))
        rep(f"\n  {nm}")
        rep(f"    {'technology':<24}{'misalign delta_k':>18}{'regret':>14}")
        for t in techs:
            rep(f"    {t:<24}{mis[t]:>18,.2f}{reg[t]:>14,.2f}")
    return out


# ---------------------------------------------------------------------------
# I6 : risk aversion
# ---------------------------------------------------------------------------

def exp_I6(args, rep):
    rep("\n" + "=" * 78)
    rep("I6  How the gap scales with risk aversion")
    rep("=" * 78)
    sets = ["energy_only", "tail_cert", "price_options", "exchange_all", "iso_all",
            "tech_PRS", "agent_PRS_nonconst", "complete"]
    u_sets = ["energy_only", "tail_cert", "exchange_all", "tech_PRS"]
    grid = [(e, args.beta) for e in args.eps_sweep] + \
           [(args.eps, b) for b in args.beta_sweep if b != args.beta]
    rows = []
    for e, b in grid:
        try:
            _, P = clear_instance(args, rep, eps=e, beta=b)
            Cx = Ctx(P, args, rep, label=f"eps{e}_beta{b}")
            r = dict(eps=e, beta=b, tail=Cx.tails["n_plus"], tie=Cx.tails["n_zero"])
            for nm in sets:
                if nm in Cx.families:
                    r[f"Delta_{nm}"] = Cx.gap(Cx.families[nm])["Delta"]
            for nm in u_sets:
                if nm in Cx.families:
                    r[f"U_{nm}"] = Cx.up(Cx.families[nm])["U"]
            rows.append(r)
            rep(f"  eps={e:<4} beta={b:<5} |T+|={r['tail']:>3} |T0|={r['tie']}"
                f"  Delta: none {_fmt(r['Delta_energy_only'])}"
                f"  cert {_fmt(r.get('Delta_tail_cert', np.nan))}"
                f"  exch {_fmt(r.get('Delta_exchange_all', np.nan))}"
                f"  techPRS {_fmt(r.get('Delta_tech_PRS', np.nan))}"
                f"  |  U none {_fmt(r.get('U_energy_only', np.nan))}")
        except Exception as exc:                                    # noqa: BLE001
            rep(f"  [skip] eps={e} beta={b}: {type(exc).__name__}: {exc}")
    return dict(rows=rows)


# ---------------------------------------------------------------------------
# I7 : the ISO as counterparty of last resort
# ---------------------------------------------------------------------------

def exp_I7(C, args, rep):
    rep("\n" + "=" * 78)
    rep("I7  The ISO as counterparty of last resort (Ben's risk-adjustment agent)")
    rep("=" * 78)
    rep("  Drop the instrument-clearing constraint: agents trade at pi = A' rho_tilde")
    rep("  and the ISO holds the net. Compare the uplift with and without clearing,")
    rep("  and price the risk the ISO takes on.")
    rows = []
    for nm in ("tail_cert", "iso_all", "price_options", "exchange_all", "tech_PRS"):
        if nm not in C.families:
            continue
        names = C.families[nm]
        try:
            u = C.up(names)
            iso = IM.iso_counterparty(C.T, C.matrix(names), u["V_br"], solver=args.solver,
                                      payout_bound=C.PB, slack_abs=C.tol / C.T["N"])
            need = bool(u["U"] > C.tol)
            # When U ~ 0 the clearing portfolio is already optimal for every
            # agent, so the ISO need hold nothing: its risk is 0 by
            # construction. The step-2 LP can still return a different
            # selection from the agents' optimal faces when the per-agent
            # slack is below solver noise; that number is kept as *_raw for
            # the record and must not be read as a cost.
            r = dict(set=nm, U=u["U"], U_noclear=iso["U_noclear"], Delta=u["Delta"],
                     counterparty_needed=need,
                     iso_risk_cost=(iso["iso_risk_cost"] if need else 0.0),
                     iso_risk_cost_raw=iso["iso_risk_cost"])
            rows.append(r)
            rep(f"  {nm:<16} U {_fmt(u['U'], 14)}   U without clearing {_fmt(iso['U_noclear'], 14)}"
                + (f"   ISO risk cost {_fmt(iso['iso_risk_cost'], 14)}" if need
                   else f"   ISO risk cost {'--':>14}   (U ~ 0: no counterparty needed)"))
        except Exception as exc:                                    # noqa: BLE001
            rep(f"  [skip] {nm}: {type(exc).__name__}: {exc}")
    return dict(rows=rows)


# ---------------------------------------------------------------------------
# I8 : seasons and delivery hours
# ---------------------------------------------------------------------------

def exp_I8(args, rep):
    rep("\n" + "=" * 78)
    rep("I8  Robustness across season and delivery hour")
    rep("=" * 78)
    sets = ["energy_only", "tail_cert", "iso_all", "exchange_all", "tech_PRS",
            "agent_PRS_nonconst", "complete"]
    u_sets = ["energy_only", "tail_cert", "exchange_all", "tech_PRS"]
    rows = []
    for season in ("winter", "summer"):
        for hour in (8, 18):
            try:
                _, P = clear_instance(args, rep, season=season, hour=hour)
                Cx = Ctx(P, args, rep, label=f"{season}_h{hour}")
                r = dict(season=season, hour=hour, tail=Cx.tails["n_plus"],
                         tie=Cx.tails["n_zero"],
                         n_nonconst=len(Cx.families["agent_PRS_nonconst"]) - 1)
                for nm in sets:
                    r[f"Delta_{nm}"] = Cx.gap(Cx.families[nm])["Delta"]
                for nm in u_sets:
                    r[f"U_{nm}"] = Cx.up(Cx.families[nm])["U"]
                rows.append(r)
                rep(f"  {season:<7} h{hour:<3} Delta none {_fmt(r['Delta_energy_only'])}"
                    f"  cert {_fmt(r['Delta_tail_cert'])}  exch {_fmt(r['Delta_exchange_all'])}"
                    f"  techPRS {_fmt(r['Delta_tech_PRS'])}  complete {_fmt(r['Delta_complete'], 10, 4)}"
                    f"  | U none {_fmt(r['U_energy_only'])}")
            except Exception as exc:                                # noqa: BLE001
                rep(f"  [skip] {season} h{hour}: {type(exc).__name__}: {exc}")
    return dict(rows=rows)


# ---------------------------------------------------------------------------
# I9 : is risk-aware clearing still worth it when insurance is incomplete?
# ---------------------------------------------------------------------------

I9_SETS = ("energy_only", "tail_cert", "iso_ladder", "iso_options", "price_swap",
           "price_options", "weather_index", "load_index", "exchange_all",
           "tech_PRS", "agent_PRS_nonconst", "complete")


def exp_I9(C, args, rep, i0=None, i4=None):
    rep("\n" + "=" * 78)
    rep("I9  Is risk-aware clearing still worth it when insurance is incomplete?")
    rep("=" * 78)
    rep("E1 values risk-aware clearing assuming COMPLETE risk sharing. Here the same")
    rep("risk-averse agents score both clearing rules' allocations when they can")
    rep("only share risk through instrument set A:")
    rep("    W_A(x) = - min_{theta clears} sum_k rho_RA[ L_k^x - A theta_k ]")
    rep("Insurance is a transfer, so each allocation's EXPECTED welfare is the same")
    rep("for every A; only risk-adjusted welfare moves. Contracts keep their")
    rep("definitions but reference each regime's own observables (RT price, system")
    rep("loss, its own beta-tail); weather and load indices are identical in both.")
    rep("This scores allocations; it is NOT the welfare of an incomplete-market")
    rep("equilibrium, which neither clearing rule's schedule need be.")

    _, P_rn = clear_instance(args, rep, eps=0.0)
    greedy = (i4 or {}).get("chosen")
    e1_gap = (i0 or {}).get("E1_gap")
    rows, verdicts = [], {}
    for e in (args.i9_eps or [args.eps]):
        try:
            if abs(e - C.T["eps"]) < 1e-12:
                C_ra = C
            else:
                C_ra = Ctx(clear_instance(args, rep, eps=e)[1], args, rep, label=f"RA_eps{e}")
            C_rn = Ctx(P_rn, args, rep, label=f"RN_scored_at_eps{e}",
                       agent_eps=e, agent_beta=args.beta)
        except Exception as exc:                                    # noqa: BLE001
            rep(f"  [skip] eps={e}: {type(exc).__name__}: {exc}")
            continue
        probs = C_ra.T["probs"]
        dE = -(float(probs @ C_ra.T["ell"]) - float(probs @ C_rn.T["ell"]))
        rep(f"\n  agents' eps = {e}, beta = {args.beta}")
        rep(f"    expected welfare, RA minus RN: {dE:,.2f} $/h   (the same under every A)")
        rep(f"    {'instrument set':<22}{'J(RA)':>6}{'J(RN)':>6}{'Delta at RA':>15}"
            f"{'Delta at RN':>15}{'W(RA)-W(RN)':>15}{'of complete':>13}")
        sets = list(I9_SETS) + (["greedy_best"] if greedy else [])
        erows = []
        for nm in sets:
            if nm == "greedy_best":
                names_ra = list(greedy)
                names_rn = [n for n in greedy if n in C_rn.lib or n in C_rn.alias]
            else:
                names_ra, names_rn = C_ra.families.get(nm), C_rn.families.get(nm)
            if names_ra is None or names_rn is None:
                continue
            try:
                d_ra = C_ra.gap(names_ra)["Delta"]
                d_rn = C_rn.gap(names_rn)["Delta"]
            except Exception as exc:                                # noqa: BLE001
                rep(f"    {nm:<22} [skip] {type(exc).__name__}: {exc}")
                continue
            w_ra, w_rn = -(C_ra.rho_ell + d_ra), -(C_rn.rho_ell + d_rn)
            erows.append(dict(eps=e, set=nm, J_RA=len(C_ra.resolve(names_ra)),
                              J_RN=len(C_rn.resolve(names_rn)), Delta_RA=d_ra,
                              Delta_RN=d_rn, W_RA=w_ra, W_RN=w_rn, dW=w_ra - w_rn,
                              dE=dE))
        comp = next((r for r in erows if r["set"] == "complete"), None)
        dW_c = comp["dW"] if comp else np.nan
        for r in erows:
            r["share_of_complete"] = r["dW"] / dW_c if (comp and abs(dW_c) > C.tol) else np.nan
            rep(f"    {r['set']:<22}{r['J_RA']:>6}{r['J_RN']:>6}{_fmt(r['Delta_RA'], 15)}"
                f"{_fmt(r['Delta_RN'], 15)}{_fmt(r['dW'], 15)}"
                f"{100 * r['share_of_complete']:>12.1f}%")
        if comp:
            rep.check("Delta(complete) = 0 at both allocations",
                      abs(comp["Delta_RA"]) <= C_ra.tol and abs(comp["Delta_RN"]) <= C_rn.tol)
            rep.check("risk-aware allocation wins under complete risk sharing (it minimises rho_RA)",
                      dW_c >= -C_ra.tol, f"W(RA) - W(RN) = {dW_c:,.2f} $/h")
            if e1_gap is not None and abs(e - args.eps) < 1e-12:
                rep.check("complete-sharing difference reproduces E1's value of insurance",
                          abs(dW_c - e1_gap) <= max(C_ra.tol, 1e-3 * abs(e1_gap)),
                          f"{dW_c:,.2f} vs E1 {e1_gap:,.2f} $/h")
        win = [r["set"] for r in erows if r["dW"] > C_ra.tol]
        lose = [r["set"] for r in erows if r["dW"] < -C_ra.tol]
        rep(f"    risk-aware clearing better for these agents under: {win}")
        rep(f"    risk-NEUTRAL clearing better under: {lose}")
        verdicts[str(e)] = dict(ra_better=win, rn_better=lose)
        rows.extend(erows)
    return dict(rows=rows, verdicts=verdicts)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", nargs="+",
                    default=["I0", "I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I9"])
    ap.add_argument("--i9-eps", nargs="+", type=float, default=None,
                    help="I9: agents' risk weights at which to compare the risk-aware "
                         "and risk-neutral allocations (default: --eps only)")
    ap.add_argument("--scenarios", type=int, default=500)
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--solver", default="GUROBI")
    ap.add_argument("--hour-of-day", type=int, default=18)
    ap.add_argument("--season", default="summer")
    ap.add_argument("--num-solar", type=int, default=6)
    ap.add_argument("--num-wind", type=int, default=6)
    ap.add_argument("--num-thermal", type=int, default=6)
    ap.add_argument("--ad-sizes", nargs="+", type=int,
                    default=[0, 1, 2, 5, 10, 25, 26, 27, 30, 50, 100, 200, 300, 400, 450, 475, 490, 500])
    ap.add_argument("--uplift-sizes", nargs="+", type=int, default=[0, 5, 25, 50, 100, 200, 400, 500])
    ap.add_argument("--random-draws", type=int, default=8)
    ap.add_argument("--uplift-random-draws", type=int, default=2)
    ap.add_argument("--greedy-steps", type=int, default=12)
    ap.add_argument("--eps-sweep", nargs="+", type=float, default=[0.1, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--beta-sweep", nargs="+", type=float, default=[0.9, 0.95, 0.99])
    ap.add_argument("--payout-mult", type=float, default=10.0,
                    help="instrument payout bound, as a multiple of max|ell*|")
    ap.add_argument("--tol-rel", type=float, default=1e-7,
                    help="zero tolerance for Delta and U, relative to |rho_RA[ell*]|")
    ap.add_argument("--with-e1", action="store_true",
                    help="I0 also recomputes E1's value of insurance for comparison")
    ap.add_argument("--out", default="outputs/results")
    ap.add_argument("--tag", default="incomplete")
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    Path("logs").mkdir(exist_ok=True)
    rep = Reporter(str(Path("logs") / f"incomplete_{args.tag}.log"))
    t0 = time.time()
    rep("=" * 78)
    rep("Incomplete insurance markets -- IM3 GO-WEST")
    rep("=" * 78)
    rep(f"  S={args.scenarios} eps={args.eps} beta={args.beta} seed={args.seed} "
        f"season={args.season} hour={args.hour_of_day} solver={args.solver}")

    results = {}
    inst, P = clear_instance(args, rep)
    C = Ctx(P, args, rep)

    def run(name, fn):
        if name not in args.experiments:
            return
        try:
            results[name] = fn()
        except Exception as exc:                                    # noqa: BLE001
            rep(f"\n  [ERROR] {name}: {type(exc).__name__}: {exc}")
            rep(traceback.format_exc())
            results[name] = dict(error=f"{type(exc).__name__}: {exc}")
            if name == "I0":
                raise

    run("I0", lambda: exp_I0(C, inst, args, rep))
    run("I1", lambda: exp_I1(C, args, rep))
    run("I2", lambda: exp_I2(C, args, rep, results.get("I1")))
    run("I3", lambda: exp_I3(C, args, rep))
    run("I4", lambda: exp_I4(C, args, rep))
    run("I5", lambda: exp_I5(C, args, rep, results.get("I4")))
    run("I7", lambda: exp_I7(C, args, rep))
    run("I6", lambda: exp_I6(args, rep))
    # After I6, whose planner solves it reuses through the cache; after I0 and
    # I4, whose E1 gap and greedy set it compares against.
    run("I9", lambda: exp_I9(C, args, rep, results.get("I0"), results.get("I4")))
    run("I8", lambda: exp_I8(args, rep))

    rep(f"\n  checks failed: {rep.fails}")
    rep(f"  elapsed {time.time() - t0:.1f}s")
    path = Path(args.out) / f"incomplete_{args.tag}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_json_safe(dict(args=vars(args), results=results)), f, indent=2)
    rep(f"  wrote {path}")
    # 3 = finished, but some [FAIL] check needs reading. Distinct from 1, which
    # is what Python returns for an uncaught exception (a crash, or I0's abort
    # on a broken Delta identity), so the SLURM script can tell them apart.
    return 3 if rep.fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
