#!/usr/bin/env python
"""Driver for the tail-welfare experiments W0-W6.

    python run_tail_experiments.py --experiments W0 W1 W2 W3 W4 W5 W6 \
        --scenarios 500 --seeds 30 --eps 0.3 --beta 0.95 \
        --solver GUROBI --tag tail

Writes one JSON per run to --out and a human-readable log to logs/.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import cvxpy as cp

import tail_experiments as X
import tail_model


class Reporter:
    def __init__(self, logfile=None):
        self.lines, self.logfile = [], logfile
        if logfile:
            Path(logfile).parent.mkdir(parents=True, exist_ok=True)
            open(logfile, "w").close()

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.lines.append(str(msg))
        if self.logfile:
            with open(self.logfile, "a", encoding="utf-8") as f:
                f.write(str(msg) + "\n")


def _json_safe(o):
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def _provenance():
    """Record enough to reproduce the run exactly."""
    def _git(*a):
        try:
            return subprocess.check_output(["git", *a], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except Exception:                                       # noqa: BLE001
            return None
    return dict(
        commit=_git("rev-parse", "HEAD"),
        branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
        dirty=bool(_git("status", "--porcelain")),
        python=platform.python_version(),
        cvxpy=cp.__version__,
        numpy=np.__version__,
        node=platform.node(),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiments", nargs="+",
                    default=["W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"],
                    choices=["W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"])
    ap.add_argument("--scenarios", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=30,
                    help="number of paired seeds")
    ap.add_argument("--seed0", type=int, default=2025, help="first seed")
    ap.add_argument("--sweep-seeds", type=int, default=15,
                    help="seeds per level in W2/W3/W4/W6 (sweeps are wider)")
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--beta", type=float, default=0.95)
    ap.add_argument("--solver", default="GUROBI")

    # scenario-family parameters (the base configuration all sweeps perturb)
    ap.add_argument("--ramp-premium", type=float, default=1.0)
    ap.add_argument("--backdown-discount", type=float, default=0.40)
    ap.add_argument("--adequacy", type=float, default=1.12)
    ap.add_argument("--voll", type=float, default=1000.0)
    ap.add_argument("--renewable-penetration", type=float, default=0.45)
    ap.add_argument("--p-stress", type=float, default=0.12)
    ap.add_argument("--ramp-limit-frac", type=float, default=None,
                    help="start-up constraint; EXTENSION beyond the paper's "
                         "Eq. (63)-(65). Omit to stay within verified theory.")

    # sweep levels
    ap.add_argument("--asymmetry-levels", nargs="+", type=float,
                    default=[0.0, 0.25, 0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--adequacy-levels", nargs="+", type=float,
                    default=[0.95, 1.00, 1.05, 1.12, 1.20, 1.30])
    ap.add_argument("--voll-levels", nargs="+", type=float,
                    default=[200.0, 500.0, 1000.0, 2000.0, 5000.0])
    ap.add_argument("--eps-levels", nargs="+", type=float,
                    default=[0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])
    # W7: four independent physical drivers of a heavy supply tail.
    ap.add_argument("--stress-prob-levels", nargs="+", type=float,
                    default=[0.02, 0.06, 0.12, 0.22, 0.35])
    ap.add_argument("--stress-depth-levels", nargs="+", type=float,
                    default=[-0.5, -1.2, -1.9, -2.8, -3.6])
    ap.add_argument("--correlation-levels", nargs="+", type=float,
                    default=[0.1, 0.4, 0.7, 0.9, 0.98])
    ap.add_argument("--outage-levels", nargs="+", type=float,
                    default=[0.0, 0.1, 0.3, 0.5, 0.7])

    ap.add_argument("--out", default="outputs/results")
    ap.add_argument("--tag", default="tail")
    ap.add_argument("--check-reference", action="store_true",
                    help="assert the vectorised model matches zavala_cvar "
                         "(needs jax + Gurobi; cluster only)")
    args = ap.parse_args()

    solver = getattr(cp, args.solver)
    seeds = [args.seed0 + i for i in range(args.seeds)]
    sweep_seeds = seeds[:args.sweep_seeds]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = Reporter(str(Path("logs") / f"tail_{args.tag}.log"))
    tail_model.LOG = rep     # licence messages from _solve land in this log too

    # gen_kw goes to generate_tail_instance; base_kw is what the W* experiments
    # forward to run_instance, which needs `use_ramp` ON TOP of the generator
    # kwargs. Keeping them separate is the whole point: job 9283898 set
    # ramp_limit_frac=0.03, printed the EXTENSION banner, and then never passed
    # use_ramp to run_instance, so `solve_planner`/`evaluate_da` both took
    # their default use_ramp=False. The ramp constraint was never applied and
    # the "rampext" stage reproduced the unconstrained run byte for byte
    # (W0, W1 and W5 were identical to the last digit). 5,986 s of compute
    # produced a duplicate, and figures/tail_rampext/* are copies of
    # figures/tail/*. See docs/EXPERIMENT_LOG.md 2026-11-19.
    gen_kw = dict(
        ramp_premium=args.ramp_premium,
        backdown_discount=args.backdown_discount,
        adequacy=args.adequacy,
        voll=args.voll,
        renewable_penetration=args.renewable_penetration,
        p_stress=args.p_stress,
        ramp_limit_frac=args.ramp_limit_frac,
    )
    use_ramp = args.ramp_limit_frac is not None
    base_kw = dict(gen_kw, use_ramp=use_ramp)

    rep("=" * 78)
    rep("Tail-welfare experiments for risk-aware market clearing")
    rep("=" * 78)
    prov = _provenance()
    rep(f"commit {prov['commit']} ({prov['branch']}"
        f"{', DIRTY' if prov['dirty'] else ''})  on {prov['node']}")
    rep(f"solver={args.solver}  S={args.scenarios}  seeds={len(seeds)}  "
        f"eps={args.eps}  beta={args.beta}")
    rep(f"base: {base_kw}")
    if use_ramp:
        rep("")
        rep("  *** ramp_limit_frac is SET. The start-up constraint")
        rep("  *** G_i(w) - g_i <= ramp_cap_i is an EXTENSION beyond the")
        rep("  *** paper's Eq. (63)-(65). Report these results separately.")

        # POSITIVE CONTROL. The banner above is a claim about the model, and
        # in job 9283898 it was false: use_ramp never reached the solver, so
        # the "extension" run reproduced the unconstrained one exactly. A
        # banner that cannot fail is worthless, so earn it: solve one small
        # instance both ways and require the constrained objective to be
        # strictly worse. The constrained feasible set is a subset, so
        # rho_ramp >= rho_free always; equality means the constraint is not
        # being applied (the bug) or is slack at this cap (not an extension
        # worth reporting). Either way the run must stop.
        from tail_scenarios import generate_tail_instance as _gen
        from tail_model import solve_planner as _sp
        _ctl = _gen(args.seed0, S=min(args.scenarios, 60), **gen_kw)
        _free = _sp(_ctl, eps=args.eps, beta=args.beta, solver=solver,
                    use_ramp=False)
        _ramp = _sp(_ctl, eps=args.eps, beta=args.beta, solver=solver,
                    use_ramp=True)
        _d = float(_ramp["objective"] - _free["objective"])
        _rel = _d / max(abs(float(_free["objective"])), 1e-9)
        rep(f"  *** positive control: rho(ramp) - rho(free) = {_d:+.6e} "
            f"({_rel:+.3e} relative)")
        if _rel <= 1e-9:
            rep("  *** [FAIL] the ramp constraint changed nothing. Either it is")
            rep("  ***        not reaching the solver, or ramp_limit_frac is")
            rep("  ***        slack. Refusing to report this as an extension.")
            raise SystemExit(2)
        rep("  *** [PASS] the constraint binds; these results really are the")
        rep("  ***        constrained model.")

    if args.check_reference:
        rep("\nPreflight: vectorised model vs zavala_cvar")
        from tail_scenarios import generate_tail_instance
        from tail_model import assert_matches_reference
        inst = generate_tail_instance(args.seed0, S=min(args.scenarios, 60),
                                      **gen_kw)
        # Two kinds of failure, and they must not be conflated. If the REFERENCE
        # cannot be loaded at all -- zavala_funcs imports jax, which is fragile
        # across machines -- that says nothing about the model being reported,
        # and must not abort a run that is otherwise fine. If the reference
        # loads and DISAGREES, every number downstream is suspect and the run
        # must stop.
        try:
            d = assert_matches_reference(inst, eps=args.eps, beta=args.beta,
                                         solver=solver, rep=rep)
            rep(f"  [PASS] objective d_rho_RA = {d['d_rho_RA']:.3e}")
            rep(f"         diagnostics: " + "  ".join(
                f"{k}={v:.2e}" for k, v in d.items() if k != "d_rho_RA"))
        except (ImportError, OSError, RuntimeError) as exc:
            rep(f"  [SKIP] reference unavailable: {type(exc).__name__}: {exc}")
            rep("  The vectorised model could NOT be cross-checked against")
            rep("  zavala_cvar on this machine. Results below stand on their")
            rep("  own; say so if they are reported without this check.")
        except Exception as exc:                                # noqa: BLE001
            rep(f"  [FAIL] model disagrees with the reference: "
                f"{type(exc).__name__}: {exc}")
            raise

    t0 = time.time()
    results = {}
    path = out_dir / f"tail_{args.tag}.json"

    def _save(status):
        # Written after EVERY experiment, not once at the end, so an abort
        # (dead licence, circuit breaker) keeps everything computed before
        # it. `status` and `failures` say how far the run got and how many
        # instances each number rests on; read them before quoting anything.
        payload = dict(args=vars(args), provenance=prov, base_kw=base_kw,
                       seeds=seeds, results=results, status=status,
                       failures=X.failure_summary(),
                       elapsed_s=round(time.time() - t0, 1))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(_json_safe(payload), f, indent=2)

    drivers = dict(p_stress=args.stress_prob_levels,
                   stress_shift=args.stress_depth_levels,
                   rho_wind=args.correlation_levels,
                   common_mode_prob=args.outage_levels)
    plan = (
        ("W0", lambda: X.W0_structural_ceiling(
            seeds, args.scenarios, args.eps, args.beta, solver, base_kw, rep)),
        ("W1", lambda: X.W1_headline(
            seeds, args.scenarios, args.eps, args.beta, solver, base_kw, rep)),
        ("W2", lambda: X.W2_asymmetry(
            sweep_seeds, args.scenarios, args.eps, args.beta, solver,
            base_kw, args.asymmetry_levels, rep)),
        ("W3", lambda: X.W3_adequacy(
            sweep_seeds, args.scenarios, args.eps, args.beta, solver,
            base_kw, args.adequacy_levels, rep)),
        ("W4", lambda: X.W4_voll(
            sweep_seeds, args.scenarios, args.eps, args.beta, solver,
            base_kw, args.voll_levels, rep)),
        ("W5", lambda: X.W5_decomposition(
            seeds, args.scenarios, args.eps, args.beta, solver, base_kw, rep)),
        ("W6", lambda: X.W6_frontier(
            sweep_seeds, args.scenarios, args.beta, solver, base_kw,
            args.eps_levels, rep)),
        ("W7", lambda: X.W7_tail_heaviness(
            sweep_seeds, args.scenarios, args.eps, args.beta, solver, base_kw,
            drivers, rep)),
    )
    current = None
    try:
        for current, run in plan:
            if current in args.experiments:
                results[current] = run()
                _save(f"partial: completed {sorted(results)}")
    except SystemExit as exc:
        # GurobiLicenceLost (gurobi_guard.py) or RunAborted (the circuit
        # breaker in tail_experiments.py). Both are SystemExit so that no
        # per-instance skip handler can swallow them; re-raising gives the
        # process a non-zero exit, which stops the SLURM job (`set -e`).
        rep(f"\n[ABORT] during {current}: {exc}")
        _save(f"ABORTED during {current}: {exc}")
        rep(f"wrote {path} -- PARTIAL, only {sorted(results)} completed")
        raise

    fs = X.failure_summary()
    rep(f"\nelapsed {time.time() - t0:.1f}s")
    rep(f"instances attempted {fs['attempted']}, failed {fs['failed']} "
        f"({100.0 * fs['failed'] / max(fs['attempted'], 1):.2f}%)")
    if fs["failed"]:
        rep("  failed: " + "; ".join(fs["failed_instances"]))
    _save("complete")
    rep(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
