# Experiment & Change Log

Running log of code changes and experimental results, kept in enough detail to
cite directly in the paper. Newest entries first.

---

## 2026-12-02 (later) — How the IM3 scenarios are built, why summer 18:00, and what follows

No new runs. These are answers to the author's questions, checked against the
code and data.

### What an IM3 scenario is, and how many data points exist
- `dataset/IM-3-GO-WEST` holds one year of hourly values: 8,760 rows for
  each of 125 buses (load, solar, wind) and 280 static thermal units. There
  are no timestamps; the code treats the rows as a non-leap year.
- A scenario is one calendar day's values at the delivery hour: system load
  plus the 6 solar and 6 wind bus outputs, 13 numbers. Thermal capacity and
  all prices are identical in every scenario.
- A season-hour therefore has **one observation per day: 92 in summer, 90
  in winter.** The true distribution is continuous; those points are all the
  data say about it.
- `_scenario_hours` draws S days from the pool, **with replacement whenever
  the pool is smaller than S** (`replace = pool.size < n_scenarios`). At
  S = 500 that is a bootstrap: 92 distinct days with multiplicities 1–10,
  mean 5.43.
  - This is the empirical distribution with multinomial random weights. It
    adds no information and creates exact ties; the I0 tie set T⁰ is one day
    drawn 10 times.
  - S = 500 was carried over from the synthetic suites. Drawing with
    replacement was never a deliberate modelling choice.
- **Recommendation (author's decision):**
  - Headline: use the 92 days directly at probability 1/92 each, i.e.
    sample-average approximation on the data we have.
  - Robustness: fit a continuous model and sample from it (e.g. a Gaussian
    copula with fitted marginals, as the W-suite does), or widen the
    window (17:00–19:00, or May–September).
  - Either way, E1–E6 and I0–I9 must be re-run.

### Why summer 18:00
- **No documented rationale.** 18:00 is the default of `--hour-of-day` in
  `run_im3_experiments.py`, and `slurm_im3.sh` sets `--season summer`.
- Checked against the data now: unscaled system totals by hour, mean over
  the season's days (numpy reproduction, no pandas).

| hour | summer load GW | summer solar GW | summer wind GW | **summer net load GW** | winter net load GW |
|---|---|---|---|---|---|
| 16:00 | 114.4 | 13.04 | 7.02 | 94.3 | 69.5 |
| 17:00 | **115.3** | 9.71 | 7.53 | 98.1 | 77.4 |
| 18:00 | 113.9 | 3.85 | 7.79 | **102.2** | 83.4 |
| 19:00 | 110.2 | 0.57 | 8.08 | 101.5 | **84.0** |
| 20:00 | 106.3 | 0.00 | 8.42 | 97.9 | 82.7 |

- In summer, mean load peaks at 17:00 and **mean net load
  (load − solar − wind) peaks at 18:00**, just as solar collapses.
- In winter both load and net load peak at 19:00.
- The annual peak load is in August at 16:00 (140.8 GW, unscaled).
- So summer 18:00 is defensible after the fact as the peak-season net-load
  peak. It was not chosen by this analysis.
- The choice does not create scarcity: the load is rescaled to a 15% margin
  over the drawn peak, so the instance is never short at any hour.
- Summer 18:00 is the most favourable of the four season-hours (E1 robustness
  table), so quote the range.

### Incomplete-markets implementation
Written out step by step in the evidence page, under "How the suite is
implemented" (`docs/risk_aware_clearing_evidence.html`). Every statement there
was checked against `incomplete_markets.py` and `run_incomplete_experiments.py`.

---

## 2026-12-02 — Job 9883888: the W-suite headline at n=30, run alone after the licence incident

Job **9883888**, `STAGES=main sbatch slurm_tail.sh`, node1819. It ran
2026-12-01 17:58:19 → 2026-12-02 02:35:27 (31,003.6 s), with no other Gurobi
job running.

**Validity**
- JSON status `complete`: **765 instances attempted, 0 failed**.
- No `[skip]` lines and no licence recovery or abort in the job output.
- Provenance: commit `3934583`, reported DIRTY on OSCAR. The per-seed
  reproduction below shows no model change.
- Preflight PASS: d_rho_RA = 1.522e-06, attributed to the T10 day-ahead cap,
  as in every run since `78fc39b`.
- `.err` carries cvxpy's "Solution may be inaccurate" warning from
  `tail_model.py:107`, so at least one solve was accepted as
  `optimal_inaccurate`. Python prints a warning once per location, so the
  count is unknown; the rung used per solve is not stored in the JSON.

**Reproducibility against job 9283898**
- W1 per-seed results on the 29 seeds the two runs share: 493 numbers,
  **max relative difference 0**.
- Seed 2037, which 9283898 lost to `user_limit`, now solves, so **n = 30**.
- Every sweep cell that was complete in 9283898 is identical here. Cells that
  had lost seeds now have all 15. That moves the shared base cell
  (adequacy 1.12, VOLL 1000, α⁺/mc 1, p_stress 0.12, …) from 5,591.5 (n=14) to
  **5,665.8 (n=15)**.
- **Correction to the 2026-11-19 entry:** the W7 `rho_wind = 0.98` cell had
  **n = 4 of 15** in 9283898, not n = 19. It now has 15/15.

All sweep cells (W2–W7) have n = 15, and **every seed improves at every
level** (`frac_positive = 1.0` in all 38 cells).

### W0 — structural ceiling (30 seeds)
- max |ΔCVaR₀.₉₅[unserved]| = 1.02e-10 MW on a 236.14 MW base (rel
  4.3e-13): unserved energy is policy-invariant.
- 76.4% of tail cost is unreachable (unserved × VOLL). Reachable tail cost is
  56,309 of 243,093 $, so a gap quoted as X% of tail cost is **4.24×** that
  as a share of reachable cost.

### W1 — paired headline (n = 30, ε = 0.3, β = 0.95)

| risk-aware vs … | risk-neutral stochastic | deterministic |
|---|---|---|
| CVaR welfare gain, $ | **+6,147 [4,939, 7,356]**, p = 2.7e-11 | +8,431 [7,099, 9,763] |
| % of tail cost | +2.45 [2.08, 2.81] | +3.22 [2.84, 3.60] |
| % of reachable cost | **+10.48 [8.89, 12.06]** | — |
| % of "total welfare" (code name; the denominator is the baseline's CVaR welfare) | +0.80 [0.64, 0.97] | +1.10 [0.92, 1.29] |
| $/MWh served | +6.16 [4.95, 7.37] | +8.45 [7.11, 9.79] |
| expected-welfare change | −1,307 [−1,563, −1,051] | +248 [−31, +527] (n.s.) |
| seeds improved | 30/30, Wilcoxon p = 1.9e-9 | 30/30 |

Every $1 of expected welfare given up buys $4.70 of CVaR welfare
(6,147 / 1,307).

**Prices, mean over the 30 seeds (range):**
- day-ahead p₀ is **$136.89/MWh** (113.0–169.5) risk-neutral and
  **$285.05/MWh** (206.7–341.0) risk-aware;
- under risk-aware clearing, E_ρ[Π] = $126.43 and E_ρ̃[Π] = $285.37;
- |p₀ − E_ρ̃[Π]| has mean $0.31 and max $1.06 (consistency holds under the
  tilted measure, not the raw one);
- all 500 scenarios are priced in every seed (ε < 1).

**Scenario diagnostics, mean over the 30 seeds:**
- corr(demand, renewable) −0.77;
- net-load p95/p50 1.67 and p99/p50 1.81;
- renewable CF 5th percentile 0.031;
- P(physical shortfall) 8.0%; expected shortfall 13.1 MW.

### W2 — asymmetry sweep, now with the symmetric control (15 seeds per level)

| α⁺/mc | 0 | 0.25 | **0.4 (α⁺ = α⁻)** | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|---|
| gap $ | 1,847 | 2,758 | **2,277** | 2,346 | 5,666 | 8,348 | 9,838 |
| 95% CI | [1,759, 1,935] | [2,509, 3,007] | [2,112, 2,441] | [2,003, 2,690] | [3,872, 7,460] | [5,525, 11,170] | [7,095, 12,581] |
| % reachable | 5.50 | 6.65 | 5.01 | 4.90 | 9.81 | 13.40 | 15.16 |

- **At the exact symmetric point the gain is 2,277 $, 15/15 seeds.** That is
  the CVaR re-positioning of the day-ahead quantile with no price asymmetry
  at all.
- From 0.4 upward the gain rises monotonically to 9,838.
- If the re-positioning component is read as constant in α⁺, then at the
  base (α⁺/mc = 1) 40% of the gain (2,277) needs no asymmetry and 60%
  (3,389) is the asymmetry channel. At α⁺/mc = 4 the split is 23% / 77%.
  That reading is an assumption, not a measured decomposition.
- Below 0.4 the asymmetry is *reversed* (α⁺ < α⁻) and the gain is not
  monotone: 1,847 at 0, 2,758 at 0.25. Level 0 is not a null (2026-12-01
  item 2).

### W3 — adequacy (15 seeds)
- gap $ is 9,020 / 9,366 / 8,474 / 5,666 / 3,750 / 3,103 at adequacy 0.95 /
  1.0 / 1.05 / 1.12 / 1.2 / 1.3.
- It peaks near 1.0 and decays as capacity becomes abundant. Only that
  right-hand claim is made (2026-12-01 item 3).

### W4 — VOLL (15 seeds)
- $/MWh is 14.93 / 8.36 / 5.67 / 6.06 / 11.09 at VOLL 200 / 500 / 1000 /
  2000 / 5000.
- The curve is U-shaped, not flat. The gain is positive at every VOLL and
  largest at the lowest, so the result is not a high-VOLL artefact. The
  "flat in VOLL" wording must still go.
- % of tail cost falls with VOLL (12.8% → 1.4%) because VOLL inflates the
  unreachable denominator.

### W5 — decomposition of the tail loss (30 seeds)
Risk-aware minus risk-neutral: tail loss **−6,246**. The components:

| component | change ($) |
|---|---|
| energy | −1,104 |
| dev_up | **−5,730** |
| dev_dn | +1,256 |
| load_dev | −1,659 |
| −value | +990 |

- The gain is mostly cheaper upward adjustment in the tail.
- Components condition on each policy's own β-tail.
- `unserved_cost` −4,348 is printed as a conditioning diagnostic, and
  invariance is measured in the same run.

### W6 — frontier (15 seeds)

| ε | dE | dCVaR | p₀ $/MWh | dCVaR / (−dE) |
|---|---|---|---|---|
| 0 | 0 | 0 | 138.39 | — |
| 0.1 | −89 | +1,591 | 187.59 | 17.8 |
| 0.2 | −422 | +3,474 | 235.74 | 8.2 |
| 0.3 | −1,166 | +5,666 | 280.29 | 4.9 |
| 0.5 | −4,126 | +10,143 | 370.23 | 2.5 |
| 0.7 | −7,028 | +12,213 | 465.35 | 1.7 |
| 0.9 | −8,536 | +12,642 | 551.22 | 1.5 |

The frontier is concave: each step in ε buys less tail welfare per dollar of
expected welfare. p₀ rises 4× from ε = 0 to 0.9. ε = 1 is excluded (T11).

### W7 — tail-heaviness, four independent drivers (15 seeds per cell)

| driver | levels | gap $ | Spearman (gap / reach%) | growth |
|---|---|---|---|---|
| p_stress | 0.02 → 0.35 | 2,285 → 10,134 | **+1.0** / +0.8 | 4.4× |
| stress_shift | −0.5 → −3.6 | 3,173 → 8,870 | **+1.0** / +0.9 | 2.8× |
| rho_wind | 0.1 → 0.98 | 2,603 → 6,384 | **+1.0** / +0.9 | 2.5× |
| common_mode_prob | 0 → 0.7 | 2,393 → 13,448 | **+1.0** / +0.9 | 5.6× |

The `rho_wind` row is now clean. In 9283898 its Spearman was +0.7 / +0.6,
with a 0.98 cell at n=4. Here it is monotone like the other three.

### What changes in the paper
- Quote W1 at **n = 30** from this job. It supersedes the 9283898 n = 29
  numbers, which it reproduces.
- W7 may now quote all four drivers.
- W2 should show the symmetric control and say what it does and does not
  separate.
- `figures/tail/*` were regenerated by this job from this JSON.
- The W-suite results set (main, β = 0.99, start-up extension) is now
  complete: main from this job, β = 0.99 and rampext from 9862345.

### Audit while writing the evidence page (no new runs)

All experiments, assumptions and prices are collected in
**`docs/risk_aware_clearing_evidence.html`**, published as a private Artifact
(https://claude.ai/artifact/HeNvtdkK23jaA9hnx2nTxi).
Writing it meant re-reading the instance builders. That turned up the
following.

**1. E4 defect: the test instance re-selects its renewable buses.**
- `im3_data.build_instance` ranks solar and wind buses by mean output at
  *its own* drawn hours, and `exp_E4` builds train and test separately. So
  the training commitment of renewable agent j is scored against whichever
  bus is column j in the test instance.
- Reproduced without pandas (`csv` + numpy 2.0.2, same `default_rng`
  calls). The reimplementation recovers the headline instance's logged bus
  lists exactly.
- Over the 30 day-disjoint replications, **the selected bus set differs in
  25/30 and the agent-to-bus order differs in 30/30**. Example, rep 1: the
  wind sets differ by `bus_530021` vs `bus_701721`.
- Thermal buses and the pinned load scale are identical in both halves. The
  log line "the two instances describe the same physical system" holds for
  those only.
- The error enters only through renewable deviation charges, α ≤ 0.151
  $/MWh against the load's 100. It is small next to the reported
  differences, but it is a defect.
- **Fix:** build the test instance with the training run's bus lists, then
  re-run E4 (about 1 h). Until then quote E4 with this caveat.

**2. Winter 18:00 has no solar.** Solar output is exactly 0 MW at every
drawn winter-18:00 hour. The six "solar" agents in the winter-h18 E1/E2 run
and in I8 are therefore zero-capacity columns: an arbitrary tie-break among
all-zero buses. The run's meta lists `bus_100011`, `bus_100221`,
`bus_100251`, `bus_100331`, `bus_100351` and `bus_100931`.

**3. Correction to the 2026-11-18 E5 write-up.**
- That entry says the unpaired bar is "~18× the ε=0.1 effect". It is not.
- `exp_E5`'s "unpaired ±" is 1.96·sd/√30 of each method's own mean:
  ±113,483 (ε=0.1) and ±113,778 (risk-neutral), against an effect of
  31,643. That is **3.6×** each.
- The claim that stands: the effect is smaller than either method's own
  unpaired bar, while the paired bar (±4,765) is 0.15× the effect.

**4. Tail-suite details that bound the claims.** Nothing here changes a
number.
- Policies are scored **in-sample**, on the same 500 scenarios they were
  planned on. The only true holdout in the project is IM3's E4.
- W7's `p_stress` and `common_mode_prob` sweeps change the number of RNG
  calls, so marginal costs are redrawn between levels. The other sweeps keep
  common random numbers.
- At `rho_wind = 0.98` the copula's residual variance floors at zero, so the
  wind marginal departs from its target Beta.
- The base `rho_wind = 0.80` is not one of W7's sweep levels.
- Scenario probabilities are Dirichlet(3, …, 3), near-uniform but not equal.

**5. Two descriptions to keep straight.**
- IM3's "renewable share 15.1%" is a share of available *capacity*:
  6,510 / (6,510 + 36,733).
- The W-suite's `renewable_penetration = 0.45` is a sizing target at calm
  capacity factors; the realised share is not recorded.

---

## 2026-12-01 (night, results) — What jobs 9862318, 9862348 and the valid stages of 9862345 show

Which outputs are valid, and why the tail headline is not, is in the next
entry down. Everything below comes from runs with **0 skipped instances and 0
failed checks**. The W-suite headline (W0–W7, unconstrained) is being re-run
(`STAGES=main sbatch slurm_tail.sh`) and is not reported here.

### A. Reproducibility: the unchanged experiments reproduce bit for bit

| output | compared with | numbers compared | max relative difference |
|---|---|---|---|
| E1/E2/E3/E6 (`im3_…_9862348_main.json`) | job 9253564 | 230 | **0** |
| E1/E2 summer h18, winter h18, winter h8 | job 9253564 | 101 each | **0** (2.5e-15) |
| E1/E2 summer h8 | job 9253564 | 101 | 3.0e-2 on 2 numbers† |
| E5 paired (`…_paired.json`) | job 9253564 | 68 | **0** |
| D1–D5 (`decentralized_dec_S500_9862348.json`) | job 9253564 | 315 | **0** |
| W0/W1/W2 at β = 0.99 (`tail_tail_9862345_beta99.json`) | job 9283898 | per-seed, 14 shared seeds | **0** |

† Nuclear's own-risk term π_k: 1.478e-11 vs 1.523e-11. Theory says it is
exactly 0 for a constant-loss agent; this is floating-point noise around zero.

`verify_theory.py` reproduces every verdict at ε = 0.1, 0.3, 0.5: Σρ̃ = 1, not
1+ε (§8.1.2 typo); the corrected sign of Eq. (111)–(112) supports the
allocation, the printed one does not (gap ratio ~10¹²); Theorem 9's t* = Σt_k
is not circular; Remark 11's (ε_min, β_P) planner is feasible for every agent.

### B. E4 is now a real out-of-sample test, and the tail benefit survives it

The 92-day summer pool is split 46/46 by calendar day at each of 30
replications. Train and test draw S=400 each from opposite halves, with
`load_scale` pinned to 0.236268 for both. **Shared calendar days: max 0, mean
0.00.** Each entry is held-out loss of risk-aware minus risk-neutral clearing,
mean ± 95% CI half-width; negative favours risk-aware.

| quantity | old E4 (≈99% shared days, job 9253564) | **new E4 (0 shared days, job 9862348)** |
|---|---|---|
| ΔCVaR₀.₉₅[ℓ] (tail) | −219,602 ± 2,744, better in 30/30 | **−211,623 ± 12,551, better in 30/30** |
| Δρ_RA[ℓ] (planner objective) | −29,083 ± 3,817, better in 29/30 | **−22,251 ± 5,670, better in 27/30** |
| ΔE[ℓ] (price of protection) | +52,567 ± 5,342, better in 0/30 | **+58,909 ± 8,199, better in 0/30** |

**For the paper.** Risk-aware clearing's tail protection generalises to
calendar days it never saw. The mean tail benefit is 3.6% smaller than the
resampling estimate, and its interval is 4.6× wider, as it should be once
test days are genuinely new. The risk-adjusted benefit keeps 77% of its
resampling value. It stays significant, but is no longer universal: 27 of 30
replications instead of 29. The expected-loss cost is 12% larger out of
sample. Supports the claim that the risk-aware schedule's advantage is a
property of the uncertainty, not of the training draw.

### C. The start-up (ramp-limit) extension is real this time, and it changes the mechanism

Job 9283898's "rampext" never applied the constraint. This run's positive
control passed: ρ(ramp) − ρ(free) = +3,238.4 (+3.75e-3 relative) on the S=60
control instance, so the constraint binds. The model adds
G_i(ω) − g_i ≤ 0.03 · capacity_i, an **extension beyond Eq. (63)–(65)**,
reported separately.

**W0: unserved energy is no longer policy-invariant.** Risk-aware clearing
lowers CVaR₀.₉₅[unserved] in **29 of 30 seeds and raises it in none**, by
18.8 MW on average (7.4% of the 255 MW base) and by up to 39.6 MW. Without the
constraint the two policies agree to 1e-10 MW (W0 of every unconstrained
run). Once the day-ahead schedule is physically binding, risk-aware clearing
buys adequacy, not just cheaper adjustment.

**W1 (n=30), risk-aware vs risk-neutral stochastic, with the constraint:**

| | with start-up constraint (9862345, n=30) | unconstrained (9283898, n=29)‡ |
|---|---|---|
| CVaR welfare gain, $ | **+8,991 [6,744, 11,238]**, p=5e-9 | +6,128 [4,876, 7,380] |
| % of tail cost | **+3.63 [2.78, 4.47]** | +2.45 [2.08, 2.83] |
| $/MWh served | **+9.03 [6.77, 11.29]** | +6.14 [4.88, 7.40] |
| expected-welfare change | **−336 [−459, −213]** | −1,300 [−1,565, −1,035] |
| seeds improved | 29/30 (Wilcoxon p=2.6e-6) | 29/29 |

‡ The unconstrained column is the job-9283898 number (n=29). The re-run will
replace it with n=30; until then compare with that caveat.

The constraint raises the tail benefit by about half and cuts its price in
expected welfare by three quarters. Against the deterministic policy the gap
is enormous (+51% of tail cost), because a schedule built on expected
capacities cannot ramp into the tail.

**W2 (15 seeds per level, all 15 solved): the asymmetry mechanism switches
off.** The CVaR gain is 8,520 / 8,516 / 8,416 / 8,122 / 8,045 $ at
α⁺/mc = 0 / 0.5 / 1 / 2 / 4: flat, slightly *falling* with asymmetry. In the
unconstrained model it rises with asymmetry (job 9283898; the re-run adds the
symmetric 0.4 control). So there are two distinct channels:
(i) deviation-price asymmetry, which is the paper's model; (ii) physical
commitment, the extension, which dominates once it exists. They must not be
reported as one effect.

**W5 decomposition, with the constraint (30 seeds).** Tail loss, risk-aware
minus risk-neutral, is **−9,021.8** (W1's CVaR gain is 8,991; the two
condition slightly differently). It is made up of:

| component | change |
|---|---|
| value of served load (enters the loss with a minus sign) | +9,676.6 |
| energy | −1,564.7 |
| dev_up | −67.9 |
| dev_dn | +1,568.4 |
| load_dev | +719.0 |

The benefit is almost entirely **more load served in the tail**.

The W5 printout under that run says "unserved_cost −24,068.8 <- NOT a saving.
W0 shows unserved energy is policy-invariant". That label is **wrong for
this configuration**; W0 of the same run shows it is not. It is fixed in
`tail_experiments.W5_decomposition`, which now measures invariance itself.
The −24,069 is still not a clean saving, since each policy is conditioned on
its own β-tail. The `value` row is the clean accounting.

### D. β = 0.99 robustness (15 seeds, all solved; seed 2037 recovered by the ladder)

- **W0:** invariant (1.7e-13 MW); 82.9% of tail cost unreachable.
- **W1:** risk-aware vs risk-neutral:
  - CVaR gain **+21,409 [17,166, 25,652]**, +4.50% [3.60, 5.40] of tail cost
    (p=3.9e-8);
  - expected welfare −3,641 [−4,379, −2,903];
  - **15/15 seeds improved**.
- **W2:** CVaR gain at α⁺/mc = 0 / 0.5 / 1 / 2 / 4 is 1,829 / 7,567 / 21,409 /
  24,526 / 24,924 $. Monotone and saturating: the asymmetry mechanism is
  sharper in the deeper tail. Level 0 is reversed asymmetry, not a null (see
  2026-12-01 item 2); the symmetric control 0.4 is in the main re-run only.

### E. Incomplete insurance markets on IM3 (I0–I9): first real-data results

Same instance as E1/E2: summer, hour 18, S=500, seed 2025, ε=0.3, β=0.95,
Gurobi. 19 agents: 6 solar, 6 wind, 1 coal, 3 gas, 2 nuclear, 1 load. Four
agents (coal, gas#13, both nuclear) have a constant loss and are trivially
aligned. Library: 65 distinct instrument payoffs. Runtime 2,942 s. **All
checks pass.**

**Read first: the 500 scenarios are 92 distinct days.** Draws are with
replacement from the 92-day pool; each day appears 1–10 times (mean 5.43),
and copies of a day share their system loss ℓ*. The 10 scenarios tied at the
VaR level (T⁰) are **one day** (day-of-year 163, drawn exactly 10 times).
This was checked by reproducing the draw (`default_rng(2025)`) and mapping
I0's stored T⁰ indices. T⁺ (20 scenarios) is therefore a union of whole
day-groups: a handful of days, not 20 states. Δ and U are unaffected. Counts
of Arrow–Debreu securities below are in **scenario copies**. The random
baseline in I1 is inflated by this: a random subset must happen to contain
every copy of each tail day. A state-level (deduplicated) I1 would give the
counts in days; it has not been run.

**I0, validation (all PASS).**
- Eq. (110): max|Σ_k L_k − ℓ*| = 3.7e-9.
- Dual consistency: E_ρ̃[ℓ*] = ρ_RA[ℓ*] to 1.5e-8 on 2.4e7.
- Σρ̃ = 1.000000000000.
- Day-ahead quantities ≥ 0.
- Δ(complete) = −5.7e-6 ≈ 0 and Δ(bond) = Δ(energy-only), as the theorems
  require.
- **Proposition D:** the 15 non-constant agents' proxy-revenue swaps give
  Δ = 2.3e-7, i.e. 15 instruments do what 500 AD securities do.
- **Theorem 6 on real data (first time):** with complete insurance,
  U = 5.1e-5 $/h and max regret 3.0e-6 $/h. The risk-aware schedule is an
  R-SCER.
- 0 ≤ U ≤ Δ, and g_k ≤ 0 for every agent (max 1.6e-12).

**Headline: the energy-only market at the risk-aware schedule.**

| | $/h |
|---|---|
| risk-sharing gap Δ | **50,809** |
| risk uplift U | **23,689** (47% of Δ) |
| agents with positive regret | 14 of 19 |
| E1's value of insurance (different question, same units) | 32,786 |

**I1, which AD securities.** These are bond + AD securities on the first m
scenarios of each ordering. Δ is monotone along all 11 orderings (11/11 PASS).

| ordering | smallest m with Δ = 0 | Δ at m=5 | Δ at m=25 |
|---|---|---|---|
| tail_first | **30** = \|T⁺\| + \|T⁰\| | 40,463 | 10,731 |
| cover_first (König cover, then T⁰) | **30** | 50,809 | 11,771 |
| nontail_first | 490 | 50,809 | 49,653 |
| random (8 orderings) | 475, 490, 500 ×6 | 50,591–50,809 | 46,587–50,755 |

**I2, structure.**
- Every non-constant generator is tail-*misaligned*: c_k < 0 for all 6 solar,
  all 6 wind and gas #15, #16, from −599 to −40,388 $/h. The load is strongly
  aligned (c = +1,256,233).
- The violation graph is complete: 9,400 of 9,400 (tail, non-tail) pairs are
  mis-ordered by some agent.
- König: maximum matching = minimum vertex cover = 20, all on the tail side.
  So **any AD subset that decentralises needs ≥ 20 securities** (scenario
  copies), and the cover plus T⁰ meets conditions (a) and (b), giving Δ = 0.
- The Prop. E closed form agrees with the LP on **49/49** sets.
- Prop. F does not apply (T⁰ ≠ ∅). Its LP value is Δ(tail certificate) =
  10,731; adding AD on the tied day (12 instruments) gives 0.

**I3, standard contracts** (rank = dimension of the payoff span):

| instrument set | J | rank | Δ $/h | % of Δ closed | U $/h | agents with regret |
|---|---|---|---|---|---|---|
| energy only | 0 | 0 | 50,809 | 0 | 23,689 | 14 |
| tail certificate | 2 | 2 | 10,731 | 78.9 | 1,756 | 13 |
| tilt | 2 | 2 | 12,658 | 75.1 | 12,223 | 13 |
| RT-price swap | 2 | 2 | 9,453 | 81.4 | **3.6** | 0 |
| RT-price options | 5 | 4 | 9,453 | 81.4 | **3.6** | 0 |
| ISO ladder | 7 | 7 | 499 | 99.0 | 0.4 | 0 |
| **ISO options** | 7 | 7 | **0** | 100 | 0 | 0 |
| **load index** | 8 | 7 | **0** | 100 | 0 | 0 |
| **technology PRS** | 5 | 5 | **0** | 100 | 0 | 0 |
| weather index | 22 | 18 | 0 | 100 | 0 | 0 |
| exchange (all) | 33 | 27 | 0 | 100 | 0 | 0 |
| complete | 501 | 500 | 0 | 100 | 0 | 0 |

**I4, greedy design.** Over 50 market instruments (agent swaps and AD
excluded), **one contract closes the whole gap**: a swap on total system loss
ℓ* (`swap_ell`), with the bond, takes Δ from 50,809 to 0 and U to 0.
*Open question:* this run did not store the Δ-optimal portfolios, so how
*large* the swap positions are is unknown. The LP runs inside a box where each
instrument pays at most 10·max|ℓ*| per scenario. Since Δ ≥ 0
(subadditivity), a zero found inside the box is a true zero, but the position
sizes are the natural referee question and should be reported.

**I5, who is left exposed** (misalignment δ_k / regret, $/h, by technology):

| instrument set | wind | solar | gas | coal, nuclear, load |
|---|---|---|---|---|
| energy only | 29,610 / 11,460 | 14,512 / 5,613 | 6,687 / 6,616 | 0 / 0 |
| tail certificate | 7,358 / 1,123 | 3,369 / 629 | 5 / 5 | 0 / 0 |
| RT-price options | 6,747 / **3.3** | 2,706 / **0.3** | 0 / 0 | 0 / 0 |
| exchange, tech PRS, ISO (all), greedy | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

**Finding: incentive compatibility is not the same as efficient risk
sharing.** With five RT-price options (rank 4), every agent's regret is below
3.3 $/h, so the risk-aware schedule is (to 1.5e-7 of scale) an equilibrium.
Yet wind and solar stay tail-misaligned and 9,453 $/h of risk sharing (19% of
Δ) is lost. U ≤ Δ (Prop. G) is far from tight here. This is Remark H's slack
at material size on real data. Eq. (94)-style alignment is not necessary for
the schedule to be decentralised, only for the decentralised outcome to be
risk-efficient. (The toy had suggested the opposite: U within 0.3% of Δ.)

**I7, the ISO as counterparty of last resort.** Dropping instrument clearing
and letting the ISO hold the net changes nothing: U with and without clearing
is 1,756.29 vs 1,756.29 (tail certificate) and 3.57 vs 3.57 (price options),
with ISO risk cost 0. The bottleneck is the **span** of the instruments, not
the lack of a counterparty.

**I6, scaling with risk aversion and tail depth** (Δ $/h):

| ε, β | Δ energy only | Δ tail cert | U energy only | exchange / tech PRS |
|---|---|---|---|---|
| 0.1, 0.95 | 17,528 | 3,575 | 7,282 | 0 / 0 |
| 0.3, 0.95 | 50,809 | 10,731 | 23,689 | 0 / 0 |
| 0.5, 0.95 | 80,425 | 18,288 | 35,702 | 0 / 0 |
| 0.7, 0.95 | 115,985 | 26,647 | 47,490 | 0 / 0 |
| 0.9, 0.95 | 145,225 | 34,226 | 53,147 | 0 / 0 |
| 0.3, 0.90 (\|T⁺\|=47, \|T⁰\|=6) | 42,856 | 7,382 | 17,001 | 0 / 0 |
| 0.3, 0.99 (\|T⁺\|=0, \|T⁰\|=6) | 59,488 | 59,488 | 32,607 | 0 / 0 |

- Δ is close to linear in ε: Δ/ε = 175k, 169k, 161k, 166k, 161k. With θ = 0
  it is exactly ε(Σ_k CVaR[L_k] − CVaR[ℓ*]) at each schedule, so the schedule
  barely moves.
- U is concave in ε.
- The tail certificate leaves 20–24% at every ε.
- At β=0.99 the whole 1% tail lies inside one day's copies, T⁺ is empty, and
  the certificate degenerates to the bond.

**I8, season and hour** (ε=0.3, β=0.95; Δ energy only / Δ tail certificate /
U energy only, $/h):

| season | hour | Δ energy only | Δ tail cert | U energy only |
|---|---|---|---|---|
| winter | 8 | 35,171 | 7,521 | 8,599 |
| winter | 18 | 22,273 | 137 | 4,623 |
| summer | 8 | 41,228 | 4,000 | 12,968 |
| summer | 18 | 50,809 | 10,731 | 23,689 |

Exchange contracts and technology PRS close 100% in all four; Δ(complete) = 0
in all four.

**I9, is risk-aware clearing still worth it when insurance is incomplete?
Yes, on IM3, under every instrument set and every agent ε tested.**
W_A(x) = −min_{θ clears} Σ_k ρ_RA[L_k^x − Aθ_k] scores each clearing rule's
allocation by the risk-adjusted welfare that agents reach by sharing risk
through A only.

| agents' ε | E-welfare, RA − RN | W(RA)−W(RN), complete | energy only | tail cert | price options |
|---|---|---|---|---|---|
| 0.1 | −1,746 | +1,475 | +1,400 (94.9%) | +1,436 (97.4%) | +1,473 (99.9%) |
| 0.3 | −48,996 | +32,786 | +34,336 (104.7%) | +32,665 (99.6%) | +32,772 (100.0%) |
| 0.5 | −355,522 | +144,765 | +151,606 (104.7%) | +144,161 (99.6%) | +156,273 (107.9%) |
| 0.9 | −486,441 | +576,827 | +588,680 (102.1%) | +574,431 (99.6%) | +569,985 (98.8%) |

- "Risk-neutral clearing better under": **none**, at any ε, for all 13
  instrument sets.
- The complete-sharing difference at ε=0.3 reproduces E1 exactly (32,785.79
  vs 32,785.79).
- Shares above 100% happen because the risk-neutral schedule's risk is
  *harder* to share. Δ at the RN allocation exceeds Δ at the RA allocation
  (52,360 vs 50,809 at ε=0.3), so missing insurance costs the risk-neutral
  rule more.
- The toy had given the opposite sign under energy-only (−34.66); that was a
  toy artefact and was never quoted.
- **Caveat (unchanged):** this scores allocations; it is not the welfare of
  an incomplete-market equilibrium, which neither schedule need be.

### Predictions from docs/INCOMPLETE_MARKETS.md §6, settled

| prediction | outcome on IM3 |
|---|---|
| Δ(complete) = Δ(agent PRS) = 0, U(complete) = 0 | **confirmed** (−5.7e-6, 2.3e-7, 5.1e-5) |
| random AD subsets stay far from Δ=0 until m ≈ S; tail-first does much better | **confirmed**, but inflated by duplicate draws (see above) |
| the tail alone does not suffice because condition (b) binds | **refuted on IM3**: T⁺ ∪ T⁰ suffices, (b) holds; the toy needed near-tail scenarios, IM3 does not |
| instruments that work index low demand / high renewables, not scarcity | **consistent, not tested at instrument level**: load and weather indices close 100%; which legs carry the weight was not recorded |
| U ≤ Δ everywhere; is U materially below Δ? | **confirmed, and yes**: U/Δ = 47% (energy only), 16% (tail cert), 0.04% (price options) |

### Open items this run raises

1. **Position sizes behind the one-swap result (I4).** Store the Δ-optimal θ
   and report max_k |θ_k| · range(ℓ*) / range(L_k).
2. **A state-level I1**: merge identical draws into 92 days with probabilities
   = multiplicity/500, so security counts are in days.
3. **Store T⁺ indices** so the distinct tail days can be named. T⁰ is
   day 163.

---

## 2026-12-01 (night) — Job 9862345's headline stage was destroyed by the Gurobi licence and exited 0; root cause and fix

Three jobs were submitted together on 2026-12-01, on my instruction ("they are
independent and can run concurrently"). Computationally they were; for the
licence they were not.

| job | script | node | start → end | exit | outcome |
|---|---|---|---|---|---|
| 9862318 | `slurm_incomplete.sh` | node2322 | 12:26:53 → 13:17:48 | 0 | complete, 0 skipped, 0 failed checks |
| 9862345 | `slurm_tail.sh` | node1819 | 12:27:59 → 15:40:31 | 0 | **headline stage invalid**; rampext and beta99 complete |
| 9862348 | `slurm_im3.sh` | node1751 | 12:27:59 → 15:59:08 | 0 | complete, 0 skipped, 0 failed checks |

### What happened to the tail headline (stage 1, 12:28:04 → 13:08:05)

W0 solved all 30 seeds and W1 solved seed 2025. Every later instance in that
process failed with the same message, `RuntimeError: solve failed: SolverError
on barrier/1e-8+crossover: Solver 'GUROBI' failed`, and was skipped:

| experiment | instances attempted | solved |
|---|---|---|
| W0 | 30 | 30 |
| W1 | 30 | **1** (seed 2025) |
| W2 / W3 / W4 | 105 / 90 / 75 | **0** |
| W5 / W6 / W7 | 30 / 105 / 300 | **0** |

734 instances were skipped in a row. W1 was printed on n=1 with degenerate
"confidence intervals", W2–W7 on nothing, the stage took 2,384.5 s instead of
29,415 s (job 9283898), and the job **exited 0**. The plotting step then
overwrote `figures/tail/fig1_structural_ceiling.*` and `fig2_headline.*` with
the n=1 output.

### Root cause: an academic WLS licence allows two concurrent sessions

The `.out` files show the licence: `Set parameter WLSAccessID … Academic
license 2885856`. That is a Gurobi Web License Service licence. Gurobi
documents three facts about it that together explain the failure:

- an academic WLS licence allows **two concurrent sessions**;
- a session's token outlives its process by **5 minutes**
  (`WLSTokenDuration` cannot go lower);
- exceeding the cap is tolerated briefly, then refused with error 10030
  ("Overage for too long, X active sessions …").

Each Python process holds one session. The im3 job alone started 13 Gurobi
processes (13 licence banners in its `.out`), 7 of them in its first 9
minutes, each leaving a 5-minute token behind. With the tail and incomplete
jobs added, the cap was exceeded from 12:28 onward. W0 plus one W1 instance
take about 23 minutes at ≈45 s per instance, so the server refused the tail
headline process's session roughly 23 minutes into the overage. From then on
every `model.optimize()` in that process raised a `GurobiError`. The 734
failures then took the remaining ≈16 minutes, about 1.3 s each: compiling
plus three instantly failing rungs.

**Evidence that it was the process, not the model.** The base configuration
of seed 2025 (W2 level 1.0 is identical to W1's instance) *solved* in W1 and
*failed* minutes later in W2. Every failure is contiguous, from W1 seed 2026
to the end of the process. The next two processes ran the same code on the
same node and solved every instance (0 skipped, below). Rampext started at
13:08 and overlapped the incomplete job only for that job's last 9 minutes,
presumably inside the overage grace. Beta99 started at 14:40, when only im3
remained.

**Why nothing reported it.** cvxpy's Gurobi interface
(`cvxpy/reductions/solvers/conic_solvers/gurobi_conif.py`, `solve_via_data`)
wraps the solve in

```python
try:
    model.optimize()
    ...
except Exception:
    pass
solution["status"] = self.STATUS_MAP.get(model.Status, s.SOLVER_ERROR)
```

so the licence error is discarded, the model stays in status LOADED, and cvxpy
raises the generic `SolverError("Solver 'GUROBI' failed")`. The tail
experiments treat a failed solve as one numerically hard instance and skip it,
which was the right policy for the 45 scattered `user_limit` failures of job
9283898 and the wrong one here.

**Honesty note.** The actual Gurobi error text was swallowed, so "licence" is
an inference, not an observation. It is a strong one: process-state failure,
the timing, the documented two-session cap, and clean solves in the same
code once the concurrency ended. The probe added below prints the real
Gurobi error if it ever happens again.

### What is kept and what is not

- `outputs/results/tail_tail_9862345_main.json` → renamed
  `tail_tail_9862345_main.INVALID-licence-lost.json`. Its W0 (30/30 seeds) is
  numerically fine but superseded by the re-run; nothing else in it may be
  used. Its log `logs/tail_tail_9862345_main.log` keeps the old file name in
  its last line.
- `figures/tail/fig1_*`, `fig2_*` restored to their job-9283898 versions
  (`git checkout 6969fed`).
- **Valid:** `tail_tail_9862345_rampext.json` (W0 W1 W2 W5, 30/15 seeds,
  0 skipped) and `tail_tail_9862345_beta99.json` (W0 W1 W2, 15 seeds,
  0 skipped), and `figures/tail_rampext/*`, which replace the duplicates
  of job 9283898. Results in the next entry.
- **Valid:** everything from jobs 9862318 and 9862348.

### Reproducibility check that came for free

β = 0.99 ran the same code path as job 9283898. On the 14 seeds both runs
solved, **every per-seed value is bit-identical** (max relative difference
0.0). The only difference is seed 2037, which 9283898 lost to `user_limit` and
the solver ladder (commit 1e0aa46) now recovers: W1 and every W2 level of
beta99 are n=15, where 9283898 had n=14 in W1 and in three of five W2 levels.
The ladder does exactly what it was added for, and changes nothing else.

### Fix (this commit)

1. **`gurobi_guard.py` (new).** `probe()` solves a 1-variable LP in the same
   default environment cvxpy uses. `licence_is_the_problem()` runs it after a
   solve raised. Gurobi healthy → the failure is the LP's own, handled exactly
   as before. Probe fails → dispose of the default environment (drops the dead
   session), wait 1, 2, 4, 8, 16 min, re-probe; on recovery the solve is
   retried; if the licence stays dead after 31 min it raises
   `GurobiLicenceLost`, a `SystemExit` subclass so that no
   `except Exception` skip handler can swallow it.
2. **`tail_model._solve`, `incomplete_markets._solve`.** After the ladder
   fails *with an exception* (never after a returned status), ask the guard.
   On recovery, retry the ladder with `warm_start=False`, because cvxpy's
   cached Gurobi model belongs to the disposed environment. The first pass
   keeps cvxpy's default `warm_start=True` and the same parameters, so a run
   without licence trouble takes exactly the old code path. `gurobipy.
   GurobiError` is now caught as well as `SolverError`.
3. **Circuit breaker (`tail_experiments._attempt`).** All five per-instance
   skip sites go through one helper. 25 consecutive failed instances raise
   `RunAborted` (also a `SystemExit`): that many in a row is systemic, never
   hard instances. The worst scattered cluster seen so far was 11 (job
   9283898, W7, before the ladder).
4. **`run_tail_experiments.py`** writes the JSON after **every** experiment,
   with `status` (`partial` / `complete` / `ABORTED during Wk: …`) and
   `failures` (attempted, failed, which instances). On an abort it saves
   what exists and re-raises, so the process exits non-zero and `set -e`
   stops the SLURM job. It also prints `instances attempted N, failed M`
   at the end.
5. **W5 label.** W5 printed "NOT a saving. W0 shows unserved energy is
   policy-invariant" unconditionally. Under the start-up constraint (rampext)
   that is false: W0 there finds up to 39.6 MW of ΔCVaR[unserved]. W5 now
   measures it itself and prints the right caveat; the printed label in
   `logs/tail_tail_9862345_rampext.log` is wrong and is corrected in the next
   entry.
6. **`slurm_one_gurobi_job.sh` (new), sourced by all three SLURM scripts.**
   If one of your zavala jobs that was submitted earlier is running, the job
   exits 4 immediately. The earlier job always wins, so two jobs that start
   together never both quit.
7. **`submit_chain.sh` (new).** `./submit_chain.sh a.sh b.sh c.sh` submits with
   `--dependency=afterany:<previous>`, so jobs run one after another.
8. **`slurm_tail.sh` stage selector.** `STAGES=main sbatch slurm_tail.sh` runs
   only the headline (default: `main rampext beta99`). The headline stage still
   has no `|| log` fallback: if it aborts, the job fails.
9. **`tests/smoke_guard.py` (new), 18 checks, all pass offline.** They cover:
   - healthy / recovered / lost licence;
   - both aborts escaping `except Exception`;
   - `_solve` retrying cold after a recovery, not retrying a numerical
     failure, and never probing after a returned status;
   - the breaker firing at 25 and resetting on success;
   - an aborted run writing a partial JSON that keeps W0, is marked
     `ABORTED during W1`, and exits non-zero.

   The shell guard was tested against a fake `squeue`. An earlier zavala job
   makes it refuse with exit 4; a later zavala job, a non-zavala job, or a
   failing `squeue` lets it continue.

### Operational rule

**One Gurobi job at a time.** That includes interactive Gurobi sessions on a
login node, which the guard cannot see. Re-run of the headline only:

```bash
STAGES=main sbatch slurm_tail.sh
```

---

## 2026-12-01 (latest) — Incomplete insurance markets: theory, code, and the I0–I8 suite (no IM3 results yet)

The question: what happens to decentralisation when Arrow–Debreu insurance
exists for only a *subset* of scenarios, or only through a few standard
contracts, and how can it be fixed? Asked for on the same IM3 instance as
E1/E2 so the results are comparable. Full theory, with proofs, is in
`docs/INCOMPLETE_MARKETS.md`. This entry records what was built and checked.

### 1. The theory (proved; see the note)

- **Theorem A.** The planner's allocation is an equilibrium with instrument set
  A (priced at A^⊤ρ̃) whenever every agent's insured loss is *tail-aligned*:
  it ranks the planner's CVaR tail above all other scenarios. This is Lemma 5
  + Theorem 6 with "complete" replaced by "aligned".
- **Risk-sharing gap Δ(A)** = min over clearing portfolios of
  Σ_k ρ_RA[L_k − Aθ_k] − ρ_RA[ℓ*]. It is ≥ 0, monotone in span(A),
  price-free, one LP, and **zero iff tail alignment holds**.
- **Proposition D.** At most |K_nc| instruments suffice (agents with
  non-constant loss), independent of the number of scenarios: 16 on IM3
  against 500. **This contradicts the Conclusions' claim that AD securities
  for every scenario are *necessary*; they are sufficient.**
- **Proposition E.** An AD subset M decentralises iff (a) M covers a bipartite
  "violation graph" on (tail, non-tail) and (b) an aggregate interval
  condition holds. Minimum size ≥ the König matching number.
- **Proposition F.** One ISO-issued tail certificate suffices iff
  Σ_k (min_tail L_k − max_non-tail L_k) ≥ 0.
- **Proposition G.** Risk uplift U(A), the least make-whole payment that
  sustains the schedule, satisfies **0 ≤ U ≤ Δ**.
- **Remark H.** §8.2.2's "(94) if and only if" is only "if". Real-time
  stationarity survives any positive tilt (bound multipliers rescale), which
  leaves one scalar day-ahead condition per agent. Practical size unknown: no
  case of misaligned-but-zero-regret appeared on the toy. Not to be quoted as
  a finding.
- Related, for the paper: E1's `max|γ_k − γ| = 0.012` includes the
  constant-loss coal/nuclear agents, whose γ_k is an arbitrary solver choice
  (∂CVaR(const) is the whole risk set). Exclude them from that statistic.
- §8.1.2 states Σρ̃ = 1 + ε. By (69) it is 1. Typo.

### 2. Literature check (sources verified by search)

The general theory exists: Ralph & Smeers 2015; Philpott–Ferris–Wets 2016;
Gérard–Leclère–Philpott 2018; Ferris & Philpott 2022; Willems & Morbee 2010;
de Maere d'Aertrycke et al. 2017; Embrechts–Liu–Wang 2018. **Closest:**
Khajepour, Pritchard, Ralph & Zakeri (2025, arXiv:2504.18436), on monotone
completion of incomplete risk markets. Read it before claiming novelty for
Props D–F. **Missing from the paper's references:** Dahlin & Jain (2020, ACC),
a risk-aware planner with risk-neutral generators in a two-stage market, which
is Ben's §8.2 concern exactly.

### 3. Code

- `incomplete_markets.py` (new, no jax dependency): tail partition robust to
  VaR ties, alignment diagnostics, violation graph + König cover, Prop. E
  closed form, the Δ LP, per-agent best responses, U and its decomposition,
  and the ISO-counterparty variant.
- `run_incomplete_experiments.py` (new): I0–I8 (table in the note, §6).
- `slurm_incomplete.sh` (new): an S=60 preflight that exercises every gate,
  then the S=500 headline. EXIT-trap commit. Exit code 3 means soft check
  failures, distinguished from a crash.
- `tests/smoke_incomplete.py`, `tests/smoke_runner.py` (new): toy planner
  mirroring `zavala_cvar`, run with CLARABEL/HiGHS.

### 4. Bugs found while building it

- **Latent, no reported number affected:** `im3_experiments.clear()` built
  agent losses with `planner_losses`' default mc/10, ignoring its own
  `delta_scale`. It was correct only at the default 0.1. E6 sweeps
  delta_scale but saves only the fields computed via `evaluate_recourse`,
  which handles it correctly. Fixed by passing the deviation prices
  explicitly.
- **Caught by the new gates before reaching OSCAR:** the instrument library
  de-duplicated identical payoffs. For a single-agent technology,
  `agent_swap:k == prs_<tech>`, so the load's (and coal's) swap was silently
  dropped from the "agent PRS" family, and the Proposition D gate failed
  (Δ = 115 instead of 0). Fixed by aliasing duplicates instead of dropping
  them.
- The ISO-risk LP (I7) is ill-posed when U ≈ 0: a purely relative per-agent
  slack is below solver noise, so it excluded the optimal clearing portfolio
  and reported 65k $/h of spurious ISO risk on the toy. Fixed with an absolute
  slack; when U ≈ 0 the ISO risk is reported as 0 by construction, with the
  raw LP value kept as `iso_risk_cost_raw`.
- A same-quote nested f-string that is illegal before Python 3.12 (OSCAR runs
  3.11). Fixed.

### 5. Local validation (code checks on a toy, NOT results)

All pass: the best-response LP matches `solve_agent` for every agent to about
1e-6; U(complete) ≈ 0 (Theorem 6); Δ(complete) = Δ(agent PRS) = 0; bond
neutrality; 0 ≤ U ≤ Δ; g_k ≤ 0; Prop. E closed form vs LP 48/48; Prop. F.
These run on a synthetic toy (S = 40/60). The toy's numbers are **not**
predictions for IM3 and must not be quoted.

### 6. Decision: report observationally, and add I9

The paper will report I0–I9 as measurements rather than develop the theory;
`docs/INCOMPLETE_MARKETS.md` stays as background. The one fact the framing
rests on: insurance is a zero-sum transfer, so at a fixed allocation EXPECTED
welfare is identical under every instrument set, and only risk-adjusted
(certainty-equivalent) welfare moves. Δ(A) is exactly that loss. The welfare
of an incomplete-market *equilibrium* is not measured by anything here.

**I9 (new)** asks whether risk-aware clearing is still worth it when insurance
is incomplete. The same risk-averse agents score the risk-aware and the
risk-neutral planner's allocations under each instrument set:
W_A(x) = −min_{θ clears} Σ_k ρ_RA[L_k^x − Aθ_k]. With complete sharing the
difference is E1's value of insurance, and I9 gates on reproducing it.
Contracts keep their definitions but reference each regime's own observables.
`agent_table` gained `agent_eps`/`agent_beta` so the risk-neutral allocation
can be scored with risk-averse agents while prices keep the planner's
measure. Planner solves are cached so I6 and I9 share them.

Smoke test on the toy passes all gates, and the toy shows the comparison can
change sign: at ε = 0.3 with no instruments the risk-NEUTRAL allocation scored
higher for these agents, and one tail certificate restored 45% of the
risk-aware advantage. Toy only; not a prediction for IM3.

### 7. Assumption audit: the common prior (raised 2026-12-01)

The paper assumes every agent and the planner share one scenario set Ω and one
probability vector ρ. Definitions 2 and 3 take a single market
M = (m, n, Ω, P), every agent problem uses the planner's ρ_ω, and the proof of
Theorem 6 says so explicitly: "assuming that the agents share knowledge of the
same probability distribution and ε". It is stated only inside that proof and
should be promoted to an explicit assumption next to the market definition.
Strictly it is a common prior (homogeneous beliefs), not common knowledge in
the game-theoretic sense; price-taking equilibrium needs no knowledge
hierarchy. A second, related assumption is rational expectations of prices:
agents know the whole posted vector p* of scenario-contingent real-time prices.

**It is load-bearing for existence, not cosmetic.** With agent-specific
beliefs ρ_k and complete AD markets, insurance stationarity (108) becomes
q_ω = (1−ε)ρ_{k,ω} + γ_{k,ω} with 0 ≤ γ_k ≤ ερ_k/(1−β) and Σγ_k = ε. So q must
lie in every agent's risk set Q_RA(ρ_k). Outside it the agent's insurance
problem is unbounded: it bets without limit. Each Q_RA(ρ_k) is a box
intersected with the simplex, so a common q exists iff

- (1−ε) Σ_ω max_k ρ_{k,ω} ≤ 1,
- (1 + εβ/(1−β)) Σ_ω min_k ρ_{k,ω} ≥ 1,
- max_k ρ_{k,ω} / min_k ρ_{k,ω} ≤ (1 + εβ/(1−β))/(1−ε) for every ω.

This is the mean-CVaR instance of Ralph & Smeers' (2015) intersection-of-risk-
sets result. For two agents the first condition is
**TV(ρ_1, ρ_2) ≤ ε/(1−ε)**: 0.43 at ε = 0.3 and 0.11 at ε = 0.1, and as ε → 0
any disagreement at all destroys existence. The (1−ε) risk-neutral part makes
agents bet against each other through the AD securities. Remark 11
(heterogeneous ε) has the same box structure. Derived here, not yet in the
paper; worth a short proposition or a limitation paragraph.

Possible extension, not run: renewable owners with private forecasts. Fewer
instruments also means fewer ways to bet, so incompleteness may *help*
existence under heterogeneous beliefs, a trade-off against everything in
I0–I9.

### 8. Pending

`sbatch slurm_incomplete.sh` on OSCAR. Results go to
`outputs/results/incomplete_incomplete_<job>_main.json`.

---

## 2026-12-01 — Preparing the next OSCAR run: a real E4 holdout, the missing W2 control, and a W3 claim withdrawn

No new results in this entry — this is the code that the next job runs.

### 1. E4 is now a true day-disjoint holdout

The 2026-11-18 retraction stood because train and test drew from the same
92-day conditional pool. Re-measured directly at the configuration the suite
actually uses (summer, hour 18, S=400):

```
OLD behaviour (same pool, seeds 1000 vs 500000):
    overlap 91 of 91 test days = 100.0%
```

Every single test day had already been seen during clearing. Implemented:

- `im3_data.conditional_day_pool(hour_of_day, season)` returns the distinct
  days a conditional draw can come from.
- `im3_data.build_instance(..., day_filter=...)` and `_scenario_hours(...,
  day_filter=...)` restrict the draw to a set of days.
- `meta["scenario_days"]` now records the calendar days behind the drawn
  scenarios, so overlap can be **audited** rather than assumed.
- `exp_E4(..., day_disjoint=True)` (the new default) permutes the 92-day pool
  freshly at each replication, gives train the first 46 days and test the
  other 46, and **raises** if any day appears in both. `--e4-overlapping-days`
  restores the old behaviour for comparison.

Verified locally (numpy-only reimplementation of the draw, since `pandas` is
ABI-broken against `numpy 2.0.2` on the laptop):

```
 rep  train_d  test_d  OVERLAP   raw_peak_tr   raw_peak_te   gap%
   0       46      46        0       135,192       132,137  -2.26
   3       46      46        0       134,860       135,192  +0.25
distinct train-halves over 30 reps: 30
times each day appears in train: min 9  max 21  mean 15.0 / 30
```

Zero overlap, 30 distinct splits, and no day is systematically train-only or
test-only, so the result cannot ride on one lucky partition.

**A trap this exposed, which would have silently invalidated the split.**
`build_instance` computes `load_scale = firm/(1+margin)/peak` from the peak of
the *drawn* scenarios. The two halves have peaks differing by up to **2.26%**,
so each would have been scaled to a *different physical system* and the
day-ahead commitment would have been evaluated against the wrong one. `exp_E4`
now pins `load_scale` once from the full pool and passes the same value to
both halves.

Caveat to state in the paper: each half is 46 distinct days, so at `beta=0.95`
the tail is estimated from ~20 scenarios drawn over 46 days. That is a real
holdout but a small pool; it bounds how strong the generalisation claim can be.

### 2. W2 gains the control it was missing — and level 0 was never a null

W2 sweeps `ramp_premium` with `backdown_discount` held at 0.40. For thermal
units `dgp = ramp_premium * mc` and `dgn = backdown_discount * mc`, so:

- **`ramp_premium = 0.4` is the exact symmetric point**, `dgp == dgn`. It was
  not in the sweep. Added to `--asymmetry-levels` in `slurm_tail.sh`; no code
  change needed.
- **`ramp_premium = 0` is not a null.** There `dgp` floors at
  `renewable_delta_floor = 0.50` while `dgn` reaches `0.4 x 110 = 44` for
  peakers — asymmetry *in reverse*. That is why job 9283898 still measured a
  1,844 gain at that level, and it must not be described as a zero-asymmetry
  baseline.

What the 0.4 point buys is a **decomposition, not a null**. Even with fully
symmetric deviation prices a gain should remain, because minimising
`E[alpha|x(w) - x|]` puts the day-ahead quantity at the *median* and the CVaR
tilt moves it to a different quantile — the same mechanism established for IM3
on 2026-11-18. So:

```
gain at ramp_premium = 0.4   ->  pure CVaR quantile repositioning
gain above 0.4 minus that    ->  the asymmetry channel this paper claims
```

That separation is the sharpest mechanism evidence available in the suite, and
it costs one extra sweep level.

### 3. W3's "vanishes at both ends" is withdrawn

Checked the manuscript and `THEORY_ERRATA.md`: **no theorem, proposition or
discussion predicts how the gain varies with capacity adequacy.** The claim
existed only as a `rep(...)` line in `W3_adequacy`.

It is also probably half wrong. W0 proved the policy moves only adjustment
cost, so "the benefit vanishes when capacity is absent" requires *adjustment
cost* to vanish. It does not: as adequacy falls thermal runs flat out and
`G_i(w) = gbar_i(w)` is forced, but the day-ahead `g_i` is still free and
`alpha|gbar_i(w) - g_i|` is still paid — it becomes a pure positioning problem
against the outage distribution, which the CVaR tilt still moves.

Decision: **do not extend the sweep leftward.** Report the right half for what
it is — the benefit decays as capacity becomes abundant, peaking near
adequacy 1.0 — and delete the two-sided wording. The three things a leftward
extension could have bought (sensitivity check, pre-empting "you only showed a
tight system", locating the result) are already delivered by the right half.

---

## 2026-11-19 — Job 9283898 lands: the W-suite is genuinely scarce, and two bugs that must be fixed before any of it is quoted

Job **9283898** (node1819, started 2026-11-18 10:45:51, **exit 0**) ran the full
W0–W7 tail-welfare suite at `S=500`, 30 seeds, `eps=0.3`, `beta=0.95`, plus a
`beta=0.99` robustness run (15 seeds) and a "ramp extension" run. Total
elapsed: 29,415.5 s (main) + 5,986.3 s (rampext) + 3,439.0 s (beta99).

Artifacts: `outputs/results/tail_tail_9283898_{main,rampext,beta99}.json`,
`logs/tail_tail_9283898_*.log`, `outputs/logs/zavala_tail_9283898.{out,err,log}`,
figures in `figures/tail/` and `figures/tail_rampext/`.

The preflight reference check **passed**: `d_rho_RA = 1.522e-06`, attributed to
the T10 day-ahead cap (the reference's own solution exceeds nameplate by
191.890 MW, 1.62e-01 relative, so it is infeasible for us and our objective is
higher with exactly the forced sign). That is the attribution logic added in
`78fc39b` doing its job on a real run for the first time.

### 1. RESOLVED: the W-suite does **not** share the IM3 no-scarcity defect

This was the open question left by the 2026-11-18 entry (item 6). The answer is
in W0 and it is unambiguous:

```
beta=0.95   CVaR[unserved] = 234.35 MW   unserved x VOLL = 76.3% of tail cost
beta=0.99   CVaR[unserved] = 418.94 MW   unserved x VOLL = 82.8% of tail cost
```

Unserved energy in the tail is **strictly positive**, so the W-suite tail is a
real adequacy event. IM3's defect came from `load_scale = firm/(1+margin)/peak`,
which makes shortfall impossible by construction; `tail_scenarios.py` instead
sizes thermal as `adequacy * mean_demand` (1.12) and makes thermal capacity
scenario-dependent through independent (`forced_outage_rate=0.05`) and
common-mode (`common_mode_prob=0.30`, `common_mode_frac=0.35`) outages. That is
what produces genuine scarcity.

**Consequence for the paper: the W-suite, not IM3, should carry the tail story.**

A local re-derivation of this without a solver (`check_w_suite_scarcity.py`, new
in this commit) could not be run on the laptop: `scipy` is ABI-broken against
`numpy 2.0.2` there, the same breakage that disables `pandas`. The script is
committed and runs on OSCAR; the conclusion above rests on the job's own W0
output, not on it.

### 2. W0's other finding, which bounds everything: unserved energy is policy-invariant

```
max |CVaR[unserved]_aware - CVaR[unserved]_neutral| = 3.411e-13 MW
                                      on a base of   234.35 MW   (rel 1.46e-15)
```

Because `gbar(w)` is exogenous and `VOLL >> mc`, the planner always serves the
physical maximum, so shedding is fixed by the scenario before clearing happens.
Risk-aware clearing **cannot improve adequacy**; it can only move adjustment
cost. 76.3% of tail cost is therefore unreachable, and a gap quoted as X% of
tail cost is **4.22x** that as a share of the cost a day-ahead policy can
actually move (5.80x at `beta=0.99`).

This must be stated in the paper rather than left for a referee. The honest
headline is **+9.7% of reachable cost**, not "+2.45% of tail cost", and under no
reading is it "risk-aware clearing prevents lost load".

### 3. Headline results (main run, `beta=0.95`)

W1, paired on the seed, risk-aware vs risk-neutral **stochastic** (the honest
baseline), **n = 29** (seed 2037 lost to a solver limit — see item 6):

| metric | mean | 95% CI | p |
|---|---|---|---|
| CVaR welfare gain, % of tail cost | +2.4549 | [+2.0794, +2.8305] | 1.08e-13 |
| CVaR welfare gain, % of total welfare | +0.7980 | [+0.6278, +0.9681] | 2.31e-10 |
| CVaR welfare gain, $/MWh served | +6.1415 | [+4.8829, +7.4002] | 9.73e-11 |
| CVaR welfare gain, absolute $ | +6128.03 | [+4875.88, +7380.18] | 9.11e-11 |
| Expected-welfare change | −1300.02 | [−1565.21, −1034.84] | — |

**30 of 30 attempted seeds improved (100%), Wilcoxon p = 3.73e-09.** The
expected-welfare loss of −1300.02 is the premium paid for the tail gain; that
the sign is negative is the risk-return trade-off behaving as the theory
predicts, and it should be reported, not hidden.

Against the deterministic policy the gain is larger (+8341.09, +3.2124% of tail
cost) and expected welfare is statistically flat (+241.32, CI [−47.54, +530.18]).
That comparison is weaker and should stay secondary: the deterministic policy
never sees the scenario set.

At `beta=0.99` (15 seeds, n=14) the gain roughly triples to **+21,371.41**
(+4.5529% of tail cost, +25.93% of reachable cost), with expected welfare
−3582.20. Deeper tail, bigger prize, higher premium — the expected shape.

### 4. W2–W7: the mechanism evidence holds, with two caveats

**W2 (asymmetry sweep, the mechanism).** Monotone in `alpha+/mc`, as the theory
requires, since the day-ahead position is priced only through the deviation
terms:

| `alpha+/mc` | 0 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| gap $ | 1844.2 | 2758.1 | 2346.4 | 5591.5 | 8347.8 | 9838.1 |
| % of reachable | +5.47 | +6.65 | +4.90 | +9.73 | +13.40 | +15.16 |

Not strictly monotone at the bottom (0.25 > 0.5) but clean from 0.5 up. Note the
gain is **non-zero at `alpha+ = 0`** (1844.2): symmetric deviation prices still
leave `backdown_discount = 0.4` asymmetry in `alpha-`, so this is not a true
null. A genuine null needs `ramp_premium = backdown_discount`.

**W3 (adequacy).** Prediction was that the benefit vanishes at *both* ends.
Observed:

| adequacy | 0.95 | 1.0 | 1.05 | 1.12 | 1.2 | 1.3 |
|---|---|---|---|---|---|---|
| gap $ | 9019.6 | 9366.1 | 8473.5 | 5591.5 | 3750.1 | 3103.4 |

The decay above 1.0 is clear. **The left-hand decay is not observed** — 0.95 is
still near the maximum. The sweep does not go low enough. Needs extending to
roughly 0.75–0.90 before the "vanishes at both ends" claim can be made; as it
stands only half of it is supported.

**W4 (VOLL).** The stated test was "roughly flat in VOLL". It is **not flat**:

| VOLL | 200 | 500 | 1000 | 2000 | 5000 |
|---|---|---|---|---|---|
| $/MWh | 14.93 | 8.36 | 5.60 | 6.06 | 11.20 |

It is U-shaped, varying 2.7x. The *conclusion* survives and is arguably
stronger — the gain is **largest at the lowest VOLL**, so the result is
certainly not a high-VOLL artefact — but the flatness test as written fails and
the wording must change.

**W6 (frontier).** Clean and monotone; `dCVaR` saturates while `dE` keeps
falling, which is the expected concave frontier:

| eps | 0.0 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|---|---|---|
| dE | 0.0 | −90.3 | −413.9 | −1142.1 | −4022.7 | −6905.2 | −8485.6 |
| dCVaR | 0.0 | +1606.6 | +3445.5 | +5591.5 | +9988.7 | +12027.3 | +12477.0 |
| p0 | 138.82 | 187.44 | 234.93 | 279.04 | 367.24 | 461.09 | 545.02 |

`eps = 1.0` is correctly absent (theory note T11).

**W7 (the central claim).** All four independent tail-heaviness drivers move the
gap the right way:

| driver | Spearman(gap $) | Spearman(reach%) | growth |
|---|---|---|---|
| `p_stress` | +1.000 | +0.800 | 4.5x |
| `stress_shift` | +1.000 | +0.900 | 2.8x |
| `rho_wind` | +0.700 | +0.600 | 2.4x |
| `common_mode_prob` | +1.000 | +0.900 | 5.6x |

Four different physical mechanisms agreeing is the strongest evidence in the
suite that the result is about tail-heaviness rather than one knob. **Caveat:**
the `rho_wind` row is contaminated — its 0.98 cell lost 11 of 30 seeds to solver
limits (n=19) and is not comparable to the other cells. Re-run before quoting.

### 5. BUG — the "ramp extension" run never applied the ramp constraint

`run_tail_experiments.py` computed `use_ramp = args.ramp_limit_frac is not None`
and then used it **only to print the EXTENSION banner**. It was never passed to
`run_instance`, so `solve_planner` and `evaluate_da` both took their default
`use_ramp=False`. Verified directly:

```
main base_kw    ramp_limit_frac = None
rampext base_kw ramp_limit_frac = 0.03
W0: main == rampext ?  True
W1: main == rampext ?  True
W5: main == rampext ?  True
```

Byte-identical JSON. **5,986.3 s of compute produced a duplicate of the main
run**, and `figures/tail_rampext/*` are copies of `figures/tail/*`. Nothing from
the rampext stage may be cited; it says nothing about start-up constraints.

Fixed in this commit:
- `run_tail_experiments.py` now separates `gen_kw` (generator kwargs) from
  `base_kw = dict(gen_kw, use_ramp=use_ramp)` (what the W* functions forward).
- `tail_experiments.py::_sweep` pops `use_ramp` out of `kw` before calling
  `run_instance`, which would otherwise be a duplicate-keyword `TypeError`.
- **Positive control added.** When `ramp_limit_frac` is set, the run now solves
  one small instance both ways and requires `rho(ramp) > rho(free)` strictly
  (the constrained feasible set is a subset, so the sign is forced). Equality
  means the constraint is not reaching the solver, or is slack, and the run
  aborts with exit 2. A banner that cannot fail is worthless; this one can.

### 6. BUG — the W5 decomposition table does not sum, and its `unserved_cost` row invites a false reading

`tail_model._losses` defines

```
loss = energy + dev_up + dev_dn - value + load_dev
```

`unserved_cost = VOLL * (dbar - D)` is **not a term in the loss** — it is the
diagnostic complementing `value`. W5 printed the four real components plus
`unserved_cost` and **omitted `value`**, so the column summed to nothing. Its
printed change row was:

```
energy -1135.2   dev_up -5731.0   dev_dn +1263.4   load_dev -1659.2
unserved_cost -4500.7
```

That last row reads as risk-aware clearing avoiding $4,500 of lost load — which
**W0 rules out in the same run**, having shown unserved energy is identical
scenario by scenario to 1.5e-15 relative. The row moves because
`tail_decomposition` conditions on *each policy's own* `beta`-tail and the two
tails are different scenario sets. It is a change of conditioning set, not a
saving.

Fixed in this commit: W5 now prints the identity that closes (`energy + dev_up +
dev_dn + load_dev − value = tail loss`, with a `= tail loss` row), prints
`unserved_cost` in a separate block labelled as a conditioning diagnostic, and
annotates the change row with the W0 cross-reference. The real components are
unchanged and remain quotable: **`dev_up` falls by 5,731.0, which is where the
gain comes from**, partly given back as `dev_dn` +1,263.4.

### 7. 45 solves lost to `status=user_limit`

Gurobi barrier hit its iteration cap without reaching `BarConvTol=1e-12`. The
losses were not uniform:

```
seed 2037 failed 25 times (nearly every stage)
seed 2036  5x;  2038, 2033, 2031, 2025  2x each;  seven more 1x
W7 rho_wind=0.98 lost 11 of 30 seeds in a single cell  -> n=19
```

`1e-12` was never required. It was chosen for well-centred duals for price
identification (Eq. 107); `1e-9` is still two orders tighter than Gurobi's
default `1e-8`. Fixed in this commit with a fallback ladder in
`tail_model._solve`:

1. `barrier/1e-12` (unchanged first attempt)
2. `barrier/1e-9`
3. `barrier/1e-8+crossover`

Only `user_limit` / `solver_error` retries; infeasible or unbounded breaks
immediately, so a genuinely wrong model still fails loudly. The rung used is
returned as `solve_rung` in `solve_planner`'s output — **anything reading
`Pi`, `rho_tilde` or `p0` off a rung-3 solve must report that the duals are a
crossover vertex, not a central solution.**

### What to re-run

The main-run numbers in items 2–4 stand (subject to the n=29 / n=19 caveats);
the rampext stage must be redone and W5 reprinted. See the commands in the
commit message.

---

## 2026-11-18 — Auditing job 9253564 for the advisor brief: four findings, one of them a retraction

Writing the detailed instance specification for the advisor brief meant reading
the scenario builders line by line and re-deriving the headline numbers from the
result JSONs. That turned up four things that were not visible from the result
tables alone. The first is a retraction.

### 1. E4 is **not** a true out-of-sample test — retract the claim

`exp_E4` clears on a train instance (`seed = 1000 + r`) and evaluates on a test
instance (`seed = 500_000 + r`). Different seeds, so different *draws* — but both
draw from the **same conditional pool**, which for summer/18:00 is only 92
distinct days (June 30 + July 31 + August 31). At `S = 400`, each draw covers
essentially the whole pool.

Measured over the 30 replications actually used (`run_im3_experiments.py`
reproduces the draws exactly, since `_scenario_hours` consumes the rng first):

```
fraction of TEST days that also appear in TRAIN
    mean 0.9894    min 0.9670    max 1.0000
```

**98.9% of the test days were already seen during clearing.** So E4 establishes
that the risk-aware commitment is robust to *re-weighting* the same 92 days —
genuinely useful, because it rules out the result being an artefact of one
particular empirical probability vector — but it does **not** establish
generalisation to unseen weather.

Revision 1 of the advisor brief described E4 as the number that "distinguishes
'CVaR genuinely reduces tail loss' from 'CVaR fits the in-sample tail'". It does
not. That sentence is retracted and must not reach the paper.

**Fix, to run before submission:** partition the 92-day pool into two disjoint
day sets (46/46) and resample within each; or widen the conditioning window
(shoulder months, or delivery hour ±1) so the pool is large enough to partition
without gutting either side. Until then E4 is a *resampling* check.

The 30/30 tail wins and the 4.18× tail-gain-to-expected-loss ratio are unchanged
and still worth reporting — only the interpretation narrows.

### 2. `|Ω| = 500` overstates the information content by ~5×

Same root cause, and it affects every IM3 result, not just E4. Verified draws:

| configuration | pool | S | distinct | max mult. | mean mult. |
|---|---|---|---|---|---|
| summer 18:00 | 92 | 500 | 92 | 10 | 5.4 |
| winter 18:00 | 90 | 500 | 90 | 12 | 5.6 |
| E4 train | 92 | 400 | 92 | 10 | 4.3 |
| E4 test | 92 | 400 | 91 | 12 | 4.4 |
| E5 | 92 | 300 | 88 | 9 | 3.4 |

Consequences for the paper:

- The **effective sample size is 92, not 500**. A standard error computed as if
  there were 500 independent scenarios is too small by roughly √5.4 ≈ 2.3.
  (This does *not* affect E4/E5, whose intervals are across *replications*, each
  with its own independent draw — those are correctly computed.)
- The **β = 0.95 tail is about five distinct days**: 26 tail scenarios at mean
  multiplicity 5.4. The CVaR is an average over roughly five summer evenings.
- The paper must state `|Ω|` **and** the distinct-day count. It currently states
  neither anywhere.

### 3. The E2 technology rows are **bus** labels, not fuel labels

`build_instance` aggregates thermal units by bus and takes the fuel of the
*largest* unit at that bus as the label, while capacity is the bus total and
marginal cost is the capacity-weighted average. The six selected buses are mixed:

| bus | label in E2 | total MW | actual composition |
|---|---|---|---|
| 500991 | BIT (Coal) | 6,922.3 | 3,927 coal (6 units) + 2,995 gas (5) |
| 605141 | NG | 6,837.6 | 4,475 gas (10) + 2,363 coal (6) |
| 408441 | NUC | 6,742.1 | 4,210 nuclear (1) + 2,532 gas (2) |
| 261001 | NG | 6,521.7 | 6,522 gas (7) — pure |
| 403691 | NG | 4,908.6 | 3,689 gas (4) + 1,219 coal (2) |
| 261331 | NUC | 4,800.5 | 2,323 nuclear (1) + 2,478 gas (5) |
| **total** | | **36,732.8** | **22,691 gas · 7,509 coal · 6,533 nuclear** |

So the E2 row "NUC, n=2, 11,542.58 MW" is two *buses whose largest unit is
nuclear*, not 11.5 GW of nuclear. The aggregate conclusions survive — all thermal
capacity is scenario-invariant, so every thermal row has π_k ≈ 0 whatever the
fuel — but a fuel-labelled table invites the referee to read it as a fuel result.
**Relabel the rows "thermal bus 1–6", or disaggregate.**

Related, from the same read: all 224 gas units are floored to the 6.40 MMBtu/MWh
minimum (dataset max is 5.28), so the **entire gas fleet shares one marginal cost
of exactly $21.20/MWh**. The merit order inside the gas block is flat; the
`+1e-3·i` tie-break is the only thing separating those units. Floored counts:
224/224 gas, 43/53 coal, 3/3 nuclear = 270/280, which is the number the log
prints.

### 4. E3: the §9.2 claim fails in welfare but **holds in prices**, 16.4×

The decarbonisation sweep was recorded as a null result — value per MWh moves
1.2227 → 1.1698 $/MWh across a 15%→75% renewable sweep, a factor of 0.96. That
stands. But the price columns, which were in the JSON and not previously read,
tell a different and better story:

| target share | firm MW | $/MWh | ΔE[ℓ] | ΔCVaR | p₀ (RN) | p₀ (RA) | **risk premium** |
|---|---|---|---|---|---|---|---|
| 0.15 | 36,757 | 1.2227 | +48,997 | −223,625 | 21.82 | 20.66 | **−1.16** |
| 0.30 | 30,270 | 1.2426 | +49,323 | −226,164 | 20.46 | 18.73 | **−1.73** |
| 0.45 | 23,784 | 1.2375 | +48,711 | −224,280 | 16.97 | 12.78 | **−4.19** |
| 0.60 | 17,297 | 1.2156 | +47,540 | −219,593 | 22.87 | 16.59 | **−6.28** |
| 0.75 | 10,811 | 1.1698 | +41,586 | −201,608 | 50.97 | 31.91 | **−19.05** |

The day-ahead risk premium `p₀^RA − p₀^RN` grows **monotonically, 16.4×**, with no
reversals, while the welfare gap is flat. The risk-neutral price itself jumps
2.3× at the top of the sweep as firm capacity (10.8 GW) falls below mean load
(26.8 GW) and the system enters genuine scarcity.

Why welfare stays flat: the value gap is dominated by *deviation* cost, which
scales with δ (E6 shows this is exact to 1.7e−11%), not with scarcity depth.
Scarcity changes who is marginal, and therefore the price; it does not change the
adjustment bill by much.

**Recommendation:** restate the §9.2 claim in prices — "as the firm fleet
retires, the risk-aware day-ahead price departs ever further from the
risk-neutral one" — which is true here, monotone, and is the signal a regulator
would actually observe. The welfare null should be reported alongside it, not
hidden; it is the more surprising half.

### Smaller items from the same audit

- **Do not quote E1's "0.1357% of risk-adjusted welfare".** The denominator is
  ρ_RA itself, dominated by gross consumer value at VOLL (26,817.92 MWh/h ×
  $1000 = $26,817,921/h). The defensible normaliser is system cost =
  `E[ℓ] + VOLL·E[Σd̄]` = $594,532.91/h, against which the insurance value of
  $32,785.79/h is **5.515%**, the expected welfare given up is 8.241%, and the
  tail saving is 2.993% of tail system cost. The substitution is valid because
  unserved energy is identical under both policies (relative 4.7e−8), so
  `E[Σd̄]` cancels. "Completing the insurance market is worth 5.5% of system
  cost" is the same number stated honestly.

- **`exp_E1`'s narration overstates on IM3.** The log prints "the agents do not
  agree on where the tail is", but on the IM3 instance every agent's tail count
  is 25 against the planner's 26 — they nearly coincide. What establishes the
  Eq. (94) failure *there* is `max_k |γ_k − γ| = 0.012`. The counts genuinely
  spread on the synthetic instance (D2: 21–29 vs planner 25). That hard-coded
  sentence should be softened in `im3_experiments.py` and must not be repeated
  in the paper for the IM3 case.

- **D3: the equal-share rule is not Pareto-improving in CVaR.** Every agent's
  insured CVaR comes out at the identical −16,347.99 $/h — that is what pooling
  means. For the six unreliable generators it is a large gain (gen_0:
  35,944.95 → −16,347.99, a reduction of 52,292.94). But the load, the *least*
  tail-exposed agent at −159,279.70, is pushed up to the pool average: its own
  CVaR **worsens by 142,931.71 $/h**. Together with E2's finding that the flat
  pool share (−104,273.09 $/h) swamps the per-agent term, this is a second,
  independent, measured argument for discussing δ_k as a design choice rather
  than a normalisation.

- **E1, E2, E3, E6 and the seasonal table are single-seed** — no error bars at
  all. Only E4 and E5 are replicated (30 each). This must be stated wherever
  those numbers are quoted.

### 5. The tail saving is *exactly* proportional to δ, and the 223,610 figure is not a finding

E6 established that the **ρ_RA gap** is linear in the deviation bid price. Checking
the same sweep's tail column shows the **ΔCVaR is linear too**, to ten significant
figures:

| δ | ΔCVaR $/h | ΔE[ℓ] $/h | ΔCVaR / δ |
|---|---|---|---|
| 0.02 | −44,721.96 | +9,799.18 | −2,236,097.8646 |
| 0.05 | −111,804.89 | +24,497.96 | −2,236,097.8646 |
| 0.10 | −223,609.79 | +48,995.92 | −2,236,097.8646 |
| 0.20 | −447,219.57 | +97,991.84 | −2,236,097.8646 |
| 0.40 | −894,439.15 | +195,983.68 | −2,236,097.8646 |

So "risk-aware clearing cuts the 95% tail cost by $223,610/h" is a restatement of
`δ = 0.1`. Parameter-free forms to quote instead:

```
tail saving  = 2,236,097.86 x delta   $/h
             =        83.3807 x delta $/MWh served
             =         8.3381% x delta of the load's deviation bid price
dCVaR / dE[l] = -4.5638            (constant in delta, eps and scale)
```

The exchange rate is the real invariant: **every $1 of expected welfare given up
buys $4.56 off the tail**, independent of δ.

Recourse penalties actually used (δ = 0.1, so α⁺ = α⁻ = 0.1 × own valuation):
solar $0.050/MWh, wind $0.151, "NUC" buses $1.370 and $1.539, "NG" buses
$2.122–$2.246, "BIT" bus $2.327, and **load $100.00**. The load's penalty is
**43× the most expensive generator's**, so deviation cost in this instance is
almost entirely load-deviation cost.

Three framings to avoid, all of which the brief now corrects explicitly:

- **"We make $223,610 in the tail."** ℓ is a welfare loss; this is avoided system
  cost, not anyone's revenue. The distributional side is E2 and D3.
- **"$287.2 M/yr."** That is the ρ_RA gap × 8760. ρ_RA is a risk measure, not
  cash. The cash decomposition, if every hour resembled summer 18:00, is
  expected cost **+$429.2M/yr**, tail-state cost **−$97.9M/yr** (the tail is 5%
  of hours), risk-adjusted net −$287.2M/yr. Further, the seasonal table spans
  $0.39–$1.22/MWh, so annualising the headline configuration overstates by up to
  3×.
- **"Risk-aware clearing improves reliability."** Unserved energy is identical
  under both policies to relative 4.7e−8. It reallocates adjustment cost; it
  cannot improve adequacy.

### 6. **The headline instance is never scarce, and the β-tail is the LOW-demand tail**

Asked what actually changes between the risk-neutral and risk-aware commitment,
given that δ is symmetric and identical in both. The answer is computable without
a solver, and it turned up something that outranks everything else in this entry.

New diagnostic, committed as `check_tail_composition.py` (numpy only, no solver,
runs in seconds — it reconstructs the headline scenario set exactly and solves
the reduced problem in closed form).

**The mechanism.** With VOLL ≫ mc and firm capacity above peak load, demand is
served in full in every scenario, so the day-ahead quantities enter the loss
*only* through the symmetric deviation terms α|x(ω) − x|. Minimising
E[α|d̄(ω) − d|] puts d at the **median** of d̄; the CVaR tilt reweights toward the
worst scenarios and moves it to a different quantile:

| day-ahead load commitment d | MW | percentile of d̄ |
|---|---|---|
| risk-neutral | 27,484.1 | 50.4 — the median |
| risk-aware, ε = 0.3 | 25,309.0 | 27.6 |
| **shift** | **−2,175.1** | **−22.8 pts** |

The reduced 1-D model reproduces the Gurobi run closely, which confirms that this
is the whole mechanism:

| | 1-D model | actual (E1) | error |
|---|---|---|---|
| ΔE[ℓ] | +47,386.91 | +48,995.92 | 3.3% |
| ΔCVaR | −217,509.20 | −223,609.79 | 2.7% |
| ratio | −4.590 | −4.564 | 0.6% |

The ~3% residual is the generator-side deviation cost the reduced model omits.
This also *explains* the exact δ-linearity of item 5: α multiplies the only term
that depends on d, so the optimal d is independent of δ and every cost difference
scales by it exactly.

**The problem.** The loss is `ℓ = cost − VOLL·demand` and demand is always served,
so ℓ is very nearly a decreasing linear function of demand:

```
corr( l , demand )    =  -0.9999

std( VOLL * demand )  =  2,809,288 $/h   <- 102.8% of std(l)
std( merit cost )     =     83,031 $/h   <-   3.0% of std(l)
mean VOLL * demand    = 26,817,921 $/h   <- 74x the cost it is netted against
```

So the β = 0.95 "tail" is **the 30 quietest summer evenings**: mean demand
20,423 MW against 27,226 MW elsewhere, at the **2.2nd percentile** of demand.
Renewable output in those scenarios is *above* average (88.7th percentile), not
below.

And the instance is **never scarce**:

```
firm thermal alone        36,732.8 MW
peak demand               31,941.6 MW
firm / peak                  1.150     (15.0% margin, by construction)
scenarios with capacity < demand:  0 of 500
minimum reserve over all scenarios:  4,791.3 MW
```

This follows directly from the sizing rule in §I.5 of the brief:
`load_scale = firm/(1+0.15)/peak` makes a shortfall *impossible by
construction*. "Unserved energy is identical under all policies to relative
4.7e−8" (logged earlier as the W0 structural ceiling) is, for IM3, the stronger
statement that it is identically zero.

So "risk-aware clearing cuts tail loss by $223,610/h" means, mechanically: *it
commits less load day-ahead so that unusually quiet evenings incur smaller
deviation charges.* Arithmetically correct; not the economics §9.2 describes.

**What the tail would be under a cost definition.** Same decomposition, loss
redefined as merit-order cost rather than negative social surplus:

| loss definition | CVaR_.95 | tail demand | tail renewables | corr w/ demand | corr w/ renewables |
|---|---|---|---|---|---|
| cost − VOLL·demand (as implemented) | −20,088,384 | 2.2nd pct | 88.7th pct | −0.9999 | +0.4516 |
| merit-order cost only | +514,378 | **90.8th pct** | **6.7th pct** | +0.9285 | −0.7575 |

Under a cost definition the tail is high demand with low wind and solar — the
scarcity tail the narrative is about. Note this is **not** a re-normalisation:
CVaR is not invariant to adding a scenario-dependent constant, so it is a
genuinely different optimisation with a different optimal commitment.

**Three ways forward — an author decision, not a patch:**

- **(a) Make scarcity real.** Size against *mean* demand rather than peak, or
  model thermal forced outages so ḡ varies. Keeps the welfare formulation the
  theory is written in, makes the tail an adequacy event, and is the only option
  under which E2's incidence story becomes interesting (thermal would finally
  acquire scenario-dependent capacity). **Recommended.**
- **(b) Report the tail of cost.** Cleanest if the claim is about scarcity cost,
  but every E-result needs re-running.
- **(c) Keep the welfare definition and state plainly** that with inelastic,
  always-served demand the welfare tail is the low-demand tail. Honest, much
  weaker paper.

**Does this affect the W-suite?** Unknown, and it matters, because W0–W7 carry the
central claim. `tail_scenarios.py` sizes thermal as `adequacy * mean_demand` with
`adequacy = 1.12` (and W3 sweeps it down to 0.95), *not* as a margin against
peak — so it may well be genuinely scarce where IM3 is not. This must be checked
the moment job 9283898 lands, by running the same decomposition on a W-suite
instance. Do not assume either way.

All of the above is derived from files already in the repo plus the new
diagnostic; no solver was run, and nothing in `outputs/results/` changed. The
advisor brief (`docs/advisor_brief_2026-11-18.html`, revision 4) carries the same
content in presentable form.

---

## 2026-11-18 (later) — The W-suite model is **not** `zavala_cvar`, and the difference is the T10 cap

Three tail jobs (9264173, 9264959, and the rerun) died in the `--check-reference`
preflight. The failure was real and the diagnosis took two wrong turns worth
recording, because each was a different kind of mistake.

**Wrong turn 1 — blaming the environment.** 21-second failures looked like the
jax import inside `zavala_funcs`. It was not; jax loaded fine. But the episode
exposed a genuine flaw: an `ImportError` in an optional cross-check would have
killed a 14-hour run under `set -e`. Infrastructure failure and model
disagreement are now distinguished — the first is a `[SKIP]` with a warning
that the check did not happen, the second still aborts.

**Wrong turn 2 — blaming the tolerance.** The first failure reported
`d_p0 = 3.06e-05` and `d_cvar = 1.05e-05` against `tol = 1e-5`, while
`d_expected_loss` and `d_sum_gamma` passed. I reasoned that `E[l]`, `CVaR` and
`p0` are individually non-unique under LP degeneracy — true, and worth keeping —
and rebuilt the test around `ρ_RA = (1−ε)E[l] + ε·CVaR_β[l]`, which *is* unique.
That reasoning was sound but it was not the cause.

**The actual cause.** With the objective test in place the failure became
`d_rho_RA = 1.52e-06`, `d_sum_gamma = 0.00e+00` exactly. Comparing the two
constraint sets directly:

| constraint | `zavala_cvar` | `solve_planner` |
|---|---|---|
| day-ahead balance | yes | yes |
| real-time balance | yes | yes |
| `G ∈ [0, ḡ_ω]`, `D ∈ [0, d̄_ω]` | yes | yes |
| CVaR link | yes | yes |
| **`g ≤ max_ω ḡ_ω`, `d ≤ max_ω d̄_ω`** | **no** | **yes** |

The last row is the T10 boundedness cap. It makes `solve_planner`'s feasible set
a **strict subset** of the reference's, so `ρ_mine ≥ ρ_ref` necessarily — which
is the sign observed. The models are not the same model, the check was right to
fail, and no tolerance should have been moved.

**Why this matters beyond the check.** That cap is also absent from the paper's
Eq. (63)-(65), which bound only the realised quantity `x_i + x⁺_iω − x⁻_iω`.
So even a passing equivalence test against `zavala_cvar` would not have licensed
the experiments, because the experiments run **with** the cap. `solve_planner`
now takes `da_cap` (default `True`); the comparison sets it `False` so like is
compared with like, and the check additionally solves both ways and reports the
signed cost of the cap. That deviation from the paper is now a measured number
printed in every run, not an assumption.

**Status: the cap's magnitude is not yet measured at scale.** The
`d_rho_da_cap` figure arrives with the next run. Until then, no absolute
welfare number from the W-suite should be quoted without it.

---

## 2026-11-18 — First full Gurobi run at publishable scale (OSCAR job 9253564)

Everything below is measured, not piloted: `S=500`, Gurobi, node2411, 2h09m
wall. Commit `35593dd`. Verified complete by `./check_oscar_run.sh 9253564`
(SLURM exit 0:0, end-of-recipe marker, 10/10 artefacts, all JSON parseable).
**These numbers supersede every CLARABEL pilot figure quoted earlier in this
log for the D- and E-suites.** The W-suite (tail welfare) has *not* yet run at
this scale — `slurm_tail.sh` is still pending.

### Verification suites

`verify_theory.py` at ε ∈ {0.1, 0.3, 0.5}: **ALL THEORY CHECKS PASSED.** The
two sign conventions separate by 12 orders of magnitude (corrected max rel gap
`6.1e-13` ≈ solver tolerance, printed `1.2e+00`), so T1 is not a judgement
call. Theorem 9's construction verified; both readings of `t*` agree to
`1.2e-15`, confirming shift-invariance.

`verify_cvar_pricing.py`: **ALL CHECKS PASSED**, including ε=1.0, which killed
job 9252850. The T11 fix behaves correctly under Gurobi: at ε=1 the tilted
measure concentrates on exactly 5/100 = (1−β)S scenarios, prices are finite on
that support, and the other 95 are reported as unpriced rather than as a fake
0/0 price. Also measured: the uncorrected denominator would shift `E[Π]` by
−$21 to −$32/MWh, with per-scenario errors of exactly ε (30%, 50%) — the bug
was not numerically negligible.

### D1–D5, decentralisation (S=500, ε=0.1, β=0.95)

All invariants hold at solver tolerance: Eq. (110) price cancellation
`1.7e-10`, Eq. (95) state-by-state clearing `2.0e-10`, (UM) optimality
`2.2e-15`, Eq. (94) multiplier agreement `1.7e-18`, Eq. (113) slope-1
`1.1e-16`, Eq. (121) constant insured loss over the tail `3.6e-12`.

**D2 is the economically interesting one.** Without insurance, agents' tail
sets genuinely disagree — per-agent tail-scenario counts range 21–29 against
the planner's 25 — and Eq. (94) fails by `1.5e-02` with an allocation error of
218.7 MW. This is the obstruction of §8.2.2 measured rather than asserted.

**D5 caveat for the paper:** the ε=1.0 row of the transfer table prints `nan`
for the tail premium and `mean|r|`. That is T11 propagating correctly — the
transfers depend on `p_w`, which does not exist off the tail at ε=1 — but it
must be rendered as "—" with a footnote, not as `nan`. *Open item.*

### E1–E6, IM3 GO-WEST (S=500, ε=0.3, β=0.95, summer, hour 18)

Value of completing the insurance market: **$32,786/h = $1.2225/MWh served**
(0.136% of risk-adjusted welfare, $287.2M/yr annualised). The decomposition is
the mechanism in two numbers: risk-aware clearing *gives up* $48,996/h of
expected welfare to buy back $223,610/h of tail loss.

**E6 is the most defensible way to quote this.** The value is linear in the
deviation bid price `δ` to within 0.000% across a 20× sweep, so a single
headline $/MWh figure is a restatement of an arbitrary constant. Report the
slope: **12.225 $/MWh per unit δ**, equivalently **1.2225% of the load's
deviation bid price**. That is a property of the uncertainty, not of a tuned
parameter — and it is the answer to the referee who assumes the result was
bought with a large VOLL.

**E4, out-of-sample (30 reps, train S=400, test on a disjoint S=400):**

| metric | held-out diff (RA − RN) | improved in |
|---|---|---|
| `E[l]` | +52,567 ± 5,342 | 0/30 |
| **`CVaR₀.₉₅[l]`** | **−219,602 ± 2,744** | **30/30** |
| `ρ_RA[l]` | −29,083 ± 3,817 | 29/30 |

The tail column is the claim: 30/30 on *held-out* scenarios rules out
"CVaR merely fits the in-sample tail". The 0/30 on `E[l]` is not a failure —
it is the trade being made, and its sign is predicted by the theory.

**E5, paired statistics (30 reps).** This repairs the reporting in Tables 1
and 3, where the difference is smaller than either unpaired error bar:

| method | mean CVaR₀.₉₅[l] | unpaired ± | **paired diff** | paired ± | wins |
|---|---|---|---|---|---|
| risk-neutral | −19,731,241 | 113,778 | — | — | — |
| CVaR ε=0.1 | −19,762,885 | 113,483 | −31,643 | 4,765 | 30/30 |
| CVaR ε=0.3 | −19,957,863 | 114,123 | −226,622 | 6,404 | 30/30 |
| CVaR ε=0.5 | −20,313,667 | 98,670 | −582,426 | 20,533 | 30/30 |
| CVaR ε=1.0 | −20,369,989 | 98,598 | −638,748 | 16,436 | 30/30 |

The unpaired bar is ~18× the ε=0.1 effect; the paired bar is ~0.15× it. Same
data, opposite conclusion. **Tables 1 and 3 must be re-reported as paired.**

**Seasonal / delivery-hour robustness** (E1, four configurations):

| config | $/h | $/MWh |
|---|---|---|
| winter, h08 | 13,852 | 0.4928 |
| winter, h18 | 11,473 | 0.3904 |
| summer, h08 | 30,122 | 1.1212 |
| summer, h18 | 32,786 | 1.2225 |

Positive everywhere, ~2.5–3× larger in summer. The headline configuration is
the most favourable of the four, so quote the range, not just summer h18.

### Two dataset limitations to state in the paper, not hide

1. **E2 risk incidence:** `π_k` is *exactly* zero for coal and nuclear. This is
   the dataset, not the theory — thermal capacity in `thermal_gens.csv` is
   constant across scenarios, so an infra-marginal unit has constant `L` and
   `Σ_w (q_w − ρ_w)L = L·0 = 0`. Forced outages would give thermal genuine tail
   exposure. The load carries 99.1% of the tail-risk premium and is the natural
   buyer of cover; renewables are mildly negative and sell it.
2. **Eq. (111) equal-share rule:** the flat pool share (−$104,273/h) swamps the
   per-agent signal, making the net column nearly identical across generators.
   A contribution-weighted `δ_k` would allocate it sensibly. Property of the
   rule, worth a remark.

3. **E3:** `270 of 280` thermal heat rates were floored to physical minima
   because the dataset's gas heat rates are not physical. Flagged in-log.

### Infrastructure fixed in this round

- OSCAR compute nodes have **no outbound network**, so the in-job `git push`
  could never work. Jobs now commit only; `push_results.sh` pushes from a login
  node. The old failure mode looked like a lost run but never was.
- `check_oscar_run.sh` added: SLURM exit code, end-of-recipe marker, per-stage
  artefact inventory, `json.load` on every output (a killed job leaves
  truncated JSON that `ls` reports as present), and push status.

---

## 2026-11-17 (rev. 2) — W7: the tail-heaviness thesis is CONFIRMED

The first version of this entry (below) led with the structural ceiling and
read as though risk-aware clearing does not scale with tail-heaviness. **That
was a wrong reading of a correct result, and the error was in the denominator.**

W7 sweeps four *independent* physical drivers of a heavy supply tail. All four
agree, with perfect rank correlation:

| driver | gap $, light → heavy | growth | % of reachable cost | Spearman |
|---|---|---|---|---|
| stress probability | 2,848 → 10,646 | **3.7×** | 7.6 → 15.5% | +1.000 |
| stress depth | 3,607 → 8,445 | **2.3×** | 9.0 → 13.8% | +1.000 |
| spatial correlation `ρ` | 3,345 → 7,011 | **2.1×** | 8.5 → 12.8% | +1.000 |
| common-mode outage | 2,824 → 11,209 | **4.0×** | 6.9 → 16.7% | +1.000 |

(S=300–500, 4 paired seeds, ε=0.3, β=0.95, CLARABEL pilot. Against the
*deterministic* policy the gap reaches **$20,739**, ~17× the light-tail case.)

So the thesis — tail-heavy supply ⇒ tail-heavy welfare ⇒ risk-aware clearing is
worth materially more — **holds, across every driver, monotonically.**

### Why the first reading was wrong

Quoted as a share of *total* tail cost the gain looks flat (~2.3–3.7%) at every
tail-heaviness. That is an artefact. Heavier tails raise unserved energy, which
W0 shows is policy-invariant, so the denominator inflates at nearly the same
rate as the numerator and the ratio cancels. The `unreach%` diagnostic makes it
explicit: it climbs 61% → 83% across the stress sweep.

**Use `pct_of_reachable_cost` or `$/MWh`. Do not quote `pct_of_total_welfare`,
and quote `pct_of_tail_cost` only alongside the unreachable share.** `gaps()`
returns all three with this reasoning in its docstring.

The ceiling (W0) is still real and still worth reporting: risk-aware clearing
reallocates adjustment cost and cannot improve adequacy. But "the denominator
grows with tail-heaviness" and "the method does not scale with tail-heaviness"
are different claims, and only the first is true.

### Recommended framing

1. Lead with W7: the gain scales 2–4× with supply tail-heaviness, confirmed on
   four independent mechanisms.
2. Report W0 immediately after, as scope rather than apology: the gain is
   concentrated in adjustment cost because adequacy is physically fixed. This
   pre-empts the obvious referee question instead of inviting it.
3. Quote `$/MWh` and `% of reachable tail cost`.
4. Keep W4 (VOLL 200–5000) as the standing rebuttal to "it is a VOLL artefact".

---

## 2026-11-17 — Tail-welfare experiments (W0-W6) and a structural ceiling on them

> **Superseded in part by the W7 entry above.** The ceiling result stands; the
> conclusion that the advantage does not grow with tail-heaviness does not —
> that was a denominator artefact, corrected above.

### Headline, stated plainly

**In the paper's formulation, risk-aware clearing cannot improve reliability.
It reallocates adjustment cost.** Unserved energy is *identical* under the
risk-aware, risk-neutral and deterministic policies — not approximately, but to
solver precision (max relative difference `4.7e-08`). Since unserved energy is
**73–82% of conditional tail cost**, this caps the achievable tail-welfare gain
before any clearing happens.

The proof is one line. Real-time capacity `ḡ(ω)` is exogenous, so

    Σ_j D_j(ω) ≤ min( Σ_i ḡ_i(ω), Σ_j d̄_j(ω) )

and because VOLL greatly exceeds every marginal cost the planner always serves
the physical maximum. How much load is shed in scenario ω is fixed by the
scenario, not by the day-ahead decision. **No scenario family changes this** —
it is a property of the formulation, so searching for a distribution that makes
the gap large is searching for something that does not exist.

This is almost certainly why referees are unconvinced: they expect a reliability
gain the model structurally cannot produce. Reporting the ceiling converts the
objection into a contribution.

### What the method *does* do, and it is statistically solid

Pilot at S=100, 5 paired seeds, ε=0.3, β=0.95, CLARABEL:

| metric | gain | 95% CI (paired) | p |
|---|---|---|---|
| % of tail cost | **+2.41%** | [+0.76, +4.07] | 0.016 |
| % of total welfare | +0.74% | [−0.09, +1.58] | 0.068 |
| $/MWh served | +5.71 | [−0.43, +11.86] | 0.061 |

100% of seeds improved. The decomposition shows precisely what is bought:

    upward adjustment   −3780      ← pre-positioning avoids expensive ramps
    load adjustment     −1893
    downward adjustment  +422      ← the premium paid to back down
    energy                  −1
    unserved                 0     ← untouchable, as above

### The denominator is doing a lot of damage

Expected social surplus is dominated by the gross consumer value `α^d · D ≈ 9e5`,
which barely moves between policies. **A gain quoted as a percentage of total
welfare is divided by that near-constant and reads ~3.3× smaller than a gain
quoted against the cost the policy can actually move.** Both are reported in
`gaps()`; the paper should lead with tail cost or $/MWh and state the
relationship, not quote the diluted figure.

This compounds the S5 finding below: the headline $/MWh figure is proportional
to `delta_scale`, so a single number is a restatement of that constant. Quote
the slope.

### Mechanism is confirmed, monotone and causal

The day-ahead position is priced *only* through the deviation terms, so the
benefit must scale with `α⁺`. It does, cleanly (W2, 3 seeds, pilot):

| `α⁺/c` | 0 | 1 | 3–4 |
|---|---|---|---|
| gain (% of tail cost) | +1.17 | +2.45 | +7.45 |

`zavala_funcs.py` hard-codes `α⁺ = α⁻ = mc/10`, which is economically backwards:
starting an uncommitted unit costs far more than backing a committed one down.
Paper Eq. (3) already defines the two separately, so **asymmetry is within the
existing theory** and is simply not being used. `tail_model.py` supports it;
passing `dgp == dgn` recovers the current model exactly.

### The one extension that breaks the ceiling

Adding a start-up constraint `G_i(ω) − g_i ≤ R_i` makes the day-ahead schedule
physically binding, and then unserved energy *does* respond to policy:

| `R_i`/nameplate | Δ CVaR unserved | gain (% tail cost) |
|---|---|---|
| none (paper's model) | **−0.00 MW** | 2.21 |
| 0.30, 0.15 | **−0.00 MW** | 0.6–1.3 |
| 0.05 / 0.02 / 0.00 | −2.5 / −7.2 / −7.5 MW | 2.3 |

This is an **extension beyond Eq. (63)–(65)** and is run and reported
separately (`--ramp-limit-frac`, the `_rampext` output). It does not obviously
dominate the asymmetry channel at these settings.

Also note the invariance is a *consequence of VOLL dominating*: at VOLL=200 the
peaker ramp premium becomes comparable to VOLL, shedding becomes a genuine
choice, and `Δ unserved = −37.6 MW`. The ceiling is a high-VOLL phenomenon.

### Scenario family

`tail_scenarios.py` replaces assumed shocks with estimable dependence: a
one-factor Gaussian copula over Beta capacity-factor marginals (spatial
correlation), a two-component regime mixture for the latent weather factor
(wide-area low-renewable events), demand loading on `−z` (the same weather that
kills wind raises load), and correlated thermal forced outages with a
common-mode block failure. Realised `corr(demand, renewables) = −0.71`,
net-load p95/p50 = 1.66. No inflated VOLL is required, and W4 sweeps VOLL over
200–5000 to demonstrate it.

### Files

- `tail_scenarios.py` — dependence-structured instance generator
- `tail_model.py` — vectorised model with asymmetric `α±`; common recourse
  evaluator; `assert_matches_reference` checks it against `zavala_cvar`
- `tail_experiments.py` — W0–W6
- `run_tail_experiments.py` — CLI, records git commit and solver provenance
- `plot_tail_figures.py` — six conference-ready PDF/PNG figure pairs
- `slurm_tail.sh` — OSCAR batch job; pushes results back

### A correctness fix folded in

`zavala_rt_energy_only` scored the deterministic baseline with the objective
`(mc + δ)|G − g_da|`, which omits the energy cost and the load's value entirely
— it minimises schedule *change*, not cost. Every policy is now scored through
one `evaluate_da`, making the three-way comparison apples-to-apples.

### Status / not yet done

- Numbers above are a **local pilot** (CLARABEL, S=80–100, 3–6 seeds). The
  cluster run at S=500 with 30 paired seeds under Gurobi is pending; CIs will
  tighten materially.
- `--check-reference` has not yet run (needs jax + Gurobi, cluster only).
- Consider whether the paper's strongest claim is tail welfare at all: the
  pricing and decentralisation results (T1–T11, D1–D5) all verify with
  residuals at `1e-13`, which is a far stronger position than a 2% welfare gap.

---

## 2026-11-04 — Decentralisation & insurance experiments (D1-D5), and a sign error in Eq. (111)-(112)

### Headline

Implemented Sections 8.3-8.7 (the agents' problems, the insurance market, the
transfer constructions) and built five experiments. **All checks pass** at
S=30 locally under CLARABEL. In the process, found and numerically confirmed a
**sign error in Eq. (111)-(112)**.

### The sign error

Section 8.4 states the agent's per-scenario payoff is `u_k + r_k`, so the loss
entering the CVaR constraint Eq. (97)/(101) is

    -u_k - r_k = L_k - r_k.

Flattening *that* requires

    r_k(w) = +L_k(w) - ell(w)/N - delta_k        [corrected]

giving insured loss `L_k - r_k = ell(w)/N + delta_k`. But Eq. (111)-(112) as
printed give

    r_k(w) = -L_k(w) + ell(w)/N + delta_k        [as printed]

which flattens `L_k + r_k` instead. Against the actual CVaR constraint it does
not hedge the agent at all — it roughly **doubles** its exposure.

**Both signs satisfy market clearing Eq. (95)**, which is why the error survives
that check: `sum_k r_k = -ell + ell = 0` either way.

**Corroboration inside the paper.** Eq. (122) in Theorem 9 already uses the
corrected sign, `r_k = L_k - t_k - w_k(ell - t*)`. With `w_k = 1/N` and
`sum_k t_k = t*` it reduces exactly to the corrected equal-share rule. So
Eq. (111)-(112) are the inconsistent pair, not Eq. (122).

**Numerical evidence** (s_real10_mix, S=30, seed 2025, beta=0.95), maximum
relative (UM) gap over all 11 agents — 0 means the planner's allocation is
agent-optimal:

| eps | corrected sign | Eq. (111)-(112) as printed |
|-----|----------------|----------------------------|
| 0.1 | 7.6e-11        | 9.0e-01                    |
| 0.3 | 4.9e-10        | 1.6e+00                    |
| 0.5 | 0.0            | 9.9e-01                    |
| 1.0 | 0.0            | --                         |

At `eps = 0` the gap is exactly 0 under both signs, because insurance is
redundant there (Remark 10). That is also the control establishing that the
agent model itself is correct: it reproduces risk-neutral (UM) exactly.

### Experiment design

| ID | Question | Verifies |
|----|----------|----------|
| D1 | Does the decentralised market reproduce the planner's allocation? | Thm 6, 7, 8; Eq. (94), (109) |
| D2 | What breaks without the insurance market? | Section 8.2.2, Eq. (94) |
| D3 | What do the equilibrium transfers look like? | Remarks 7, 8, 9; Eq. (113) |
| D4 | Do heterogeneous confidence levels still clear? | Thm 9, Eq. (121)-(123) |
| D5 | How do transfers scale with the risk weight? | Remark 10 |

**Testing methodology.** Definition 3's (UM) makes insurance a *choice*
variable, so each agent optimises over physical position **and** `r` at prices
`q`; the test is whether its optimal objective equals the objective at
(planner allocation, constructed transfer). Real-time optima are degenerate —
several allocations tie — so allocation distance is reported as a diagnostic
only and the objective value is the criterion.

### Results at S=30 (local smoke run; cluster run at S=500 pending)

- **D1.** (UM) gap 7.6e-11. Eq. (109) `gamma_k = gamma` holds to 5.2e-10:
  every agent's CVaR multiplier equals the planner's. Market clears to 2.9e-10.
- **D2.** Without insurance Eq. (94) **fails**, as Section 8.2.2 predicts:
  `max_k max_w |gamma_k - gamma| = 8.0e-02`. Per-agent tail-scenario counts
  range from 2 to 7 against the planner's 2 — agents disagree about where the
  tail *is*, which is exactly the obstruction.
- **D3.** Eq. (113) holds exactly: slope 1 to 2.2e-16, affine residual 1.5e-11.
  Economically, **the unreliable units buy cover and the reliable units sell
  it**: unreliable generators pay 13,198 more in premium than they expect back,
  reliable generators collect +12,826. Tail premium `gamma . r` is positive for
  every unreliable unit and negative for every reliable one.
- **D4.** Theorem 9 verified — the construction the manuscript marks as not yet
  proof-checked. With beta drawn from {0.90, 0.95, 0.99} and beta_min = 0.90,
  the 10 agents in `S_>` hold a constant insured loss across the tail to
  2.3e-13 (Eq. 121); the equal-share rule gives them a spread of 4.0e+03, i.e.
  it violates Eq. (121) exactly as Theorem 9 predicts.
- **D5.** At eps = 0 the tail premium vanishes (1.7e-09 relative) and insurance
  is redundant. As eps rises the day-ahead price climbs steeply
  (206.9 -> 295.1 -> 473.9 -> 638.0 -> 1000.0) while `E_rho[Pi]` stays near 200.

### Modelling observations worth a sentence in the paper

1. **The equal-share rule pools gross welfare, not just cost.** The load holds
   most of the surplus, so its `L` is large and negative and it becomes the
   dominant risk-bearer. The free constants `delta_k` shift the level but not
   the shape. A cost-only or capacity-weighted pooling rule would distribute
   differently; Remark 9 already notes `delta_k` is free, but the *shape* is
   not.
2. **`p0` tracks `E_rhotilde[Pi]`, not `E_rho[Pi]`.** At eps=0.1,
   `p0 = 295.09` against `E_rhotilde[Pi] = 294.84` but `E_rho[Pi] = 205.38`.
   The risk-neutral consistency property holds only under the tilted measure.
   This is worth stating explicitly, since `price_distortion()` still measures
   against the raw measure (flagged in the previous entry).
3. **The repo's planner leaves day-ahead quantities free**, whereas Eq. (12)/
   (18)/(65) impose `x, y >= 0`. The solutions seen so far satisfy it anyway;
   `build_planner` now warns if a run ever violates it.

### Files

- `zavala_decentralized.py` — agent problems, transfer constructions, utilities.
  `transfers_equal_share(..., as_printed=True)` reproduces Eq. (111)-(112)
  verbatim for the comparison above.
- `run_decentralized_experiments.py` — D1-D5 driver; writes JSON + log.
- `slurm_decentralized.sh` — cluster script: Gurobi invariant check, then D1-D5
  at eps=0.1, then D1/D3 at eps in {0.3, 0.5, 1.0}, all at S=500.

### Not yet done

- Cluster run at S=500 with Gurobi (local runs used CLARABEL at S=30; the local
  Gurobi licence expired 2026-03-21).
- Remark 11's jointly-heterogeneous `(eps_k, beta_k)` case is deferred in the
  paper and not implemented.

---

## 2026-11-04 — Fix CVaR real-time price identification (paper Eq. 67 / 107)

### Summary

`zavala_cvar` computed real-time prices with the wrong probability weight in the
denominator. The optimisation model itself was correct; only the dual readout was
wrong. Fixed, and verified numerically against the paper's KKT identities.

### The defect

Paper Eq. (67) defines the CVaR-tilted probability weight

    rho_tilde_w = (1 - eps) * rho_w + gamma_w

and Eq. (107) identifies the prices as

    p_0 = lambda                      (day-ahead)
    p_w = nu_w / rho_tilde_w          (real-time, scenario w)
    q_w = rho_tilde_w                 (Arrow-Debreu / insurance)

where `eps` is the risk weight (`lambda_cvar` in code), `nu_w` is the multiplier on
the real-time balance constraint, and `gamma_w` the multiplier on the CVaR shortfall
constraint Eq. (62).

`zavala_funcs.py` divided by `(rho_w + gamma_w)` — omitting the `(1 - eps)` factor:

```python
# before
Pi = jnp.array([real_time_balance[p].dual_value / (probs[p] + cvar_link[p].dual_value) ...])
# after
rho_tilde = (1.0 - eps) * probs_np + gamma
Pi = jnp.array(nu / rho_tilde)
```

**Origin.** That denominator is correct for the *un-normalised* objective
`E[loss] + eps*CVaR`. Commit `251f501` ("regularized cvar objective") changed the
objective to the normalised form of paper Eq. (58),
`(1 - eps)*E[loss] + eps*CVaR`, but left the price formula untouched.

### Magnitude of the error

For any scenario with `gamma_w = 0` (all non-tail scenarios) the old price was too
low by exactly a factor of `(1 - eps)`, i.e. a relative error of exactly `eps`.
Measured on a 40-scenario `s_real10_mix` instance (seed 2025, beta=0.95):

| eps | bias in E[Pi] (old - new), $/MWh | max per-scenario relative error |
|-----|----------------------------------|---------------------------------|
| 0.1 | -6.07                            | 10.0 %                          |
| 0.3 | -14.78                           | 30.0 %                          |
| 0.5 | -23.91                           | 50.0 %                          |
| 1.0 | -85.85                           | 100.0 %                         |

The old formula **systematically under-reported CVaR real-time prices.**

### What this does and does not invalidate

- **Not affected — all welfare results.** `compute_social_surplus` reads primal
  allocations only. The LP solved was always the correct one, so dispatch,
  expected welfare and tail welfare are sound. That covers Table 1, Table 3,
  Table 4, Table 6, and Figures 1-3.
- **Affected — every reported price under CVaR clearing.** In particular Table 5
  (`E[RT price]` = 989.96 for CVaR) and the $100/MWh day-ahead premium discussion
  in Appendix C, which is stated relative to that number. These need re-running.

### Verification

New script `verify_cvar_pricing.py` checks the planner's KKT identities directly.
Run locally with CLARABEL (Gurobi licence on this machine expired 2026-03-21);
reproduce on the cluster with `--solver GUROBI`. Full output in
`logs/verify_cvar_pricing_local.log`.

Checks, all passing on `s_real10_mix`, S=40, G=10, beta=0.95, eps in {0.1,0.3,0.5,1.0}:

| Check | Identity | Result |
|-------|----------|--------|
| Eq. (69) | `sum_w gamma_w = eps` | max abs dev 2.1e-09 |
| Eq. (67) | `sum_w rho_tilde_w = 1` | max abs dev 2.1e-09 |
| Eq. (70) | `0 <= gamma_w <= eps*rho_w/(1-beta)` | satisfied |
| Eq. (107) | `rho_tilde_w > 0` so `p_w` well defined | satisfied |
| Remark 10 | `eps = 0` reproduces risk-neutral `zavala` | `|dpi| = 3.7e-07`, `max|dPi| = 3.4e-05`, `max|gamma| = 2.3e-09` |

This also **confirms the CVXPY sign convention**: `cvar_link[p].dual_value` is
exactly the paper's `gamma_w`, with no rescaling needed.

Note: only 2 of 40 scenarios carry tail mass (`gamma_w > 0`) at beta=0.95, as
expected — `(1-beta)*S = 2`.

### Two inconsistencies in the paper (not code)

The same stale normalisation appears in the manuscript, in two places that
contradict Eq. (58), (67) and (107):

1. **p. 19:** "Moreover, `sum_w rho_tilde_w = 1 + eps`, so the normalised weights
   `rho_tilde_w/(1+eps)` define a probability measure." Under Eq. (58) the correct
   sum is `(1-eps) + eps = 1`; no normalisation is needed. Stated correctly on
   p. 21, p. 25 and p. 27 (Lemma 5 proof).
2. **p. 26**, Walras' law proof: "since `p_0 = lambda/(1+eps)`" contradicts
   Eq. (107)'s `p_0 := lambda`.

Both read as leftovers from the pre-normalisation objective — the same root cause
as the code defect.

### Open modelling question

`price_distortion()` computes `|pi - sum_w rho_w * Pi_w|` using the **raw**
probabilities. Under the risk-aware model the natural analogue is the tilted
measure, `|pi - sum_w rho_tilde_w * Pi_w|`. The paper does not state which it
intends (Section 9 reports welfare, not distortion). Flagged; not changed.

### Other changes in this commit

- `generate_instance(...)` now takes `input_scenario` as a parameter, defaulting
  to **`s_real10_mix`** — the setup in Section 9.1 / Table 2. It was hard-coded to
  `s_htoy_mix_v2` (the 2-generator toy), so the repo as committed did not reproduce
  the paper's synthetic experiment.
- `zavala(...)` and `zavala_cvar(...)` take an optional `solver` (default unchanged:
  Gurobi) and `verbose` flag, so invariants can be checked without a Gurobi licence.
  The model is untouched.
- Both now raise on non-optimal solver status instead of silently returning `None`
  duals.

### Still unimplemented

The insurance market (Section 8.3-8.5): nothing computes `q_w`, `r^c` or `r^g`.
`q_w = rho_tilde_w` is now available for free from the fix above. Section 9 makes
no insurance claims, so this is not a gap in the current results.

---

## 2026-11-05 — Pre-flight verification of the OSCAR decentralisation run

Audit of `slurm_decentralized.sh` before submission. Three defects found and fixed;
no change to any experiment's logic or results.

### 1. Result logs were silently gitignored (blocking)

`.gitignore` inherited a blanket `*.log` rule from the GitHub Python template.
Both `logs/decentralized_<tag>.log` (the full paper-ready narrative log) and
`logs/verify_cvar_pricing_gurobi.log` matched it, so the documented
round-trip (`git add logs outputs && git push`) would have pushed the JSON
results but **silently dropped every human-readable log**. Verified with
`git check-ignore`. Fixed with explicit negations; re-verified all four
artifact paths now stage.

### 2. GPU partition requested for a pure-CPU workload

All three SLURM scripts requested `--partition=gpu --gres=gpu:nvidia_rtx_a5000:1`.
The workload is cvxpy + Gurobi linear programming, which is CPU-only; `jax` is
used solely for PRNG-keyed instance generation and `requirements.txt` pins the
CPU `jaxlib` wheel. Confirmed by grep: no `cuda`/`device` reference anywhere in
`zavala_funcs.py`, `zavala_real_data.py`, `run_decentralized_experiments.py`,
`zavala_decentralized.py`. Switched to `--partition=batch` (OSCAR's default
general-purpose CPU partition). Queue time only — no effect on results.

### 3. `logs/` not created by the job script

The script `mkdir -p outputs/logs outputs/results` but then piped the Gurobi
sanity check through `tee logs/...`. Under `set -euo pipefail` a missing `logs/`
would abort the job at step one. Added `logs` to the `mkdir`, and added
`outputs/logs/.gitkeep` so the SBATCH `--output` directory exists at submission
time (SLURM resolves `--output` *before* the script body runs).

### 4. Added a Gurobi licence preflight

A trivial one-variable LP now runs before any experiment, so an expired or
missing licence fails in seconds with an actionable message instead of a cryptic
solver error partway through D3.

### Runtime and scale validation

| S | configuration | wall time | result |
|---|---|---|---|
| 30 | D1, CLARABEL | 4.9 s | pass |
| 80 | D1, CLARABEL | 5.4 s | pass |
| 200 | **D1–D5, CLARABEL** | **81.8 s** | **ALL CHECKS PASSED** |
| 40 | D1–D5 + eps sweep {0.3,0.5,1.0} | ~60 s | ALL CHECKS PASSED |

The S=200 run is the important one: all identities that were previously only
confirmed at the S=30 smoke scale continue to hold an order of magnitude
larger. The `--time=04:00:00` limit is generous by a wide margin.

Every command in `slurm_decentralized.sh` was dry-run locally with its exact
flag set (CLARABEL substituted for GUROBI, reduced S). All exited 0.

**Caveat carried forward:** every number to date is CLARABEL, not Gurobi,
because the local Gurobi licence expired 2026-03-21. The pass/fail identities
are structural and solver-independent, but the economic magnitudes in D3 and D5
should be quoted from the OSCAR Gurobi run, not from these.

---

## 2026-11-05 — Theory audit + IM3 GO-WEST economic experiments (E1–E6)

Two deliverables: a full adjudication of the manuscript's theory
(`docs/THEORY_ERRATA.md`, 10 items + 5 empirical ones), and a new experiment
suite on real Western Interconnection data that tests what the theory *buys*
rather than only that its equations hold.

### New files

| File | Purpose |
|---|---|
| `verify_theory.py` | Adjudicates T1–T8. Each test can only pass if the corrected statement is right. |
| `im3_data.py` | IM3 GO-WEST instance builder: real marginal costs, conditional scenario sampling, fleet sizing. |
| `im3_experiments.py` | E1–E6 plus a recourse evaluator and CVaR/ρ_RA helpers. |
| `run_im3_experiments.py` | Driver. |
| `slurm_im3.sh` | OSCAR job: theory → D1–D5 → E1–E6 → seasonal robustness. |
| `docs/THEORY_ERRATA.md` | The errata list with the numbers behind each verdict. |

### Theory findings

Confirmed errors **T1** (`Σρ̃ = 1`, not `1+ε`; contradicted three times by the
paper itself), **T2** (`p₀ = λ`, not `λ/(1+ε)`), **T3**/**T4** (sign of
Eq. 111–113). Two *gaps* rather than errors: **T9**, the agent's insured program
is exactly flat in `r` at `q = ρ̃` so the argmax is a flat set and the LP is
numerically unbounded; **T10**, the agent's optimum exists only because `α^± > 0`,
which the paper never states.

Two retractions/corrections of our own earlier claims:

* **Theorem 9 "verified" was overstated.** D4 checked only Eq. (95) and Eq. (121),
  which hold for *any* `{t_k}` and so cannot discriminate. The (UM) test now lives
  in `verify_theory.py::test_T5` and passes (1.3e−05, solver tolerance).
* **The suspected `t*` circularity in Eq. (122) is not an error.** Both readings
  give identical objectives (1.1e−10) because a constant shift of `r` is
  objective-neutral — which holds *precisely because* `Σρ̃ = 1` (T1).

**Remark 11 verified** and promotable from a deferred remark: with ε,β
anti-correlated so `β_P` falls outside the agents' own pool, `ε_min = 0.2`,
`φ_min = 4.5`, `β_P = 0.957447` against `{0.90, 0.99}`; the resulting `q` is
feasible for every agent (max violation 2.8e−09).

### Data-layer corrections (all affect the published tables)

* **Marginal costs were randomised** (`Uniform[35,55]`) despite real `Heat_Rate`
  and `Fuel` columns. Now `mc = Heat_Rate × fuel_price + VOM`, giving
  nuclear $13.70 < NG $21.22 < coal $23.27. **Caveat: 270 of 280 gas heat rates
  are non-physical (mean 4.02 MMBtu/MWh) and are floored.**
* **Scenarios were consecutive hours**, conflating the diurnal cycle (solar
  0→13.8→0 GW within a day) with forecast uncertainty. Now conditioned on a
  delivery hour and sampled across days.
* **The published instances sit in permanent scarcity**: full WECC load (mean
  82 GW) against a few-bus fleet, so price pins to VOLL. Load *level* is now
  scaled to a 15% reserve margin; *shape* untouched. Market prices at
  **$21.92/MWh** with a sensible merit order.
* **`delta_scale` is now a parameter of `zavala_cvar`** (default 0.1, reproducing
  all earlier results exactly). It was hard-coded as `mc/10` with the comment
  "just a heuristic".

### Results (local smoke, CLARABEL, S=50–80 — magnitudes pending OSCAR/Gurobi)

**E1 — value of the missing insurance market.** $27,839/h = **1.03 $/MWh**
= $244M/yr, 0.11% of risk-adjusted welfare. Decomposes into E[ℓ] +55,765 (worse)
against CVaR −222,916 (better). Without insurance the agents' tail sets range
over 3–60 scenarios against the planner's 3; `max|γ_k − γ| = 0.10` where Eq. (94)
requires 0.

**E2 — incidence.** The **load is the residual risk bearer** (π = +1.55M/h):
its loss spikes exactly where the market prices heavily, so it is the natural
buyer of cover. Renewables are mildly negative (they sell cover). π is *exactly*
zero for coal and nuclear — a property of the dataset, not the theory: thermal
capacity is scenario-invariant, so an infra-marginal unit has constant `L` and
`Σ(q−ρ)L = L·0 = 0`. Forced outages would change this.

**E3 — decarbonisation.** Scaling renewables *on top of* an unchanged thermal
fleet leaves the insurance value flat (1.31 → 1.25 $/MWh), because firm capacity
still covers peak and the tail never moves. Redesigned as substitution at fixed
total capacity (thermal retires as renewables enter): **still flat**
(1.3075 → 1.1988 $/MWh from 15% to 75% renewable share). Reported as a negative
result.

**E4 — out-of-sample.** Clearing on one scenario set and evaluating the day-ahead
commitment on a disjoint set from the same conditional pool:
tail loss **−211,356 ± 14,134, improved in 5/5 replications**; expected loss
+38,005 (worse); planner objective −36,803, 5/5. Risk-aware clearing genuinely
reduces held-out tail loss rather than fitting the in-sample tail.

**E5 — paired statistics.** Repairs Tables 1 and 3.

| method | mean | unpaired ± | paired diff | paired ± | wins |
|---|---|---|---|---|---|
| risk-neutral | −19,646,193 | 416,371 | — | — | — |
| CVaR ε=0.1 | −19,707,113 | 425,760 | −60,920 | 29,956 | 5/5 |
| CVaR ε=0.3 | −19,884,763 | 433,269 | −238,570 | 22,833 | 5/5 |
| CVaR ε=1.0 | −20,324,748 | 379,285 | −678,555 | 44,455 | 5/5 |

The unpaired interval is **14× wider** than the paired one. At ε=0.1 the effect is
invisible unpaired and clearly significant paired — exactly Table 1's situation.

**E6 — what the headline number depends on.** The insurance value is linear in
the deviation bid price to **0.003%**:

| `delta_scale` | 0.02 | 0.05 | 0.10 | 0.20 | 0.40 |
|---|---|---|---|---|---|
| $/MWh | 0.1931 | 0.4827 | 0.9655 | 1.9309 | 3.8621 |

**value = 9.655 × `delta_scale` $/MWh = 0.9655% of the load's deviation bid price.**
The paper should quote this slope, not a point value.

### Honest caveats

* All magnitudes above are CLARABEL at S=50–80 (local Gurobi licence expired
  2026-03-21). Pass/fail identities are structural; **economic magnitudes will
  move** on the S=500 Gurobi run.
* E3 is a negative result and is reported as one.
* The single inelastic load at VOLL means essentially all tail risk lands on it;
  a richer demand side would redistribute the incidence in E2.
