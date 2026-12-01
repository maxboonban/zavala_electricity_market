# Incomplete insurance markets for risk-aware clearing

*Extension of paper Section 8. Drafted 2026-12-01. Status of every claim is
marked: **[proved]** (proof below, checked by hand), **[code-checked]**
(identity verified numerically on a toy instance), **[prediction]** (what the
OSCAR run was designed to test).*

*IM3 results landed the same night (job 9862318, all checks pass). They are
in docs/EXPERIMENT_LOG.md, "2026-12-01 (night, results)", section E, and the
predictions in §6 are settled there and below. One caveat applies to every
count of securities: the 500 scenarios are 92 distinct days drawn with
replacement, so counts are in scenario copies, not states.*

---

## 1. The question

Section 8.3 completes the market with one Arrow–Debreu (AD) security per
scenario, and the Conclusions state that this is *necessary*:

> "we show that it is necessary to introduce Arrow-Debreu securities, an
> 'insurance market' with trading instruments indexed to every scenario"

What happens to decentralisation when insurance exists for only some
scenarios, or only through a few standard contracts? And what is the cheapest
way to restore it?

**Short answer [proved]:** complete AD markets are *sufficient* (Theorem 6),
not necessary. What the risk-aware allocation needs is **tail alignment**:
every agent's insured loss must rank the planner's CVaR tail above every other
scenario. That condition is checkable by one LP for any instrument set. It can
always be met with at most |K_nc| instruments, the number of agents whose loss
varies across scenarios. That is 16 on the IM3 fleet against 500 AD
securities, independent of the scenario count.

---

## 2. Setting

Paper Section 8 notation, common (ε, β), ε ∈ [0, 1). Write
ρ := ρ_RA = (1−ε)E + ε·CVaR_β, with dual representation
ρ(Z) = max_{Q ∈ 𝒬_RA} E_Q[Z], where 𝒬_RA = {(1−ε)P + εQ : Q ∈ 𝒬_β} and
𝒬_β = {Q : 0 ≤ Q_ω ≤ ρ_ω/(1−β), Σ Q_ω = 1}.

The planner's optimum (x*, y*, X*, Y*) has duals (λ*, ν*, γ*), tilted measure
ρ̃ = (1−ε)ρ + γ* and prices (107). Two facts from the paper's KKT system are
used throughout:

- **(DC) dual consistency.** Σγ* = ε (69) and 0 ≤ γ* ≤ ερ/(1−β) (70) give
  ρ̃ ∈ 𝒬_RA, and complementary slackness (77) makes ρ̃ a worst case for the
  aggregate loss: E_ρ̃[ℓ*] = ρ(ℓ*). *(Note: §8.1.2 states Σρ̃ = 1 + ε; by (69)
  it is 1, as Lemma 5 and Theorem 6 use. Typo to fix.)*
- **(RN) risk-neutral decentralisation under ρ̃.** At prices (107), each agent's
  planner allocation minimises its ρ̃-expected loss over its own feasible set:
  x_k* ∈ argmin_{x_k ∈ X_k} E_ρ̃[L_k(x_k)]. This is exactly what the KKT
  matching in the proof of Theorem 6 establishes. It requires the planner's
  allocation to be feasible for the agent, so the I0 gate checks day-ahead
  quantities ≥ 0.

Let L_k* be agent k's loss at the planner's allocation and prices, so
Σ_k L_k* = ℓ* (110).

**Instruments.** A payoff matrix A ∈ ℝ^{Ω×J} with prices π ∈ ℝ^J. Agent k
holds θ_k ∈ ℝ^J, receives Aθ_k in each scenario and pays π^⊤θ_k up front. The
complete market is A = I, π = q. Agent k solves

> P_k(A, π):  min_{x_k ∈ X_k, θ_k ∈ ℝ^J}  ρ(L_k(x_k) − Aθ_k) + π^⊤θ_k .

**R-SCER(A).** Definition 3 with r_k restricted to span(A): (F) planner-
feasible allocation, (UM) each (x_k*, θ_k*) solves P_k(A, π), and
(C) Σ_k θ_k* = 0.

Throughout, instruments are priced by the planner's own measure,
**π = A^⊤ρ̃**. The bond (column of ones) then costs 1.

---

## 3. Results

### Lemma 1 (what "aligned" means) [proved]

For any Y ∈ ℝ^Ω, E_ρ̃[Y] ≤ ρ(Y). For ε > 0, equality holds iff
μ* := γ*/ε maximises E_Q[Y] over 𝒬_β. Equivalently, there is a threshold t
with Y ≥ t where μ* is full (ρ/(1−β)), Y ≤ t where μ* = 0, and Y = t where μ*
is fractional.

*Proof.* E_ρ̃[Y] = (1−ε)E[Y] + ε E_{μ*}[Y] ≤ (1−ε)E[Y] + ε max_{Q∈𝒬_β} E_Q[Y].
The inner LP is a fractional knapsack. Its optimality conditions say mass fills
from the largest Y_ω down, which is exactly the threshold structure. ∎

**Ties.** When ℓ* has ties at its VaR level with slack mass, ρ(ℓ*) has many
worst cases. Section 3's results need alignment against *every* one of them,
which reduces to: Y ≥ t on T⁺, Y ≤ t on T⁻, and Y = t on T⁰. Here T⁺, T⁰ and
T⁻ are computed from ℓ* alone (`incomplete_markets.tail_sets`), not from
whichever dual vertex the solver happened to return. E1 reported "26 of 500"
planner tail scenarios at S(1−β) = 25. That points to a two-scenario tie
(|T⁰| = 2) on IM3, which I0 checks.

### Theorem A (tail alignment suffices) [proved]

If there exist θ with Σ_k θ_k = 0 such that every insured loss is aligned,
E_ρ̃[L_k* − Aθ_k] = ρ(L_k* − Aθ_k) for all k, then the planner's allocation
with portfolios θ and prices ((107), π = A^⊤ρ̃) is an R-SCER(A).

*Proof.* (F) and (C) hold by assumption. For (UM), take any feasible
(x_k, θ'). Then

ρ(L_k(x_k) − Aθ') + π^⊤θ'
 ≥ E_ρ̃[L_k(x_k) − Aθ'] + ρ̃^⊤Aθ'   (ρ̃ ∈ 𝒬_RA)
 = E_ρ̃[L_k(x_k)]
 ≥ E_ρ̃[L_k*]   (RN)
 = E_ρ̃[L_k* − Aθ_k] + π^⊤θ_k
 = ρ(L_k* − Aθ_k) + π^⊤θ_k   (alignment). ∎

This is Lemma 5 + Theorem 6 with "complete market" replaced by "aligned".

### Proposition C (the risk-sharing gap Δ) [proved; code-checked]

Define

> **Δ(A) := min_{θ : Σ_k θ_k = 0} Σ_k ρ(L_k* − Aθ_k) − ρ(ℓ*).**

1. Δ(A) ≥ 0, and the minimum is attained. It is an LP (Rockafellar–Uryasev).
2. Δ is monotone: span(A) ⊆ span(A′) ⇒ Δ(A′) ≤ Δ(A).
3. **Δ(A) = 0 iff the hypothesis of Theorem A holds** for some clearing θ.
4. Δ(I) = 0 (complete markets), and Δ(∅) = Σ_k ρ(L_k*) − ρ(ℓ*).
5. Δ does not depend on the instrument prices π.

*Proof.* Lemma 1 and (DC) give Σ_k ρ(Y_k) ≥ Σ_k E_ρ̃[Y_k] = E_ρ̃[ℓ*] = ρ(ℓ*)
whenever Σ_k Y_k = ℓ*. Equality holds iff every term is equal, which proves 1
and 3. Part 2 holds because the feasible set grows. For part 4, take
Y_k = ℓ*/N + δ_k (Remark 7, sign-corrected) and use positive homogeneity and
cash invariance. For part 5, premiums sum to π^⊤Σθ_k = 0 under clearing. ∎

**Reading.** Δ is the gap between a *restricted inf-convolution* of the
agents' risk measures and the planner's risk (cf. Barrieu & El Karoui 2005).
It is the extra risk cost that the decentralised market bears at the
planner's allocation, in $/h.

### Proposition D (at most |K_nc| instruments suffice) [proved; code-checked]

Let K_nc be the agents whose L_k* is not constant across scenarios. If
span(A) ⊇ span{1, L_k* : k ∈ K_nc}, then Δ(A) = 0.

*Proof.* r_k := L_k* − ℓ*/N lies in that span, because ℓ* = Σ_j L_j* and a
constant loss is a multiple of 1. The r_k sum to zero, and Y_k = ℓ*/N is
aligned (Lemma 1, positive homogeneity). Apply C.3. ∎

**Consequences.**
- **Correction to the Conclusions.** "Necessary" should read "sufficient". The
  exact requirement is alignment, and alignment needs at most |K_nc|
  instruments however many scenarios there are. On IM3 that is 16 against 500;
  E2 shows coal and nuclear have constant losses.
- **Real products.** Per-agent loss swaps are *proxy revenue swaps*, which
  have traded for wind farms since 2016 (Allianz Risk Transfer / Bloom Wind).
  Technology-level PRS are the 6-instrument version tested in I3.

### Proposition E (which Arrow–Debreu subsets work) [proved; code-checked 48/48]

Let A = [1, e_ω : ω ∈ M] with T⁰ ⊆ M. Then Δ(A) = 0 iff both of the
following hold:

- **(a)** M is a vertex cover of the bipartite violation graph
  G = (T⁺ ∪ T⁻, E). Here (ω, ω′) ∈ E iff some agent has
  L_k*(ω) < L_k*(ω′), i.e. it mis-orders a tail/non-tail pair.
- **(b)** [Σ_k lo_k, Σ_k hi_k] meets I_M. Here
  lo_k = max_{T⁻∖M} L_k*, hi_k = min_{T⁺∖M} L_k*, and
  I_M = [max_{M∩T⁻} ℓ*, min_{M∩T⁺} ℓ*], intersected with {VaR level} if
  T⁰ ≠ ∅.

Hence every decentralising AD subset has |M| ≥ τ(G) = ν(G) (König), and τ is
computable by maximum matching.

*Proof.* An uninsured scenario's insured loss is L_k*(ω) − b_k (bond only). An
insured scenario's insured losses are any split of ℓ*(ω) across agents. If
both scenarios of a violated pair are uninsured, the bond shifts them equally,
so the order can never be fixed: that gives (a). For the rest, set
s_k = t_k + b_k. Alignment on uninsured scenarios is lo_k ≤ s_k ≤ hi_k.
Alignment on insured scenarios needs ℓ*(ω) ≥ Σ_k t_k = Σ_k s_k on M∩T⁺ (and ≤
on M∩T⁻, = on T⁰): that gives (b). Conversely, any such s_k can be realised by
splitting ℓ*(ω) as t_k + (ℓ*(ω) − Σt)/N on M, and these AD positions clear
scenario by scenario. ∎

**Why this matters.** Condition (b) is an *aggregate* condition that no
per-agent argument sees. Insuring exactly the tail scenarios satisfies (a)
whenever every violation involves the tail side. But (b) can still fail when
the agents' individual worst non-tail scenarios are spread out, because
Σ_k max_{T⁻} L_k* then exceeds min_{T⁺} ℓ*. On the toy instance, insuring the
tail cover left Δ at 15% of its energy-only value, and decentralisation needed
the tail plus the *near-tail* scenarios. [code-checked on the toy]

**On IM3, (b) does not bind** (job 9862318). The minimum vertex cover is all of
T⁺ (20 scenario copies). Cover plus T⁰ satisfies (a) and (b), and Δ = 0 at
exactly m = |T⁺| + |T⁰| = 30. No near-tail scenario is needed, so the toy's
behaviour does not carry over. The closed form agreed with the LP on 49/49
sets.

### Proposition F (one ISO tail certificate) [proved; code-checked]

Suppose T⁰ = ∅ and A = [1, 1_{T⁺}], i.e. one certificate paying $1 in exactly
the scenarios the planner's tail measure charges. The ISO can issue it, since
it computes T⁺ while clearing. Then

> Δ(A) = 0  iff  Σ_k c_k ≥ 0,  with c_k := min_{T⁺} L_k* − max_{T⁻} L_k*.

*Proof.* Aligning Y_k = L_k* − b_k − θ_k 1_{T⁺} is the condition θ_k ≤ c_k.
A clearing solution of θ_k ≤ c_k exists iff Σc_k ≥ 0. ∎

Note that Σ_k c_k ≤ min_{T⁺}ℓ* − max_{T⁻}ℓ*, the system's own tail gap. So a
single certificate suffices only when the agents' dispersion inside and outside
the tail fits within that gap.

### Proposition G (risk uplift; 0 ≤ U ≤ Δ) [proved; code-checked]

With π = A^⊤ρ̃, let V_k^BR(A) be the negated optimal value of P_k(A, π), and
define

> **U(A) := Σ_k V_k^BR(A) − max_{θ : Σθ_k = 0} Σ_k f_k(x_k*, θ_k)**,
> where f_k(x*, θ) = −ρ(L_k* − Aθ) − π^⊤θ.

1. U(A) ≥ 0, and **U(A) = 0 iff the planner's schedule is an R-SCER(A)**. U is
   the least total make-whole payment that sustains it: the lost-opportunity-
   cost uplift of non-convex pricing (Gribik, Hogan & Pope 2007). Here it is
   caused by missing risk markets, not integrality.
2. g_k := V_k^BR(A) + E_ρ̃[L_k*] ≤ 0. No agent with fewer instruments beats its
   complete-market value.
3. U(A) = Δ(A) + Σ_k g_k(A) + r, where r = ρ(ℓ*) − E_ρ̃[ℓ*] = 0 by (DC).
   **Hence 0 ≤ U(A) ≤ Δ(A).**
4. U need not be monotone in A, because adding instruments raises both the
   agents' outside options and the schedule's value.

*Proof.* For 2, apply the chain in Theorem A's proof with A′ = I. Every
portfolio in span(A) at price π is a complete-market portfolio at the same
cost, so min P_k(A, π) ≥ E_ρ̃[L_k*]. For 3, write
f_k(x*, θ_k) = −(ρ(Y_k) − E_ρ̃Y_k) − E_ρ̃L_k*. Its clearing maximum is
−(Δ + ρ(ℓ*)); add Σ_k V_k^BR = Σ_k(g_k − E_ρ̃L_k*). ∎

Per agent, regret_k = δ_k + g_k, where δ_k = ρ(Y_k) − E_ρ̃Y_k ≥ 0 is the
agent's misalignment at the schedule. Only the totals are unique. The
per-agent split depends on which optimal clearing portfolio the LP returns.

### Remark H (Eq. (94) is sufficient, not necessary) [proved; practical size unknown]

§8.2.2 says the planner's and agents' KKT "coincide **if and only if**
γ^c_{i,ω} = γ^g_{j,ω} = γ_ω (94)". Sufficiency holds; necessity does not.

The real-time conditions (89)–(90) hold for *any* positive agent tilt
ρ̃_{k,ω}: rescale the bound multipliers (μ̄, μ̲, σ) by ρ̃_{k,ω}/ρ̃_ω, which
preserves sign and complementary slackness. Substituting into (88) leaves one
scalar day-ahead condition per agent,

> Σ_ω (ρ̃_{k,ω} − ρ̃_ω) m_{k,ω} = 0,  with m_{k,ω} ∈ p_ω ± α_k − p₀,

where the sign follows the deviation direction and m is set-valued when there
is no deviation. In words, the agent's own risk-adjusted value of day-ahead
energy must equal p₀. This fails generically, so the qualitative conclusion
stands, but the statement should say "if", and the obstruction is one number
per agent rather than |Ω| of them.

A related artefact: agents with a *constant* loss have ∂CVaR(const) = 𝒬_β, so
any tail is a valid multiplier for them. E1's "max|γ_k − γ| = 0.012" includes
the coal and nuclear agents, whose γ_k is an arbitrary solver choice. They are
trivially aligned and should be excluded from that statistic.

*Practical size:* on the toy instance no agent was misaligned with zero
regret, and U was within 0.3% of Δ.

**On IM3 the slack is material** (job 9862318):
- Under energy-only, no agent is misaligned with zero regret, but U is
  already only 47% of Δ.
- Under five RT-price options (rank 4), wind and solar remain tail-misaligned
  (δ = 6,747 and 2,706 $/h), yet every agent's regret is below 3.3 $/h and
  U = 3.6 $/h against Δ = 9,453 $/h.

The risk-aware schedule is then (to 1.5e-7 of scale) an equilibrium without
tail alignment. Alignment is what makes the decentralised outcome
*risk-efficient*, not what makes the schedule *decentralisable*. That is
Remark H with a real-data example, and it can be quoted as an observation on
this instance.

---

## 4. What exists, and what is new

**Existing theory** (verified citations):
- *General incomplete markets.* Radner (1972); Hart (1975, JET) on constrained
  inefficiency, including that opening a market can hurt; Geanakoplos &
  Polemarchakis (1986); Magill & Quinzii (1996). Spanning with options: Ross
  (1976, QJE).
- *Risk trading with coherent measures in energy.* Ralph & Smeers (2015, SIAM
  J. Optim. 25(4)) cover complete and incomplete risk markets, a "system risk
  agent", and existence. Philpott, Ferris & Wets (2016, Math. Prog.) is the
  paper's [16]. Gérard, Leclère & Philpott (2018, ORL) is the paper's [9].
  Ferris & Philpott (2022, OR 70(3)) treat dynamic risked equilibrium with
  complete AD markets.
- **Closest:** Khajepour, Pritchard, Ralph & Zakeri (2025, arXiv:2504.18436),
  *On monotone completion of risk markets*. It gives an iterative completion
  mechanism with welfare increasing at each step and limit results for prices.
  **Read before claiming novelty for Propositions D–F.**
- *Applied.* Willems & Morbee (2010, Energy Econ.) find welfare rises with the
  number of derivatives, with most of the gain from 1–3 options. de Maere
  d'Aertrycke, Ehrenmann & Smeers (2017, Energy Policy) study incomplete risk
  markets and investment. Makrides, Suski & Spyrou (2025, arXiv:2510.13514)
  study missing risk markets with CVaR and LDES. Mieth, Roveto & Dvorkin
  (2020) is the paper's [14].
- *Risk sharing with ES/CVaR.* Embrechts, Liu & Wang (2018, OR 66(4));
  Barrieu & El Karoui (2005).
- **Not cited by the paper and should be:** Dahlin & Jain (2020, ACC), *A Risk
  Aware Two-Stage Market Mechanism for Electricity with Renewable Generation*.
  It puts CVaR in the planner's objective with risk-*neutral* generators and
  constructs a sequential competitive equilibrium. That is the exact setting
  of Ben's comment in §8.2.

**What appears new.** This is to the best of a targeted search, not an
exhaustive one.
1. Tail alignment as the exact condition for decentralising mean-CVaR
   two-stage clearing with restricted instruments, and the price-free LP Δ(A)
   that tests it (Theorem A, Prop. C).
2. Finite, exact completion with |K_nc| instruments, independent of |Ω|
   (Prop. D). Limit results show convergence; this gives a finite count.
3. The closed form for AD subsets: a bipartite vertex cover (König) plus an
   aggregate condition (Prop. E).
4. The one-certificate condition Σ_k c_k ≥ 0 (Prop. F).
5. Risk uplift and 0 ≤ U ≤ Δ (Prop. G).
6. The correction to Eq. (94) (Remark H).

**Recommendation:** develop it. The general framework exists and must be
cited. The CVaR-specific characterisation, the finite instrument count and the
uplift bound are tractable, provable, and directly answer the question the
paper's Conclusions get wrong.

---

## 5. Open problems (where the theory is not done)

1. **The incomplete-market equilibrium itself.** U prices the cost of
   *sustaining the planner's schedule*. It does not compute what the market
   would do unaided when Δ > 0. That equilibrium (prices endogenous, possibly
   non-unique per Gérard et al.) needs an MCP solve (e.g. PATH). This is the
   natural next experiment.
2. **Second-best planner.** min over allocations and clearing θ of
   Σ_k ρ(L_k − Aθ_k), with prices tied to the allocation, is a bilevel
   problem.
3. **Heterogeneous β under incompleteness.** By Theorem 9, agents with
   β_k > β_min need a *constant* insured loss on the tail (121). Instruments
   must then span those agents' losses on the tail, which should raise the
   count.
4. **Dual selection at ties.** When T⁰ ≠ ∅, alignment needs equalities.
   Choosing among optimal duals (prices) to minimise U is a convex problem in
   π (Σ_k V_k^BR is a max of affine functions of π, and the clearing term does
   not depend on π). It is the risk analogue of convex-hull pricing.

---

## 6. Experiments (run_incomplete_experiments.py, slurm_incomplete.sh)

Same instance as E1/E2: summer, hour 18, S = 500, seed 2025, ε = 0.3,
β = 0.95.

| | Tests | Claim |
|---|---|---|
| I0 | Eq. (110), (DC), Theorem 6 on IM3 (U(complete) = 0; never run on real data), Prop. D, bond neutrality, U ≤ Δ; headline Δ(∅), U(∅) beside E1 | A, C, D, G |
| I1 | Δ and U vs number m of AD securities, chosen tail-first, cover-first, non-tail-first, random | E |
| I2 | per-agent c_k, violation graph, König cover, Prop. E closed form vs LP on every I1 set, Prop. F | E, F |
| I3 | ISO certificates, options on ℓ*, RT-price swap/options, weather and load indices, tech PRS, agent PRS, complete | C, D, F |
| I4 | greedy: add the market instrument that most reduces Δ; U along the path | design |
| I5 | misalignment and regret by technology | incidence (cf. E2) |
| I6 | Δ and U across ε ∈ {0.1 … 0.9}, β ∈ {0.9, 0.95, 0.99} | scaling |
| I7 | ISO as counterparty of last resort: U with and without clearing, ISO's risk cost | Ben's §8.7 agent |
| I8 | four season × hour instances | robustness |
| I9 | the same risk-averse agents score the risk-aware and risk-neutral allocations under each instrument set; with complete sharing the difference is E1's value of insurance, so I9 shows how much of E1 survives with only realistic contracts, at ε ∈ {0.1, 0.3, 0.5, 0.9} | observational welfare comparison |

**Observational framing (chosen 2026-12-01).** The paper can report I0–I9 as
measurements without the proofs above. Only the definitions of Δ and U are
needed, plus the one fact that drives the framing: insurance is a zero-sum
transfer, so at a fixed allocation *expected* welfare does not depend on the
instruments at all, and only risk-adjusted (certainty-equivalent) welfare
does. Δ(A) is exactly that welfare loss. What none of the experiments measure
is the welfare of the incomplete-market *equilibrium* (open problem 1). I9
scores the two clearing rules' allocations; it does not claim either is what
an unaided market would reach.

### Predictions, and what IM3 showed (job 9862318)

- Δ(complete) = Δ(agent PRS, 16 instruments) = 0 and U(complete) = 0. These
  are theorems; failure means a bug.
  → **Confirmed:** −5.7e-6, 2.3e-7 (the 15 non-constant agents' swaps
  suffice), 5.1e-5 $/h.
- Random AD subsets stay far from Δ = 0 until m is close to S. Tail-first does
  much better, but the tail alone does not suffice, because condition (b)
  binds.
  → **First half confirmed:** random needs 475–500, tail-first 30. Part of
  that contrast is duplicate draws, since a random subset must contain every
  copy of a tail day. **Second half refuted:** T⁺ ∪ T⁰ suffices; (b) holds.
- On IM3 the β-tail is the *low-demand* tail (2026-11-18 log, item 6). The
  instruments that work should therefore index **low demand / high
  renewables** (load puts, renewable calls), not scarcity. A scarcity cat bond
  would be the wrong contract here. Run the W-suite before generalising.
  → **Consistent, not tested at the instrument level:** the load index (8
  contracts) and weather index (22) close 100%. Which legs carry the weight
  was not recorded.
- U ≤ Δ everywhere. Whether U is materially below Δ (Remark H's slack) is
  open.
  → **Confirmed, and it is material:** U/Δ = 47% (energy only), 16% (tail
  certificate), 0.04% (price options).

Not predicted:
- A single swap on total system loss ℓ*, with the bond, closes the gap
  entirely (I4). The position sizes it needs were not stored; see the log's
  open items.
- An ISO counterparty of last resort changes nothing (I7).
- Risk-aware clearing beats risk-neutral clearing under every instrument set
  and every agent ε tested (I9).

### Code validation done locally [code-checked]

`tests/smoke_incomplete.py` and `tests/smoke_runner.py` run on a toy planner
that mirrors `zavala_cvar` (cvxpy + CLARABEL/HiGHS, S = 40/60):
- The best-response LP matches the repo's verified `solve_agent` for every
  agent, uninsured and fully insured, to about 1e-6.
- U(complete) ≈ 0, Δ(complete) = Δ(agent PRS) = 0, bond neutrality, and
  0 ≤ U ≤ Δ all hold.
- The Prop. E closed form agrees with the LP on 48/48 sets, and Prop. F agrees.

These are **code checks on a synthetic toy, not results.**
