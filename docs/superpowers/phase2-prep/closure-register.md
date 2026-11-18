# Pre-freeze closure register for G1 (`prereg-v1`)

*Written 2026-11-18 by the closure agent from the three spec-gap audits. It is a
**proposal**: none of it has been applied to any doc. The controller has ruled that every
gap the frozen protocol needs must be pinned before the freeze, and this register is the
list of those pins.*

**Inputs, read in full:**
- [`audit-02-training.md`](audit-02-training.md), cited as `02-#n` (guess list), `02-Bn`
  (binding conflicts) and `02-Cn` (spec conflicts);
- [`audit-04-evaluation.md`](audit-04-evaluation.md), cited as `04-An`, `04-Bn` and
  `04-Cn` (guess tiers) and `04-Xn` (its §4 contradiction table);
- [`audit-05-06-experiments-engineering.md`](audit-05-06-experiments-engineering.md),
  cited as `56-Sn` (states with no rule), `56-Bn` (budget), `56-En` (engineering guess
  list, §3 item n) and `56-Cn` (contradictions).

**Line numbers.** Every `file:line` was re-read at HEAD (`a2216a5`) plus the working tree
on 2026-11-18. `prereg/` and `src/jepa_mu/mu/` are being edited by other agents right now,
so prereg locations are given by section and quoted text, and line numbers there may
drift.

**How to read this (for a learner).** An audit found places where two careful people
implementing the same spec would write different code. Each such place is an *item*, and
every item gets exactly one class:

| Class | Meaning | Who decides |
|---|---|---|
| **A**, executor pin | The binding files already decide it, or any reasonable choice is fine as long as it is written down before the freeze. | The executor writes the value; the user sees it at the G1 checklist. |
| **B**, interpretation | It decides what a binding hypothesis or threshold *means*. Two readings can turn the same data into a pass or a fail. | The user. |
| **C**, budget or gate | It spends GPU-hours or decides what a gate does. | The user. |
| **D**, defer | No sentence of the prereg depends on it. It must be settled before P1 or P2, not before G1. | The executor, later. |

```mermaid
flowchart LR
  accTitle: How the audits become a freeze
  accDescr: Three audits feed one deduplicated list. Each item is classed A, B, C or D, or dropped as already fixed. B and C items become eight user questions in two rounds. A items become work orders. The prereg freezes only after the answers and the work orders have landed.
  AU["3 audits<br/>~215 raw items"] --> DD["dedupe and<br/>re-verify at HEAD"]
  DD --> X["13 dropped<br/>(already fixed)"]
  DD --> A["66 class A<br/>work orders"]
  DD --> BC["21 B + 11 C"]
  DD --> D["25 class D<br/>(before P1/P2)"]
  BC --> Q1["Round 1<br/>Q1–Q4"] --> Q2["Round 2<br/>Q5–Q8"]
  Q2 --> W["answers land as<br/>marked glosses + 04/prereg text"]
  A --> W
  W --> F["prereg-v1 freeze"]
```

---

## 0. Summary

| Class | Count | Where |
|---|---|---|
| A, executor pin | **66** work orders (A01–A66). 9 depend on a user answer (A14, A16, A22, A27, A53, A59, A62, A64, and A03's figures). | §3 |
| B, interpretation | **21** items (B01–B21) | §1 (headline items) and §2 |
| C, budget or gate | **11** items (C01–C11) | §1 and §2 |
| D, defer | **25** items (D01–D25) | §5 |
| Dropped, already fixed | **13** | §6 |
| User questions | **8**, two rounds of 4 | §1 |

**The five things that matter most.**
1. **The plan only fits the caps with a SpeechCommands cut and one new pin.** Once Arm P's
   per-epoch validation is costed, L0-A (the full grid) fails test (i) at planning rates:
   210 h against 180 h. With the recommended tabular time-cap pin (Q7) the rule's choice
   becomes **L0-B (SpeechCommands at 50%), 175.1 h matrix and 201.8 h all-in**. That leaves
   4.9 h under 180, 38 h under 240 and 98 h under 300. All of these are estimates (§4).
2. **Without that pin, the Table-11 tabular cases (b) and (c) give no passing grid** at
   central estimates, so the pilot-budget trigger would fire at G3.
3. **If Arm S trains to its full compute cap instead of plateauing early, no ladder
   combination passes in any case.** No current run measures Arm S, and P1 as written
   times only B1/`jepa`. Q7 adds the measurement.
4. **The LR-sweep estimate is about 2–3 times too low.** Using 02 §4.2's own formula the
   3-point sweep costs 48 h in case (a), so 05 §5.3's 25 h rule selects the 2-point grid at
   planning rates. 05's G3 table assumes 3-point in all three cases.
5. **Two confirmatory rules are not yet safe.** H2's "scored domain" reading lets a null
   study pass 5–25% of the time (Q1). The sign-resolvability interval as specified calls a
   true-zero cell "resolvable" 14–16% of the time (Q3). Both have recommended fixes that
   bring the error to ≤ 2% and about 4% respectively.

Also on the list:
- None of 02's training pins has a freeze vehicle (A01).
- The Arm P sweep can select toward collapse (Q4).

---

## 1. User questions

The questions come in two rounds. Each one stands alone, and the recommended option is
always option 1. Every question names the binding sentence it reads and says what each
option does to the result.

- **Round 1 (Q1–Q4)** decides what the two confirmatory tests mean, plus one training
  choice that changes what the grid runs.
- **Round 2 (Q5–Q8)** decides the secondary readings, the budget and the gates.

No Round 2 answer changes a Round 1 option, but Q3's answer changes the power figures that
A53 writes into the prereg.

### Round 1

#### Q1. How H2 counts domains, and which verdict wins when two apply (class B)

**What you are deciding.** H2 asks whether μ predicts the *sign* of the benefit, domain by
domain. A domain only counts if enough of its cells have a clear sign, and the text uses
two phrases for this: "≥ 6 resolvable cells" and "scored". You are deciding whether these
are the same thing, and what is reported when the pass and falsification clauses are both
true.

**Binding text it reads.**
- RQ:273–274: "computed only over sign-resolvable cells (benefit CI excluding 0), in each
  domain with ≥ 6 resolvable cells."
- RQ:276–278: "Balanced accuracy's 95% CI includes 0.5 in ≥ 2 domains with enough
  resolvable cells; **or** < 12 of 24 cells are sign-resolvable, in which case H2 is
  declared *underpowered*."
- RQ:326–329 (user gloss): "H2 needs at least 2 scored domains."

**Why it is open.** "Scored" is never defined. A domain with 2 resolvable cells has a
defined balanced accuracy, so read literally it is "scored". With a 5 / 5 / 2 split of
resolvable cells, H2 can then pass even though no domain reaches the 6-cell bar the
prediction states (K1, `04-A2`). The order of the verdicts is also unwritten (`04-A3`).

**Options.**
1. **(Recommended)** A *scored* domain is one that is **not excluded and has ≥ 6
   resolvable cells**, the same set as "enough resolvable cells". The verdicts are checked
   in a fixed order, and the first that applies is reported:
   1. **underpowered** if fewer than 12 cells are resolvable or fewer than 2 domains are
      scored;
   2. **falsified** if the CI "includes 0.5" in ≥ 2 scored domains (that phrase is read
      under Q2);
   3. **pass** if every scored domain has BA ≥ 0.75;
   4. otherwise **not supported**.

   *Consequence:*
   - Under the null, the chance of a false pass is ≤ 2% (0.0–1.8% across the audit's four
     resolvability scenarios, `04` §3.3).
   - Power: 0.73 when 80% of cells resolve and μ gets 9 signs in 10 right, 0.21 when 60%
     resolve.
   - The price is honesty, not power: H2 will often be reported as underpowered.
2. *Scored* = any non-excluded domain with a defined BA (the literal reading), with the
   same order.

   *Consequence:* a null study passes 5–25% of the time. In 16% of null studies at 60%
   resolvability, H2 passes although no domain reaches 6 resolvable cells.
3. The recommended definition, but **pass is checked before falsified**.

   *Consequence:* some data meet both clauses. The stratified bootstrap gives a perfect
   stratum zero variance, so BA = 0.83 can sit next to a CI touching 0.5. At 6 resolvable
   cells, 6 of the 17 passing configurations do both, and at 9 cells, 10 of 44 do. Under
   this option they are reported as passes.

**Bundled, and settled by your answer** (§2): B02 verdict order, B03 "enough" = ≥ 6,
B04 the name "not supported", and B05 the missing-cell rule.

**Where it lands.** A marked gloss under RQ H2, 04 §7.3–§7.6 text, prereg §5 (the gloss
copy) and §10.6, and the flowchart below, added to 04 §7.3.

```mermaid
flowchart TD
  accTitle: H2 verdict order under option 1
  accDescr: The edge rule and the outcome-blind one-sided exclusion are applied first. A scored domain is one that is not excluded and has at least six resolvable cells. Underpowered is checked first, then falsified, then pass. Anything else is not supported.
  s["resolvable cells, signs,<br/>filed predictions"] --> e["edge rule +<br/>outcome-blind exclusion"]
  e --> q["scored := not excluded<br/>AND ≥ 6 resolvable"]
  q --> u{"< 12 resolvable OR<br/>< 2 scored domains?"}
  u -- yes --> U["UNDERPOWERED"]
  u -- no --> f{"≥ 2 scored domains with<br/>CI including 0.5 (Q2)?"}
  f -- yes --> F["FALSIFIED"]
  f -- no --> p{"every scored domain<br/>BA ≥ 0.75?"}
  p -- yes --> P["PASS"]
  p -- no --> N["NOT SUPPORTED"]
```

#### Q2. Does a result that is significantly *wrong-signed* count as falsification? (class B)

**What you are deciding.** Both confirmatory tests are falsified when a confidence
interval "includes" a null value. A CI lying entirely *below* the null (μ predicts
significantly backwards) does not literally "include" it. Read literally, a backwards μ
therefore escapes falsification.

**Binding text it reads.**
- RQ:208 (H1): "Pooled estimate's CI includes 0, **or** domain-level ρ ≤ 0 in ≥ 2 of 3
  domains."
- RQ:276 (H2): "Balanced accuracy's 95% CI includes 0.5 in ≥ 2 domains".

**Why it is open.** Take H1 with ρ = (−0.9, +0.1, +0.1). The pooled ρ is −0.28, its CI can
lie entirely below 0, and only one domain is ≤ 0. Under the literal text that is neither a
pass nor a falsification (`04-A5`). H1 also has no name for that "neither" state
(`04-A6`). It occurred in 0.8–10% of simulated H1 studies.

**Options.**
1. **(Recommended)** Read "CI includes v" as "**CI lower bound ≤ v**", meaning the
   interval does not lie entirely above the null.
   - H1 is then falsified iff the pooled CI's lower bound ≤ 0, or ρ ≤ 0 in ≥ 2 domains.
   - H2 counts a scored domain toward falsification iff its BA CI's lower bound ≤ 0.5.
   - H1 gets the same third verdict as H2, **not supported** (neither clause met).

   *Consequence:* a significantly backwards μ is reported as falsified, which is what the
   hypothesis's intent requires. The type-I error of the *pass* clause is unchanged,
   because the pass rule is untouched.
2. Keep the literal reading, and report a CI entirely below the null as **not
   supported**.

   *Consequence:* a backwards μ is never "falsified". A reader would see "not supported"
   for a result that actually contradicts the theory.

**Bundled** (§2): B08, H1's third verdict.

**Where it lands.** A marked gloss under RQ H1 and H2, 04 §7.6, and prereg §5 (the gloss
copy) and §10.6.

#### Q3. Which 95% interval decides that a cell's sign is "resolvable"? (class B)

**What you are deciding.** H2 scores only cells whose benefit CI excludes 0. The interval
as specified is a percentile bootstrap over 3 P runs and 5 S runs. With so few runs that
interval is too narrow: it treats the 3 observed runs as the whole population, and it uses
normal quantiles where a t with about 4 degrees of freedom is honest.

**Binding text it reads.**
- ED:543–544: "a cell's benefit is **sign-resolvable** iff its 95% cluster bootstrap CI
  (resampling seeds within arm) excludes 0".
- RQ:446 (and 04:232): "cells with true |benefit| ≲ 1 pt are sign-unresolvable by design".

**The measurements.** This register's simulation (`resolvability.py`, 2,000 synthetic
cells per row, B = 2,000, deterministic seed) reproduces the audit's A.1:

| Interval | P(resolvable) when the true Δ = 0 (should be 5%) | P(resolvable) at true Δ = 1 / 2 / 3 pts (σ_t 1.5, σ_p 0.3) |
|---|---|---|
| As specified (percentile) | **13.5–15.9%** | 0.30 / 0.61 / 0.85 |
| Welch t on per-run means | 3.9–4.9% | 0.11 / 0.29 / 0.55 |
| Hybrid: bootstrap SE + Welch t quantile | 2.9–4.5% | 0.10 / 0.28 / 0.54 |

The Monte-Carlo SE of each rate is about ±0.5 points.

**Options.**
1. **(Recommended) The hybrid.**
   - Keep the two-stage cluster bootstrap exactly as 04:223–227 specifies, but use it only
     for its standard error.
   - Per arm, rescale the variance of the bootstrap arm means by n/(n − 1).
   - The interval is Δ̂ ± t₀.₉₇₅,df · SE, with df from Welch–Satterthwaite on the per-run
     means.
   - "Excludes 0" is strict.

   *Consequence:*
   - A true-zero cell is called resolvable about 4% of the time.
   - The ED wording "cluster bootstrap CI" still describes what is computed.
   - The price is power. Only about half the cells with a true 3-pt benefit resolve, so
     the "unresolvable band" is about 3 pts wide, not 1 pt.
   - H2 will most likely be declared underpowered unless benefits are ≳ 3 pts in most
     cells of at least two domains.
2. **Welch t on per-run means**, with no bootstrap.

   *Consequence:* the same calibration and power as option 1, but it no longer is a
   "cluster bootstrap CI", so ED:543 needs a gloss saying so.
3. **As specified, plus disclosure** in the prereg and the paper.

   *Consequence:* about 1 cell in 7 with no true effect is declared resolvable, and its
   coin-flip sign is then scored by H2. That inflates H2's apparent power with noise.

**Bundled** (§2): B10, the "by design" sentence. A59 rewrites it under option 1 or 2.

**Cost.** 0 GPU-h, since this is analysis only.

**Where it lands.** 04 §4 (04:223–234), the ED:543 gloss (option 2 only), RQ:446 and 04:232
(A59), the prereg §10.4 and §10.6 copy, and the power statement (A53).

#### Q4. How does the Arm P LR sweep pick its winner? (class B)

**What you are deciding.** Each arm tries 3 learning rates on seed 0 and keeps the best
one. Arm P currently picks the LR with the lowest validation JEPA loss. A partly collapsed
encoder can reach a *low* JEPA loss, because predicting targets that carry fewer
directions is easier. So in a cell where a high LR collapses, the sweep can choose the
collapsed run. μ is a theory of which cells collapse, so this choice would feed a
μ-correlated training failure straight into the benefit that μ is scored on.

**Binding text it reads.**
- ED:234–236: "each arm gets the identical budget — a 3-point LR sweep on seed 0, winner
  reused for all seeds. Why: 2003.08505 — undertuned baselines manufacture gaps, and μ
  would get credit for predicting an artifact."
- RQ:21: "equal-tuning-budget arms; frozen linear probe at a fixed layer as primary
  endpoint".

The selection metric itself is 02's choice (02:334), not binding text.

**Options.**
1. **(Recommended) Arm P picks by validation linear-probe accuracy at truncation.**
   - At each sweep point's truncation checkpoint, extract features and fit the endpoint
     probe (04 §2: BN + Linear, its own 3-LR grid) with probe seed 0 only.
   - The winner is the sweep LR with the highest val top-1. Ties go to the lower LR.
   - Arm S keeps val top-1 of its own head.

   *Consequence:*
   - Both arms are tuned on the same kind of number: how well a linear readout of the
     representation classifies held-out data.
   - A collapsed run cannot win.
   - Cost ≈ +0.3 GPU-h of extraction for 72 sweep checkpoints, with the probes on CPU
     (estimate).
2. **JEPA loss with a collapse guard.** A sweep point is ineligible if its truncation
   RankMe (centred) is < 0.5 × the largest RankMe among that cell's points. The lowest val
   JEPA loss wins among the rest.

   *Consequence:* about 0 GPU-h. The 0.5 is arbitrary and becomes a frozen free
   parameter.
3. **As written** (lowest val JEPA loss), disclosed as a limitation.

   *Consequence:* 0 GPU-h. The confound described above stays in the design.

**Bundled** (§2): B12, which encoder is evaluated. The recommendation is the **online
encoder** for every endpoint, matching the mediators (04:246 and prereg §10.5), with the
EMA teacher stored alongside.

**Where it lands.** 02 §4.2 (the "Selection metric" row) and 02:156–158, 04 §1 (one
sentence on the encoder), prereg §10.7 (A01), and A16's sweep mechanics.

### Round 2

#### Q5. When do the H4 links "fail", and how is H3 estimated? (class B)

**What you are deciding.** H4 splits any failure of μ into *which link broke*: μ → early
rank growth (L1), then early rank → benefit (L2). H3 asks whether the benefit grid is
main-effect-shaped. Several of their clauses cannot be computed as written.

**Binding text it reads.**
- RQ:379–381: "L1 fails in a domain (ρ < 0.4 or CI includes 0) … L1 holds and L2 fails →
  **early collapse is not the bottleneck**". L2's failure is never defined.
- RQ:376–378: "Mediation: in each domain, |ρ(trajectory, d)| ≥ |ρ(μ, d)| − 0.1".
- RQ:358–366: H3 (a) and (b).
- ED:555: "two-way random-effects decomposition".

**Options.**
1. **(Recommended) One package:**
   - **L2 fails** iff ρ(trajectory, d) < 0.4 or its CI's lower bound ≤ 0 (the mirror of
     L1, with "includes" read as in Q2).
   - **L1**: the failure test is checked first. L1 holds iff ρ ≥ 0.7 and it has not
     failed. Otherwise it is "indeterminate".
   - **The mediation inequality** is reported as *uninformative* in a domain where
     |ρ(μ, d)| < 0.1, because it then holds automatically. "μ consistently beats the
     trajectory" means it does so in every informative domain, with at least 2
     informative domains. Sign agreement is reported alongside.
   - **"Anchor OK"** (05:838) means both anchor cells' early-rank-slope CIs lie above 0.
     If the ladder drops `b3`, the one remaining cell decides.
   - **H3** uses the expected-mean-squares random-effects estimator: σ²_B = (MS_B −
     MS_BC)/n_D, σ²_D = (MS_D − MS_BC)/n_B, and σ²_BC = MS_BC − v̄, with v̄ the mean
     within-cell seed variance of d.
     - A negative component is set to 0 and reported.
     - Shares are taken over σ²_B + σ²_D + σ²_BC.
     - If all three components are ≤ 0, H3 is "not estimable".
     - Inference is conditional on the grid's 8 (or 7) datasets.
   - **H3b** is a match iff the descending order of T_b equals the descending order of
     α̂_b. Exact float ties count as a mismatch. "While H1 holds" means H1's pass
     verdict.

   *Consequence:* every H3 and H4 verdict becomes computable from the frozen outputs, and
   L2's "mechanism-level null" (RQ §5, 05:837) can actually be reached.
2. Option 1, except **L2 fails iff its CI's lower bound ≤ 0** only, with no ρ floor.

   *Consequence:* L2 fails less often. A weak positive link, such as ρ = 0.3 with a CI
   above 0, then "holds".
3. **Leave H3 and H4 readings to the analysis**, flagged exploratory.

   *Consequence:* H3 and H4 lose their pre-registered status, and the "which link broke"
   story, which is what makes a null citable, becomes post hoc.

**Bundled** (§2): B14 L1 precedence, B15 mediation vacuity, B16 anchor OK, B17 the H3
estimator, and B18 the H3b ordering.

**Where it lands.** Marked glosses under RQ H3 and H4, 04 §7.4–§7.5, 05:838, and prereg
§10.6.

#### Q6. How is H5 ("μ beats every trivial control") scored? (class B)

**What you are deciding.** μ must beat each of six cheap statistics by ≥ 0.10 in rank
correlation. Three things are unwritten:
- whether a control that predicts benefit strongly *negatively* counts as a good
  predictor;
- what "ties" means;
- what happens when a control is constant within a domain, which leaves its Spearman
  undefined.

**Binding text it reads.**
- RQ:394–397: "μ's pooled within-domain rank correlation exceeds that of *each* control …
  by ≥ 0.10 (paired bootstrap, one-sided 90% CI above 0)".
- RQ:398: "Any control ties or beats μ."

**Options.**
1. **(Recommended)**
   - **Δρ = ρ_μ − |ρ_control|**, because a practitioner can flip a control's sign for
     free.
   - **Falsified** iff, for at least one control, the one-sided 90% CI's lower bound of
     Δρ is ≤ 0, meaning μ is not shown to beat it ("ties or beats").
   - **Pass** iff, for every control, Δρ̂ ≥ 0.10 and the lower bound is > 0.
   - Otherwise **not supported**.
   - **An undefined Spearman** inside a bootstrap replicate drops that domain for both μ
     and that control in that replicate (a paired drop), with the domain weights
     renormalized. If it is undefined on the full data, the domain is dropped for that
     control only, with disclosure.

   *Consequence:* a strongly inverse control (ρ = −0.6) is treated as the threat it is.
2. **Signed Δρ = ρ_μ − ρ_control** (the literal reading), with the same verdict rule.

   *Consequence:* that same control is "beaten" by any μ with ρ > −0.5, so the bar falls
   exactly when a trivial statistic predicts benefit well.
3. Option 1, but "ties" also includes **|Δρ̂| < 0.10** on the point estimate.

   *Consequence:* stricter. A μ that is better by 0.08 with a CI excluding 0 is reported
   "falsified" rather than "not supported".

**Bundled** (§2): B21, the undefined-Spearman rule, which applies to H1 and H4 too.

**Where it lands.** A marked gloss under RQ H5, 04 §7.6 and 04:924–926, and prereg §10.6.

#### Q7. How are tabular runs capped, and what does P1 measure? (class C)

**What you are deciding.** The tabular epoch cap is "[PIN:G3 from pilot]" with no rule
(02:98). G3's projection formula is unpinned (`56-S8`), and P1 as written times only
B1/`jepa` (`56-C20`). The register's budget re-derivation (§4) finds that the plan's
feasibility turns on exactly these three gaps.

**Binding text it reads.**
- ED:329, row 10: "3 backbones × 3 TAB slots (≤ 0.5 A100-h class ⇒ ≤ ~1.6 3050-h at 5×
  conversion) | pilot-fixed | ~1.6 h".
- The RQ:32 gloss: the A100-h class is replaced by the pilot-timing rule.
- RQ:60–63: test (i) matrix ≤ 180 h and test (ii) all-in ≤ 240 h.

**Options.** Costs are central estimates. The tabular time-cap makes cases (a), (b) and (c)
coincide. Headroom is shown against 180 h / 240 h / 300 h.

1. **(Recommended)**
   - **Tabular time-cap.** Each tabular dataset's epoch cap = floor(1.6 GPU-h ÷ the
     mean, over the three backbone families, of its measured full-protocol epoch time,
     validation included). This is ED row 10's own "~1.6 h" per run, turned into a rule.
     - All families of a dataset get the same epoch count, so the backbones stay
       comparable.
     - A cap below 50 epochs makes the slot infeasible, and the TAB ID rule then
       swaps it.
   - **P1 full-protocol timing pass.** All 3 families × both arms, with validation,
     snapshots and checkpoint writes inside the timed loop, plus one Arm S plateau run per
     slot. Cost ≈ +5.2 GPU-h.
   - **Arm P projected at its epoch cap.**
   - **Test (ii) counts every GPU-h spent**, including reserve spent before G3.
   - **Validation as written**: every epoch, on the full val split.

   *Cost:* L0-B (SpeechCommands at 50%), **175.1 h / 201.8 h**, with headroom
   4.9 / 38.2 / 98.2.
2. Option 1, plus **Arm P validation on a fixed 2,048-sample subset** of each val split
   (SC, the anchor and AudioMNIST shrink; TS and tabular are already near that size).

   *Cost:* ≈ 166.6 / 193.3 h, still L0-B, with headroom 13.4 / 46.7 / 106.7. The price
   is a noisier plateau signal on the three largest val sets, and the 8-draw averaging
   was put there precisely to fight noise.
3. Option 1, **without the P1 additions** (P1 as written).

   *Cost:* 169.9 / 196.6 h at L0-B. But Arm S, B2 and B3 rates stay unmeasured. If Arm S
   runs to 50% of its cap the matrix is about 50 h higher, and nobody would know until
   P2.
4. **As written**: no tabular rule, and P1 as written.

   *Cost:*
   - case (a): L0-B, 179.0 / 205.6 (1.0 h of headroom);
   - case (b): L1-C (drop `jannis`, SpeechCommands at 25%);
   - case (c), Table-11 rates for both arms: no combination passes, so the
     **pilot-budget trigger fires at G3**.

**Bundled** (§2): C02 the projection formula, C03 the pilot timing protocol, C04 test
(ii)'s scope, and C05 validation cost.

**Where it lands.** 02 §1.2 (02:98), 05 P1 and G3 (05:402–410, 05:460–467), the ED row 10
gloss, prereg §10.7 and §11, A14, and A62.

#### Q8. What happens at G2, and when the budget breaks late? (class C)

**What you are deciding.** Three gate states have no rule:
- G2's smoke test has no pass statistic (`56-S2`);
- its escalation never ends (`56-S3`);
- the phase-gate "late trigger" abandons the study for the fallback if the projection
  exceeds 240 h after the ladder, which could happen at P5 or P6 after 150–200 h of spend
  (`56-S20`).

Who flips the fallback switch is also inconsistent: DM:363 says automatic, while 05:343
says the user's call (`56-C13`).

**Binding text it reads.**
- DM:363: "Switch to the fallback if any of these fires".
- DM:369: "the week-one pilot cannot bring the grid under ~180 h", a *week-one* trigger.
- constraints.md:30: "≤ 300 GPU-hours … Leave ≥ 20% margin".
- 05:696–698 extends the trigger to every phase gate.

**Options.**
1. **(Recommended)**
   - **G2 passes iff** both smoke runs finish 75 epochs with finite losses, **and**
     `-muhi`'s early-rank slope (epochs 0–5) is greater than `-mulo`'s, **and**
     `-muhi`'s realized unstable count at epoch 5 is greater than `-mulo`'s.
   - **G2 escalation**: after 10 GPU-h of reserve spent on the smoke test, the user
     chooses between {fallback; proceed with G2 recorded as failed under the source
     paper's K.2 caveat}.
   - **Late trigger**: a phase-gate projection > 240 h after the full ladder **finishes
     the grid if the projection is ≤ 300 h**, and the breach of the 240 h working cap is
     disclosed. Above 300 h the grid stops and the fallback switch goes to the user.
   - **Every fallback switch is the user's ruling**, recorded in the ledger. A DM:363
     gloss says so (A64).

   *Cost:* up to 60 GPU-h beyond 240 in the late case. That spends constraints.md:30's
   20% margin, which exists for failed runs and debugging, so it needs your explicit
   ruling as a marked gloss on that line.
2. The G2 rules and the switch rule of option 1, but the **late trigger as written**: over
   240 h after the ladder, the fallback follows at any phase gate.

   *Cost:* 0 extra GPU-h. Up to about 200 GPU-h of finished grid runs would be abandoned
   for a fallback that then has only the remaining 100 h.
3. The G2 rules and the switch rule of option 1, but a late breach **stops the grid** and
   the completed phases are reported as a truncated, disclosed study, with no fallback.

   *Cost:* 0 extra GPU-h. Whole domains may be missing, so H1 and H2 likely become
   underpowered by construction.

**Bundled** (§2):
- C07, the G2 escalation;
- C09, who switches;
- C10, `smoke_pair.json` with `pair: null`;
- C11, the scoop judgment at G4.

**Where it lands.** 05 G2, G4 and §8.2, the 05 phase-gate item 4, the DM:363 gloss (A64),
the constraints.md:30 gloss (option 1 only), and the prereg §1 scope note.

---

## 2. Class B/C items resolved by recommendation inside a bundle

These items are not asked separately. If you accept a question's option 1, each item below
takes the reading shown. If you pick another option, the reading follows that option
instead.

| Item | Class | Source | Carried by | Reading under option 1 |
|---|---|---|---|---|
| B01 *(headline)* | B | K1, `04-A2` | Q1 | scored = not excluded AND ≥ 6 resolvable |
| B02 | B | `04-A3` | Q1 | verdict order: underpowered → falsified → pass → not supported |
| B03 | B | `04-A4` | Q1 | "enough resolvable cells" = ≥ 6, the same set as "scored" |
| B04 | B | `04-A6` (H2) | Q1 | the third verdict is named **not supported** and is reported as no support |
| B05 | B | `04-A14` (H2 part) | Q1 | a cell without a complete seed set at analysis time (A09) is *not resolvable* and stays in the 24 (or 21) denominator; thresholds unchanged |
| B06 *(headline)* | B | `04-A5` (H2) | Q2 | "CI includes 0.5" = lower bound ≤ 0.5 |
| B07 *(headline)* | B | `04-A5` (H1) | Q2 | "CI includes 0" = lower bound ≤ 0 |
| B08 | B | `04-A6` (H1) | Q2 | H1 gets the third verdict **not supported** |
| B09 *(headline)* | B | `04-A1` | Q3 | hybrid interval (bootstrap SE, Welch t quantile, strict exclusion) |
| B10 | B | `04-X17` | Q3 | the RQ:446 and 04:232 "≲ 1 pt by design" sentence is corrected by gloss (A59) |
| B11 *(headline)* | B | `02-#4` | Q4 | Arm P sweep picks by val linear-probe accuracy at truncation |
| B12 | B | `02-#2`, `02-C20`, `04-A7`, `56-E1` | Q4 | every endpoint reads the **online** encoder; the teacher is stored alongside |
| B13 *(headline)* | B | `04-B6` | Q5 | L2 fails iff ρ < 0.4 or CI lower ≤ 0 |
| B14 | B | `04-B7` | Q5 | L1: failure checked first; holds iff ρ ≥ 0.7; else indeterminate |
| B15 | B | `04-B8` | Q5 | mediation inequality "uninformative" when \|ρ(μ, d)\| < 0.1; "consistently" = every informative domain, ≥ 2 of them |
| B16 | B | `04-B9`, `04-X15` | Q5 | "anchor OK" = both anchor cells' slope CI > 0 (one cell if `b3` is laddered out) |
| B17 | B | `04-B4`, `04-X12`, `04-X13` | Q5 | EMS random-effects estimator; shares over the component sum; "not estimable"; conditional on the datasets |
| B18 | B | `04-B5` | Q5 | H3b: descending-order match; float ties are mismatches; "H1 holds" = H1 pass |
| B19 | B | `04-B1` | Q6 | Δρ = ρ_μ − \|ρ_control\| |
| B20 *(headline)* | B | `04-B2` | Q6 | falsified iff some control's one-sided 90% lower bound ≤ 0; pass needs Δρ̂ ≥ 0.10 and lower > 0 for all controls |
| B21 | B | `04-A13` | Q6 | an undefined Spearman is handled by a paired drop of the domain, with weights renormalized |
| C01 *(headline)* | C | `02-#26`, `56-S7`, `56-E8` | Q7 | tabular time-cap of 1.6 GPU-h, validation included, with a 50-epoch floor |
| C02 | C | `56-S8`, `56-E16`, `56-B2`, `56-C20` | Q7 | P projected at the epoch cap; S, B2 and B3 projected from P1's full-protocol pass; S from its measured plateau epoch |
| C03 | C | `02-#28` | Q7 | P1 timing includes validation, snapshots and checkpoint writes; timing runs do not plateau-stop |
| C04 | C | `56-S6`, `56-B5` | Q7 | test (ii) counts every GPU-h spent, pre-G3 reserve included |
| C05 | C | new (02:152 "seconds") | Q7 | validation as written; the subset is option 2 |
| C06 *(headline)* | C | `56-S2`, `56-E15` | Q8 | G2 statistic: finite at 75 epochs, slope and realized count ordered `-muhi` > `-mulo` |
| C07 | C | `56-S3` | Q8 | escalation at 10 GPU-h → the user picks {fallback; proceed, recorded as failed} |
| C08 *(headline)* | C | `56-S20`, `56-C12` | Q8 | late trigger: finish if ≤ 300 h, disclose the 240 h breach; > 300 h → the user |
| C09 | C | `56-C13` | Q8 | every fallback switch is the user's ruling, recorded in the ledger |
| C10 | C | `56-S1` | Q8 | `pair: null` → the user picks at G1 from {run G2 without the smoke test, recorded as a gap in the ledger and paper; fallback} |
| C11 | C | `56-S12` | Q8 | the executor runs q1–q8 and writes one relevance paragraph per hit; the **user** rules scoop or not in the ledger; a ruled scoop → fallback |

---

## 3. Class A work orders, by owner document

**Format.** Each work order gives where it goes, the old text and the new text (or "add
after <anchor>"), and why. **[dep Qn]** means the order cannot be finished until Qn is
answered. Every training pin also enters prereg §10.7 through A01, and every evaluation pin
through prereg §10.

### 3.1 `docs/architecture/05-experiments.md`

**A01 — Freeze vehicle for 02's training pins.** Sources: `02-#1`, `02-B6`, `56-C16`.

*Where:* 05 §4.2 Stage A, after item 8 (05:270–273, ending "…the swap can never look ad
hoc.").

*Add item 9:*
> 9. **Training protocol** (closure register, 2026-11-18). The [PIN:G1] rules of
> `02-training.md` are copied into prereg §10.7. That covers:
> - the loss and target normalization (§1.1);
> - the optimizer, weight-decay groups, LR schedule formula, batch and the
>   gradient-accumulation fallback (§1.2);
> - the epoch and mask-draw definitions (§1.3);
> - the EMA schedule and its index (§1.4);
> - the validation split and its mechanics (§1.5);
> - the plateau rule and the fixed-horizon re-read (§1.6);
> - the Arm S recipe, augmentation = none, and cap_S accounting (§2.1–§2.2);
> - the LR-sweep protocol (§4.2);
> - snapshot cadence and step rule (§6.2), precision (§7.1), the divergence policy and the
>   seed scheme (§7.3).
>
> Values only gate 3 can fill are frozen here as *rules* and instantiated in amendment 1:
> the tabular epoch caps, the per-(cell, arm) micro-batch, the sweep grid size and the SC
> variant.

*Also:* add prereg §10.7 "Training protocol (05 §4.2 item 9; 02)" after §10.6, and a §0
coverage-table row for item 9.

*Why:* RQ:20–21 makes "plateau-stopped, total-compute-matched, equal-tuning-budget arms"
part of the question itself. The rules that implement those words must therefore be as
frozen as the thresholds. Today nothing carries them into the freeze.

**A02 — Sweep order.** Sources: `02-C2`, `56-C1`.

*Where:* 05:585–590 (P2's "Order within the phase"). The old text is "1. LR sweeps (§5.3)
for all cells, both arms; 2. all `jepa` runs … 3. per-cell compute caps derived (§5.4);
4. all `sup` runs …".

*New:*
> 1. Arm P LR sweep (§5.3) for every cell;
> 2. all `jepa` runs, each followed by its feature cache and probe/kNN fits;
> 3. per-cell compute caps (§5.4);
> 4. Arm S LR sweep for every cell (each point at 25% of the cell's cap_S);
> 5. all `sup` runs, each followed by its fits.

*Why:* the S sweep horizon is 25% of cap_S, and cap_S exists only after the P finals
(02:336). 05's order cannot be executed.

**A03 — Sweep run count and cost statement.** Sources: `02-C3`, `56-C2`, `02-B3`, `02-C4`,
`56-B1`. **[figures dep Q7]**

*Where 1:* 05:650–651. Old: "~15–20 GPU-h total across the grid (2 extra short runs × 48
cells-arms, dominated by SC and tabular)".

*New:*
> 3 short runs per cell-arm (2 under the 2-point grid), 24 cells × 2 arms. Planning
> estimate by 02 §4.2's own formula: points × 0.25 × Σ_cells(one Arm-P run) × (1 + f),
> where f ≤ 1 is Arm S's share of cap_S actually used. At the G3 case-(a) rates and f = 1
> that is ≈ 48 h (3-point) or 32 h (2-point), and 43 h or 29 h at f = 0.8. §5.3's 25 h rule
> therefore selects the 2-point grid at planning rates. G3 re-estimates it from measured
> rates.

*Where 2:*
- 02:339–341, "≈ 15–20 GPU-h": the same figures.
- 02:355, "≈ 10–13 GPU-h at planning rates": "≈ 29–32 GPU-h".
- 05:527–528, "sweeps 15–20 h (3-point) or 10.0–13.3 h (2-point …)": state that this
  table predates the closure register, and point to its §4.
- prereg §17, the bullet "The 15–20 h LR-sweep estimate is a planning number": "≈ 29–48 h
  by 02 §4.2's formula; 2-point at planning rates".

*Why:* 15–20 h was a harmonized guess (99 §2.3 row 23). The formula the docs themselves
specify gives 2–3 times as much.

**A04 — The 25 h comparison is made once.** Source: `56-S5`.

*Where:* 05:504–505. Old: "if the measured 3-point sweep estimate exceeds 25 h".

*New:* "if the measured 3-point sweep estimate **for L0-A (the full grid, before any cut),
computed once at G3**, exceeds 25 h".

*Why:* each combination has a different sweep cost. Without this, the rule could be
evaluated per combination and would give different answers.

**A05 — Two-layer config freeze.** Sources: `56-S24`, `56-C3`, `56-E21`, `02-C14`.

*Where:* 05:178–181 (the generated set is a "gate-3 artifact") and 06 §7.3 (06:525).

*Add after 05:181:*
> G3 freezes `configs/runs/*.yaml` with every field except `lr` and `compute_cap_gpu_s`.
> Those two are written by the runner to `configs/derived/{run_id}.json` (sweep winner;
> cap_S), when they become known. Each derived file's sha256 is recorded in the ledger
> when written. The preflight checks the frozen layer against the G3 manifest and each
> derived file against its ledger record.

*Prereg:* one sentence in §10.7.

*Why:* the preflight demands a G3 hash for values that only exist mid-grid, so every Arm S
run would otherwise be refused.

**A06 — Ladder fixes.** Sources: `56-S18`, `56-C4`, `56-C24`, `04-X8`, `56-B7`.

*Where:* 05:718–720. Three edits:
- **Item 2.** Old: "Drop attentive-probe deltas (secondary endpoint): −~1 h." New: "…:
  −~1.5–3.5 GPU-h (estimate; 216 GPU fits, A44)."
- **Item 3.** Old: "Drop fixed-horizon sensitivity re-reads (analysis-only; costs re-eval
  time)." New: "Drop fixed-horizon sensitivity re-reads: seed 0 then stops at its plateau
  like seeds 1–2. This saves seed 0's continuation (≈ 5–8 GPU-h at planning rates, 02 §1.6)
  and 26 probe sets."
- **Item 4.** Delete it ("SC: switch to the pre-listed subsample variant …") and renumber.

*Why:* re-subsampling SC after G3 is prohibited (prereg §11, 03:1055–1056). Item 3 does
save training compute, not just re-eval time. Item 2's cost was undercounted.

**A07 — Amendment approval.** Source: `56-S19`.

*Where:* 05 §4.4, after "…the analysis treats anything it touched as exploratory." (05:317).

*Add:*
> Every amendment is drafted by the executor and takes effect only after the user approves
> it in writing. The approval is its own ledger line (date, approver, amendment number).
> This covers amendment 1 (G3) and every ladder activation.

**A08 — Mid-grid training-code fix.** Sources: `56-S22`, `56-E39`.

*Where:* 05 §4.4, after A07.

*Add:*
> A training-code bug found mid-grid is fixed on a new commit and filed as an amendment.
> The amendment lists the affected runs (those whose code path the fix touches) and what
> had been observed. The affected runs are re-executed from step 0 with their original
> seeds, funded from the reserve, and unaffected completed runs stand. The preflight
> accepts a new `code_commit` only for a run config that carries the amendment number.

*Prereg:* one sentence in §10.7.

**A09 — Failed runs.** Sources: `56-S13`, `56-S14`, `56-C22`, `56-E24`.

*Where:* 05 §5.5 item 1 (05:686–687), as an added paragraph.

*Add:*
> A run that reaches `failed` (3 attempts, 06:570–573) blocks only its dependents (its
> cell's cap_S and S configs), never other cells.
> - If the cause is environmental, it is re-executed under the same seed and config,
>   keeping `.failed.{n}`.
> - If the cause is code, A08 applies.
> - A run that still cannot complete is reported as missing, and completeness counts it as
>   resolved for gating. Its cell is scored under B05.

**A10 — Variance and throughput reviews.** Sources: `56-S15`, `56-S16`, `56-C28`, `56-E37`.

*Where:* 05:691–694 (item 3) and 05:703–704 (item 5).

*New item 3 tail:*
> "Wildly larger" = a cell's seed SD above 4 pts (twice the planning envelope's upper
> 2 pts). The review may only look for a bug (A08) or record the fact. It never changes
> thresholds, seeds or arms.

*New item 5 tail:*
> 06:410's 60% is a logged alert only. A run whose mean throughput is < 75% of the pilot
> rate stops the queue at the next run boundary. The investigation may fix the environment
> (thermal, background load), never the protocol.

**A11 — Tag push is a freeze step.** Source: `56-C14`.

*Where:* 05:303–306. Old: "Two free strengtheners, left to the user's choice: push the tag
to any existing free remote … or run OpenTimestamps".

*New:*
> "Pushing the tag to a private free remote is freeze step 5 (prereg §2); the user names
> the remote at freeze time (prereg:141–142). OpenTimestamps stays optional and is not
> assumed."

*Why:* the prereg already makes the push a step, and 05 must not contradict it.

**A12 — Timing-run failure and the VRAM envelope.** Sources: `56-S4`, `56-S10`.

*Where:* 05:440–442. Old: "An alternate whose timing run exceeds the VRAM envelope of 01
§7 is infeasible."

*New:*
> The VRAM envelope is the **measured peak allocated memory ≤ 3.3 GiB at the micro-batch
> chosen under A21** (constraints.md), not a token count. A P1 timing run that fails for a
> reason other than download or parse is handled by cause:
> - OOM even at micro-batch 64, or a crash that recurs on one re-run, makes the slot
>   infeasible, and the TAB ID rule or the alternates swap applies;
> - a non-finite loss does not, because the s/epoch measured before it stands.

**A13 — No mid-epoch checkpointing.** Sources: `02-#30`, `56-S9`, `56-E33`.

*Where 1:* 05:406–408. Old: "verify from the measured timings that **no cell's epoch
exceeds ~10 min** (else that cell gets mid-epoch checkpointing — 06 §6.3's epoch-boundary
relaxation is licensed by this check);".

*New:* "record the longest measured epoch. An epoch over ~10 min lengthens only the window
a crash can lose, and 99 §2.3 row 19 (epoch boundaries only) stands;".

*Where 2:* the same edit at 02:491–493, whose old text reads "(gate 3 re-verifies this …;
any cell with epochs over ~10 min gets mid-epoch checkpointing after all)".

*Why:* no spec designs that machinery, 06 rejects it, and the longest planned epoch is
about 3 min (SC).

**A14 — Thermal discount D.** Source: `56-E17`. **[dep Q7]**

*Where:* 05:461–462 ("with the measured thermal discount").

*Add:*
> D = (median throughput over minutes 40–60 of row 3's 1 h re-bench) ÷ (median over
> minutes 0–5), capped at 1. Projected time = measured per-epoch time ÷ D. Under Q7
> option 1, a family whose full-protocol timing pass runs ≥ 40 min uses its own
> late-window throughput instead.

### 3.2 `docs/architecture/02-training.md`

**A15 — Plateau semantics.** Source: `02-#3`.

*Where:* add after the "Rule:" bullet at 02:153–155.

*Add:*
> Improvement at epoch e iff v_e < best · (1 − 1e-3) (strict). On improvement, best ← v_e
> and e\* ← e. Otherwise nothing moves: a sub-threshold gain does not reset the count.
> best is initialized at epoch 1's value, since step 0 is not used. Stop at the end of
> epoch e iff e − e\* ≥ patience **and** e ≥ W_ep + patience, where W_ep = warmup epochs.
> The primary checkpoint is the one at e\*. Arm S uses the mirror rule on val top-1:
> improvement iff a_e > best · (1 + 1e-3).

*Why:* every clause changes the stop epoch, and so changes cap_S and Δ.

**A16 — Sweep mechanics.** Sources: `02-#5`, `56-E2`. **[selection-metric line dep Q4]**

*Where:* the 02 §4.2 table, as rows added after "Horizon".

*Add:*
> - **Streams.** Seed 0's init, data-order and mask streams (A35), the same as the seed-0
>   final run's.
> - **Schedule.** The full-cap schedule, truncated: P at ceil(cap/4) epochs, S at the
>   first epoch boundary ≥ 25% of cap_S GPU-s.
> - **No plateau stop inside a sweep run.** Validation (or probe extraction, under Q4) runs
>   only at truncation.
> - **Selection.** The value at truncation counts, not the best so far. Ties go to the
>   lower LR.
> - **Divergence.** A point with a non-finite loss before truncation is ineligible. If all
>   points diverge, the lowest LR is used and the event is logged.
> - **No reuse.** A sweep run is never reused as a final run's prefix.
>
> The selection metric for P is the one chosen under Q4.

**A17 — Loss reduction.** Sources: `02-#7`, `56-E6`.

*Where:* 02:80. Old: "**L = mean over masked tokens, then over batch, of ‖ĝ − LayerNorm(teacher
latent)‖²**".

*New:* "**L = (1/B) Σ_i (1/|M_i|) Σ_{t∈M_i} (1/d_fam) ‖ĝ_t − LN(z_t)‖²**, computed in
fp32: an elementwise mean over feature dimensions and masked tokens per sample, then a
mean over the batch".

*Why:* this matches 01:423's "mean squared error". A sum over d_fam would scale the
gradient by 128–256, differently per family.

**A18 — Target LayerNorm.** Source: `02-#8`.

*Where:* add after 02:80.

*Add:*
> The target is `F.layer_norm(z.float(), (d_fam,), eps=1e-5)`, with no affine parameters,
> applied to the teacher trunk's returned latents (after the trunk's own final norm),
> under `no_grad`. This matches upstream `train.py:447`.

**A19 — Anchor multiblock target.** Sources: `02-#9`, `56-E7`.

*Where:* add after A18.

*Add:*
> Anchor only: the predictor runs **once per target block**, 4 passes per sample, each
> given the context features and that block's mask queries. L is the mean over the 4
> blocks of the per-block value above. The ragged union of the blocks is never formed.
> Block order is the sampling order of `simulate_multiblock_batch` (`masks.py:424`).

**A20 — Mask drawing.** Sources: `02-#10`, `02-C11`.

*Where:* 02:74 ("draw a mask per sample from the frozen domain distribution") and 02:105
("Masks are drawn per sample per step from the run RNG — fresh every epoch.").

*New for 02:105:*
> Each optimizer step's masks are drawn in the main process by one call per step:
> `sample(spec, rng_mask, B)` (`masks.py:453`), or `simulate_multiblock_batch(spec,
> rng_mask, B)` for the anchor, where B = 256 is the full batch, before any micro-batch
> split. They come from the run's mask stream (A35). Dataloader workers never draw masks.

*Why:* the anchor's μ was filed for a 256-sample collated multiblock draw (01 §3.2). Any
other granularity changes the mask distribution μ describes.

**A21 — OOM fallback becomes gradient accumulation.** Sources: `02-#11`, `02-C12`,
`02-C13`, `56-E13`.

*Where 1:* 02:96. Old: "OOM fallback b128 with LR × 0.5, logged".

*New:*
> "OOM fallback: gradient accumulation. The 256-sample batch and its one mask draw (A20)
> are split into micro-batches of 128 (or 64), and each micro-batch loss is weighted by
> its share of the batch. LR and schedule are unchanged. The micro-batch is a per-(cell,
> arm) value fixed at G3 from the P1 timing pass, applies to the cell's sweep and all its
> seeds, and is logged. It never changes mid-run. *Exactness:* this is exact for B1 and
> B3, which use LayerNorm. If B2 uses BatchNorm, its statistics are per micro-batch, and
> that is disclosed."

*Where 2:* the ED:213–214 gloss: "'Fallback at any OOM: b128' is read as a *micro*-batch of
128 inside the binding effective batch of 256 (gradient accumulation; 02 §1.2)".

*Where 3:* the 01 §7 pointer "02-training §7" (01:690–692) → "02-training §1.2".

*Why:* b128 with LR × 0.5 changes the binding batch of 256 and the anchor's filed mask
draw. Accumulation keeps both.

**A22 — Validation mechanics.** Sources: `02-#12`, `56-E34`. **[subset clause dep Q7]**

*Where:* add after 02:147–148 ("8 fixed mask draws per validation sample …").

*Add:*
> The model is in `eval()` mode. The teacher is the current EMA teacher. Validation runs
> under `no_grad` with the training bf16 autocast. Teacher targets are computed once per
> sample per evaluation and reused across the 8 draws, since the teacher sees the full
> sequence. The 8 draws are **per dataset, not per run**: `np.random.default_rng(2000 +
> d)`, where d is the dataset's index in `src/jepa_mu/data/registry.py` order, pinned in
> the file header, saved once as `val_masks/{dataset}.npz`. Every seed and family of a
> dataset therefore sees identical validation masks. The validation loss is the mean over
> draws of the training loss formula (A17–A19).

*Why:* per-dataset draws remove one noise source from the plateau signal and make
validation curves comparable across seeds. The old text ("drawn once per run") is replaced.

**A23 — LR schedule formula.** Source: `02-#13`.

*Where:* add after the "Schedule" row (02:95).

*Add:*
> Per optimizer step k (0-indexed), with S = steps_per_epoch × epoch cap and W =
> max(3 · spe, round_half_up(0.05 · S)):
> - lr_k = base · (k + 1)/W for k < W;
> - otherwise lr_k = η_min + (base − η_min) · ½(1 + cos(π (k − W)/(S − W))), with
>   η_min = base/100.
>
> The cosine length excludes warmup. Past S (Arm S only), lr = η_min.

**A24 — Weight-decay groups by module type.** Source: `02-#14`.

*Where:* the "Weight decay" row (02:93).

*Add:*
> Decay = the `weight` of every `nn.Linear` and `nn.Conv1d/2d`, including the patch and
> frame `proj`. No decay = every bias; every parameter of a norm layer (LayerNorm,
> BatchNorm); `nn.Embedding` tables; learned positional and channel embeddings; mask
> tokens and predictor queries; and TokenwiseLinear's 3-D weight (the tabular feature
> tokenizer, following the rtdl FT-Transformer convention). The rule is by module type,
> never by `ndim`.

*Why:* an `ndim` rule would decay TokenwiseLinear and the mask tokens, which 02:93's
categories exclude.

**A25 — LR for the runs that are not swept.** Sources: `02-#15`, `56-E9`.

*Where:* 02 §9 (02:583).

*Add:*
> The P1 timing runs, the two G2 smoke runs and the P6 anchor use base LR 1e-3. That is
> upstream DvD's `lr: 0.001` (`cifar100_vits4_ep100.yaml`), and also the middle grid
> point. Their schedule follows A23.

**A26 — What cap_S counts.** Sources: `02-#16`, `04-C5`, `56-E4`.

*Where:* 02:286–287. Old: "probe-fit GPU-s of the primary checkpoint's 3 probe seeds".

*New:*
> "the GPU-s of **all 9** probe fits of the primary checkpoint (3 LRs × 3 seeds) when
> probes run on the GPU, and **0** when they run on CPU (A37 puts linear probes on CPU)".

*Add:*
> The event bracket encloses forward, backward, optimizer step and the EMA update.
> Validation, snapshots, extraction and checkpoint writes are outside it. The cap is
> checked at epoch boundaries: S stops at the boundary whose cumulative GPU-s is nearest
> to cap_S, predicted from the running mean epoch time.

**A27 — Seed-0 continuation, H_fix and the Δ_fix comparator.** Sources: `02-#17`, `04-B14`,
`56-E10`, `56-C23`. **[cost sentence dep Q7]**

*Where:* 02:165–171. Old: "to a pinned horizon H_fix (= the epoch cap unless the pilot
re-pins it) … Cost ≈ 5–8 GPU-h across the grid, charged to the 63 h reserve".

*New:*
> "to **H_fix = the epoch cap** (not re-pinned). The primary checkpoint is fixed at the
> plateau epoch e\* (A15) and never overwritten. cap_S uses the GPU-s accumulated at the
> plateau stop decision. **Arm S has no continuation.** The sensitivity comparator is
> Δ_fix = (P seed 0 at H_fix) − (the mean of the 5 S primaries). With n_P = 1, Δ_fix has
> no seed CI and is reported as a point estimate. *Cost:* when rows are projected at the
> epoch cap (Q7), the continuation is already inside rows 4–12, so the reserve line is
> 0."

*Also:* 04:91–93 and 04:130–134 get the same comparator sentence.

**A28 — Snapshot steps and the x-axis.** Sources: `02-#18`, `04-B11`, `56-E11`, `56-C27`.

*Where:* add after 02:420–422.

*Add:*
> Quarter-epoch snapshot k (k = 1…20) is taken at step round_half_up(k · spe/4). Later
> snapshots fall on every 5th epoch boundary (step 5j · spe). Step 0, the primary
> checkpoint and the final step are also snapshotted. The x-axis is step/spe. When spe < 4
> (03:399–401), duplicate steps collapse to one snapshot, and the OLS slope uses the
> distinct points, with their count logged.

**A29 — Snapshot end points.** Sources: `02-#19`, `02-C5`, `04-X5`.

*Where:* 02:420–421, "plus step 0 and the final step".

*New:* "plus step 0, **the primary (plateau) checkpoint**, and the final step". 04:247–248
and prereg §10.5 already name the plateau checkpoint, so both now hold.

**A30 — Medprobe text.** Sources: `02-#20`, `02-C6`, `04-X4`.

*Where:* 02:418–419. Old: "2,048 fixed samples from the train split (seeded draw, indices
hashed into the run manifest; every dataset's train split exceeds 2,048)."

*New:* "the dataset's fixed `medprobe` set (`03-data.md` §5.3; 2,048 samples, or the whole
train split for the four alternates with 900 or 1,075 train rows). It is per dataset, not
per run." Also fix 02:477 ("probe-set draw") to match.

**A31 — Precision.** Sources: `02-#21`, `02-C9`, `04-A9`, `04-X6`.

*Where:* 02:445–446. Old: "around forward + loss for all training and feature extraction".

*New:* "around forward + loss for training, **including the teacher forward**. Feature
extraction, snapshots and the retrieval audit run in **fp32 without autocast**.
`torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 =
False` are set at process start."

*Why:* 04:93 and the prereg already say float32 extraction, so 02 is the outlier.

**A32 — Divergence policy for grid runs.** Sources: `02-#22`, `04-A14`, `56-S21`, `56-E5`.

*Where:* add after 02:478–480 ("No seed is ever re-rolled …").

*Add:*
> A run whose training or validation loss becomes non-finite stops at once with
> `stopped_by=diverged`. Its primary checkpoint is the best finite-validation checkpoint
> so far, or step 0 if there is none, and it is probed like any other. It is never
> re-seeded, re-tuned or dropped, and the cell keeps its seed count. A diverged sweep point
> is ineligible (A16).

*Also:* 05:779 (the `stopped_by` enum) gains `diverged`.

**A33 — Augmentation is frozen.** Sources: `02-#23`, `02-C1`, `02-C15`.

*Where:* prereg §10.7 (A01) states "Augmentation: none, in either arm (02 §2.1)". At
05:812–815 the word "augmentation", as something seeds vary, becomes "mask draws".

*Why:* 99:1156–1157 says the ruling "goes into the gate-1 freeze as pinned", but nothing
carries it there.

**A34 — EMA momentum index.** Source: `02-#24`.

*Where:* 02:111–113.

*Add:*
> The k-th optimizer update (k = 0, 1, …) uses m_k = m₀ + (1 − m₀) · k/S, with S =
> spe × epoch cap, so m stays below 1.0 inside the cap. This matches upstream
> `train.py:287–288, 499–501` (a generator started at i = 0, advanced once per step).

**A35 — Seed scheme.** Sources: `02-#25`, `02-C10`, `56-C5`, `56-C6`, `56-E14`.

*Where:* 02 §7.3 (02:472–478) and 06:453–457 (the fixed offsets s … s+6).

*New for both:*
> Every stream is `np.random.SeedSequence([20261118, cell_id, arm_id, seed_index,
> stream_id])`, where the ids are the integer positions in `results/cells.csv` and fixed
> enums. The streams are: 0 init, 1 data order (one generator per run, advanced once per
> epoch and checkpointed at epoch boundaries), 2 masks, 3 probe (with the probe-seed index
> appended), and 4 sweep. Arm R reuses Arm P's init stream (02:477, kept). S inits are
> independent of P. P1 runs use the same scheme with their own cell ids. The G3 seed table
> is generated *from* this rule, for audit only.

*Why:* P1 runs happen before G3, so a G3 table cannot seed them. 02 and 06 disagree on the
source of truth.

**A36 — Text fixes in 02**, plus one in 06.
- 02:152 `02-C7`, `56-C19`. Old: "(the validation set is ≤ ~8.5k samples everywhere;
  seconds)". New: "(validation sets are ≤ ~10k samples: SC 9,981, ALOI 8,640. With 8 draws
  per sample, one validation pass costs ≈ 16–46% of a training epoch (estimate), and the
  G3 projection counts it)".
- 02:528 `02-C17`, the accDescr. Old: "…atomically renames them every ten minutes … and
  replays the dataloader to the exact batch." New: "Training writes temp checkpoints at the
  first epoch boundary at least ten minutes after the previous one and atomically renames
  them. On any crash or sleep, a supervisor restarts the process. It validates the newest
  checkpoint, falls back to the previous one if that is corrupt, restores all state, and
  resumes at the start of the next epoch."
- 02:468 `02-C18`, `56-C17`: "`tokenizer.py`, `masking.py`" → "`src/jepa_mu/data/tokenizers.py`,
  `src/jepa_mu/data/masks.py`". 06 §7.3's preflight list (06:524–527) gains "the gate-1
  hash check (`jepa_mu.mu.verify`) passes".
- 02 Flag 7 (02:629–631) `02-C19`: prefix it with "*Superseded by 07 D12 (the EMA is not a
  μ input); kept for the record.*"
- 02:582 `02-B4`: "| compute-capped |" → "| — (no scratch arm: ED row 12; 05 §9 item 4) |".
- 02:620 `02-C4`: "(~10–15 GPU-h)" → "(≈ 29–48 GPU-h at planning rates, and 2-point by the
  25 h rule; §4.2)".
- 02:103–104 `56-C6`: "(sampler seed = f(run_seed, epoch) — needed for mid-epoch resume,
  §7.3)" → "(one data-order generator per run, A35, checkpointed at epoch boundaries)".

### 3.3 `docs/architecture/04-evaluation.md`

**A37 — Probe device.** Source: `04-A11`.

*Where:* 04 §2, a new table row after "Cost".

*Add:*
> Device: linear probes and kNN on **CPU** in float32, with a thread count fixed at G3 and
> recorded in the env fingerprint. The attentive probe runs on the GPU.

*Why:* floating-point results differ by device, and CPU probes cost 0 GPU-h, which A26
uses.

**A38 — Probe LR selection, mechanics and fit count.** Sources: `02-#6`, `04-A8`, `04-A10`,
`56-E3`, `02-B5`, `04-X7`, `56-B4`.

*Where 1:* the 04:116 row ("independently per (cell, arm, training seed)").

*Add:*
> Each (run, checkpoint) gets 9 fits (3 LRs × 3 probe seeds). The LR is chosen by the mean
> over the 3 probe seeds of val top-1 at epoch 100. Ties go to the smaller LR. The
> endpoint is the mean over the 3 seeds of test top-1 at the chosen LR. Mechanics:
> `drop_last=False`; a reshuffle every epoch from the probe seed's generator; cosine
> stepped per step to 0 with no warmup; BN in train mode while fitting and in eval mode
> (running stats, momentum 0.1) at val and test.

*Where 2:* 04:119, "the full ~250-fit eval phase" → "the eval phase: **2,664 linear fits**
(296 probed checkpoints × 9) plus 216 attentive fits". The 296 checkpoints are 72 P
primaries, 24 H_fix, 6 anchor primaries, 2 anchor H_fix, 120 S and 72 R. The same count
goes into 05:95 ("~250 probe fits") and 02:379 ("3 × ~250 fits").

**A39 — Bootstrap mechanics, and the conditioning sentence.** Source: `04-A12` and the 04
audit §3.1 scope note.

*Where:* 04 §7, opening.

*Add:*
> Every analysis draws from its own `SeedSequence([20261118, "analysis", analysis_id])`.
> Percentiles use `np.percentile(…, method="linear")`. B = 10,000 everywhere. In a nested
> replicate, a dataset drawn twice gets independent seed resamples. **Every CI is
> conditional on the fixed test sets**: no test example is resampled, so the estimand is
> "benefit on these pinned test sets".

**A40 — The Spearman formula.** Source: `04-A15`.

*Add (04 §7):*
> Spearman = the Pearson correlation of average ranks (ties averaged), never the
> 1 − 6Σd² shortcut. μ is read from `predictions-v1.csv` as filed.

**A41 — G3's LR cut does not touch the probe grid.** Source: `04-A16`.

*Where:* 04:61–62, after "may cut the LR sweep to {3e-4, 1e-3}".

*Add:* "(the pretraining sweep only; the probe grid {3e-4, 1e-3, 3e-3} is never cut)".

**A42 — kNN.** Sources: `04-C1`, `04-X16`.

*Where:* 04:142–143.

*Add:*
> The vote weights are exp(s/τ), with s the cosine similarity and τ = 0.07. Each class
> scores the sum of its neighbours' weights, and ties go to the smallest class index. The
> gallery is the train split minus val. kNN is computed on every probed checkpoint of
> every arm. "Ranks only" means it feeds only the within-domain Spearman of a kNN-based
> benefit column, which is secondary.

02:386–387 restates this.

**A43 — Retrieval audit.** Sources: `04-C2`, `04-X1`, `04-X2`, `04-X3`.

*Pins:*
- the **primary** checkpoint of every Arm P run and the anchor, read with the **online**
  encoder (Q4, B12);
- statistics: MRR and top-1, with a 1,000-permutation null, flagged when MRR is below the
  null's 99.9th percentile;
- masks from seeds 1001/1002 through the cell's own sampler, n = 2,048;
- ties broken by index;
- the word "bits" is deleted.

*Edits:*
- 04:261, "final checkpoints" → "primary checkpoints";
- 05:629, "on every final checkpoint" → "on every primary checkpoint";
- 05:690, "the phase's final checkpoints" → "the phase's primary checkpoints";
- 02:437, "bits vs log2(…) chance" → "MRR against the permutation null (04 §3.4)";
- ED glosses at ED:273 and ED:527: "'final-checkpoint' and 'run on every final checkpoint'
  are read as the primary (plateau) checkpoint, and 'bits vs chance' as MRR against a
  permutation null (04 §3.4)".

**A44 — Attentive probe.** Sources: `04-C3`, `56-E12`, `04-X8`.

*Where:* 04:150–156.

*Add:*
> It runs on **Arm P's** seed-0 primary checkpoint of each of the 24 grid cells. The block
> is LN on keys and values, then cross-attention from 4 learned queries (init N(0, 0.02))
> with 4 heads at width d_fam. There is no MLP and no residual. The concatenated query
> outputs go through BN(affine = False), then Linear. It uses the §2 recipe (3 LRs × 3
> seeds) and runs on the GPU. *Cost:* ≈ 1.5–3.5 GPU-h (estimate).

**A45 — Arm R semantics.** Source: `04-C4`.

*Where:* 04:160–162.

*Add:*
> The encoder is evaluated in eval mode at init, with BN running stats at their init values
> and no recalibration. **The anchor has no Arm R.**

**A46 — Hedges J.** Source: `04-B15`.

*Where:* 04:219–221.

*Add:* "J(m) = Γ(m/2) / (√(m/2) · Γ((m − 1)/2)), the exact gamma form, with m = n_P + n_S −
2 = 6, giving J = 0.8686 (the approximation would give 0.8696)."

**A47 — RankMe.** Source: `04-B10`.

*Where:* 04:255.

*New:* "RankMe = **exp**(−Σ p_i log p_i), with p_i = s_i/Σ s_j over all min(2048, d_fam)
singular values; 0·log 0 = 0 and no ε is added; **not** normalized by d_fam
(arXiv:2210.02885)".

**A48 — Realized unstable count.** Source: `04-B12`.

*Where:* 04:258.

*Add:*
> The count is strict (>), and i indexes the descending-sorted singular values at both
> times. The per-cell value is the mean over the 3 seeds, a float.

**A49 — Disattenuation.** Source: `04-B13`.

*Where:* 04:947–952.

*Add:*
> The split halves are A = {P0; S0, S1, S2} and B = {P1, P2; S3, S4} (1P+3S | 2P+2S).
> R̂ is the Spearman–Brown-corrected between-half correlation of d. R̂ ≤ 0 means "not
> estimable". |ρ_disatt| > 1 is reported as is and flagged.

**A50 — H5's CI mechanics.** Source: `04-B3`.

*Where:* 04:924–926.

*Add:*
> The one-sided 90% bound is the 10th percentile of the paired-bootstrap Δρ. C6 (the
> one-epoch diagnostic) is recomputed inside each replicate from the same resampled P
> seeds as d.

**A51 — The leverage note.** Source: `04-C7`.

*Where:* 04:750–756.

*Add:*
> In a 2-dataset domain (audio), dropping one dataset leaves 3 cells, so the leave-one-out
> Spearman takes only values in {−1, −½, ½, 1}. It is reported, not interpreted.

**A52 — The C4 level and the θ\* N wording (K3).**
- 04:286: the level column of C4, "| cell |" → "| dataset |", with "(07 D10: the
  predictor-side factor is one grid-wide constant, so the count varies only with the data
  side)".
- prereg §6.1, "Units". Old: "(N from tens of tabular features to 3,072 CIFAR
  coordinates)". New: "(within a domain N differs by up to 31×: time series 16–496
  coordinates, one value for audio, tens of tabular features. The CIFAR anchor does not
  enter θ\*, which is computed per domain from that domain's primary cells)".
- 04:765–772 is the first-checkpoint paragraph. It is already marked superseded and is
  **left as history**.

**A53 — Power statements and the headline conjunction.** Source: the 04 audit §3.8–§3.9.
**[dep Q1, Q3]**

*Where:* 04 §7.7, with a copy in prereg §10.6.

*Add:*
> - H1 power at σ = 1.5 pts: 0.44 at a true within-domain ρ ≈ 0.6, 0.80–0.93 at 0.66–0.81,
>   and ≥ 0.995 above 0.86. H1 is weak below about 0.6.
> - H2, under the Q1 and Q3 readings, is most likely declared underpowered unless
>   benefits are ≳ 3 pts in most cells of at least two domains.
> - The abstract claims a positive result only if H1 **and** H2 both pass, the ED §9
>   tree's positive branch. Everything else is reported as mixed.

### 3.4 `docs/architecture/06-engineering.md`

**A54 — Close Flag 5.** Source: `56-C18`.

*Where:* 06:665.

*Prefix:* "*Closed (99 §2.3 row 20): the CUDA-event-bracketed GPU-seconds of 02 §2.2 and 05
§5.4 supersede the wall-clock definition below.*"

(06's seed offsets are replaced under A35, and its preflight hash check is added under
A36.)

### 3.5 `docs/architecture/07-mu-estimator.md`

**A55 — Stale RQ pointers, and the Flag 19 status.**
- "research-question.md:57" → ":96" and ":62" → ":101", at 07:1276, 07:2370,
  07:2520–2521, 07:2901 and 07:2943–2945.
- Once A57 and A58 land, the 07:2520 bullet ("Still open, not ruled …") becomes "Glossed
  2026-11-18 at RQ:96 and RQ:101 (executor reading, for user confirmation at G1)".
- The same pointer fix applies to prereg §17's "RQ:57" and "RQ:62" (prereg sync, A65).

### 3.6 `docs/architecture/99-redteam-report.md`

**A56 — Row 23 note.** Sources: `02-B3`, `56-B1`.

*Where:* append to §2.3 row 23 ("Harmonized to 15–20 h (conservative), re-estimated at G3").

*Add:* "*2026-11-18, closure register §4:* 02 §4.2's formula gives ≈ 48 h (3-point) or 32 h
(2-point) at the 05 G3 case-(a) rates, so the 2-point grid applies at planning rates."

### 3.7 Marked glosses on binding files (RQ, ED, DM)

Each one is appended as `> **Gloss (G1 checklist, 2026-11-18, executor reading — for user
confirmation at G1):** …`, the format of RQ:294.

**A57 — RQ:96 (07 Flag 19a, K2).** Under "3. **EMA rate, mask ratio, and predictor scale
are equivalent knobs on μ**":
> "Equivalent knobs on μ" is the source paper's abstract phrasing. Read it as *knobs on the
> dynamics μ governs*. Only mask ratio and predictor scale move the init-time unstable-mode
> count this study files. The EMA rate changes how fast a mode escapes or collapses, not
> whether it does (07 D12; the source's Mechanism 3). No hypothesis, threshold or
> prediction changes.

**A58 — RQ:101 (07 Flag 19b, K2).** Under "configs plus CIFAR/STL/ImageNet I-JEPA":
> The quantitative init-time boundary is confirmed on tabular data only. For images the
> source states that the init-time quantity is null (its Appendix K.2), and its
> CIFAR/STL/ImageNet evidence is equilibrium-time. This study's "published boundary" is the
> tabular boundary plus the 07 D13 smoke pair (07 §8 item 7). No hypothesis changes.

*Why these two are class A, not B:* both sentences are background describing the source
theory. Neither is a hypothesis, threshold or prediction. The gloss text is 07's own
adjudicated wording (07:1276–1281, 07:2366–2371).

**A59 — RQ:446 and 04:232, "≲ 1 pt by design".** Source: `04-X17`. **[dep Q3]**
> Under the calibrated resolvability interval (Q3), the unresolvable band is wider than
> 1 pt. At a per-run SD of 1.5 pts, only about half of the cells with a true 3-pt benefit
> resolve. H2's underpowered verdict is the honest outcome when benefits are small.

04:232 gets the same sentence as body text.

**A60 — ED:204, "checkpoint/resume every 10 min".** Source: `02-B2`.
> Read as "at the first epoch boundary at least 10 min after the previous checkpoint",
> per 99 §2.3 row 19 (06 §6.3, 02 §8).

**A61 — ED row 13 (ED:332), "~250 fits … 5.0".** Sources: `02-B5`, `56-B4`.
> The row is 2,664 linear fits plus 216 attentive fits (04 §2–§3). Its GPU-h is ≈ 2.6–4.6:
> extraction ≈ 1 h, attentive 1.5–3.5 h, retrieval ≈ 0.05 h, and linear/kNN on CPU, 0
> GPU-h. Estimate; G3 projects it.

**A62 — ED reserve items (a) and (b) (ED:376, ED:379).** Sources: `02-B3`, `02-#17`.
**[item (b) dep Q7]**
> (a) The LR sweeps cost ≈ 29–48 GPU-h at planning rates by 02 §4.2's formula, and the
> 25 h rule makes the sweep 2-point (≈ 29–32 h).
>
> (b) The fixed-horizon continuations add 0 GPU-h when rows are projected at the epoch cap
> (Q7), because seed 0's run to H_fix = cap is already in the row.

**A63 — DM:339, "≥ 60 h true reserve".** Source: `56-C21`.
> This is superseded by the 2026-11-18 budget test (RQ:55–69). After G3, the reserve is
> 240 h − the all-in projection. At the closure register's central estimate that is
> ≈ 38 h, and ≈ 98 h to the 300 h budget.

**A64 — DM:363, "Switch to the fallback if any of these fires".** Source: `56-C13`. **[dep
Q8]**
> Under Q8, every fallback switch is the user's ruling, recorded in the gate ledger. The
> triggers fire automatically; the switch does not. The late-trigger reading follows the
> Q8 option chosen.

### 3.8 `prereg/preregistration.md`

**A65 — Dependency on a separate prereg sync round (K4).** This register does not edit the
prereg body. It depends on one sync round, owned by whoever edits `prereg/`, that brings
the prereg level with 04 §7.3. That round has three known targets:
- the one-sided trigger in §5's H2 block ("a domain's **resolvable cells are all
  predicted** …") is still the resolvable-cell version;
- the ≥ 2 scored-domain minimum is missing;
- §6.2 states B1's t_min ≥ 2.57 where 04 §7.3 has 2.56.

The same round carries the prereg halves of A01 (§10.7), A03 (§17 sweep bullet), A05, A08,
A52, A53 and A55, plus every answer to Q1–Q8. A rerun of
`tests/test_prereg.py::test_thresholds_verbatim` must close that round. The B readings go
in as glosses, so the threshold paragraphs themselves never change.

### 3.9 `results/gate-ledger.md`

**A66 — Dead section references in the header.** Source: `56-C15`.
- ledger:27, "the same ordering as 05 §5.1" → "05 §4.3";
- ledger:46, "(05 §5.1 step 5)" → "(05 §4.3 step 5)";
- ledger:446, the "Next: Entry 6" comment: "05 §5.1 step 5" → "05 §4.3 step 5".

These are header and comment text only. Entries are append-only and are not touched.

---

## 4. Budget re-derivation and verdict

**Method.** Every number below is planning arithmetic, not a measurement, and every input
is labelled in the scripts:
- ED §6 rows, 05 G3's table inputs and the audits' overhead estimates;
- `budget.py` reproduces 05 G3's 27-cell table exactly (§4.1), then applies the
  corrections;
- the scripts live in the scratchpad, `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/closure/`:
  `budget.py`, `budget_extra.py`, `budget_extra2.py`, `budget_extra3.py` and
  `budget_subset.py`. They are run with `.venv/bin/python -I`, on CPU.

The rule's choice walks L0-A, L0-B, L0-C, L1-A, … L2-C (05:500) and takes the first
combination that passes both (i) matrix ≤ 180 h and (ii) all-in ≤ 240 h. SC-A/B/C are
SpeechCommands at 100/50/25%, L1 drops `jannis`, and L2 cuts the sweep.

**VRAM.** No correction changes VRAM:
- validation runs in eval mode under `no_grad`;
- the attentive probe is small;
- the binding envelope is the measured peak ≤ 3.3 GiB at the chosen micro-batch (A12).

### 4.1 G3 as currently specified (05:536–558; reproduced exactly)

| Case | L0-A matrix / all-in (low–high) | Rule's choice | Choice: matrix / all-in |
|---|---|---|---|
| (a) planning rates | 176.9 / 196.9–204.9 | **L0-A** | 176.9 / 196.9–204.9 |
| (b) Table-11 tabular, Arm P only | 223.9 / 243.9–251.9 | **L1-B** | 161.3 / 181.3–189.3 |
| (c) Table-11 tabular, both arms | 235.9 / 255.9–263.9 | **L1-B** | 167.7 / 187.7–195.7 |

### 4.2 Corrections, one at a time (at case (a), L0-A, against 05's 176.9 h)

| # | Line | As specified | Corrected (estimate) | Δ matrix | Δ all-in |
|---|---|---|---|---|---|
| 1 | Arm P validation every epoch, 8 draws, full val split (02 §1.6) | in no row ("seconds", 02:152) | overhead 16–26% of a P epoch (29–46% AudioMNIST); central 21% / 37.5% | **+28.4** (range +22.9 to +36.4) | same |
| 2 | Arm S validation (val top-1 per epoch) | in no row | 4% of S rows | +1.3 | same |
| 3 | P1 additions under Q7 option 1: validation in the timing runs 1.2, B2/B3 and S shape pass 1.8, one S plateau run per slot 2.2 | — | +5.2 | +5.2 | same |
| 4 | Row 13 eval | 5.0 | 3.6 central (2.6–4.6, linear/kNN on CPU; 3.6–7.6 on GPU) | −1.4 | same |
| 5 | Tabular time-cap pin (Q7 option 1) | 43.0 at (a), ≈ 90 at (b)/(c), no rule | row 10 = 43.0 in every case, validation inside it | −9.1 at (a); about −47 at (b)/(c) | same |
| 6 | LR sweep (all-in only) | 15–20 h (3-point) | per 02 §4.2: (a) 48.3 (3-point) → **2-point fires** → 32.2 (29.0 at f = 0.8); (b)/(c) 71.8 → 47.8; under the time-cap, 32.2 in every case | — | +12 to +17 at (a) |
| 7 | Seed-0 continuations (all-in only) | 5–8 h | 0 when P is projected at its cap (A27) | — | −5 to −8 |
| 8 | *Sensitivity:* B2/B3 cost vs B1 (unmeasured; 1.0 assumed) | — | 1.25× / 1.5× | +19.8 / +39.7 | more |
| 9 | *Sensitivity:* Arm S actual use of cap_S (unmeasured; ED rows imply ~20%) | — | 50% / 100% of cap_S | **+50.4 / +134.0** | more |

Rows 1–4 together take L0-A at (a) from 176.9 to **210.4 h**, which fails test (i). Adding
row 5 gives 201.3 h, which still fails, so the rule moves to SpeechCommands cuts.

### 4.3 Totals at the rule's choice

Under the tabular time-cap pin, cases (a), (b) and (c) give identical totals, because row
10 is 43.0 h by construction. Headroom is shown against 180 / 240 / 300.

| Scenario | (a) | (b) | (c) |
|---|---|---|---|
| As specified (§4.1) | L0-A 176.9 / 196.9–204.9 | L1-B 161.3 / 181.3–189.3 | L1-B 167.7 / 187.7–195.7 |
| Corrected, central, **no** time-cap, with P1 additions | L0-C 171.1 / 195.0 | **none** (closest L1-C 180.1 / 207.5) | **none** (L1-C 186.7 / 214.2) |
| Corrected, central, no time-cap, P1 as written (Q7 option 4) | L0-B 179.0 / 205.6 | L1-C 174.9 / 202.3 | **none** (L1-C 181.5 / 209.0) |
| **Corrected, central, time-cap (Q7 option 1, recommended)** | **L0-B 175.1 / 201.8**; headroom 4.9 / 38.2 / 98.2 | = (a) | = (a) |
| … + 2,048-sample val subset (Q7 option 2) | L0-B ≈ 166.6 / 193.3 | = (a) | = (a) |
| … without the P1 additions (Q7 option 3) | L0-B 169.9 / 196.6 | = (a) | = (a) |
| … + validate every 2nd epoch (a further lever, not proposed) | L0-B 167.2 / 193.8 | = (a) | = (a) |
| … low validation (16% / 29%) | L0-B 171.4 / 198.1 | = (a) | = (a) |
| … high validation (26% / 46%) | L0-B 178.9 / 205.5 | = (a) | = (a) |
| … linear/kNN probes on GPU | L0-B 177.1 / 203.8 | = (a) | = (a) |
| … B2/B3 at 1.25× | L0-C 172.7 / 200.6 | = (a) | = (a) |
| … B2/B3 at 1.25× and high validation | L0-C 176.5 / 204.4 | = (a) | = (a) |
| … B2/B3 at 1.5× | **L1-C** 165.2 / 190.7 | = (a) | = (a) |
| … Arm S at 50% of cap_S | **L1-C** 173.5 / 192.7 | = (a) | = (a) |
| … Arm S at 100% of cap_S | **none** (closest L2-C 223.3 / 242.4) | = (a) | = (a) |

**Arithmetic check.** Every passing choice in the table has an all-in of 191–206 h, so
test (ii) keeps ≥ 34 h of slack against 240 and ≥ 94 h against 300. **Test (i) is the one
that binds.**

**Wall-clock (estimate).** About 202 GPU-h is roughly 8–9 days of continuous GPU time,
likely 2–3 weeks on this laptop once cooldowns and availability are counted. The 2,664 CPU
probe fits add about 15–45 CPU-hours, which overlap the GPU queue.

### 4.4 Verdict

**Yes, the plan fits both caps, but only with the recommended pins (above all the tabular
time-cap of Q7) and a cut.** The cut depends on what P1 measures, and every cut is one the
user has already ordered:
- **at central estimates, SpeechCommands drops to SC-B (50%)**, choice L0-B, 175.1 / 201.8 h;
- if B2/B3 cost ≈ 1.25× B1, it goes to SC-C (25%);
- if B2/B3 cost ≈ 1.5× B1, or Arm S uses about half of its cap, the plan moves to **L1-C**:
  drop `jannis` and use SC-C.

**No combination passes if Arm S trains to its full compute cap.** The pilot-budget trigger
then fires at G3. This is the single largest unmeasured risk, which is why Q7 option 1
puts one Arm S plateau run per slot into P1.

Without the time-cap pin, the Table-11 cases (b) and (c) have no passing grid at central
estimates.

No new cut rule is needed. The SC-first, then tabular, then sweep order (RQ:64–66) already
covers every passing case above.

---

## 5. Class D deferrals

A deferral is safe when **no prereg sentence depends on the item**. The prereg freezes
*what* is measured and how it is scored. These items concern *how the machine survives
running it*. Each still needs a rule before the stage shown.

| Item | Source | Needed before | Why the prereg need not depend on it |
|---|---|---|---|
| D01 Dataloader workers, `persistent_workers` | `02-#27`, `56-E27` (part) | P1 | Data are in-RAM tensors. The worker count changes speed, not values, because masks come from the main process (A20). |
| D02 SDPA backend, `torch.compile`, determinism wording | `02-#29` | P1 | It affects bitwise resume claims in 06's tests, not any frozen definition. The resume test will catch a breaking op. |
| D03 Export fields (`epoch_frac`, continuation fields) | `02-#31` | P1 | Schema only. `stopped_by=diverged` is pinned in A32. |
| D04 `results.csv` schema: dedupe key with `metric`, the `flags.csv` side table, state enum | `56-E22`, `56-C7`, `56-C10`, `56-C11`, `56-C26` | P1 | Storage layout. The frozen quantities are defined in 04 and the prereg. |
| D05 Deliverable file names and schema (04's `grid.csv` vs 05's `results.csv`) | `04-C6`, `04-X11` | P2 | The 04 audit already marks it as the only item that can follow the freeze. |
| D06 Eval idempotency, torn-tail recovery | `56-E23` | P1 | Engineering correctness. |
| D07 Resume after sleep | `56-E25` | P1 | Covered in principle by 99 row 19. The mechanism is engineering. |
| D08 Sleep inhibition (`systemd-inhibit` vs this machine's elogind/runit), lid-close policy | `56-E26` | P1 | **The user must pick the lid-close policy before P1.** It is not a protocol item. |
| D09 `best.pt` rotation, directory fsync | `56-E27`, `56-C29` | P1 | Durability. |
| D10 Detecting half-finished runs | `56-E28` | P1 | Queue reconciliation. |
| D11 Queue dependencies and ordering rule | `56-E29`, `56-S11` | G3 | The queue order is a Stage-B (G3) artifact, not Stage A. |
| D12 Disk retention, prune rule, watchdog | `56-E30`, `56-B6`, `02-C16`, `56-C30` | P1 | Disk capacity (constraints.md:16). |
| D13 Determinism test that can pass (excluding timing columns) | `56-E31`, `56-C9` | P1 | Test design. |
| D14 Env fingerprint contents; driver/OS update hold | `56-E32`, `56-S23`, `56-C25` | P1 | **The user must decide on holding updates during the run window.** Cohort boundaries are disclosed, not frozen. |
| D15 GPU-idle preflight check | `56-E35` | P1 | Preflight. |
| D16 P1 preflight baseline | `56-E36` | P1 | Preflight. |
| D17 Feature cache layout | `56-E38` | P2 | Storage. Precision is pinned in A31. |
| D18 `nvidia-smi` field names | `56-E40` | P1 | Monitoring. |
| D19 Who runs the weekly cadence | `56-E41` | P2 | Operations. The scoop judge is settled by C11. |
| D20 Supervisor give-up policy | `02-#32`, `56-C8` | P1 | 06's ≤ 3 attempts stands; A09 says what follows. |
| D21 Snapshot replay (truncate, then append) | `02-C8` | P1 | Log mechanics. The snapshot *definition* is pinned (A28–A29). |
| D22 What counts as a run; ledger clocks and categories | `56-E18`, `56-E19` | P1 | Needed for C04's counting. The categories are bookkeeping. |
| D23 Clean-tree preflight vs `results/` | `56-E20` | P1 | Preflight. |
| D24 Completeness expected-rows function | `56-S17` | P2 | Derived from the frozen endpoint list. Mechanical. |
| D25 The checkpoint/resume gaps of the 02 audit §4 | `02` §4 | P1 | Engineering. A13 fixes the only protocol-facing one. |

---

## 6. Items dropped as already fixed

| # | Item | Evidence at HEAD | Residue kept as |
|---|---|---|---|
| 1 | The H2 one-sided exclusion trigger is outcome-blind (`04-X9`, `04-X10`) | 04:807, 04:852–868, 04:1190; RQ:331–338, which explicitly qualifies RQ:312–319 | the prereg lag: A65 |
| 2 | H2 needs ≥ 2 scored domains (the minimum itself) | RQ:323–329; 04:836–843, 04:1181; 99 §6.5 | the meaning of "scored": Q1 |
| 3 | 05 G3 table arithmetic | `budget.py` §1 reproduces all 27 cells exactly | its inputs: §4 |
| 4 | TS span ℓ ~ Geometric(1/4) conditioned to [1, 8] | ED:129–157 (user decision) | — |
| 5 | AudioMNIST licence = MIT | 03:701; ledger:428 | — |
| 6 | Medprobe for the four small alternates (900 / 1,075 train rows) | 03:985–991 and prereg §10.5 handle them | 02's false sentence: A30 |
| 7 | θ\* = per-domain median `frac_unstable`, from μ alone | 04:57–66, 04:760–767; prereg §6.1; first-checkpoint text marked superseded at 04:765–788 | the N wording: A52 |
| 8 | TAB drop by the ID rule, and the absolute 12 after a drop | RQ:280–291, RQ:308–313 | — |
| 9 | Absolute LR grid; S sweep horizon = 25% of cap_S (99 rows 21–22) | 05:642–648 matches 02 §4.2 | the run count: A03 |
| 10 | The 2-point sweep as L2, and its place in the order | 02:344–356; 05:653–657 (user, 2026-11-18) | the 25 h comparison: A04 |
| 11 | Budget test (i) + (ii) and the degradation order | RQ:55–69 (user, 2026-11-18) | test (ii)'s scope: C04 |
| 12 | GPU-seconds definition (99 row 20) | 02 §2.2 and 05:667–672 agree | stale 06 Flag 5: A54 |
| 13 | Checkpoint model, epoch boundaries only (99 row 19) | 02:489–498, 06 §6.3 | ED:204 wording (A60), 02:528 accDescr (A36), the mid-epoch sentence (A13) |

---

## Appendix. What was validated, and what was not

**Run, with output seen in this session:**
- `budget.py`: it reproduces 05's G3 table, and gives scenarios A–K and the
  per-correction deltas.
- `budget_extra.py` (L–Q), `budget_extra2.py` (R–T), `budget_extra3.py` (U, as written)
  and `budget_subset.py` (the 2,048-subset saving).
- `resolvability.py`, at 2,000 cells and B = 2,000 (13 s wall time). It reproduces the
  04 audit's A.1 table to within Monte-Carlo error, and adds the hybrid interval.
- Hedges J(6) = 0.8686 (gamma form).

**Taken from the audits, not re-run:**
- the H2 null pass rates and power (`04` §3.3 and Appendix A.2);
- H1 power (`04` §3.2);
- the co-occurrence enumeration (6/17, 10/44).

**Not validated:**
- No test was run. In particular, `tests/test_prereg.py::test_thresholds_verbatim` is for
  the prereg sync round (A65) to rerun.
- Every budget figure is an estimate built from planning rates and the audits' overhead
  model. None is a measurement. The three unmeasured multipliers (validation share, B2/B3
  cost, Arm S cap use) dominate the uncertainty, and only P1 can replace them.
- The tabular N range "tens of features" in A52 is stated loosely on purpose. The filed
  per-cell N should be quoted from `predictions-v1.csv` once P0 has written it.
