# Adversarial Review 2 — `cheap-signal-selection-audit`

**Reviewer:** adversarial reviewer 2 · **Date:** 2026-11-09 (live arXiv sweep run this session)
**Candidate:** rank #2 on the slate (score 80, ★ both lenses), ~220 GPU-h plan, flagged by the
editor as "the tightest fit on the slate" and "highest scoop risk on the board."

**Verdict: PROCEED-WITH-CHANGES — the stated headline is partially scooped and the budget
busts the cap; the surviving core (across-config selection validity + planning endpoints +
granularity reconciliation) is still untaken and null-robust, but only after a reframe and
a ~20% budget cut.** Score: 5.5/10 as written; ~7/10 after the required changes.

---

## 1. SCOOPING (live search, 2026-11-09)

Method: 8 arXiv Atom API queries this session (`all:"LeJEPA" AND all:"model selection"`,
`all:"JEPA" AND all:"model selection"`, `all:"SIGReg"` sorted by date, `all:"JEPA" AND
("Spearman" OR "checkpoint selection")`, date-filtered `"unsupervised model selection"`
2026, all JEPA submissions 2026-10-20→11-10, `all:"LeJEPA"` full listing,
`("imagination error" OR "rollout error") AND "planning"` Jun–Nov 2026), plus WebSearch on
the obvious phrasings. All IDs below were fetched live this session or appear in the repo's
research/ files.

### 1a. Direct partial scoop — the candidate's stated differentiator is dead

**arXiv:2610.35766** — *"Improving Signals, Declining Encoder: A Known-Answer Test of
Label-Free Monitoring in Self-Supervised Learning"* (v1 2026-10-26, v2 since; found via
`all:"LeJEPA"`; **absent from every repo research/ file** — the Nov-8 sweep missed it,
plausibly because the title contains no "JEPA" token). From the abstract, fetched live:

> "We trained LeJEPA encoders on synthetic images with known generating factors. In nine of
> ten seeds, the readability of those factors fell abruptly and stayed down … Meanwhile
> **the loss kept falling, and most of the eleven label-free signals we tracked kept
> improving and rated the declining runs better** than runs that did not decline …
> **selecting checkpoints by these signals mostly chose ones after** [the decline]."

This is an audit of the **SIGReg-inclusive LeJEPA total loss** (plus ten other cheap
signals) as a within-run monitoring/selection signal, with a known-answer ground truth and
an engineered-failure flavor. It kills, verbatim, three of the candidate's claims:

- "First selection audit to include the SIGReg term" — **false now.**
- "The metrics crisis … never [attacked] the SIGReg-inclusive total loss" — **false now.**
- Scoop defense "no 2026 paper has audited the SIGReg-inclusive total loss" — **falsified.**

It also substantially covers the adversarial arm (c): 2610.35766 *is* a
healthy-looking-degeneracy construction for LeJEPA on images, with change-point detection
thrown in. The within-run half of the candidate's granularity question now has **three**
independent negative results: r = −0.010 within runs (2610.19375), the $25 reproduction
(2608.10145), and 2610.35766 for the LeJEPA loss specifically.

### 1b. Near-neighbors eroding the gap-7 arm (none fatal, all missing from the repo)

- **arXiv:2608.11174** (*VIScore*, 2026-08, v2): compares SIGReg vs VISReg world models,
  finds the SSL-beneficial regularizer "does not help the planning," and proposes a
  composite encoder+predictor+planner score that "explains the success rate better …
  as reflected by a strong Spearman correlation" against straightness, physical-state
  probing, and empowerment. This is a competing *instrument* in the "what cheap signal
  predicts planning" lane at latent-WM scale. It does not audit training-loss selection,
  sizes, or checkpoints — but reviewer 2 of the eventual paper will ask why VIScore is not
  in the signal set. It must be.
- **arXiv:2609.33595** (*SALT state-affine transitions*, 2026-09): a model with
  1.48–2.19× **worse** one-step error that improves planning success by +10 pts on average
  across four environments — a constructive counterexample to one-step-fidelity selection
  inside the LeWM family.
- **arXiv:2609.02811** (2026-09): non-JEPA robotics, same question shape — open-loop
  rollout metric picks the wrong model in 18/24 conditions vs 5/24 for a replay metric
  (Spearman 0.774 vs 0.923).
- **arXiv:2609.36227** (2026-09): theory note that a one-step next-latent fit (LeNEPA/
  LeJEPA line) is not a rollout kernel, and that the isotropy penalty's gradient w.r.t.
  transition weights is zero — ammunition for *why* loss-based selection should fail for
  world models.
- **arXiv:2608.18746** (2026-08): Plan-Real Spearman / CEM-stage Spearman diagnostics for
  decision-metric alignment in LeWM-style planners — overlapping instrumentation for the
  planning endpoint.
- **arXiv:2602.02890** (*Self-Soupervision*, 2026-02): souping MAE/MoCoV3/MMCR/LeJEPA
  ingredients without labels — adjacent label-free selection flavor, not a loss audit.

### 1c. What is NOT scooped (verified absence, this session)

- **No independent replication of LeJEPA's across-config loss↔probe correlation at any
  scale.** `all:"LeJEPA" AND all:"model selection"` returns **zero** entries; the JEPA +
  "model selection"/"Spearman" queries return nothing on point; WebSearch finds only the
  original paper and secondary summaries (emergentmind etc.), no third-party audit.
  Notably, the search surfaced that **LeJEPA v1's own figure reports Spearman 94.52%
  (ViT-base/8, IN-1k)** while the ~0.99 figure circulates via secondary summaries "after a
  monotone transform" — consistent with slice 07's "verify before quoting" flag. The
  candidate's question text hard-codes "~0.99"; the pre-registration must pin the actual
  paper figure (sources: arxiv.org/pdf/2511.08544v1, arxiv.org/html/2511.08544v3,
  emergentmind.com/papers/2511.08544).
- **No across-size vs within-run granularity reconciliation in one controlled family.**
  The 2610.10515 (8B, across scaling curve, positive) vs 2610.19375 (LeWM, within-run,
  negative) contradiction has no adjudicating paper; the last-3-weeks JEPA scan (44
  entries, 2026-10-20→11-09) contains nothing on it.
- **No planning/probe/read-time extension of the loss-selection claim.** Branch-JEPA
  (2607.05238, already in the repo) selects checkpoints by a *dev-split Energy Score* —
  labeled-split selection, not cheap-signal selection.

### 1d. Scooping verdict

**Partially scooped.** The "first audit of the SIGReg-inclusive loss" headline and most of
the within-run arm are taken by 2610.35766 (+2610.19375, +2608.10145). The across-config
arm (the actual LeJEPA claim — ranking *hyperparameter configs*, not checkpoints), the
planning endpoint, and the granularity reconciliation remain open. The field's velocity in
this exact lane is the highest I measured anywhere in the sweep: 2610.35766, 2608.11174,
2609.33595, 2608.18746, 2609.02811, 2609.36227 are six 2026 papers circling the same
question, four of them missing from the repo's own sweep. Expected residual window:
**3–6 months, not more.**

---

## 2. FEASIBILITY — independent re-derivation from constraints.md measured numbers

Anchors (constraints.md, measured 2026-11-08): 5.4M ViT-Tiny, 32×32, AMP bf16 →
**1,390 img/s** (short bench), 1.12 GiB @ b256 / 2.18 GiB @ b512; JEPA ≈ **2–2.5×**
supervised cost; **plan at 8–9 TFLOPS sustained, i.e. discount the bench 20–30%** for
multi-hour runs; working cap 240 h planned, 300 h hard, single run ≤ 96 h, ≥3 seeds.

**CIFAR-100 JEPA epoch.** 50k/1,390 ≈ 36 s supervised × (2–2.5) = **72–90 s at bench
speed**; applying the constraints-mandated 20–30% sustained discount → **90–115 s/epoch**.

**Arm (a), selection grid** (12–14 configs × 3 seeds × 150–250 epochs, claimed "~3 h avg =
126–135 h"): a 200-epoch run costs 5.0–6.4 h at sustained speed; even 150 epochs costs
3.75–4.8 h. The claimed 3 h average is reachable **only** at bench speed with the 2.0×
multiplier and ~150 epochs — it silently drops the thermal discount that constraints.md
makes mandatory. Honest range for 36–42 runs: **160–230 h for this arm alone.**

**The STL-10 cell is unpriced and is the worst silent assumption.** STL-10's SSL split is
100k images at 96×96. At native resolution, patch 8 → 144 tokens vs the benched 64, and 2×
the images: ≥4–6× the CIFAR epoch cost, i.e. **20–30+ h per 200-epoch run** — one STL
config × 3 seeds would consume most of the arm's budget. The measured throughput anchor
exists only at 32×32/64-token geometry. The plan must either pin STL-10 to ≤64×64 with
patch ≥8 (≈2× CIFAR cost, acceptable) or drop STL to a 2-config spot-check. As written,
"CIFAR-100/STL-10" at ~3 h avg assumes hardware we do not have.

**Arm (b), ladder** (5 sizes 2M→30M × 3 seeds × 4–6 h = 60–90 h): epoch time scales
~linearly in params (constraints.md's own assumption), so the 30M rung runs ≈5.6× slower
than the benched 5.4M: ≈8.5–10.5 min/JEPA-epoch CIFAR-equivalent at sustained speed. A
6 h cap on the 30M rung buys **~35–42 epochs** — a severely undertrained top rung. That
creates a size×training-budget confound at the exact rung the "≤30M" headline rests on
(see §4). An honestly trained 30M rung (200 epochs) costs ~28–35 h/seed → 85–105 h for
that rung alone, which the budget cannot absorb. The fix (compute-matched ladder, below)
is also the scientifically correct one.

**VRAM at the largest model.** 30M encoder, b256, 64-token geometry: extrapolating the
measured 1.12 GiB (5.4M, b256) with ~6× params (weights+AdamW fp32 states ≈ +0.42 GiB)
and ~2× activation width → **≈2.4–3.2 GiB**, inside the 3.3 GiB cap only with AMP and
possibly b128/grad-checkpointing; an EMA copy (+60 MB bf16, no optimizer states) fits.
Feasible, but batch size becomes VRAM-coupled at the top rung — and batch is plausibly
*in* the selection set, so the grid and the ladder cannot share configs naively. Must be
smoke-tested in week 1, before pre-registration.

**Seeds and margins.** 3 seeds are priced in throughout — good. Longest single run ≤ ~7 h
(grid) or the 30M rung — far under the 96 h cap — good. But the total: claimed
219 h ≈ within cap; my re-derivation gives **(a) 160–230 + (b) 60–90 + (c) 24 + (d) ~0 =
~245–345 h planned**, i.e. the plan consumes the entire 60 h failed-run reserve before the
first crash, OOM, or re-run. The editor's own "~20 h under the working cap" is the most
optimistic corner of the estimate space. **As budgeted, this candidate fails the ≥20%
margin MUST.** It becomes feasible at ~190–200 h planned with: 150-epoch staged schedules
promoted per 2606.11387, STL pinned to ≤64×64 or dropped, the adversarial arm cut from 4
configs to 2 (it is half-scooped by 2610.35766 anyway), and a compute-matched ladder.

**A statistical feasibility fact the plan never states:** with n = 12–14 configs, the 95%
CI on an observed Spearman ρ = 0.9 is ≈ [0.69, 0.97] (Fisher z, SE = 1/√(n−3) ≈ 0.316).
The audit **cannot** distinguish 0.95 from 0.99 at this n — it can only detect gross
breakdowns (ρ ≈ 0.99 claimed vs ρ ≲ 0.6 observed, or vs ≈0 at planning). The paper must be
scoped as a breakdown detector, not a decimal-place verification of "0.99," and the config
count should be pushed toward 20+ via shorter staged schedules if the verification branch
is to carry any weight.

---

## 3. SO-WHAT

**Who cites it.** Both camps of landscape tension #3 (2610.10515 vs 2610.19375 — the
reconciliation is the citation each side needs); every Le*-descendant that currently
quotes the loss-selection property as a feature (the ~620-hit genre); budget-capped
practitioners who need a selection protocol; and now also 2610.35766 and 2608.11174, which
become anchors to build on rather than scoopers — *if* the framing changes (below).

**What decision changes.** If the loss ranks configs for probes but not planning:
"select encoders by loss, never world-model checkpoints" — a concrete two-line protocol,
plus validated budget-conditional selection curves (1909.03004) for the 4 GB class, which
this project itself needs for every subsequent run. If it fails everywhere beyond
linear-probe classification: the flagship claim of a 328-citation anchor paper gets a
scope correction, and labeled-dev-split selection (Branch-JEPA-style, 2607.05238) becomes
the defensible default. If it simply holds: first independent verification of a
never-replicated claim, extended to planning. Every cell of the table remains publishable
— the null-robustness-5 score survives this review.

**The 'CIFAR-scale, who cares' objection.** Half-preempted. In favor: LeJEPA itself claims
stability across scales and small-data viability; the metrics-crisis genre publishes at
exactly LeWM scale (2610.19375 is a NeurIPS 2026 workshop paper at that scale); and the
granularity question *requires* a trainable ladder, which only small compute can run as a
controlled family. Against: the claim being corrected was demonstrated at ImageNet/ViT-base
— a skeptic will say "it works at the scale people use it at; your corner is where
everything breaks." RoboJEPA's 8B-positive result makes scale-dependence a live rebuttal,
not a hypothetical. The paper can therefore establish the ≤30M corner of tension #3 and
*motivate* scale-dependence, but it cannot adjudicate the tension — the contribution
statement must say "at the one scale where a controlled family is trainable," and must not
promise the reconciliation of an 8B claim. The stated contribution "whatever structure
appears IS the reconciliation" overclaims; what appears is the reconciliation **at ≤30M**.

**Post-scoop citation position.** The "first audit" position is gone. The durable position
is: *the scope map* — one controlled family × {across-config, across-size, within-run} ×
{probe, kNN, planning} × read-times, with every prior point result (2511.08544 positive
across-config; 2610.10515 positive across-scale; 2610.19375/2608.10145/2610.35766 negative
within-run) placed as one cell of the matrix it fills in. That is still a paper the lane
lacks, and it is the honest framing of what remains.

---

## 4. RIGOR — confounds, parity traps, noise, protocol fragility

1. **The criterion itself is the documented 84%→8% endpoint (attenuation trap — the
   biggest).** The planning-success numbers that anchor the "beyond linear-probe" headline
   are exactly the endpoint 2608.10145 showed moves 84.0%→8.0% under four undocumented
   conventions. A cheap signal correlated against a noisy/fragile criterion yields an
   attenuated ρ — the audit could "discover" selection failure that is actually criterion
   unreliability. 2610.19375's r = −0.010 partially inherits this too; a reconciliation
   study that repeats it uncritically inherits it twice. **Required:** fix and publish all
   evaluation conventions up front (goal offsets, episode counts, replan frequency — the
   2608.10145 list); measure criterion reliability (seed-paired planning evaluations,
   split-half over episodes); report the criterion's noise ceiling next to every
   correlation, and attenuation-corrected ρ alongside raw ρ. Without this arm the headline
   is rebuttable in one paragraph.

2. **Range restriction / config-set gerrymandering (the parity trap in both directions).**
   Spearman over a config grid is a property of the grid. Include enough collapsed/broken
   configs and *any* signal that detects collapse hits ρ ≈ 0.9+ trivially (the LeJEPA
   figure spans wide ranges); restrict to near-optimal configs — the regime where a
   practitioner actually selects — and ρ attenuates toward 0 for *every* signal. Either
   choice manufactures the headline. **Required:** pre-register the grid as "what a
   practitioner would sweep" (the gap file's own phrase), and report correlations on (i)
   the full grid and (ii) the top-half subset, as co-primary numbers. If the claim only
   holds on the full grid, that IS the scope correction — say so.

3. **Size×budget confound in the ladder.** Capping every rung at 4–6 h undertrains the
   30M rung ~5× relative to the 2M rung (same wall-clock, 5.6× the per-epoch cost), so
   "across-size correlation" measures size-at-fixed-wall-clock, which is neither
   RoboJEPA's compute-scaling axis nor a clean size axis. **Required:** make the ladder an
   explicit compute ladder (size × epochs crossed, or iso-FLOP diagonals), and use dense
   checkpoints so each rung contributes a compute trajectory, not one point. This also
   fixes the power problem: 5 sizes × 3 seeds is n = 5 effective for an across-size ρ —
   a CI spanning most of [−1, 1]; checkpoints-as-compute-points is what makes the
   granularity claim estimable at all.

4. **Seed noise vs effect size.** At 3 seeds and CIFAR-scale probe std of ~0.3–1 pt
   (slice-documented GPU-type spread alone is up to 4 pts, 2609.32481), mid-table rank
   flips between adjacent configs are guaranteed. Headline correlations must be computed
   on seed-mean endpoints with bootstrap CIs over seeds; per-seed correlations reported in
   the appendix. Any claim of the form "signal X ranks correctly" needs a rank-stability
   statement, not just a point ρ.

5. **Read-time discipline.** The design already includes read-times (good — the At-Grok
   3–5× overstatement, 2607.06639, is the direct threat). The trap is selective reporting:
   pre-register which read-time is primary (final checkpoint; budget-conditional curves
   per 1909.03004 as secondary) before any correlation is computed.

6. **Signal-set completeness after the sweep.** The signal list (total loss, prediction
   term, SIGReg term, rank variants, intrinsic dimension, imagination error) must now
   also include VIScore (2608.11174) and the two-sided/centred rank variants (2610.09647)
   — an audit that omits the lane's newest instrument invites the "you audited a straw
   set" review. The adversarial arm should adapt 2610.35766's known-factor construction
   rather than invent one (it is now the published recipe, and citing it converts the
   scooper into scaffolding).

7. **Quote discipline on the claim under test.** Pre-register against LeJEPA's own figure
   value (v1 figure: Spearman 94.52%, ViT-base/8 IN-1k — verify against the PDF, not
   secondary summaries reporting ~0.99 after a monotone transform). Auditing a number the
   paper never printed is a rebuttal waiting to happen; slice 07 flagged this and the
   candidate's question text ignored the flag.

---

## 5. Required changes (conditions for proceed)

1. **Reframe the headline** from "first audit of the SIGReg-inclusive loss" to "the scope
   map of cheap selection signals across granularities and endpoints in one controlled
   family." Cite 2610.35766 as the within-run known-answer anchor; position arm (a)
   (across-config, real data, planning included) and the compute-ladder as what it does
   not cover. Add 2608.11174, 2609.33595, 2609.36227, 2608.18746 to the related-work and
   signal set. Update candidates.md's scoop-defense line, which is now false.
2. **Rebudget to ≤200 h planned** with the sustained-throughput discount applied
   everywhere: 150-epoch staged schedules (2606.11387) with promotion, STL-10 pinned to
   ≤64×64/patch-≥8 or demoted to a 2-config spot-check, adversarial arm cut to 2 configs,
   compute-matched ladder per §4.3. Publish the arithmetic in the pre-registration.
3. **Add the criterion-reliability arm** (§4.1) and the dual full-grid/top-half analysis
   (§4.2) as pre-registered co-primary analyses.
4. **Week-1 gates:** VRAM smoke test of the 30M rung (b128/b256, AMP, grad-ckpt) and a
   one-config wall-clock calibration run; abort to the designated first alternate
   (`sigreg-failure-map`) if the calibrated grid exceeds 200 h planned.
5. **Push the grid toward ≥20 configs** via shorter schedules if the verification branch
   is to be distinguishable from ρ = 0.9 at all (n = 12–14 cannot resolve 0.95 vs 0.99).
6. **Run first and fast.** Six adjacent 2026 papers appeared in this lane in four months;
   the residual window is 3–6 months. If the project picks this candidate, the
   pre-registration should be timestamped within two weeks.

## 6. Scoring

| Axis | Slate's score | This review | Why |
|---|---|---|---|
| Novelty | 4 | **3** | SIGReg-inclusive-loss differentiator scooped (2610.35766); within-run arm now 3× answered; across-config + planning + granularity survive |
| Feasibility | 4 | **2.5 as written / 4 after changes** | Plan omits the mandated thermal discount, prices STL-10 at CIFAR cost, and undertrains the 30M rung; busts the 20% margin |
| Null-robustness | 5 | **5** | Still the candidate's best property — every cell of the matrix is publishable |

**Overall: 5.5/10 as written; proceed-with-changes.** If the required rebudget fails its
week-1 calibration gate, kill in favor of the designated first alternate.

---

### Live-search source log (this session, 2026-11-09)

arXiv API queries q1–q8 and abstract fetches saved under the session scratchpad
(`arxiv/q1.xml … q8.xml`, `abs1–4.xml`). Web sources consulted:
[arxiv.org/pdf/2511.08544v1](https://arxiv.org/pdf/2511.08544v1) (v1 figure value),
[arxiv.org/html/2511.08544v3](https://arxiv.org/html/2511.08544v3),
[emergentmind.com/papers/2511.08544](https://www.emergentmind.com/papers/2511.08544)
(secondary ~0.99 relay), [arxiv.org/pdf/2607.05238](https://arxiv.org/pdf/2607.05238)
(Branch-JEPA dev-split selection), [arxiv.org/pdf/2602.03604](https://www.arxiv.org/pdf/2602.03604).
All new arXiv IDs cited above (2610.35766, 2608.11174, 2609.33595, 2609.02811, 2609.36227,
2608.18746, 2610.10299, 2605.06388, 2602.02890) were returned by the arXiv API this
session; all other IDs appear in the repo's research/ files.
