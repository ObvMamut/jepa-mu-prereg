# Adversarial Review 3 — `jepa-scaling-down-phase-diagram`

**Reviewer:** adversarial reviewer 3 · **Date:** 2026-11-09 (live searches run 2026-11-08/09)
**Candidate:** "Does JEPA self-sufficiency — stable non-collapsed training without a teacher
or distillation — switch off at a sharp model-size boundary within the 0.4M–30M parameter
band, and does the SIGReg objective shift that boundary downward relative to EMA?"
(candidates.md rank 3, score 80, ~215 GPU-h plan)

**Verdict: PROCEED WITH CHANGES — score 6.5/10.**
Not scooped (verified live). The question survives all four attacks, but the stated plan
fails the repo's own feasibility rubric in three places (seeds at the top of the band,
thermal discount, STL-10 cost), the "sharp boundary" framing is the weakest and least
likely branch of the question, and the headline SIGReg-vs-EMA comparison walks into a
tuning-parity trap that the candidate file never mentions. The fixes are concrete and
affordable; without them the paper is rebuttable on arrival.

Citation discipline: every arXiv ID below either appears in the repo's `research/` files
or was fetched this session via the arXiv API (marked **[live]**). Two non-arXiv items are
marked as such and treated as unreviewed.

---

## 1. SCOOPING — not scooped, but the band is being nibbled at

### Queries run (arXiv Atom API, 3 s between calls, all on 2026-11-08/09)

1. `all:"JEPA" AND all:"collapse"`, 30 newest. Top hits: 2611.06901, 2611.00427,
   2610.28458 (LocaLeJEPA), 2609.35288 (λ-JEPA), 2610.03587 (AVL-JEPA), 2610.02344
   (Drive-vs-Decay). **No collapse-vs-size map.** Everything is either a new regularizer
   or a LeWM-delta.
2. `all:"JEPA" AND ("model size" OR "scaling down" OR "phase diagram" OR "tiny")`, 30
   newest. Only 8 hits total; closest are RoboJEPA 2610.10515 (8B, scaling *up*), JEDI
   2609.07915 (JEPA-to-edge **distillation** — explicitly the regime this candidate asks
   whether we can avoid), and SCOTT/MIM-JEPA 2502.18056 **[live]** (small-*data*, not
   small-model; Flowers/Pets/ImageNet-100 at ordinary ViT sizes). **No map.**
3. `all:"SIGReg" OR all:"LeJEPA"`, 30 newest. All applications and alternative
   regularizers (λ-JEPA 2609.35288, MM-LeJEPA 2610.24681, LocaLeJEPA 2610.28458,
   UR-JEPA 2606.01443 **[live]**, LeAVJEPA 2610.06226). **No EMA-vs-SIGReg size study.**
4. Date-filtered `(all:"JEPA" OR all:"joint-embedding") AND submittedDate:[20261020 TO
   20261110]` — the window *after* the repo's sweep cutoff. ~40 hits reviewed; all
   domain transplants, VLA/control papers, and audits. **Nothing on the 0.4M–30M band.**
5. `all:"self-supervised" AND all:"collapse" AND ("model capacity" OR "sub-million" OR
   "capacity threshold" OR "smallest model")`. **One** hit: 2512.03862 **[live]**
   ("Diminishing Returns in SSL") — a single 5M ViT for segmentation, MIM pretraining,
   supervision-geometry story. Single size point, no JEPA collapse axis. Not a scoop.

WebSearch (2 queries, obvious phrasings): no JEPA size-boundary/phase-diagram paper
found. The searches surfaced:

- **tiny-jepa code-WM drafts** (eren23.github.io, non-arXiv, single-author, unreviewed,
  ~Apr 2026): a 1.1M-param JEPA for code world models reporting predictor effective rank
  (5–6/128) as the binding bottleneck and a ~700-step training ceiling traced to
  target-encoder collapse under fast EMA. This is the closest thing to a data point
  *inside* the candidate's band below 2M — but it is one size, one domain (code), one
  author, no SIGReg arm, no map. Evidence the band is being probed, not a scoop.
- **LeJEPA v3** (2511.08544, repo anchor) now shows small architectures in its tables
  (ResNet-18, ConvNeXt-Nano — i.e., ~11–15M). So the *published* LeJEPA floor sits in the
  top half of our band. The candidate's novelty therefore lives **below ~10M**, and
  especially below 2M, where no SIGReg result exists anywhere I could find.

### Near-neighbor table (what a reviewer could wave at us)

| Paper | What it is | Why it is not this question |
|---|---|---|
| 2610.32562 (repo) | 0.7M encoders, I-JEPA vs SimCLR, synthetic simulator | One size, synthetic, no size axis, no SIGReg arm |
| 2605.08241 (repo) | standard SSL collapses < ~0.5M, distillation handoff | Not JEPA, not a map — it is the *motivating* claim |
| tiny-jepa drafts (non-arXiv, unreviewed) | 1.1M code-JEPA, EMA collapse ceiling | Point observation, code domain, no comparison arm |
| 2512.03862 [live] | 5M ViT MIM small-capacity study | MIM/segmentation, single size, no collapse axis |
| 2502.18056 [live] | MIM-JEPA for small *data* | Model sizes ordinary; data axis, not model axis |
| 2609.07915 (repo/live list) | JEPA→edge distillation | Assumes a teacher — the regime the question asks to escape |
| λ-JEPA 2609.35288 (repo + [live] abstract) | backbone dimensional collapse under projector-space regularizers | A regularizer + a confound for us (see §4), not a map |

**Scooping verdict: NOT scooped as of 2026-11-09.** The specific object — a model-size ×
objective (EMA vs SIGReg) collapse map in 0.4M–30M — does not exist. But three
independent groups (2610.32562, the tiny-jepa author, JEDI's edge motivation) are
circling the band, and the field runs at ~10 JEPA papers/week. Assume a 3–6 month
half-life; the 3-objective × data-ratio crossing with a uniform battery is the
hard-to-duplicate artifact and must stay the framing.

---

## 2. FEASIBILITY — the arithmetic mostly checks, but three constraint violations hide in it

Grounding re-derived from constraints.md measured numbers: 36 s supervised epoch at 5.4M
(1,390 img/s, 50k imgs, 32², AMP bf16); JEPA 2–2.5× → 72–90 s/epoch; candidate uses
90 s/epoch at 5.4M, scaled linearly in params. I accept linear scaling above ~2M; below
~1M a utilization/dataloader floor (~15–20 s/epoch) makes tiny cells slightly
super-linear-cheap-but-not-free. Immaterial — errors are dominated by the big end.

### Their numbers vs mine (bench-rate, no thermal discount)

| Arm | Their claim | My arithmetic | Delta |
|---|---|---|---|
| (a) Screening: 6 sizes (0.4→13M, log, sum ≈ 25.5M) × 3 obj × 150 ep | 47 h | 150 × 90 s × (25.5/5.4) = 17.7 h/column → **53 h** | ~13% optimistic |
| (b) Data-ratio: 18 runs × 1.5 h | 27 h | 27 h | OK |
| (c) Promotion: 30 runs × "~3 h avg" | 90 h | **conditional — see below** | 30–180 h |
| (d) 26M anchor: 2 × 200 ep × 0.12 h/ep | 48 h (24 h/run) | 433 s/ep ✓ → 24.1 h/run, 48 h ✓ | OK |
| Total | ~212 h | **155–290 h depending on where the boundary lands** | — |

**Problem 1 — the promotion arm's cost is conditional on the result.** "10 boundary
cells × 3 seeds × 300 epochs ≈ 3 h avg" is only true if the boundary sits near ~6M.
300 epochs at 13M = 300 × 90 s × (13/5.4) = **6.0 h/run → 181 h** for the arm; at 2M it
is 0.93 h/run → 28 h. If 2605.08241's sub-0.5M figure transfers to JEPA, the boundary
cells are cheap and the plan is fine; if SIGReg-vs-EMA separation only appears near the
top of the band, arm (c) alone can treble. **Required: a pre-committed cap — promoted
cells ≤ 6.5M, with any boundary above that reported from screening + data-ratio evidence
only.**

**Problem 2 — the thermal discount is silently dropped.** Constraints.md itself says the
1,390 img/s bench "captures no thermal throttling; discount 20–30% for multi-hour runs."
The candidate's 212 h uses bench rate throughout. At −25%: 212 h → **~265 h > the 240 h
planned cap**, i.e., the plan spends the mandated failed-run reserve before anything
fails. (Partially offset because 90 s/epoch is already the 2.5× end of the JEPA-overhead
range — but the EMA arm genuinely sits at the expensive end, so the cushion is thin.)
**Required: trim ~40–60 h.** Cheapest cut: screening at 150 epochs is over-provisioned —
collapse onset is an early-training phenomenon (2610.02344; the sibling
`sigreg-failure-map` candidate screens at 50 epochs). 75-epoch screening saves ~26 h;
dropping or shrinking the 26M anchor saves up to 48 h.

**Problem 3 — the seed rubric is violated exactly where the question's band ends.**
Constraints.md MUST: "≥3 seeds for every headline number." Arms (a), (b), (d) are
1-seed. For screening that is defensible *if* the phase diagram presents 1-seed cells as
screening and all claims ride on 3–5-seed promoted cells. But the **26M anchor column is
1 seed × 2 objectives and is unavoidably a headline number** ("self-sufficiency holds at
the top of the band") — and making it rubric-compliant costs 3 × 2 × 24 h = **144 h,
which is unaffordable**. There is no honest configuration in which the paper reports a
0.4M–**30M** band: at bench rate +thermal, 3-seed coverage above ~15M does not fit in
240 h together with the rest of the design. **The question's band overstates what the
budget delivers. Re-scope the headline claim to 0.4M–13M** (where 3 seeds everywhere
reported is affordable), and either drop the 26M column or label it explicitly as a
1-seed existence anecdote excluded from all claims.

**VRAM check at the top.** Measured: 5.4M (d=192) peaks 1.12 GiB @ b256, 2.18 GiB @
b512. A 26M ViT at depth 12 is d≈430 (~2.2×): params-side with AMP+AdamW ≈ 0.5 GiB,
+EMA copy ~0.06–0.12 GiB (no grads/optimizer), activations ~2.2× → projected peak
**~2.6–2.9 GiB @ b256 at 32² — fits under 3.3 GiB**; b512 (~4.5+ GiB) does not, which is
fine since measured throughput was already achieved at b256. So the 26M column fails on
GPU-*hours*, not VRAM.

**Problem 4 — STL-10 is a silent hardware assumption.** The gap sketch says
"CIFAR-100/STL-10," and the run matrix never costs STL-10. At native 96², patch 4 →
576 tokens vs 64: ~9× FLOPs and activation memory per image, ~2× images (100k unlabeled
split) → an STL epoch ≈ **18–20× a CIFAR epoch**. At 26M that is ~2.2 h/epoch
(bench-rate) and activations alone likely exceed 3.3 GiB at any useful batch. Nothing in
the 212 h plan can absorb STL-10 at native resolution above ~5M params. **Required:
pre-commit to STL-10 downsampled (48² or 64², stated in the paper) or restrict STL cells
to ≤6.5M; re-cost whichever is chosen.** As written, the plan quietly assumes compute we
do not have.

**Wall-clock/uptime:** 212–265 GPU-h = 9–11 days of 24/7; realistically 3–4 weeks with
failures. Longest single run 24 h (30 h thermal-adjusted) « 96 h cap ✓. Checkpoint/resume
mandatory ✓ (standard). Disk: CIFAR/STL + checkpoints for ~100 runs « 60 GB ✓.

**Feasibility verdict:** the skeleton is genuinely affordable — this is one of the few
designs on the slate where the small end costs minutes — but the stated plan violates
the repo's own rubric at the 26M/1-seed corner, ignores its own thermal-discount
instruction, and hides an 18× dataset-cost assumption. All fixable by re-scoping;
none fatal.

---

## 3. SO-WHAT — real, but the citable object is not the one in the headline

**Who cites it.** (i) The tiny-JEPA genre — the gap file calls it the fastest-growing
2026 genre — currently picks model sizes blind; a size-selection citation ("why
ViT-Tiny") has a concrete consumer base. (ii) The edge/MCU line: 2605.08241 hands off
"below ~0.5M you need a distillation teacher" — JEDI (2609.07915) is already building
distillation pipelines; a demonstration that SIGReg extends self-sufficiency below the
EMA floor would be cited by anyone trying to skip the teacher. (iii) The Le* migration
debate: LeJEPA's published floor is ResNet-18/ConvNeXt-Nano (~11–15M); whether its
no-teacher claim survives at 1M is a scope question both the Balestriero camp and the
VISReg/λ-JEPA critics (2606.02572, 2609.35288) need answered. (iv) The 2112.10740
masked-vs-joint-embedding small-data ranking is still quoted in 2026 introductions; the
matched small-MAE arm retests it post-LeJEPA.

**What decision changes.** Boundary exists + SIGReg shifts it down → objective choice
becomes size-conditional ("below X use SIGReg, EMA is unsafe"), and sub-1M edge JEPA
without a teacher gets a go. No boundary anywhere → 2605.08241's claim does not transfer
to JEPA, the distillation-for-edge pipeline is partially unnecessary, and LeJEPA's
small-scale claims gain a floor-free extension. Both branches are decision-relevant;
the null is bounded by the four colliding repo claims (2605.08241, 2209.15007,
2112.10740, 2511.08544) exactly as candidates.md argues.

**The "CIFAR-scale, who cares" objection.** This candidate dodges it better than most:
the small-scale regime is the *object of study*, not a proxy for ImageNet. But a
sharper version of the objection lands anyway: **a boundary located on CIFAR-100 is a
property of (JEPA × that dataset), not of JEPA.** The model/data-ratio arm is supposed
to preempt this and is far too thin to do so — 2 data scales × 1 seed is decoration, not
a crossed axis. Two consequences: (1) the paper must claim the *existence/structure* of
a boundary and the *sign of the SIGReg shift* — which can plausibly generalize — and
never absolute parameter thresholds, which certainly do not; (2) either expand the
data-ratio arm to 3 scales × 3 seeds at the boundary sizes (~+25 h, affordable after the
26M cut) or drop it and scope the claim to fixed data honestly.

**The deeper so-what weakness:** the headline is phrased as "is there a *sharp*
boundary?" — the branch the gap file itself rates most likely to fail ("the boundary may
be mushy"). If the answer is "gradual degradation, no phase line" (my prior: likely,
given 2209.15007 shows *partial* dimensional collapse varying continuously with
model/data ratio), the paper's actual citable objects are the dose-response curves and
the SIGReg-vs-EMA separation. Those are good objects! But then the question should be
built around them, with sharpness as a tested secondary hypothesis — not the reverse.
As phrased, the headline bets on the least likely outcome.

---

## 4. RIGOR — one trap that could sink it, four that are manageable

**(R1) The tuning-parity trap across sizes — the big one, unaddressed in the candidate
file.** The headline comparison (EMA vs SIGReg per size) is only meaningful if both
objectives are *fairly tuned at every size*. But optimal LR, EMA momentum, SIGReg
weight, and predictor proportions all shift with width — and the repo's own evidence
says the shifts are not cosmetic: at 0.7M, widening the predictor to encoder width
**reverses the I-JEPA-vs-SimCLR ordering at every seed** (2610.32562); landscape tension
#10 says small-scale orderings are convention-fragile in general. A "boundary" measured
under one recipe transferred down the ladder can be entirely an artifact of recipe
transfer — and whichever camp loses (EMA or SIGReg) will say exactly that in a rebuttal.
The 2003.08505 tuning-parity discipline the repo invokes elsewhere is *absent from this
candidate's run matrix*. **Required:** (i) per-size LR mini-sweep at screening (3-point;
nearly free below 5M, ~+8–12 h overall); (ii) a pre-registered predictor-proportion
policy (fixed ratio to encoder width) plus a sensitivity check at 2 sizes straddling the
boundary (the 2610.32562 landmine); (iii) EMA momentum either swept coarsely per size or
set by the μ-matching logic of 2610.02344 — and the choice pre-registered.

**(R2) "Model size" is not one axis.** Width-scaling and depth-scaling at equal param
count have different collapse behavior (per-mode dynamics, 2610.02344; λ-balance across
layers, 2609.35288). A ladder that mixes them reports a curve in 2D as a point on a 1D
axis. **Required:** one declared scaling policy (recommend width-only at fixed depth
12, matching the measured reference workload), with a 2-cell depth-variation check so a
reviewer cannot claim the boundary is a depth artifact.

**(R3) Where collapse is measured decides the result.** λ-JEPA (2609.35288, abstract
fetched live) shows projector-space regularizers can leave the **backbone** at low
effective rank while the regularized embedding looks healthy — and SIGReg lives
post-projector while the EMA arm typically has no projector. Measuring the two arms at
different interfaces makes the comparison apples-to-oranges by construction; UR-JEPA
2606.01443 **[live]** further shows two regularizers at *matched accuracy* with
structurally different projected spectra (near-flat vs 4–5 orders-of-magnitude drop at
index ~20/32), i.e., spectrum-based "collapse" verdicts are regularizer-shaped.
**Required:** the collapse battery runs at the backbone output (the representation a
user would take downstream) for all three objectives, with embedding-dim-normalized
metrics (effective rank at d=96 and d=512 are not comparable raw numbers).

**(R4) The battery itself is under indictment — lean on known-answer signals.** The repo
already documents rank rising under degradation (2610.09647) and probe+rank healthy at
zero instance bits (2608.20516). A live find sharpens this: 2610.35766 **[live]**
trained LeJEPA on synthetic data with known factors, watched factor readability fall
abruptly in 9/10 seeds, and reports that **most of eleven label-free signals kept
improving and rated the declining runs as better**, with change-point detectors missing
the onset. For a paper whose *entire deliverable is a collapse map*, the instrument
risk is first-order. The candidate's battery (two-sided rank + retrieval-bits +
probe/kNN) is the right mix, but the paper must pre-register probe/kNN (label-based) as
the primary order parameter and demote spectral signals to secondary, or a reviewer
armed with 2610.35766 can question every cell of the diagram.

**(R5) Seed noise vs effect size at the boundary.** Near a phase boundary the honest
statistic is **collapse frequency across seeds**, and 3 seeds cannot distinguish
p=0.3 from p=0.7. Meanwhile the deterministic noise floor is ~1 std per cherry-picked
seed (2109.08203) and up to 4 probe points across GPU types (2609.32481) — comparable to
the probe-accuracy drop that defines a "soft" boundary. **Required:** 5 seeds in
boundary-straddling cells (cheap: these are 0.9–3 h runs; ~+20–30 h, funded by the 26M
cut), boundary reported as a per-cell collapse-probability band, and one GPU, fixed
precision, deterministic flags documented — the single-GPU setup conveniently removes
the GPU-type axis, which should be stated, citing 2609.32481's measurement.

**(R6) Protocol fragility — could 84%→8% happen here?** The 2608.10145 collapse was
planner/eval conventions in world models; this design's endpoints (probes/kNN/
retrieval-bits on CIFAR) are less fragile, but the direct analogue exists: **the
threshold choices in the collapse battery ARE the phase diagram.** Move the effective-
rank or retrieval-bits cutoff and cells flip. Mitigation is the same as the cure for the
mushy-boundary risk: dose-response curves as the primary published object (threshold-
free), the binary diagram as a derived view with thresholds pre-registered, plus probe-
protocol conventions (probe epochs, augmentation at probe time, normalization) stated in
prose per the 2608.10145 lesson. Also pre-register the MAE-arm comparison convention
(matched epochs vs matched FLOPs — MAE's decoder makes per-epoch cost different), or the
2112.10740 retest is ill-posed.

---

## Required changes (condition for proceed)

1. **Re-scope the band to 0.4M–13M** for all headline claims; 26M column dropped or
   explicitly demoted to a 1-seed, no-claims appendix anecdote. (Fixes the ≥3-seed MUST;
   frees ~48 h.)
2. **Invert the headline:** primary deliverable = dose-response curves + the
   SIGReg-vs-EMA shift (sign and magnitude); "sharp boundary" becomes a pre-registered,
   tested hypothesis with an explicit order parameter and sharpness criterion.
3. **Tuning-parity protocol across sizes** (R1): per-size LR mini-sweeps at screening,
   pre-registered predictor-proportion policy + 2-size sensitivity check, pre-registered
   EMA-momentum policy. Without this the headline comparison is rebuttable by either camp.
4. **Measure collapse at the backbone for all arms; label-based probes as primary order
   parameter** (R3, R4; cite 2609.35288 and 2610.35766 as the reason).
5. **5 seeds in boundary cells; boundary reported as collapse probability** (R5).
6. **Budget repair for the thermal discount:** screening at 75–100 epochs (collapse
   onset is early), promotion cells capped at ≤6.5M, target ≤225 h bench-rate so the
   plan survives a 25% throttle inside the 240 h cap.
7. **STL-10 either downsampled (48²/64², stated) or restricted to ≤6.5M cells — and
   actually costed.** Declare the width-only scaling policy (R2).
8. **Re-run the scoop sweep at commit time** specifically for: the tiny-jepa author
   (code-WM drafts could become an arXiv paper), 2610.32562 follow-ups, and any
   "LeJEPA/SIGReg at the edge" entries.

## Scorecard

| Attack | Result |
|---|---|
| Scooping | **Survives.** 5 arXiv API queries + 2 web searches, incl. post-sweep date window: no size×objective collapse map exists. Nearest: 2610.32562 (0.7M, synthetic, one size), unreviewed 1.1M code-JEPA drafts (non-arXiv), LeJEPA's own ~11–15M floor. Band is being circled; 3–6 month window. |
| Feasibility | **Survives with repairs.** Core arithmetic honest within ~13%; but 26M+3-seeds is unaffordable (144 h), thermal discount unapplied (212→~265 h > 240 cap), promotion cost conditional on the result (30–180 h), STL-10 silently assumed at 18–20× CIFAR cost. VRAM fits at ≤26M/b256/32². |
| So-what | **Adequate, misframed.** Real citing constituencies (tiny-JEPA genre, edge handoff of 2605.08241, Le* scope debate); dodges "CIFAR-scale" better than most since small scale is the object of study — but absolute thresholds won't generalize and the sharp-boundary headline bets on the least likely branch. |
| Rigor | **One major trap (tuning parity across sizes, unaddressed), five manageable ones.** The 84%→8% analogue here is threshold choice in the collapse battery; curable by dose-response-first reporting + pre-registration. Instrument risk sharpened by live find 2610.35766. |

**Final: proceed-with-changes, 6.5/10.** Weaker than its candidates.md billing (rank 3,
NR 5): the null is bounded, but the plan as written violates the rubric it was scored
against, and the comparison at the heart of the headline is not yet fair. With changes
1–7 it is a solid, defensible, genuinely unscooped paper; the first alternate
(`sigreg-failure-map`) should take its slot only if the project cannot stomach the
re-scoped, less-grandiose band.
