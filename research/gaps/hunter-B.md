# Gap Hunt — Hunter B: what nobody says

**Compiled:** 2026-11-08, from `research/literature/00-landscape.md`, slices 01–08, and
`research/constraints.md`. Lens: structural holes the field's framing hides, cross-domain
transfers never attempted, missing scientific analyses (scaling-down behavior, collapse
boundaries, sensitivity maps), evaluation blind spots, and "everyone assumes X but no one
has checked at small scale."

**Grounding rule obeyed:** every arXiv ID below appears in slices 01–08 (none from memory).
Every candidate was checked against slice 06's post-cutoff sweep and its explicit
already-taken list; where a 2026 paper grazes a gap, the differentiation is stated.
Feasibility is scored against constraints.md (4 GB VRAM / ≤300 GPU-h / ≤30M params / ≥3 seeds);
anything secretly requiring ImageNet-1k+ or video pretraining was discarded or scored ≤2
and cut.

---

## Ranked summary (novelty × feasibility)

| # | Gap | Type | Feas | Nov | N×F |
|---|-----|------|------|-----|-----|
| 1 | The μ-ratio as a cross-domain predictor of when JEPA pretraining helps | cross-domain-transfer | 4 | 5 | 20 |
| 2 | The SIGReg failure map: collapse boundary of the field's default regularizer | missing-analysis | 5 | 4 | 20 |
| 3 | Encoder or predictor: a provenance decomposition of small-scale JEPA value | structural-hole | 5 | 4 | 20 |
| 4 | Mask unrecoverability as a cross-modal predictor (folklore → measurement) | cross-domain-transfer | 5 | 4 | 20 |
| 5 | Auditing LeJEPA's loss-as-model-selection claim, with read-time validity | under-ablated-claim | 5 | 4 | 20 |
| 6 | The scaling-down map: JEPA collapse and performance across 0.4M–30M params | missing-analysis | 5 | 4 | 20 |
| 7 | The predictor sensitivity map on real data | under-ablated-claim | 5 | 4 | 20 |
| 8 | Environment-level queries for tiny world models (WorldTest transplant) | cross-domain-transfer | 4 | 4 | 16 |
| 9 | Late-training JEPA dynamics: the regime after the linearization breaks | missing-analysis | 4 | 4 | 16 |
| 10 | Action-free latent world models at tiny scale | structural-hole | 4 | 4 | 16 |
| 11 | A variance budget for the LeWM-delta treadmill | missing-analysis | 5 | 3 | 15 |
| 12 | Adjudicating the H-JEPA redundancy contradiction on CPU-cheap worlds | stated-open-problem | 5 | 3 | 15 |
| 13 | The predictability-bias help/harm boundary with plantable features | stated-open-problem | 5 | 3 | 15 |
| 14 | A fixed-target, audited small-scale JEPA benchmark (the missing airbench) | structural-hole | 5 | 3 | 15 |

---

## 1. The μ-ratio as a cross-domain predictor of when JEPA pretraining helps

- **Type:** cross-domain-transfer
- **Evidence:** Drive-vs-Decay derives a per-mode stability ratio μ = γ/σ that *factorizes
  into a data-side and a predictor-side term*, validated on 800+ tabular configs and CIFAR/STL
  (arXiv:2610.02344). Entirely separately, the "when does JEPA help at all?" pile has grown
  without any mechanism: benefit is a property of the *backbone*, not the dataset, in time
  series — "mechanism of backbone-dependence unexplained — an open problem handed to the
  community" (arXiv:2609.31680); flat negatives on 147 tabular datasets (arXiv:2609.25541)
  and longitudinal EHRs (arXiv:2610.29528); near-chance OOD in lung ultrasound
  (arXiv:2609.16551). Slices 02, 06 and 08 all state "no predictive theory of domain fit
  exists." Nobody has connected the two literatures.
- **Why it matters:** a pre-training-time, compute-free predictor of transplant benefit would
  be cited by every modality-transplant paper (the ~620-hit "X-JEPA" genre) and would change
  the go/no-go decision for practitioners before they burn compute. It would also be the first
  external validity test of the field's only quantitative dynamics theory.
- **Why plausibly open:** the sweep (slice 06) shows the theory camp iterating on μ and
  regularizers, and the transplant camp producing negatives, with zero cross-citation between
  the two questions; 2609.31680 is two months old and explicitly hands the mechanism over.
- **Attack sketch:** compute the data-side term of μ (token/patch correlation spectra under the
  chosen tokenizer and mask) and the predictor-side term for each backbone, on CPU, before any
  training. Pre-register predicted sign/ordering of JEPA-pretraining benefit across a grid of
  (backbone × dataset) pairs drawn from UCR/UEA, SpeechCommands, and small tabular sets —
  exactly the regime where full pipelines cost 0.34–3.64 GPU-h per dataset (arXiv:2410.05016)
  or one V100 at batch 32 (arXiv:2509.25449). Run matched pretrain-vs-scratch comparisons at
  3 seeds and score the prediction. A validated predictor is a field-level tool; a clean
  falsification ("μ governs collapse but not benefit") is still the first mechanism-level
  answer to 2609.31680's open question.
- **Feasibility: 4** — dozens of small runs across three modalities; each run minutes-to-hours;
  breadth of engineering is the only cost. No large pretraining anywhere.
- **Novelty: 5** — neither slice 06 nor any slice shows anyone using training-dynamics theory
  to predict transplant outcomes; the two literatures do not currently touch.
- **Main risk:** μ is an *early-training collapse* quantity; downstream benefit may be governed
  by something it cannot see (null-result risk moderate). Mitigation: the null is itself the
  first published test of the leading hypothesis for a question three papers name as open.

## 2. The SIGReg failure map: collapse boundary and small-regime sensitivity of the field's default regularizer

- **Type:** missing-analysis
- **Evidence:** SIGReg is now the default anti-collapse mechanism of the entire Le* ecosystem
  (arXiv:2511.08544, 2603.19312, 2608.27395, 2609.37798, 2607.00958). Its small-regime failure
  modes are *stated but never mapped*: LeWM's own limitation — "low data diversity weakens
  SIGReg in simple, low-dimensional environments where matching a high-dimensional Gaussian
  prior is harder" (arXiv:2603.19312); VISReg's claim that SIGReg "suffer[s] from vanishing
  gradients under collapse" (arXiv:2606.02572), which slice 04 notes is "apparently untested
  at small scale by anyone yet." The 2026 follow-ups (KerJEPA arXiv:2512.19605, Sub-JEPA
  arXiv:2605.09241, VISReg) open alternative design spaces without characterizing when the
  original fails.
- **Why it matters:** thousands of GPU-hours per week are being spent on SIGReg-regularized
  training (slice 06: ~10 JEPA papers/week); a practitioner map "SIGReg is safe when
  (embedding dim, batch size, slice count, data diversity) ∈ R, fails like *this* outside"
  would be cited by every Le*-descendant paper and would adjudicate the VISReg critique. This
  is exactly the "phenomenon used daily but never characterized" category.
- **Why plausibly open:** slice 06's taken-list covers anti-collapse *alternatives*
  (2608.17542, 2609.37441) and geometry debates, not an operating-envelope study of SIGReg
  itself; the vanishing-gradient claim sits unverified in a single paragraph of 2606.02572.
- **Attack sketch:** grid over embedding dimension × batch size × number of random projections ×
  data diversity, on three substrates: synthetic latent worlds (minutes/run, following
  arXiv:2609.21656's setup), CIFAR-10 subsets, and LeWM's own low-diversity control
  environments. Measure collapse onset with two-sided spectral monitoring (arXiv:2610.09647)
  plus retrieval-bits (arXiv:2608.20516). Directly test the vanishing-gradient claim by
  initializing from deliberately collapsed states and logging SIGReg gradient norms vs
  recovery time — hours of compute total. Deliver the phase map and a failure taxonomy at
  3 seeds per boundary cell.
- **Feasibility: 5** — tiny models, tiny data, mostly minutes-scale runs; the EMA-free objective
  halves memory on our card.
- **Novelty: 4** — the failure regime is *named* by the method's own authors, which both
  legitimizes and slightly exposes the gap (they may map it themselves).
- **Main risk:** scoop by the Balestriero-lab pipeline; null risk is that SIGReg is robust
  across the whole feasible grid — publishable as a negative, but less cited than a boundary.

## 3. Encoder or predictor: a provenance decomposition of where small-scale JEPA value lives

- **Type:** structural-hole
- **Evidence:** the field's framing is "JEPA pretrains encoders," yet: the usually-discarded
  JEPA *predictor* transfers across encoder families via a closed-form projection fit on 500
  images and rescues occlusion robustness (arXiv:2607.16274); frozen DINOv2 + a trained
  predictor beats V-JEPA at forecasting (arXiv:2507.19468) and underpins DINO-WM
  (arXiv:2411.04983); FAIR's own component study finds design choices dominate the objective
  (arXiv:2512.24497), and slice 06 notes "whether the recipe's rankings hold at 4GB scale is
  exactly the kind of replication question left open." Slice 08 calls "JEPA pretraining
  produces better encoders" *the weakest link in the chain of claims*.
- **Why it matters:** whoever answers "which component carries the value at small scale"
  changes what everyone reuses (frozen encoders vs ported predictors), settles landscape
  tension 7 at the one scale where it can be run factorially, and redirects the dozens of
  transplant papers that currently pretrain encoders by default.
- **Why plausibly open:** 2607.16274 ported predictors between *released large checkpoints*;
  nobody has run the full factorial (encoder provenance × predictor provenance) with matched
  training at any scale — slice 06's taken-list contains no such decomposition.
- **Attack sketch:** at CIFAR/STL (probe endpoints) and on the LeWM suite (planning endpoints),
  train the factorial: encoders {JEPA-pretrained, contrastive, supervised, frozen-random} ×
  predictors {jointly trained, ported from another encoder's training, freshly trained on
  frozen features}. Precompute frozen features once; multi-seed predictor training is then
  nearly free (the arXiv:2609.39235 pattern: a ~5.5M predictor at batch 4 on one GPU).
  Decompose endpoint differences into encoder-borne vs predictor-borne parts, mirroring
  2610.19375's error decomposition. Report where the 2607.16274 porting result does and does
  not reproduce when everything is matched and small.
- **Feasibility: 5** — frozen-feature caching makes the matrix cheap; every cell is minutes-to-
  hours; the whole program fits in tens of GPU-hours.
- **Novelty: 4** — the question is named (tension 7) but the factorial instrument has not been
  built by anyone in slices 01–08 or the sweep.
- **Main risk:** messy interactions (value may be non-decomposable, architecture-specific);
  mitigate by pre-registering the decomposition metric and reporting the interaction term as
  a first-class result.

## 4. Mask unrecoverability as a cross-modal predictor: turning mask folklore into a measured quantity

- **Type:** cross-domain-transfer
- **Evidence:** masking is theorized for images only — the wavelet null-space/unrecoverability
  account, validated with 151 ImageNet-100 runs (arXiv:2609.32481) — and folklore everywhere
  else: the audio literature *directly self-contradicts* (curriculum masks needed,
  arXiv:2311.15830, vs random-is-fine, arXiv:2507.02915, while arXiv:2405.08679 shows
  image-domain choices actively fail on audio); EEG got one isolated ablation
  (arXiv:2609.33487); transplants live or die on tokenizer+mask (arXiv:2404.16432,
  2408.02514, 2610.19411). Slice 06 states "principled mask design from data statistics
  remains open," and the landscape calls this "cited as open by nearly every slice yet
  attacked by almost nobody."
- **Why it matters:** a pre-training-time score that *predicts* mask quality across modalities
  converts the single most important JEPA design choice (per arXiv:2301.08243) from trial-and-
  error into measurement; every future transplant paper would compute it. It would also
  resolve a standing published contradiction (the three audio papers).
- **Why plausibly open:** the sweep's taken-list covers masking *ablations* (2609.32481,
  2609.33487) — both are within-modality; nobody has tested the 2609.32481 score as a
  cross-modal *predictor*, which is the part that generalizes.
- **Attack sketch:** compute unrecoverability scores (in modality-appropriate bases: wavelets
  for spectrograms and IMU per arXiv:2610.19411's tokenization, spline/Fourier atoms for UCR
  series) for a family of mask geometries in each of 2–3 cheap modalities — all on CPU,
  before training. Pre-register the predicted mask ordering per modality, including a
  prediction for which of the contradictory audio claims should win at SpeechCommands scale.
  Then run matched small JEPA pretrains (3 seeds per mask × modality) to score the
  predictions. Include frozen-target arms, because 2609.32481's own control shows mask
  effects act *through* EMA dynamics (19 pts → 1.5 pts), and an EMA-free (SIGReg) arm to test
  whether the score survives the Le* recipe.
- **Feasibility: 5** — scores are CPU-side; the training grid is SpeechCommands/UCR/IMU scale
  (slice 02 confirms all are 4GB-sized).
- **Novelty: 4** — theory exists for one modality; the transfer-as-predictor move is untouched.
- **Main risk:** the linear-measurement/wavelet model may simply not port off images (basis
  choice per modality is itself a research question); null risk real but bounded — a modality
  where the score fails is direct evidence about the theory's scope, which the theory paper
  itself flags as open.

## 5. Auditing LeJEPA's loss-as-model-selection claim — and the read-time validity of JEPA health metrics

- **Type:** under-ablated-claim
- **Evidence:** LeJEPA claims its training loss is a practical model-selection signal
  (~0.99 Spearman with ImageNet probe accuracy; slice 07 explicitly warns the figure "comes
  from the paper's figures as relayed by secondary summaries — verify before quoting," and
  notes it is "demonstrated for linear-probe classification, not for world-model/planning
  quality") (arXiv:2511.08544). Meanwhile the adjacent selection signals have all failed
  audits: one-step fidelity decorrelates from planning at r = −0.010 (arXiv:2610.19375,
  independently arXiv:2608.10145), probe+rank read healthy at zero instance bits
  (arXiv:2608.20516), rank *rises* under degradation (arXiv:2610.09647), and metrics read at
  the wrong training time overstate converged values 3–5× (arXiv:2607.06639). RoboJEPA claims
  the opposite at 8B scale (arXiv:2610.10515) — landscape tension 3, unadjudicated.
- **Why it matters:** if the claim holds at small scale, the field gets its first trusted
  cheap selection signal (every 300-GPU-hour lab needs one); if it fails outside linear-probe
  classification, a flagship claim of the year's anchor paper gets its scope corrected. Either
  way it is cited by both sides of tension 3.
- **Why plausibly open:** slice 06's metric-crisis cluster attacks one-step fidelity and
  rank, not the *SIGReg-inclusive total loss*; no slice contains an independent test of the
  0.99 figure at any scale, nor any test against planning endpoints.
- **Attack sketch:** train grids of LeJEPA (CIFAR/STL, ViT-Tiny) and LeWM-class configs across
  the hyperparameters a practitioner would actually select over; log full trajectories of
  total loss, prediction term, SIGReg term, rank variants, intrinsic dimension. Score Spearman
  of each signal against (a) linear/kNN probes and (b) planning success, at multiple read-times
  and budgets — an At-Grok-style (arXiv:2607.06639) measurement-validity audit transplanted to
  JEPA selection. 3 seeds per config; probes cost minutes at this scale (arXiv:2501.18452),
  planning evaluation is CPU-side. Report budget-conditional selection curves per
  arXiv:1909.03004.
- **Feasibility: 5** — this is precisely the "science over scale" lane; nothing exceeds hours
  per run.
- **Novelty: 4** — a heavily-cited, never-independently-verified claim with a scale/task scope
  nobody has probed.
- **Main risk:** confirmation null — the loss may track probes perfectly at our scale (still
  the first independent verification, but quieter); overlap-adjacent to the known metric-crisis
  lane, so the framing must stay on the *loss-as-signal* claim and read-time validity, which
  no 2026 paper touches.

## 6. The scaling-down map: JEPA collapse and performance across the 0.4M–30M band

- **Type:** missing-analysis
- **Evidence:** four published claims collide exactly in the consumer-GPU band and nobody has
  run the map: standard SSL collapses outright below ~0.5M params (arXiv:2605.08241); SimSiam's
  partial collapse depends on model/data ratio (arXiv:2209.15007); masked objectives beat
  joint-embedding at small data as of 2021 (arXiv:2112.10740); LeJEPA claims small-data
  in-domain viability (arXiv:2511.08544). Landscape thin-area 4: "no JEPA collapse-vs-size map
  published." The closest 2026 work is a 6M-param domain application (arXiv:2608.30594) and a
  0.7M synthetic-simulator study (arXiv:2610.32562) — neither is a map.
- **Why it matters:** every tiny-JEPA paper (the fastest-growing genre per slice 06) currently
  picks model sizes blind; a collapse/self-sufficiency boundary with budget-performance curves
  de-risks the whole genre and would be the standard citation for "why ViT-Tiny." It also
  retests the 2021 masked-vs-joint-embedding ranking after the LeJEPA recipe change — a
  ranking the field still quotes.
- **Why plausibly open:** the sweep's small-scale entries are deltas and diagnostics, not maps;
  the band is named open in slices 04, 05 and the landscape, with no taker through Nov 2026.
- **Attack sketch:** width/depth sweep from 0.4M to 30M params on CIFAR-100/STL-10 plus
  subsampled variants (to vary the model/data ratio per arXiv:2209.15007), crossing two
  objectives (EMA I-JEPA-style vs SIGReg LeJEPA-style) and a small-MAE baseline (to retest
  arXiv:2112.10740). Measure collapse two-sidedly (arXiv:2610.09647) plus retrieval-bits
  (arXiv:2608.20516) plus probes, 3 seeds per cell, with staged promotion (arXiv:2606.11387)
  to keep the grid inside budget. Deliver the boundary: where JE training becomes
  self-sufficient, and whether SIGReg moves the boundary relative to EMA.
- **Feasibility: 5** — sub-5M models train in minutes; the measured reference workload in
  constraints.md puts even 800-epoch ViT-Tiny JEPA at 20–30 h, and most of the grid is far
  smaller.
- **Novelty: 4** — loudly named open, which cuts both ways; no evidence anyone has started.
- **Main risk:** grid discipline (combinatorial blow-up) and the "visible gap" scoop risk;
  scientific risk is a boring monotone map — mitigated because either outcome (sharp boundary
  vs none) contradicts one of the four published claims.

## 7. The predictor sensitivity map on real data: the most load-bearing, least-ablated component

- **Type:** under-ablated-claim
- **Evidence:** at 0.7M params, widening the predictor to encoder width *reverses the
  I-JEPA-vs-SimCLR ordering at every seed* — in a synthetic simulator, with "whether the
  predictor-width effect transfers to natural images" stated open (arXiv:2610.32562).
  Identity-biased predictor attention (ResidualPred) improves rank and accuracy
  (arXiv:2610.02344); a near-identity predictor is the key inductive bias behind JEPA's
  emergent time-series clustering (arXiv:2511.09783); predictor theory covers only
  unconditional linear predictors (arXiv:2102.06810), and slice 04 lists "the
  depth/capacity/conditioning trade-off of the predictor is unresolved." Standard proportions
  are inherited from ViT-B-scale convention (arXiv:2301.08243).
- **Why it matters:** every JEPA config on earth sets predictor width/depth by convention; if
  small-scale rankings flip with it (as 2610.32562 shows synthetically), then *published
  small-scale JEPA-vs-baseline orderings are unsafe*, and the map becomes the default
  citation for configuring any ≤30M JEPA.
- **Why plausibly open:** the sweep's taken-list includes the width ablation (synthetic only)
  and ResidualPred; the real-data factorial (width × depth × identity-bias × conditioning ×
  objective) exists nowhere.
- **Attack sketch:** factorial predictor study at ViT-Tiny on CIFAR/STL (probes) and on one
  LeWM environment (planning): width ratio {1/4, 1/2, 1, 2} × depth {2, 6, 12} ×
  {vanilla, ResidualPred-style identity bias} × {EMA, SIGReg} — with SimCLR/BYOL baselines
  rerun at matched tuning so ordering claims are fair (arXiv:2003.08505 discipline). Test
  whether the 2610.32562 reversal reproduces on natural images and whether identity bias
  interacts with the objective. Staged promotion caps the budget; 3 seeds on promoted cells.
- **Feasibility: 5** — all cells are minutes-to-hours; predictors are the small half of the
  model.
- **Novelty: 4** — door opened by one synthetic paper that explicitly names the real-data
  question open; a race is plausible.
- **Main risk:** direct follow-up race with the 2610.32562 authors; null risk (no reversal on
  real data) is informative but needs the matched-baseline rigor to be credible.

## 8. Environment-level queries for tiny world models: transplanting WorldTest to the LeWM class

- **Type:** cross-domain-transfer
- **Evidence:** WorldTest/AutumnBench evaluates whether a learner's world model answers
  *environment-level* queries (masked-frame prediction, planning, causal-change detection)
  after reward-free interaction — instantiated on 43 CPU-cheap gridworlds, but evaluated only
  on 517 humans and five *frontier* models (arXiv:2510.19788). The decision-centric position
  paper argues latent models specifically need this kind of treatment and that L0–L3 evidence
  is routinely used for L5+ claims (arXiv:2606.15032). Meanwhile the LeWM class is evaluated
  almost solely by goal-reaching success — which models pass while missing velocity
  (arXiv:2610.04585) and failing pre-registered physical-structure tests (arXiv:2611.05577).
- **Why it matters:** this is an evaluation blind spot the field's framing hides: "plans
  successfully" has become the *only* interface to tiny world models. The first
  environment-level-query results for the JEPA-WM class would give the critique ecosystem a
  new axis and give 2606.15032's position its first small-scale instantiation — both camps
  would cite it.
- **Why plausibly open:** slice 06's sweep contains checkpoint audits and probes, but no
  transfer of the WorldTest protocol (or anything query-based) to JEPA world models; 2510.19788
  itself frames the gridworld instantiation as "a template for extending."
- **Attack sketch:** train LeWM/EB-JEPA-class models (~15M params, hours each per
  arXiv:2603.19312, 2602.03604) on AutumnBench-style gridworlds with reward-free interaction
  data; answer queries through the model's own interfaces — latent rollouts for prediction
  queries, MPC for planning queries, surprise scores for change-detection — following
  2606.15032's recommendation to judge latent models "in their own representational space."
  Report the tiny-JEPA profile against untrained-encoder controls and the published
  human/frontier numbers, 3 seeds. The environments are CPU-side (our 20 cores), so GPU cost
  is only the world-model training.
- **Feasibility: 4** — models and environments are cheap; the harness/interface engineering is
  the real cost, and interface design choices must be defended.
- **Novelty: 4** — a published protocol and a published model class that no paper has
  connected.
- **Main risk:** the query-interface mapping (how a latent MPC model "answers") is contestable
  and could dominate reviews; low null risk — any outcome (tiny JEPAs pass / fail / fail
  asymmetrically by query type) is informative.

## 9. Late-training JEPA dynamics: the uncharted regime after the linearization breaks

- **Type:** missing-analysis
- **Evidence:** the only quantitative JEPA training-dynamics result is an early-phase
  linearization around the trivial fixed point, whose authors state it says nothing about
  late-phase dynamics, EMA schedules over full runs, or feature competition
  (arXiv:2610.02344); slice 04 notes the one adjacent ICLR 2026 paper also covers only the
  early phase, and the landscape calls late-training dynamics a thin area with "no theory at
  all." Measurement-validity work shows representation metrics *lag* accuracy transitions by
  large factors (arXiv:2607.06639), and dimensionality balance is known to be dynamic
  (arXiv:2505.12576) — but no JEPA phenomenology exists.
- **Why it matters:** every practical JEPA decision past epoch ~50 (when to stop, how to
  schedule EMA, whether rank plateaus are terminal) is currently made blind; the theory camp
  (2610.02344's own future work) needs the phenomenology mapped before a late-phase theory
  can be built — the classic "characterize the phenomenon first" contribution.
- **Why plausibly open:** the sweep contains no late-phase study; the early-phase authors are
  the natural scoop threat, which is also evidence the seam is real.
- **Attack sketch:** full-length runs (200–800 epochs, ViT-Tiny/CIFAR — 5–30 h each per
  constraints.md's measured workload) across the μ phase boundary, logging per-mode spectra,
  rank, and predictor alignment densely. Add intervention probes: freeze or step the EMA
  coefficient mid-run, inject partial collapse and watch recovery (hysteresis), and test
  whether early-μ orderings of configs still predict final outcomes or when they invert.
  Run the same protocol with SIGReg in place of EMA to map how distribution-matching changes
  the late phase — the interaction 2610.02344 explicitly leaves open. 3 seeds on headline
  trajectories.
- **Feasibility: 4** — full-length multi-seed runs are the expensive end of our budget;
  a disciplined config set (~10–15 full runs plus cheap probes) fits with margin.
- **Novelty: 4** — named open by the theory's own authors and by the landscape; zero takers
  visible through Nov 2026.
- **Main risk:** descriptive-only outcome ("here are curves") without a crisp finding —
  mitigated by pre-registering the specific predictions under test (μ-ordering persistence,
  hysteresis existence, EMA-schedule sensitivity); scoop risk from the 2610.02344 group.

## 10. Action-free latent world models at tiny scale

- **Type:** structural-hole
- **Evidence:** every planner in the control slice requires action-labeled offline
  trajectories — a stated limitation of LeWM ("requires explicit action labels," with inverse
  dynamics *named* as the fix, arXiv:2603.19312) and of PLDM (arXiv:2502.14819); inverse
  dynamics is used only as an auxiliary *alongside* action labels (arXiv:2608.17542,
  2610.03137). The landscape calls reward-free-AND-action-free latent world modeling a thin
  area with "no dedicated line of work despite being the stated endgame of the 2022 position
  paper" (OpenReview: BZ5a1r-kVsf). The sweep's closest entry infers latent actions for *time
  series* only (arXiv:2610.37963).
- **Why it matters:** action-free training is the difference between learning world models
  from logged video and needing instrumented robots; whoever shows it working on the standard
  small suite (Push-T/TwoRoom) defines the baseline for the position paper's remaining IOU,
  and the label-budget curve (how few labeled trajectories ground the latent actions) is the
  number practitioners need.
- **Why plausibly open:** slice 06's taken-list has no pixel-domain action-free entry; the
  fix is "named" repeatedly, which usually precedes a rush — timing matters.
- **Attack sketch:** on existing LeWM offline datasets with action labels deleted, train a
  LeWM-class model with a quantized latent-action bottleneck: an inverse-dynamics head infers
  a discrete code per transition, the forward predictor conditions on that code, both trained
  jointly with SIGReg (the 2608.17542 lesson says collapse pressure can come from the
  transition structure itself). Then ground latent actions with k labeled trajectories and
  plan via MPC over latent actions, sweeping k to produce the label-budget curve against the
  fully-supervised LeWM ceiling, 3 seeds. Models stay ~15M params; environments are the
  standard CPU-cheap suite.
- **Feasibility: 4** — budget is fine (LeWM trains in hours); the risk is scientific, not
  computational.
- **Novelty: 4** — the hole is loudly named and empty in the pixel domain as of the sweep.
- **Main risk:** highest null risk on this list — latent-action inference is collapse-prone
  and may plainly fail at this scale; concurrent work is likely given the inverse-dynamics
  momentum. Mitigation: even a characterized failure (which bottleneck designs collapse, and
  why) lands in the live anti-collapse conversation.

## 11. A variance budget for the LeWM-delta treadmill

- **Type:** missing-analysis
- **Evidence:** the dominant 2026 genre is "LeWM + one auxiliary loss, +N points at 3 seeds"
  (arXiv:2609.37441, 2608.17542, 2611.05847, 2603.12231, …) — yet the known non-method
  variance sources in exactly this regime are enormous: four undocumented evaluation
  conventions move the same checkpoint 84.0% → 8.0% (arXiv:2608.10145); identical configs
  differ by up to 4 probe points across GPU types (arXiv:2609.32481); a cherry-picked seed is
  worth ~1 std (arXiv:2109.08203); and the variance-accounting methodology exists but has
  never been instantiated for JEPA (arXiv:2103.03098; slice 05 lists "statistically sound
  comparison under a hard GPU-hour cap" as open, and the landscape thin-area 10 says "nobody
  has published a tuning-parity, multi-seed reality check of JEPA components at fixed small
  budget").
- **Why it matters:** a measured variance decomposition (seed vs data order vs nondeterminism
  vs precision vs evaluation convention) plus a power analysis answers the question hanging
  over every delta paper: *which published gains are distinguishable from noise at 3 seeds?*
  It becomes the methods citation for the whole treadmill — the Metric-Learning-Reality-Check
  play (arXiv:2003.08505) applied to the field's busiest bench.
- **Why plausibly open:** reproduction papers found the fragility (2608.10145) but nobody has
  decomposed it; the sweep contains no variance-budget study.
- **Attack sketch:** fix one protocol (EB-JEPA TwoRoom + one non-saturated environment,
  arXiv:2602.03604) and run the random-effects design of arXiv:2103.03098: seeds × data order ×
  deterministic-flags × bf16/fp32 × perturbed evaluation conventions (goal offsets, episode
  counts, replan frequency — the exact knobs 2608.10145 identified). Estimate each variance
  component, then re-evaluate 2–3 published deltas under the full-variance protocol. Publish
  the minimal reporting standard and the power table. Tens of GPU-hours total; evaluation is
  CPU-side.
- **Feasibility: 5** — many short runs of a 15M model; our single GPU precludes the GPU-type
  axis, which must be scoped honestly (cite 2609.32481's measurement instead).
- **Novelty: 3** — the ingredients are all published; the assembly and the field-level target
  are new, but reality-check papers are a recognized (hence imitable) genre.
- **Main risk:** "just reproducibility" perception at review; and the possibility that
  variance is small and the treadmill is fine — a useful but low-drama null.

## 12. Adjudicating the H-JEPA redundancy contradiction on CPU-cheap hierarchical worlds

- **Type:** stated-open-problem
- **Evidence:** a direct, unresolved theory-vs-experiment contradiction: sample-complexity
  theory on hierarchical PCFG data says explicit stacking "such as H-JEPA is largely
  redundant" (arXiv:2605.27734); the empirical H-JEPA reports 18% → 73% on Visual AntMaze
  (arXiv:2610.06805); and a third party shows learned subgoals are "routinely physically
  unrealisable," with retrieval beating hierarchy at 13–56× less compute (arXiv:2609.31868).
  The landscape calls hierarchical JEPA "a four-year-old IOU with one data point" and says
  "nobody has reconciled them, and the contradiction is cheaply testable on CPU-simulated
  environments."
- **Why it matters:** H-JEPA is the headline promise of the 2022 position paper
  (OpenReview: BZ5a1r-kVsf) and the named future work of V-JEPA 2 (arXiv:2506.09985) and LeWM
  (arXiv:2603.19312); a controlled adjudication changes whether the field keeps building
  stacks — all three camps must cite it.
- **Why plausibly open:** slice 06 lists this as a still-open gap (its #2), so it is visible —
  but visible-and-untaken for over a year, because it requires building worlds with
  *controllable hierarchy depth*, which neither camp's setup provides.
- **Attack sketch:** build compositional gridworld families where hierarchical depth L is a
  dial (PCFG-generated goal structures over CPU-cheap navigation), satisfying the theory's
  assumptions at one end and the visual-planning setting at the other. Train flat, stacked
  (H-JEPA-style), and retrieval-subgoal (Metro-WM-style) models at matched compute and
  3 seeds; measure sample complexity vs L directly — the theory predicts exponential (flat
  token-level) vs constant (latent) separation and *no* additional gain from stacking.
  Locate where, along the toy→visual axis, the empirical hierarchy gain appears; that
  crossover is the reconciliation both sides lack.
- **Feasibility: 5** — environments CPU-side, models LeWM-class or smaller; the theory's own
  experiments were synthetic.
- **Novelty: 3** — explicitly listed in the sweep's open-gap list, so other hunters see it;
  the controllable-depth instrument is the differentiator.
- **Main risk:** scoop (it is the most visible gap here); and bridging risk — each camp can
  claim the constructed worlds miss their regime. Pre-registering per-camp predictions
  mitigates both.

## 13. The predictability-bias help/harm boundary with plantable features

- **Type:** stated-open-problem
- **Evidence:** the same mechanism is published as a catastrophic flaw and as the selling
  point: latent point-prediction pulls rare unpredictable content toward the conditional mean,
  shifting CT pathology 34.7% toward controls (arXiv:2610.13237, which explicitly calls for
  objectives that "retain diagnostic features regardless of their predictability") — while
  discarding the unpredictable is the *stated advantage* in subseasonal climate
  (arXiv:2610.03106). Predictive closure shows set-level relations can rescue individually
  unpredictable features, validated only in controlled environments (arXiv:2610.27364), and
  all tested reward-free objectives leave an exogenous control-relevant feature near chance
  (arXiv:2606.30068). Slice 02: "characterizing when it helps vs harms is open and
  small-compute-friendly."
- **Why it matters:** this is the deepest conceptual question about what JEPA *is* (landscape
  tension 6); a quantitative boundary — retention as a function of (predictability, relevance,
  relational closure, rarity) — tells medical/climate/control practitioners which side of the
  boundary their signal sits on, and directly answers 2610.13237's open call.
- **Why plausibly open:** slice 06 lists the toy-scale version as open (its #3); 2610.27364
  provides the rescue hypothesis but no boundary map; no 2026 paper crosses the help/harm
  framing.
- **Attack sketch:** extend the released known-factor simulator of arXiv:2610.32562 with
  plantable features carrying independent knobs: context-predictability, task-relevance,
  rarity, and density of predictive relations to other features (the closure dial). Train
  matched JEPAs (EMA and SIGReg arms) and measure per-feature retention via probes and
  retrieval-bits, mapping the retention surface over the knobs at 3 seeds. Test predictive-
  closure rescue quantitatively (does wiring a rare feature into the relational graph save
  it?) and one cheap mitigation (auxiliary head per arXiv:2509.12249's anchoring theorem).
  Runs are synthetic and minutes-scale.
- **Feasibility: 5** — fully synthetic, tiny models, released starting code.
- **Novelty: 3** — the question is posed on both sides of the literature and listed in the
  sweep; the knob-resolved boundary surface is the new object.
- **Main risk:** visibility (listed gap) and the synthetic-to-real objection — mitigated by
  framing results as tests of the two published hypotheses (bias vs closure), not as medical
  claims.

## 14. A fixed-target, audited small-scale JEPA benchmark — the missing airbench

- **Type:** structural-hole (evaluation infrastructure)
- **Evidence:** no citable small-scale JEPA protocol or leaderboard exists: evaluation
  methodology lives at ViT-L/8B scale (arXiv:2512.24497, 2610.10515); TwoRoom is saturated
  (arXiv:2502.14819, 2605.31111); airbench covers supervised CIFAR (arXiv:2404.00498) and the
  speedrun format transplanted cleanly to tabular (arXiv:2606.03681); EB-JEPA ships reference
  implementations but "no fixed-target competitive protocol" and no multi-seed rigor
  (arXiv:2602.03604). Slice 05 names the niche open; slice 07 documents that the needed audit
  gates already exist piecemeal: retrieval-bits (arXiv:2608.20516), two-sided rank monitoring
  (arXiv:2610.09647), state-coverage probes (arXiv:2610.04585), rankability audits
  (arXiv:2609.05461).
- **Why it matters:** dozens of 2026 small-scale JEPA papers each invent their own protocol
  (the direct cause of the 84%→8% fragility in arXiv:2608.10145); the artifact, not the
  headline number, is what gets cited in this genre (slice 05's central lesson — solo-learn,
  airbench, EB-JEPA). A fixed-target, audit-gated benchmark becomes the default harness for
  the treadmill and compounds citations for years.
- **Why plausibly open:** named open in two slices and the landscape (thin-area 8); the sweep
  shows no one shipped it — infrastructure gaps persist longer than finding gaps because they
  are unglamorous.
- **Attack sketch:** a single-file harness (format from arXiv:2606.03681) with fixed targets
  on CIFAR/STL probes plus one deliberately non-saturated world-model environment; mandatory
  gates baked in: ≥3 seeds, retrieval-bits-vs-chance, two-sided rank, position/velocity
  state-coverage probes, fixed-candidate rankability audit, and every evaluation convention
  stated in prose (the 2608.10145 lesson). Seed the leaderboard with our own tuned baselines
  (EB-JEPA, tiny LeJEPA, tiny I-JEPA, small-MAE) and publish the verification protocol. The
  compute is just the baseline runs — tens of GPU-hours.
- **Feasibility: 5** — all components demonstrated at our scale; mostly engineering.
- **Novelty: 3** — openly named; the contribution is assembly, curation, and the audit-gate
  design, not a discovery.
- **Main risk:** adoption risk (an unadopted benchmark is a null result in the only metric
  that matters); consumer-GPU nondeterminism complicates fixed-target verification
  (arXiv:2609.32481's 4-point GPU-type spread must be designed around with tolerance bands).

---

## Discards (checked and rejected)

- **Anything touching velocity/motion codes, action-sensitivity probes, fidelity-vs-planning,
  action-ranking audits, isolated masking ablations, predictor-width-only replication,
  early-phase collapse theory, anti-collapse bake-off alternatives, anisotropy, straightening,
  temporal metrics, TTT, slow-noise shortcuts, or plain hierarchical world models** — all on
  slice 06's explicit already-taken list (arXiv:2610.04585, 2610.03137, 2610.19375,
  2609.05461, 2609.32481, 2609.33487, 2610.32562, 2610.02344, 2608.17542, 2609.37441,
  2603.12231, 2611.05847, 2610.00722, 2610.35636, 2606.07770, 2610.06805). Gaps above that
  border these (7, 9, 12) state their differentiation explicitly.
- **LeWM adversarial-spoofing defenses** (arXiv:2611.00427 offers none): an arms-race genre
  with weak citation prospects outside security venues; feasible but low leverage.
- **Efficient video JEPA at tiny resolution** (arXiv:2608.27395, 2509.24317): "grazes feasible
  territory" per slice 02 but any credible comparison drags in video pretraining baselines —
  feasibility ≤2 by the rubric; discarded as secretly-requires-scale.
- **Text-JEPA multi-completion targets** (arXiv:2607.23531's open call): the diagnosis papers
  used "matched medium-scale pretraining runs" and credible LM baselines exceed our envelope;
  the toy version collapses into gap 13's simulator anyway.
- **Stochastic branching-futures benchmark** (arXiv:2601.14354, 2607.05238, 2610.13956,
  2610.05996): real and feasible, but it is slice 06's listed gap #5 verbatim with four
  method papers' authors all incentivized to ship it — worst scoop odds on the shortlist.
