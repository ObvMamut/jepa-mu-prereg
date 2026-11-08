# Gap Analysis — Merged, Deduped, Ranked

**Compiled:** 2026-11-08 by the gap-analysis editor from `hunter-A.md` (13 gaps, lens:
what the papers admit) and `hunter-B.md` (14 gaps, lens: what nobody says), scored against
`research/constraints.md` (4 GB VRAM / ≤300 GPU-h / ≤30M params / ≥3 seeds).

**Method.**
- **Dedupe:** 27 raw entries → **21 merged gaps**. Six gaps were found *independently by
  both hunters under different lenses* — treated as a strong prior that the gap is real
  and visible enough to matter, and used as the ranking tiebreaker. For each merged pair
  the better-evidenced writeup is the base, with the other hunter's unique evidence and
  instruments folded in.
- **Drop rule:** feasibility ≤ 2 → dropped. No gap fell below threshold; both hunters
  pre-filtered against constraints.md. One contested case (text-JEPA targets, A: F4 vs
  B: effectively F≤2) was reconciled to F3 and kept, ranked last.
- **Scoring:** for merged gaps each axis is the mean of the two hunters' scores;
  **combined score = novelty × feasibility**. Ties broken by (1) independent discovery,
  (2) higher novelty, (3) the hunters' own ranking.
- All arXiv IDs below are carried over from the hunter files, which took them from the
  literature slices — none from memory.

## Independent-discovery record (the dedupe table)

| Merged gap | Hunter A | Hunter B | A score (F,N) | B score (F,N) | Combined |
|---|---|---|---|---|---|
| SIGReg failure map | A4 | B2 | 5,4 | 5,4 | **20** |
| LeJEPA loss-as-selection audit | A5 | B5 | 5,4 | 5,4 | **20** |
| Scaling-down collapse map 0.4M–30M | A7 | B6 | 5,4 | 5,4 | **20** |
| Predictability-filtering boundary | A6 | B13 | 5,4 | 5,3 | **17.5** |
| Late-training dynamics | A8 | B9 | 4,4 | 4,4 | **16** |
| H-JEPA redundancy adjudication | A9 | B12 | 4,4 | 5,3 | **15.75** |

Soft cross-endorsements: Hunter A explicitly left **action-free world models** to the
structural-hole hunter (B took it, B10). Disagreements: B discarded A's **probabilistic
bake-off** (scoop odds) and **text-JEPA targets** (scale); A discarded B's **fixed-target
benchmark** (artifact-engineering, not a falsifiable question). All noted in-place below.

---

## Ranked gaps

### 1. The SIGReg failure map: collapse boundary of the field's default regularizer — score 20 ★ both hunters

- **Type:** missing-analysis / stated-open-problem · **Feasibility 5 · Novelty 4**
- **Evidence:** SIGReg is the default anti-collapse mechanism of the entire Le* ecosystem
  (2511.08544, 2603.19312, 2608.27395, 2609.37798, 2607.00958). Its failure modes are
  *stated but never mapped*: VISReg claims SIGReg "suffer[s] from vanishing gradients under
  collapse" (2606.02572) — slice 04: "apparently untested at small scale by anyone yet";
  LeWM's own limitations state low data diversity weakens SIGReg in simple low-dimensional
  environments (2603.19312). The 2026 follow-ups (KerJEPA 2512.19605, Sub-JEPA 2605.09241,
  VISReg) open alternative design spaces without characterizing when the original fails.
- **Why it matters:** thousands of GPU-hours/week are spent on SIGReg-regularized training
  (~10 JEPA papers/week per slice 06). A practitioner map — "SIGReg is safe when (embedding
  dim, batch, projections, data diversity) ∈ R, fails like *this* outside" — would be cited
  by every Le*-descendant paper, adjudicate the VISReg critique, and give the
  VISReg/KerJEPA/Action-NCE alternatives (2606.02572, 2512.19605, 2608.17542) their missing
  comparison target.
- **Why still open:** slice 06's taken-list covers anti-collapse *alternatives* (2608.17542,
  2609.37441) and geometry debates, not an operating-envelope study of SIGReg itself; the
  vanishing-gradient claim sits unverified in one paragraph of 2606.02572.
- **4GB attack sketch:** grid over embedding dim × batch × random projections × data
  diversity on three substrates: synthetic latent worlds (minutes/run, per 2609.21656),
  CIFAR-10 subsets, and LeWM's own low-diversity environments (CPU-cheap). Measure collapse
  onset with two-sided spectral monitoring (2610.09647) plus retrieval-bits (2608.20516).
  Test the vanishing-gradient claim directly: initialize at/near collapsed solutions, log
  SIGReg vs VICReg/Action-NCE gradient norms through recovery (hours of compute). Bonus
  instrument from Hunter A: test whether the failure boundary follows the μ=γ/σ phase-ratio
  prediction of 2610.02344, connecting the two theory threads. 3 seeds per boundary cell;
  total ≈ 80–150 h. EMA-free objective halves memory on the 4 GB card.
- **Risk:** scoop by the Balestriero-lab pipeline; null risk is SIGReg robust across the
  whole feasible grid — publishable as a negative, less cited than a boundary. The
  vanishing-gradient claim may be true-but-inconsequential (recovery still happens) —
  hedged by the second axis (LeWM's own stated failure), which has direct practical stakes.

### 2. LeJEPA's loss-as-model-selection claim, audited for read-time validity and planning — score 20 ★ both hunters

- **Type:** under-ablated-claim · **Feasibility 5 · Novelty 4**
- **Evidence:** LeJEPA claims training loss is a practical model-selection signal (~0.99
  Spearman with ImageNet probe accuracy, 2511.08544); slice 07 warns the figure comes via
  secondary sources, classification-only — "verify before quoting." Every adjacent cheap
  signal has failed audits: one-step fidelity vs planning r = −0.010 (2610.19375,
  corroborated by the $25 reproduction 2608.10145), probe+rank healthy at zero instance
  bits (2608.20516), rank *rising* under degradation (2610.09647), metrics read at the
  wrong time overstating effects 3–5× (2607.06639). RoboJEPA claims the opposite at 8B
  scale (2610.10515) — landscape tension #3, unadjudicated.
- **Why it matters:** if the claim holds at small scale, every budget-capped JEPA project
  (including this one) gets its first trusted cheap selection signal; if it fails outside
  linear-probe classification, a flagship claim of the year's anchor paper (328 citations)
  gets a scope correction. Both camps of tension #3 must cite it.
- **Why still open:** no paper in slice 06 independently replicates the loss-selection
  property at any scale; the metric-crisis cluster attacked one-step fidelity and rank, not
  the *SIGReg-inclusive total loss*; 2610.19375 tested only the prediction component.
- **4GB attack sketch:** train grids of LeJEPA (CIFAR-100/STL-10, ViT-Tiny, 20–30 configs)
  and LeWM-class configs across hyperparameters a practitioner would actually select over;
  log full trajectories of total loss, prediction term, SIGReg term, rank variants,
  intrinsic dimension. Score Spearman of each signal against (a) linear/kNN probes and
  (b) planning success, at multiple read-times and budgets — an At-Grok-style (2607.06639)
  measurement-validity audit transplanted to JEPA selection, reported as
  budget-conditional selection curves (1909.03004). Include Hunter A's adversarial arm:
  configs known to produce healthy-looking degenerate solutions (2608.20516-style) to find
  where the signal breaks. Probes are sub-minute (2501.18452); planning eval is CPU-side.
  3 seeds per config; ≈ 150–250 h; reuse gap 7's checkpoint ladder if run together.
- **Risk:** confirmation null (the claim just holds) — still the first independent
  verification, but quieter; the planning extension hedges this since the metrics-crisis
  literature predicts failure there. Framing must stay on loss-as-signal + read-time
  validity, which no 2026 paper touches.

### 3. The scaling-down map: JEPA collapse and performance across the 0.4M–30M band — score 20 ★ both hunters

- **Type:** missing-analysis · **Feasibility 5 · Novelty 4**
- **Evidence:** four published claims collide exactly in the consumer-GPU band: standard
  SSL collapses below ~0.5M params (2605.08241); SimSiam's partial dimensional collapse
  depends on model/data ratio (2209.15007); masked objectives beat joint-embedding at small
  data as of 2021 (2112.10740); LeJEPA claims small-data in-domain viability (2511.08544).
  Landscape thin-area #4: "no JEPA collapse-vs-size map published." Closest 2026 points: a
  6M-param domain application (2608.30594) and a 0.7M synthetic-simulator study
  (2610.32562) — neither is a map.
- **Why it matters:** every tiny-JEPA paper (the fastest-growing 2026 genre) picks model
  sizes blind; the collapse/self-sufficiency boundary becomes the standard "why ViT-Tiny"
  citation, decides whether sub-1M JEPA (MCU/edge) is possible without a distillation
  teacher (2605.08241's open handoff), and retests the still-quoted 2021
  masked-vs-joint-embedding ranking after the LeJEPA recipe change.
- **Why still open:** the sweep's small-scale entries are deltas and diagnostics, not maps;
  the band is named open in slices 04, 05 and the landscape with no taker through Nov 2026.
- **4GB attack sketch:** width/depth sweep 0.4M → 30M (log-spaced) on CIFAR-100/STL-10 plus
  subsampled variants (varying model/data ratio per 2209.15007), crossing objectives:
  EMA I-JEPA-style vs SIGReg LeJEPA-style vs a small-MAE baseline (the 2112.10740 retest).
  Two-sided collapse battery: effective rank + centred variant (2610.09647), retrieval-bits
  (2608.20516), probe + k-NN. Small-end runs are minutes; the 30M end ≈ 20–30 h. Staged
  promotion (2606.11387) prunes dead cells to stay near 200 h at 3 seeds/cell. Deliverable:
  a phase diagram (model size × data size × objective) of where JEPA self-sufficiency
  begins and whether SIGReg moves the boundary relative to EMA.
- **Risk:** the boundary may be mushy (gradual degradation, no clean phase line) — report
  dose-response curves instead; grid-discipline/combinatorial blow-up; visible-gap scoop
  risk. Either outcome (sharp boundary vs none) contradicts one of four published claims,
  so the scientific null is bounded.

### 4. The μ-ratio as a cross-domain predictor of when JEPA pretraining helps — score 20 (B1)

- **Type:** cross-domain-transfer · **Feasibility 4 · Novelty 5** (highest novelty on the board)
- **Evidence:** Drive-vs-Decay derives a per-mode stability ratio μ = γ/σ that *factorizes
  into a data-side and a predictor-side term*, validated on 800+ tabular configs and
  CIFAR/STL (2610.02344). Entirely separately, the "when does JEPA help at all?" pile grows
  without a mechanism: benefit is a property of the *backbone*, not the dataset, in time
  series — mechanism "handed to the community" (2609.31680); flat negatives on 147 tabular
  datasets (2609.25541) and longitudinal EHRs (2610.29528); near-chance OOD in lung
  ultrasound (2609.16551). Slices 02, 06, 08: "no predictive theory of domain fit exists."
  The two literatures have zero cross-citation.
- **Why it matters:** a pre-training-time, compute-free predictor of transplant benefit
  would be cited by every modality-transplant paper (the ~620-hit "X-JEPA" genre) and
  changes practitioners' go/no-go decision before compute is burned. It is also the first
  external-validity test of the field's only quantitative dynamics theory.
- **Why still open:** the theory camp iterates on μ and regularizers while the transplant
  camp produces negatives, with no bridge; 2609.31680 is two months old and explicitly
  hands over the mechanism.
- **4GB attack sketch:** compute μ's data-side term (token/patch correlation spectra under
  the chosen tokenizer and mask) and predictor-side term per backbone, on CPU, before any
  training. Pre-register predicted sign/ordering of JEPA-pretraining benefit across a
  (backbone × dataset) grid from UCR/UEA, SpeechCommands, and small tabular sets — the
  regime where full pipelines cost 0.34–3.64 GPU-h/dataset (2410.05016) or one V100 at
  batch 32 (2509.25449). Run matched pretrain-vs-scratch at 3 seeds and score the
  predictions. Dozens of minutes-to-hours runs; no large pretraining anywhere.
- **Risk:** μ is an *early-training collapse* quantity; downstream benefit may be governed
  by something it cannot see — moderate null risk. Mitigation: the null is itself the first
  published test of the leading hypothesis for a question three papers name as open
  ("μ governs collapse but not benefit" is a mechanism-level answer).

### 5. The teacher trilemma: EMA vs frozen teacher vs no teacher, never cleanly compared — score 20 (A1)

- **Type:** stated-open-problem · **Feasibility 5 · Novelty 4**
- **Evidence:** slice 01's open-problems list states it verbatim: SALT shows a *frozen*
  reconstruction-trained teacher suffices (2509.24317), LeJEPA removes the teacher entirely
  (2511.08544), classic I-JEPA treats the EMA teacher as load-bearing (2301.08243) — "two
  incompatible simplifications and no clean comparison." C-JEPA showed EMA does not
  reliably prevent collapse (2410.19560); Drive-vs-Decay recasts EMA as one of several
  equivalent knobs on a stability ratio (2610.02344); a *fourth* regime appeared in 2026 —
  Anchor-WM's pretrained-DINO training-only teacher (2610.23984) — also unmatched.
- **Why it matters:** every JEPA practitioner must pick a target regime first; the choice
  decides memory cost (EMA = 2× encoder params — decisive at 4 GB), hyperparameter count,
  and (per gap 6) whether masking theory even applies. The LeJEPA/SALT groups, EB-JEPA
  maintainers (2602.03604), and any "which JEPA recipe" survey would cite it.
- **Why still open:** slice 06 lists anti-collapse *regularizer* head-to-heads (2608.17542)
  but no EMA/frozen/no-teacher factorial anywhere; SALT is video-only and never compared
  against SIGReg; LeVJEPA (2608.27395) compares against V-JEPA 2 at scale, not under
  matched tiny-budget tuning.
- **4GB attack sketch:** fix one testbed (CIFAR-10/100 + STL-10, ViT-Tiny, EB-JEPA stack)
  and one tuning-parity protocol (2003.08505, slice 05). Four target regimes — EMA, frozen
  reconstruction-trained teacher (SALT transplanted to images), no teacher + SIGReg, frozen
  pretrained-feature teacher — 3+ seeds, 200–400 epochs (5–15 h/run per constraints.md),
  crossed with 2 data scales. Report probe + k-NN + retrieval-bits (2608.20516) so the
  comparison survives the metrics crisis. Staged promotion (2606.11387) keeps it near 200 h.
- **Risk:** "no significant difference anywhere" null — mitigated because equivalence at
  matched tuning is itself the publishable answer (validates the heuristics-free turn at
  small scale); moderate scoop risk given the Le* program's velocity.

### 6. Does mask geometry matter at all without a teacher? — score 20 (A2)

- **Type:** under-ablated-claim · **Feasibility 5 · Novelty 4**
- **Evidence:** the masking-theory paper's own control shows mask geometry acts *through*
  EMA target dynamics: with a frozen target the block-vs-random gap collapses from 19
  points to 1.5 (2609.32481) — slice 04 calls the entanglement "a sharp, cheap open
  experiment." LeVJEPA finds *uniform random token dropping* improves accuracy under
  teacher-free SIGReg (2608.27395), contradicting the block-mask orthodoxy I-JEPA
  established as "the single most important ingredient" (2301.08243). The EEG masking
  ablation (2609.33487) covers MAE and EMA-JEPA frameworks only.
- **Why it matters:** if mask design is an EMA-era artifact, the entire "principled mask
  design" agenda (named open in nearly every slice) is scoped to a dying regime and the
  field's new default is free to use cheap random dropping. Anyone designing a modality
  transplant (slice 02: transplants live or die on the mask) needs this before choosing a
  tokenizer/mask.
- **Why still open:** slice 06 lists masking ablations (2609.32481, 2609.33487) as taken —
  both within teacher-based frameworks; no paper runs mask geometry × target regime as a
  factorial, and 2609.32481 itself flags the interaction as unexplained.
- **4GB attack sketch:** 2×4 factorial: mask family (block / random / strip / ratio sweep)
  × target regime (EMA / frozen target / SIGReg-no-teacher) on CIFAR-100 and STL-10 at
  ViT-Tiny, 3 seeds, with 2609.32481's precomputable wavelet-recoverability score (CPU) as
  predictor variable. Headline test: does the recoverability score's predictive power for
  probe accuracy vanish when the teacher is removed? ~36 runs × 5–10 h ≈ 180–250 h; trim
  strip masks if over budget.
- **Risk:** partial scoop (the 2609.32481 authors are best-placed); null risk low — "mask
  geometry still matters without EMA" and "it doesn't" are both citable rewrites of masking
  theory's scope.

### 7. Imagination-error proxy: valid across scales, invalid across checkpoints — untested in one setup — score 20 (A3)

- **Type:** under-ablated-claim (published contradiction) · **Feasibility 5 · Novelty 4**
- **Evidence:** RoboJEPA claims latent-rollout imagination error reliably proxies planning
  at 8B scaling-curve granularity (2610.10515); One-Step Fidelity shows prediction error
  decorrelates from planning *within* runs at LeWM scale (r = −0.010, 2610.19375),
  corroborated by the $25 reproduction (2608.10145), echoing classic objective mismatch
  (2002.04523). Landscape tension #3: "possibly scale- and claim-dependent; unadjudicated."
  Kinematic diagnostics (2607.05966) and action-ranking audits (2609.05461) deepen the
  puzzle without resolving it.
- **Why it matters:** decides whether cheap model selection for world models is possible at
  all — the open question 2610.19375 explicitly leaves. Everyone training JEPA world models
  needs it to allocate compute; both camps must cite the reconciliation.
- **Why still open:** slice 06's taken list has the within-run decorrelation and the
  audits; its own still-open #1 confirms no paper tests across-sizes vs within-run
  correlation in one controlled family.
- **4GB attack sketch:** train a ladder of LeWM-class world models (≈2M → 30M, 5 sizes ×
  3 seeds) on 2–3 environments (Push-T, FourRoom-style, Reacher), logging imagination error
  and planning success per checkpoint. Compute the correlation at both granularities:
  across the size/compute ladder (RoboJEPA's claim) and across checkpoints within runs
  (2610.19375's claim). If both reproduce at tiny scale the contradiction dissolves into a
  granularity statement with practical selection rules; if not, one claim is
  scale-dependent. ~15 runs × 4–8 h + eval ≈ 100–150 h; environments CPU-side.
- **Risk:** moderate scoop risk (slice 06 warns the metric-crisis area moves fast); null
  risk low since any correlation structure found is the answer. Shares infrastructure with
  gap 2 — bundle if both are pursued.

### 8. Encoder or predictor: a provenance decomposition of small-scale JEPA value — score 20 (B3)

- **Type:** structural-hole · **Feasibility 5 · Novelty 4**
- **Evidence:** the field's framing is "JEPA pretrains encoders," yet the usually-discarded
  *predictor* transfers across encoder families via a closed-form projection fit on 500
  images and rescues occlusion robustness (2607.16274); frozen DINOv2 + a trained predictor
  beats V-JEPA at forecasting (2507.19468) and underpins DINO-WM (2411.04983); FAIR's own
  component study finds design choices dominate the objective (2512.24497), with slice 06
  noting the 4GB-scale replication question is open. Slice 08 calls "JEPA pretraining
  produces better encoders" *the weakest link in the chain of claims*.
- **Why it matters:** answering "which component carries the value at small scale" changes
  what everyone reuses (frozen encoders vs ported predictors), settles landscape tension #7
  at the one scale where it can be run factorially, and redirects the transplant genre that
  pretrains encoders by default.
- **Why still open:** 2607.16274 ported predictors between *released large checkpoints*;
  nobody has run the full factorial (encoder provenance × predictor provenance) with
  matched training at any scale.
- **4GB attack sketch:** at CIFAR/STL (probe endpoints) and on the LeWM suite (planning
  endpoints), train the factorial: encoders {JEPA-pretrained, contrastive, supervised,
  frozen-random} × predictors {jointly trained, ported from another encoder's training,
  freshly trained on frozen features}. Precompute frozen features once; multi-seed
  predictor training is then nearly free (2609.39235 pattern: ~5.5M predictor at batch 4 on
  one GPU). Decompose endpoint differences into encoder-borne vs predictor-borne parts,
  mirroring 2610.19375's error decomposition. Tens of GPU-hours total.
- **Risk:** messy interactions (value may be non-decomposable, architecture-specific) —
  mitigate by pre-registering the decomposition metric and reporting the interaction term
  as a first-class result.

### 9. Mask unrecoverability as a cross-modal predictor: folklore to measurement — score 20 (B4)

- **Type:** cross-domain-transfer · **Feasibility 5 · Novelty 4**
- **Evidence:** masking is theorized for images only — the wavelet null-space account,
  validated with 151 ImageNet-100 runs (2609.32481) — and folklore everywhere else: the
  audio literature *directly self-contradicts* (curriculum masks needed, 2311.15830, vs
  random-is-fine, 2507.02915, while 2405.08679 shows image-domain choices fail on audio);
  EEG got one isolated ablation (2609.33487); transplants live or die on tokenizer+mask
  (2404.16432, 2408.02514, 2610.19411). Slice 06: "principled mask design from data
  statistics remains open"; the landscape: "cited as open by nearly every slice yet
  attacked by almost nobody."
- **Why it matters:** a pre-training-time score that *predicts* mask quality across
  modalities converts the single most important JEPA design choice (2301.08243) from
  trial-and-error into measurement; every future transplant paper would compute it, and it
  resolves a standing three-paper audio contradiction.
- **Why still open:** the sweep's masking entries are within-modality ablations; nobody has
  tested the 2609.32481 score as a cross-modal *predictor* — the part that generalizes.
- **4GB attack sketch:** compute unrecoverability scores in modality-appropriate bases
  (wavelets for spectrograms/IMU per 2610.19411's tokenization, spline/Fourier atoms for
  UCR series) for a family of mask geometries in 2–3 cheap modalities — all CPU, before
  training. Pre-register the predicted mask ordering per modality, including which of the
  contradictory audio claims should win at SpeechCommands scale. Run matched small JEPA
  pretrains (3 seeds per mask × modality). Include frozen-target arms (2609.32481's own
  19→1.5 control) and an EMA-free SIGReg arm to test whether the score survives the Le*
  recipe — the bridge to gap 6.
- **Risk:** the linear-measurement/wavelet model may not port off images (per-modality
  basis choice is itself a research question); bounded null — a modality where the score
  fails is direct evidence about the theory's scope, which the theory paper flags as open.

### 10. The predictor sensitivity map on real data — score 20 (B7)

- **Type:** under-ablated-claim · **Feasibility 5 · Novelty 4**
- **Evidence:** at 0.7M params, widening the predictor to encoder width *reverses the
  I-JEPA-vs-SimCLR ordering at every seed* — in a synthetic simulator, with the natural-
  images transfer stated open (2610.32562). Identity-biased predictor attention improves
  rank and accuracy (2610.02344); a near-identity predictor is the key inductive bias
  behind JEPA's emergent time-series clustering (2511.09783); predictor theory covers only
  unconditional linear predictors (2102.06810); slice 04 lists the depth/capacity/
  conditioning trade-off as unresolved. Standard proportions are inherited from ViT-B-scale
  convention (2301.08243).
- **Why it matters:** every JEPA config sets predictor width/depth by convention; if
  small-scale rankings flip with it (as shown synthetically), *published small-scale
  JEPA-vs-baseline orderings are unsafe*, and the map becomes the default citation for
  configuring any ≤30M JEPA.
- **Why still open:** the sweep's taken-list includes the width ablation (synthetic only)
  and ResidualPred; the real-data factorial (width × depth × identity-bias × conditioning ×
  objective) exists nowhere.
- **4GB attack sketch:** factorial predictor study at ViT-Tiny on CIFAR/STL (probes) and
  one LeWM environment (planning): width ratio {1/4, 1/2, 1, 2} × depth {2, 6, 12} ×
  {vanilla, ResidualPred-style identity bias} × {EMA, SIGReg} — with SimCLR/BYOL baselines
  rerun at matched tuning (2003.08505 discipline) so ordering claims are fair. Staged
  promotion caps budget; 3 seeds on promoted cells; cells are minutes-to-hours (predictors
  are the small half of the model).
- **Risk:** direct follow-up race with the 2610.32562 authors; null (no reversal on real
  data) is informative but needs the matched-baseline rigor to be credible.

### 11. Predictability filtering: bug (CT) or feature (climate) — where is the boundary? — score 17.5 ★ both hunters

- **Type:** structural-hole / stated-open-problem · **Feasibility 5 · Novelty 3.5** (A: N4, B: N3 — B discounts for visibility in the sweep's open list)
- **Evidence:** the same mechanism is published as catastrophic flaw and selling point:
  latent point-prediction pulls rare unpredictable content toward the conditional mean,
  shifting CT pathology 34.7% toward controls (2610.13237, which calls for objectives that
  retain diagnostic features regardless of predictability) — while discarding the
  unpredictable is the *stated advantage* in subseasonal climate (2610.03106). Predictive
  closure shows set-level relations can rescue individually unpredictable features,
  validated only in controlled toys (2610.27364); all tested reward-free objectives leave
  an exogenous control-relevant feature near chance (2606.30068). Slice 02 and slice 06
  still-open #3 both name the help/harm boundary open.
- **Why it matters:** the deepest conceptual question about what JEPA *is* (landscape
  tension #6). A quantitative boundary — retention as a function of (predictability,
  relevance, rarity, relational closure) — tells medical/climate/control practitioners
  which side their signal sits on and tells objective designers what a fix must preserve.
  The 2610.13237 and 2610.27364 groups are direct citers.
- **Why still open:** the nearest 2026 neighbor (2606.30068) requires reward labels for its
  remedy; the label-free boundary with plantable rare-relevant features remains open, with
  2610.32562's released known-factor simulator as the natural starting point.
- **4GB attack sketch:** extend the released simulator (2610.32562) with plantable features
  carrying independent knobs: context-predictability, task-relevance, rarity, and density
  of predictive relations (the closure dial). Train matched small JEPAs (0.7M–5M encoders,
  EMA and SIGReg arms, minutes-to-hours/run) across the grid, 3 seeds, measuring
  per-feature retention via probes and retrieval-bits — the first empirical boundary map.
  Then test the label-free rescues at the boundary: predictive-closure wiring (2610.27364)
  and an auxiliary anchoring head (2509.12249). Total ≈ 60–120 h.
- **Risk:** toy-to-real objection (mitigate with one small real anchor, e.g. a UCR task
  with rare events, and by framing results as tests of the two published hypotheses rather
  than medical claims); the closure rescue may simply fail — which itself answers
  2610.13237's open call negatively and is citable.

### 12. Late-training JEPA dynamics and the untested knob-equivalence prediction — score 16 ★ both hunters

- **Type:** stated-open-problem / missing-analysis · **Feasibility 4 · Novelty 4**
- **Evidence:** the only quantitative JEPA dynamics theory is an early-phase linearization
  around the trivial fixed point (2610.02344) whose authors name late-stage dynamics, EMA
  schedules over full runs, and feature competition as uncovered; slice 04 notes the one
  adjacent ICLR 2026 paper also stops at the early phase, and the landscape calls
  late-training dynamics a thin area with "no theory at all." At-Grok shows representation
  metrics read at the wrong time overstate effects 3–5× (2607.06639); dimensionality
  balance is known to be dynamic (2505.12576). Drive-vs-Decay also predicts
  EMA/masking/predictor-scale are *equivalent* knobs on μ — never tested at the level of
  final downstream quality.
- **Why it matters:** every practical decision past epoch ~50 (when to stop, how to
  schedule EMA, whether rank plateaus are terminal) is made blind; the phenomenology is the
  dataset the next theory paper needs, and it tells practitioners whether early-stopping/
  selection on early signals is safe. The knob-equivalence test gives it a falsifiable
  spine.
- **Why still open:** slice 06 lists early-training collapse theory as taken and nothing on
  the late phase; the 2610.02344 group is the natural scoop threat — which is also evidence
  the seam is real.
- **4GB attack sketch:** instrumented full-length runs (400 epochs ≈ 10–15 h, one pair
  verified at 800) across the knob triplet {EMA rate, mask ratio, predictor scale} chosen
  to equalize early-phase μ, 3 seeds: if the equivalence holds, matched-μ runs converge to
  matched rank/probe; divergence localizes where the linearization dies. Log per-mode
  spectra densely (cheap SVDs on cached embeddings), apply At-Grok read-time audits to
  every metric. Add Hunter B's intervention probes: freeze or step the EMA coefficient
  mid-run, inject partial collapse and watch recovery (hysteresis), test whether early-μ
  orderings still predict final outcomes, and rerun the protocol with SIGReg in place of
  EMA — the interaction 2610.02344 leaves open. ≈ 180 h.
- **Risk:** descriptive-paper risk ("nice curves, no mechanism") — sharpened by
  pre-registering knob-equivalence, μ-ordering persistence, and hysteresis existence as the
  falsifiable hypotheses; null (equivalence holds throughout) is a strong confirmation
  result for 2610.02344. Budget is the tightest of the top group.

### 13. Environment-level queries for tiny world models (WorldTest transplant) — score 16 (B8)

- **Type:** cross-domain-transfer · **Feasibility 4 · Novelty 4**
- **Evidence:** WorldTest/AutumnBench evaluates whether a learner answers
  *environment-level* queries (masked-frame prediction, planning, causal-change detection)
  after reward-free interaction — instantiated on 43 CPU-cheap gridworlds but evaluated
  only on 517 humans and five *frontier* models (2510.19788). The decision-centric position
  paper argues latent models specifically need this treatment and that L0–L3 evidence is
  routinely used for L5+ claims (2606.15032). The LeWM class is meanwhile evaluated almost
  solely by goal-reaching — which models pass while missing velocity (2610.04585) and
  failing pre-registered physical-structure tests (2611.05577).
- **Why it matters:** "plans successfully" has become the *only* interface to tiny world
  models — an evaluation blind spot the framing hides. First environment-level-query
  results for the JEPA-WM class give the critique ecosystem a new axis and 2606.15032 its
  first small-scale instantiation; both camps cite it.
- **Why still open:** slice 06 contains checkpoint audits and probes but no transfer of the
  WorldTest protocol (or anything query-based) to JEPA world models; 2510.19788 frames its
  gridworld instantiation as "a template for extending."
- **4GB attack sketch:** train LeWM/EB-JEPA-class models (~15M params, hours each per
  2603.19312, 2602.03604) on AutumnBench-style gridworlds with reward-free interaction
  data; answer queries through the model's own interfaces — latent rollouts for prediction,
  MPC for planning, surprise scores for change-detection — judging latent models "in their
  own representational space" (2606.15032). Report the tiny-JEPA profile against
  untrained-encoder controls and published human/frontier numbers, 3 seeds. Environments
  are CPU-side (20 cores); GPU cost is only world-model training.
- **Risk:** the query-interface mapping (how a latent MPC model "answers") is contestable
  and could dominate reviews; low null risk — pass/fail/asymmetric-by-query-type are all
  informative.

### 14. Action-free latent world models at tiny scale — score 16 (B10; A deferred it to B's lens)

- **Type:** structural-hole · **Feasibility 4 · Novelty 4**
- **Evidence:** every planner in the control slice requires action-labeled trajectories — a
  stated limitation of LeWM ("requires explicit action labels," inverse dynamics named as
  the fix, 2603.19312) and PLDM (2502.14819); inverse dynamics is used only as an auxiliary
  *alongside* labels (2608.17542, 2610.03137). The landscape calls reward-free AND
  action-free latent world modeling a thin area with "no dedicated line of work despite
  being the stated endgame of the 2022 position paper" (OpenReview: BZ5a1r-kVsf). The
  sweep's closest entry infers latent actions for *time series* only (2610.37963).
- **Why it matters:** action-free training is the difference between learning world models
  from logged video and needing instrumented robots; the first working demonstration on the
  standard small suite defines the baseline for the position paper's last untouched IOU,
  and the label-budget curve (how few labeled trajectories ground latent actions) is the
  number practitioners need.
- **Why still open:** no pixel-domain action-free entry in the sweep; the fix is "named"
  repeatedly, which usually precedes a rush — timing matters. (Hunter A independently
  judged the gap real but routed it here, noting the inverse-model scale risk.)
- **4GB attack sketch:** on existing LeWM offline datasets with action labels deleted,
  train a LeWM-class model with a quantized latent-action bottleneck: an inverse-dynamics
  head infers a discrete code per transition, the forward predictor conditions on it, both
  trained jointly with SIGReg (2608.17542's lesson: collapse pressure comes from transition
  structure itself). Ground latent actions with k labeled trajectories, plan via MPC over
  latent actions, sweep k for the label-budget curve against the fully-supervised LeWM
  ceiling, 3 seeds. ~15M params; standard CPU-cheap environments.
- **Risk:** highest null risk of the upper list — latent-action inference is collapse-prone
  and may plainly fail at this scale; concurrent work likely given inverse-dynamics
  momentum. Mitigation: a characterized failure (which bottleneck designs collapse, and
  why) lands in the live anti-collapse conversation.

### 15. Probabilistic JEPAs: five fixes, zero comparisons, no branching-futures benchmark — score 16 (A10; B discarded for scoop odds)

- **Type:** structural-hole · **Feasibility 4 · Novelty 4**
- **Evidence:** determinism-under-stochasticity is named a core flaw across slices
  (2610.05996, 2607.23531); the published fixes — variational (2601.14354, 2603.20111),
  finite-support (2607.05238), mixture-density (2610.13956), flow-matching predictors
  (2610.05996) — "have never been compared, and no common branching-futures benchmark
  exists at any scale" (landscape thin-area #2; slice 06 still-open #5).
- **Why it matters:** whoever defines the benchmark defines the subfield's scoreboard (the
  PLDM grid became a reusable protocol per slice 07; TwoRoom saturated). Each of the five
  fix papers becomes a citer; the result decides which probabilistic mechanism the LeWM
  ecosystem adopts for partial observability.
- **Why still open:** all five approaches are in the 2026 sweep individually; the sweep's
  own gap list confirms no comparison or benchmark as of Nov 2026. **Editor note:** Hunter
  B discarded this as "slice 06's listed gap #5 verbatim with four method papers' authors
  all incentivized to ship it — worst scoop odds on the shortlist." Kept at A's scoring,
  with scoop risk promoted to the headline risk.
- **4GB attack sketch:** build a MiniGrid/2D-physics suite with *controlled branching
  factor* (stochastic doors, occluded goals, forked corridors), CPU-simulated, with
  ground-truth future distributions. Implement the four cheapest predictor heads on one
  frozen LeWM-class backbone (heads are small; most compute is shared); score calibrated
  multi-future coverage plus planning success under occlusion, 3+ seeds. Release the suite
  as the artifact (slice 05: the artifact is what gets cited). ~100–150 h including
  backbone training.
- **Risk:** worst scoop odds on the board (see editor note); implementation fidelity (a
  weak reimplementation of someone's fix invites rebuttal — use released code where it
  exists).

### 16. Is hierarchy redundant? Adjudicating H-JEPA vs sample-complexity theory — score 15.75 ★ both hunters

- **Type:** stated-open-problem / under-ablated-claim · **Feasibility 4.5 · Novelty 3.5** (A: F4 N4; B: F5 N3)
- **Evidence:** a direct, unresolved theory-vs-experiment contradiction: sample-complexity
  theory on hierarchical PCFG data calls explicit stacking "largely redundant"
  (2605.27734); H-JEPA reports 18%→73% on Visual AntMaze (2610.06805); Metro-WM shows
  learned subgoals are routinely physically unrealizable, with retrieval beating hierarchy
  at 13–56× less compute (2609.31868); T2G nearly matches hierarchy with everything frozen
  (2611.05847). The landscape calls hierarchical JEPA "a four-year-old IOU with one data
  point"; slice 06 lists the adjudication as still-open #2.
- **Why it matters:** H-JEPA is the headline promise of the 2022 position paper
  (OpenReview: BZ5a1r-kVsf) and the named future work of V-JEPA 2 (2506.09985) and LeWM
  (2603.19312); whether hierarchy earns its complexity decides the architecture roadmap for
  everyone attacking the horizon wall. All three camps must cite an adjudication.
- **Why still open:** all four papers are in the sweep; none runs the others' setting; the
  theory's PCFG world and the empirics' AntMaze have never been bridged — visible-but-
  untaken for over a year because it requires worlds with *controllable hierarchy depth*,
  which neither camp's setup provides.
- **4GB attack sketch:** build compositional gridworld families where hierarchy depth L is
  a dial (PCFG-generated goal structures over CPU-cheap navigation), satisfying the
  theory's assumptions at one end and the visual-planning setting at the other. Train flat,
  stacked (H-JEPA-style), retrieval-subgoal (Metro-WM-style), and frozen-metric (T2G-style)
  models at matched compute (all ≤30M), 3 seeds; measure planning success and sample
  complexity vs L. Theory predicts flat tracks hierarchy at every L given data; H-JEPA
  predicts a widening gap — pre-register per-camp predictions and locate the crossover.
  ~20 runs × 4–8 h ≈ 100–160 h.
- **Risk:** most visible gap on the board (scoop); construct validity — each camp can claim
  the built worlds miss their regime (mitigate with one standard maze task and the
  pre-registered per-camp predictions).

### 17. A variance budget for the LeWM-delta treadmill — score 15 (B11)

- **Type:** missing-analysis · **Feasibility 5 · Novelty 3**
- **Evidence:** the dominant 2026 genre is "LeWM + one auxiliary loss, +N points at 3
  seeds" (2609.37441, 2608.17542, 2611.05847, 2603.12231, …) — yet known non-method
  variance in exactly this regime is enormous: four undocumented evaluation conventions
  move the same checkpoint 84.0% → 8.0% (2608.10145); identical configs differ by up to 4
  probe points across GPU types (2609.32481); a cherry-picked seed is worth ~1 std
  (2109.08203). The variance-accounting methodology exists but was never instantiated for
  JEPA (2103.03098); slice 05 and landscape thin-area #10 name the hole.
- **Why it matters:** a measured variance decomposition (seed vs data order vs
  nondeterminism vs precision vs evaluation convention) plus a power table answers the
  question over every delta paper: *which published 3-seed gains are distinguishable from
  noise?* It becomes the methods citation for the field's busiest bench — the
  Metric-Learning-Reality-Check play (2003.08505) applied to JEPA.
- **Why still open:** reproduction papers found the fragility (2608.10145) but nobody
  decomposed it; the sweep contains no variance-budget study.
- **4GB attack sketch:** fix one protocol (EB-JEPA TwoRoom + one non-saturated environment,
  2602.03604) and run the random-effects design of 2103.03098: seeds × data order ×
  deterministic-flags × bf16/fp32 × perturbed evaluation conventions (goal offsets, episode
  counts, replan frequency — the exact knobs 2608.10145 identified). Estimate each
  component, re-evaluate 2–3 published deltas under the full-variance protocol, publish the
  minimal reporting standard and power table. Tens of GPU-hours; evaluation CPU-side. The
  single-GPU setup precludes the GPU-type axis — scope honestly, citing 2609.32481's
  measurement.
- **Risk:** "just reproducibility" perception at review; possibly a low-drama null
  (variance is small and the treadmill is fine).

### 18. Is reconstruction really the culprit? Retesting the founding claim beyond a toy — score 15 (A12)

- **Type:** under-ablated-claim · **Feasibility 5 · Novelty 3**
- **Evidence:** the pro-JEPA cornerstone — reconstruction produces uninformative features
  (2402.11337, cited by the whole lineage per slice 01) — is directly challenged by a gated
  predictive autoencoder matching JEPA on a controlled LDS testbed, relocating the
  advantage from the objective to feature *selection* (2603.14131, self-limited to "toy
  testbed only"). PiLaMIM suggests pixel-vs-latent is a false dichotomy (2501.03005).
  Landscape tension #6 lists the challenge as live and unresolved.
- **Why it matters:** if gated reconstruction matches JEPA at CIFAR/STL scale, the standard
  motivation paragraph of hundreds of JEPA papers needs rewriting and reconstruction
  methods (more robust at small data per 2112.10740) re-enter exactly the small-compute
  regime; if it fails outside the toy, the founding claim gains its first adversarial
  confirmation.
- **Why still open:** 2603.14131 stops at the toy; no 2026 paper extends gated-AE-vs-JEPA
  to real images; 2402.11337's own experiments are TinyImageNet-scale — the dispute already
  lives at this compute class.
- **4GB attack sketch:** reproduce 2402.11337's subspace analysis on CIFAR-100/TinyImageNet,
  port 2603.14131's gating to a conv/ViT-Tiny autoencoder, and run gated-AE vs I-JEPA vs
  LeJEPA-style vs plain MAE under tuning parity, 3 seeds, probe + k-NN + retrieval-bits.
  Add a noise-structure axis (high-entropy nuisance vs task-relevant-unpredictable, per the
  2602.02603 vs 2610.13237 contrast) to test the feature-selection account's prediction
  about *when* each side wins. ~120–180 h.
- **Risk:** either confirmation outcome has lower novelty than a reversal — the
  noise-structure axis is designed so the paper delivers a boundary statement rather than a
  binary verdict.

### 19. LeWM's surprise-detection claim is unaudited at its own scale — score 15 (A13)

- **Type:** under-ablated-claim · **Feasibility 5 · Novelty 3**
- **Evidence:** LeWM claims its latents support "surprise evaluation [that] flags
  implausible events" (2603.19312) — repeated across the ecosystem. Meanwhile prediction
  error is shown *not* to be a reliable physical-surprise signal on large video models —
  impossible events can score lower error than possible ones (2611.01815) — and no studied
  latent world model passes the latent-rollout-consistency faithfulness test (2610.37588).
  Slice 06 still-open #6: "LeWM-scale end-to-end models' surprise and faithfulness …
  remain unaudited"; the pre-registered audit methodology is proven at ~70 consumer-GPU
  hours (2611.05577).
- **Why it matters:** surprise/VoE is the reward-free evaluation the lineage leans on
  (2502.11831 and its contested aftermath); if the field's standard small substrate fails
  the audit, every LeWM-delta paper quoting surprise numbers inherits the correction. The
  audit genre is the dominant 2026 small-lab lane.
- **Why still open:** 2611.01815 audited large video models only; 2610.37588's LRC metric
  has not been applied to LeWM-class end-to-end models — but the sweep says "move fast."
- **4GB attack sketch:** pre-register (2611.05577 template: sealed held-out data, one-shot
  tests) a surprise audit on released LeWM checkpoints: possible/impossible event pairs in
  its own environments (teleporting blocks, wall violations — trivial to script in the CPU
  simulators), test whether surprise localizes to violation frames and survives threshold
  choice (2611.01815's failure modes), apply the LRC faithfulness metric. Near-zero
  training compute; retrain 2–3 LeWM seeds only for checkpoint-generality. ≤ 50 h.
- **Risk:** highest scoop risk on the list (explicitly flagged "move fast"); null outcome
  (surprise works fine at LeWM scale) is a useful positive but modest — bundle with gap 2
  or 7 infrastructure.

### 20. A fixed-target, audited small-scale JEPA benchmark (the missing airbench) — score 15 (B14; A discarded as artifact-engineering)

- **Type:** structural-hole (evaluation infrastructure) · **Feasibility 5 · Novelty 3**
- **Evidence:** no citable small-scale JEPA protocol or leaderboard exists: evaluation
  methodology lives at ViT-L/8B scale (2512.24497, 2610.10515); TwoRoom is saturated
  (2502.14819, 2605.31111); airbench covers supervised CIFAR (2404.00498) and the speedrun
  format transplanted cleanly to tabular (2606.03681); EB-JEPA ships reference
  implementations but no fixed-target competitive protocol (2602.03604). The needed audit
  gates exist piecemeal: retrieval-bits (2608.20516), two-sided rank (2610.09647),
  state-coverage probes (2610.04585), rankability audits (2609.05461).
- **Why it matters:** dozens of small-scale JEPA papers each invent their own protocol —
  the direct cause of the 84%→8% fragility (2608.10145); in this genre the artifact is
  what gets cited (slice 05: solo-learn, airbench, EB-JEPA) and compounds for years.
- **Why still open:** named open in two slices and the landscape (thin-area #8);
  infrastructure gaps persist because they are unglamorous. **Editor note:** Hunter A
  discarded this as "an artifact-engineering play, not a falsifiable question; novelty as
  *research* is low." Kept at B's scoring; best treated as a chassis that gaps 1, 3, 17
  would partially build anyway, not a standalone paper.
- **4GB attack sketch:** a single-file harness (2606.03681 format) with fixed targets on
  CIFAR/STL probes plus one deliberately non-saturated world-model environment; mandatory
  gates baked in: ≥3 seeds, retrieval-bits-vs-chance, two-sided rank, position/velocity
  state-coverage probes, fixed-candidate rankability audit, every evaluation convention
  stated in prose (the 2608.10145 lesson). Seed the leaderboard with tuned baselines
  (EB-JEPA, tiny LeJEPA, tiny I-JEPA, small-MAE). Tens of GPU-hours.
- **Risk:** adoption risk (an unadopted benchmark is a null result in the only metric that
  matters); consumer-GPU nondeterminism complicates fixed-target verification (design
  tolerance bands around 2609.32481's 4-point GPU-type spread).

### 21. A text-JEPA target that preserves multiple completions, at toy scale — score 12 (A11; feasibility reconciled 4→3 after B's challenge)

- **Type:** stated-open-problem · **Feasibility 3 · Novelty 4** (A: F4; B: effectively F≤2 — "the diagnosis papers used matched medium-scale pretraining runs and credible LM baselines exceed our envelope; the toy version collapses into the simulator gap." Editor reconciliation: the PCFG toy version is compute-feasible, but external validity and baseline credibility cap feasibility at 3.)
- **Evidence:** the JEPA Paradox paper proves deterministic latent regression fails when a
  masked span has many valid completions, reproduces the collapse cascade across 5 seeds,
  and states the open call: text-compatible objectives "must preserve multiple plausible
  completions rather than compress them into a single latent point" (2607.23531). All 2026
  responses dodge rather than answer: paired views at 3× compute (2509.14252), a diffusion
  substrate (2606.00091), a geometric prior on one benchmark (2602.22617).
- **Why it matters:** text is the modality where JEPA's failure is best-diagnosed and
  least-answered; even a toy-scale demonstration that a distributional target breaks the
  measured collapse cascade would be the first direct answer to the open call, and shares
  its determinism root with gap 15's mechanisms.
- **Why still open:** slice 06 contains no paper answering the call; all 2026 text entries
  route around it.
- **4GB attack sketch:** synthetic PCFG languages with a controllable number of valid
  completions per masked span (ground truth known), at the matched small-model scale
  2607.23531 itself used. Vanilla T-JEPA as the failure baseline, then distributional
  targets from gap 15's menu (mixture-density and finite-support heads are cheapest),
  tracking the paper's own cascade metrics (MI saturation → target-variance inflation →
  rank degeneration) plus completion-set recall, 5 seeds. The branching knob yields a
  dose-response curve. ~60–100 h.
- **Risk:** high null risk (every tried target may still collapse — a clean instrumented
  negative still extends 2607.23531); toy-language external validity will be questioned;
  B's scale challenge means any claim beyond the toy is out of reach.

---

## Dropped and reconciled

- **Dropped for feasibility ≤ 2: none.** Both hunters pre-filtered against constraints.md
  (Hunter B explicitly discarded efficient-video-JEPA as "secretly-requires-scale,"
  feasibility ≤2, before submission; Hunter A's discards were already-taken or low-impact).
- **Reconciled:** text-JEPA targets (gap 21) F4→3 after B's scale challenge; H-JEPA (gap
  16) and predictability boundary (gap 11) use mean scores where the hunters split on
  novelty.
- **Contested keeps:** probabilistic bake-off (gap 15, B discarded on scoop odds) and
  fixed-target benchmark (gap 20, A discarded on research-novelty grounds) — kept with the
  objections recorded as headline risks.

## Top 6 gaps

These feed research-question generation next. Three are independent double-discoveries
(strongest signal); the other three are the highest-leverage singles at the same combined
score. All six fit comfortably inside the 300 GPU-h envelope; several share
infrastructure (4↔6↔9 share the mask/μ instruments; 1↔12 share collapse instrumentation;
2↔7 share the checkpoint ladder).

| Rank | Gap | Score | Found by | Why it leads |
|---|---|---|---|---|
| 1 | **The SIGReg failure map** | 20 | A4 + B2 ★ | The field's default regularizer, failure modes stated in print by both critics (2606.02572) and authors (2603.19312), never mapped; hours-scale runs; double-discovered. |
| 2 | **LeJEPA loss-as-model-selection audit** | 20 | A5 + B5 ★ | Never-replicated headline claim (2511.08544) of the year's anchor paper, extended to planning where the metrics crisis (2610.19375, 2608.20516) predicts failure; double-discovered. |
| 3 | **The scaling-down collapse map (0.4M–30M)** | 20 | A7 + B6 ★ | Four published claims (2605.08241, 2209.15007, 2112.10740, 2511.08544) collide in exactly our hardware band with no map; double-discovered. |
| 4 | **The μ-ratio as cross-domain transplant predictor** | 20 | B1 | Highest novelty on the board (5): connects the dynamics theory (2610.02344) to the transplant-negatives literature (2609.31680, 2609.25541, 2610.29528) — two literatures with zero cross-citation. |
| 5 | **The teacher trilemma (EMA / frozen / none / pretrained)** | 20 | A1 | Named verbatim as open; decides every practitioner's first design choice and 2× memory at 4 GB; four published regimes (2509.24317, 2511.08544, 2301.08243, 2610.23984), no factorial. |
| 6 | **Mask geometry without a teacher** | 20 | A2 | The theory's own control (19→1.5 pts, 2609.32481) plus LeVJEPA's random-dropping win (2608.27395) suggest mask design is an EMA-era artifact; the factorial nobody ran scopes an entire agenda. |

**Field-velocity caveat (both hunters):** ~10 JEPA papers/week. Re-run the post-cutoff
sweep before committing — especially for gaps 15, 19 (worst scoop odds) and the top-6
double-discoveries, whose visibility is exactly what makes them strong.
