# Hunter A — Research Gaps: What the Papers Admit

**Lens:** stated open problems, "future work" IOUs, under-ablated claims everyone cites,
contradictions between published claims, and theoretical predictions never tested empirically.
**Compiled:** 2026-11-08 from slices 00–08 in `research/literature/` against
`research/constraints.md` (4 GB VRAM / ≤300 GPU-h / ≤30M params / ≥3 seeds).
**Grounding rule:** every arXiv ID below is taken from the slice files, never from memory.
Every candidate was checked against slice 06 (post-cutoff sweep) — gaps already filled by a
2026 paper were discarded or narrowed to the part the 2026 paper left open.

**Ranking:** by novelty × feasibility (ties broken by sharpness of the admitted evidence and
by what decision the answer changes).

---

## Gap 1 — The teacher trilemma: EMA vs frozen teacher vs no teacher has never been cleanly compared

- **Type:** stated-open-problem (plus contradiction between published simplifications)
- **Evidence:** Slice 01's open-problems list states it verbatim: SALT shows a *frozen*
  pixel-reconstruction-trained teacher suffices (2509.24317), LeJEPA removes the teacher
  *entirely* (2511.08544), and classic I-JEPA treats the EMA teacher as load-bearing
  (2301.08243) — "two incompatible simplifications and no clean comparison." C-JEPA had
  already shown EMA does not reliably prevent collapse (2410.19560), and Drive-vs-Decay
  recasts EMA as just one of several equivalent knobs on a stability ratio (2610.02344). A
  *fourth* regime appeared in 2026 — Anchor-WM uses pretrained DINO features as a
  training-only teacher (2610.23984) — without any matched comparison either.
- **Why it matters:** Every JEPA practitioner must pick a target regime first; the choice
  decides memory cost (EMA = 2× encoder params — decisive at 4 GB), hyperparameter count,
  and (per Gap 2) whether masking theory even applies. The LeJEPA/SALT author groups, the
  EB-JEPA maintainers (2602.03604), and anyone writing a "which JEPA recipe" survey would
  cite a clean adjudication.
- **Why plausibly still open:** Slice 06's "already taken" list covers anti-collapse
  *regularizer* head-to-heads (2608.17542: SIGReg vs Action-NCE) but no EMA/frozen/no-teacher
  factorial anywhere; SALT is video-only and never compared against SIGReg; LeVJEPA
  (2608.27395) compares against V-JEPA 2 at scale, not under matched tiny-budget tuning.
- **Attack sketch:** Fix one testbed (CIFAR-10/100 + STL-10, ViT-Tiny, EB-JEPA stack) and one
  tuning protocol with parity (per 2003.08505's playbook, slice 05). Run the four target
  regimes — EMA teacher, frozen reconstruction-trained teacher (SALT transplanted to images),
  no teacher + SIGReg, and frozen pretrained-feature teacher — each at 3+ seeds, 200–400
  epochs (~5–15 h/run per constraints.md bench), crossed with 2–3 data-scale points.
  Report probe + k-NN + retrieval-bits (2608.20516's audit) so the comparison survives the
  metrics crisis. Budget ≈ 4 regimes × 3 configs × 3 seeds × ~8 h ≈ 290 h is too tight, so
  trim to 2 data scales and use 2606.11387-style staged promotion to stay near 200 h.
- **Feasibility:** 5 — pure CIFAR/STL-scale training, all components have public reference code.
- **Novelty:** 4 — the question is named in print but unanswered; pieces exist, factorial doesn't.
- **Main risk:** "no significant difference anywhere" null — mitigated because equivalence at
  matched tuning is itself the publishable answer (it would validate the heuristics-free turn
  at small scale); scoop risk moderate given the Le* program's velocity.

## Gap 2 — Does mask geometry matter at all without a teacher?

- **Type:** under-ablated-claim (contradiction between the mask-theory paper and the LeVJEPA observation)
- **Evidence:** The masking theory paper's own control shows mask geometry acts *through* EMA
  target dynamics: with a frozen target the block-vs-random gap collapses from 19 points to
  1.5 (2609.32481) — slice 04 calls this entanglement "a sharp, cheap open experiment"
  nobody has unpicked. Meanwhile LeVJEPA finds *uniform random token dropping* improves
  accuracy under the teacher-free SIGReg objective (2608.27395) — directly contradicting the
  block-mask orthodoxy that I-JEPA established as "the single most important ingredient"
  (2301.08243). The EEG masking ablation (2609.33487) covers MAE and EMA-JEPA frameworks only.
- **Why it matters:** If mask design is an EMA-era artifact, the entire "principled mask
  design" agenda (named open in nearly every slice) is scoped to a dying regime, and the
  field's new default (LeJEPA-style) is free to use cheap random dropping. Anyone designing a
  modality transplant (slice 02 shows transplants live or die on the mask) needs this answer
  before choosing a tokenizer/mask.
- **Why plausibly still open:** Slice 06 lists masking ablations (2609.32481, 2609.33487) as
  taken — but both are within teacher-based frameworks; no paper runs mask geometry × target
  regime as a factorial, and 2609.32481 itself flags the interaction as unexplained.
- **Attack sketch:** 2×4 factorial: mask family (block / random / strip / ratio sweep) ×
  target regime (EMA / frozen target / SIGReg-no-teacher) on CIFAR-100 and STL-10 at
  ViT-Tiny, 3 seeds, using 2609.32481's precomputable wavelet-recoverability score (CPU) as
  the predictor variable. The headline test: does the recoverability score's predictive power
  for downstream probe accuracy vanish when the teacher is removed? ~36 runs × 5–10 h ≈
  180–250 h at 200–400 epochs; trim strip masks if over budget. Any outcome rewrites the
  scope of masking theory.
- **Feasibility:** 5 — exactly the compute class of the original study's CIFAR analogue; scores precompute on CPU.
- **Novelty:** 4 — the interaction is explicitly flagged open by the theory paper itself.
- **Main risk:** Partial scoop (the 2609.32481 authors are best-placed to run this); null risk
  low — "mask geometry still matters without EMA" and "it doesn't" are both citable.

## Gap 3 — The imagination-error proxy: valid across scales, invalid across checkpoints — nobody has tested both granularities in one setup

- **Type:** under-ablated-claim (direct contradiction between published papers, flagged unadjudicated)
- **Evidence:** RoboJEPA claims latent-rollout imagination error is a *reliable proxy* for
  planning, at 8B-scale scaling-curve granularity (2610.10515). One-Step Fidelity shows
  prediction error decorrelates from planning *within* runs at LeWM scale (r = −0.010,
  2610.19375), independently corroborated by the $25 reproduction (2608.10145), echoing
  classic objective mismatch (2002.04523). Landscape tension #3: "possibly scale- and
  claim-dependent; unadjudicated." LeWM-class kinematic diagnostics (2607.05966) and
  action-ranking audits (2609.05461) deepen the puzzle without resolving it.
- **Why it matters:** This decides whether cheap model selection for world models is possible
  at all — the open question 2610.19375 explicitly leaves ("what should be used for
  checkpointing/ablation selection remains open"). Everyone training JEPA world models at any
  scale needs the answer to allocate compute; both camps (RoboJEPA authors, the
  diagnostics wave) would have to cite the reconciliation.
- **Why plausibly still open:** Slice 06's taken list includes the within-run decorrelation
  (2610.19375) and the audits, but its own still-open list #1 confirms nobody has run the
  candidate metrics against each other — and *no* paper tests across-sizes vs within-run
  correlation in one controlled family.
- **Attack sketch:** Train a ladder of LeWM-class world models (≈2M → 30M params, 5 sizes ×
  3 seeds) on 2–3 environments (Push-T, FourRoom-style, Reacher), logging imagination error
  and planning success per checkpoint. Compute the correlation at both granularities: across
  the size/compute ladder (RoboJEPA's claim) and across checkpoints within each run
  (2610.19375's claim). If both reproduce simultaneously at tiny scale, the contradiction
  dissolves into a granularity statement with practical selection rules; if not, one claim is
  scale-dependent. ~15 runs × 4–8 h + evaluation ≈ 100–150 h, leaving margin for a third
  environment.
- **Feasibility:** 5 — LeWM is the published single-GPU operating point; environments are CPU-side.
- **Novelty:** 4 — both sides are published and heavily cited; the reconciliation experiment is absent.
- **Main risk:** Moderate scoop risk (slice 06 warns the metric-crisis area moves fast);
  null-result risk low since any correlation structure found is the answer.

## Gap 4 — SIGReg's stated failure modes are unmapped (vanishing gradients, low-diversity data, dimension dependence)

- **Type:** stated-open-problem (published claims about the field's standard regularizer, never tested)
- **Evidence:** VISReg claims SIGReg "lack[s] flexibility and suffer[s] from vanishing
  gradients under collapse" (2606.02572) — slice 04: "a concrete, testable training-dynamics
  claim — apparently untested at small scale by anyone yet." LeWM's own limitations state
  "low data diversity weakens SIGReg in simple, low-dimensional environments where matching a
  high-dimensional Gaussian prior is harder" (2603.19312) — stated, never mapped. KerJEPA
  opens a kernel-family design space without characterizing failure boundaries (2512.19605).
- **Why it matters:** SIGReg is now the anti-collapse mechanism of the field's standard
  substrate (LeWM, LeVJEPA, GLaS-JEPA, LeNEPA — slices 02/03). A failure-mode map (when does
  it stall, at what latent dim / data diversity / init) changes which regularizer every
  small-data practitioner picks, and gives the VISReg/KerJEPA/Action-NCE alternatives
  (2606.02572, 2512.19605, 2608.17542) their missing comparison target.
- **Why plausibly still open:** Slice 06 lists geometry *alternatives* as taken, but no paper
  in the sweep measures SIGReg's gradient behavior under deliberate collapse or sweeps the
  data-diversity/latent-dim boundary LeWM named.
- **Attack sketch:** Three cheap instruments: (i) initialize encoders at/near collapsed
  solutions on CIFAR and toy environments, measure SIGReg gradient norms vs VICReg/Action-NCE
  through recovery (hours per run); (ii) sweep offline-data diversity and latent dimension on
  TwoRoom/Push-T-class LeWM training to map the stated low-diversity failure (the environments
  are CPU-cheap); (iii) test whether the failure boundary follows the μ=γ/σ phase-ratio
  prediction of 2610.02344, connecting the two theory threads. 3 seeds throughout; total
  ≈ 80–150 h.
- **Feasibility:** 5 — deliberately small models, short runs, instrumented training.
- **Novelty:** 4 — the claims are in print from both the critics and the authors; the map is not.
- **Main risk:** The vanishing-gradient claim may be trivially true but inconsequential
  (recovery still happens) — partially a null risk; mitigated by the second axis (LeWM's own
  stated failure mode), which has direct practical stakes.

## Gap 5 — LeJEPA's "training loss is a model-selection signal" claim has never been stress-tested — and never tested for planning

- **Type:** under-ablated-claim (a result everyone cites, nobody has stress-tested)
- **Evidence:** LeJEPA reports ~0.99 Spearman between training loss and ImageNet linear-probe
  accuracy, pitched as "the first practical loss for model selection without supervised
  probing" (2511.08544) — slice 07 flags that the figure comes via secondary sources,
  classification-only, and says "verify before quoting." Meanwhile the entire metrics-crisis
  wave shows cheap signals failing: one-step loss vs planning r = −0.010 (2610.19375), probe +
  rank healthy at zero instance bits (2608.20516), rank rising under degradation (2610.09647).
  Landscape tension #3 lists this exact three-way conflict as unadjudicated.
- **Why it matters:** If the claim holds at small scale it solves model selection for every
  budget-capped JEPA project (including ours); if it fails outside classification it is a
  high-profile scoping correction to a 328-citation paper. Either answer changes how the
  LeWM/EB-JEPA ecosystem selects checkpoints.
- **Why plausibly still open:** No paper in slice 06 replicates the loss-selection property
  independently, at small scale, or in the world-model setting — LeWM uses a LeJEPA-style
  loss but 2610.19375 tested only the *prediction component*, not the combined
  loss-with-SIGReg as a selection signal.
- **Attack sketch:** (i) Replicate: LeJEPA on CIFAR-100/STL-10 across a 20–30-config
  hyperparameter grid × 3 seeds, measure loss↔probe Spearman (runs are 5–15 h; probes are
  sub-minute per 2501.18452). (ii) Extend: on LeWM-class world models, test combined training
  loss (and its SIGReg component separately) as a ranking signal for planning success across
  the same grid. (iii) Adversarial: include configs known to produce healthy-looking
  degenerate solutions (2608.20516-style) to find where the signal breaks. ≈ 150–250 h total;
  reuse Gap 3's checkpoint ladder if run together.
- **Feasibility:** 5 — grid of short runs plus nearly-free evaluation.
- **Novelty:** 4 — independently verifying the headline operational claim of the field's anchor paper; untouched per slices 06/07.
- **Main risk:** Confirmation null (claim just holds) — still citable as the first independent
  verification, but lower impact; the planning extension hedges this since the metrics-crisis
  literature predicts failure there.

## Gap 6 — Predictability filtering: bug (medical) or feature (climate)? The boundary has no testbed

- **Type:** structural-hole (opposing published claims, no theory or benchmark of the boundary)
- **Evidence:** JEPA's predictability bias is catastrophic in CT — pathology pulled 34.7%
  toward controls (2610.13237, which explicitly calls for objectives that retain diagnostic
  features regardless of predictability) — yet the *same* filtering is the stated advantage
  in subseasonal climate (2610.03106). Predictive closure shows set-level relations can
  rescue individually unpredictable features (2610.27364), validated only in controlled toys.
  Slice 02 names the pair "a genuine research question about when predictability-filtering
  helps vs harms"; slice 06 still-open list #3 confirms it.
- **Why it matters:** This is the deepest conceptual question about what JEPA *is* (landscape
  tension #6). A quantitative boundary — in terms of feature rarity, relevance, and predictive
  connectivity — tells medical/scientific-domain users when JEPA is disqualified, and tells
  objective designers what a fix must preserve. The 2610.13237 and 2610.27364 author groups
  are direct citers.
- **Why plausibly still open:** The nearest 2026 neighbor is the controlled mechanistic study
  of *exogenous control-relevant* features (2606.30068), whose remedy requires reward labels;
  the label-free predictability-bias boundary with plantable rare-relevant features remains
  open per slice 06 — which also notes 2610.32562's released known-factor simulator as the
  natural starting point.
- **Attack sketch:** Extend the released known-factor simulator (2610.32562) with plantable
  features parameterized by (a) marginal predictability from context, (b) predictive
  connectivity to other features (the predictive-closure axis), and (c) rarity. Train small
  JEPAs (0.7M–5M encoders, minutes-to-hours per run) across this 3-axis grid, 3 seeds,
  measuring per-feature retention — producing the first empirical boundary map of when
  filtering destroys task-relevant content. Then test the one proposed label-free rescue
  (strengthening predictive relations, per 2610.27364) at the boundary. Total ≈ 60–120 h.
- **Feasibility:** 5 — synthetic, tiny models, released simulator to build on.
- **Novelty:** 4 — both sides published; the boundary experiment is explicitly called for and absent.
- **Main risk:** Toy-to-real transfer objection (reviewers may ask for a real-data anchor —
  mitigate with one small real dataset, e.g. a UCR time-series task with rare events);
  predictive-closure rescue may simply fail → that itself answers 2610.13237's open call negatively.

## Gap 7 — The JEPA collapse-vs-size map in the 0.4M–30M band

- **Type:** missing-analysis (four published claims collide in our band; no map exists)
- **Evidence:** Standard SSL collapses below ~0.5M params (2605.08241); SimSiam's partial
  dimensional collapse depends on the model/data ratio (2209.15007); masked objectives beat
  joint-embedding at small data in 2021 (2112.10740); LeJEPA claims small-data in-domain
  viability (2511.08544). Landscape thin-area #4: these "collide exactly in the consumer-GPU
  band, with no JEPA collapse-vs-size map published." Slice 05 lists it as an open problem in
  its own words.
- **Why it matters:** Every small-compute JEPA paper (the dominant 2026 genre per slice 06)
  implicitly assumes its model size is in the stable regime; the map is the de-risking
  reference they would all cite — and it decides whether sub-1M JEPA (MCU/edge) is possible
  without a distillation teacher (2605.08241's open handoff).
- **Why plausibly still open:** Closest 2026 points: LeJEPA at ~6M on radio galaxies
  (2608.30594 — one point, one domain, not a map) and 0.7M encoders in a simulator
  (2610.32562 — predictor-width question, not collapse). No map in the sweep.
- **Attack sketch:** Grid of encoder sizes (0.2M → 30M, log-spaced) × data scales
  (CIFAR-10 subsets → STL-10 unlabeled 100k) × two objectives (EMA-JEPA vs LeJEPA-style),
  3 seeds, with a two-sided collapse battery (effective rank + centred variant per
  2610.09647, retrieval-bits per 2608.20516, probe + k-NN). Runs at the small end are
  minutes; the 30M end ≈ 20–30 h — budget ≈ 200 h with staged promotion (2606.11387) to prune
  dead cells early. Deliverable: a phase diagram (model size × data size × objective) of where
  JEPA self-sufficiency begins, directly testing whether the 2021 masked-vs-JE ranking
  (2112.10740) survives LeJEPA.
- **Feasibility:** 5 — this band is literally our hardware's native range; the main cost is the big-end cells.
- **Novelty:** 4 — explicitly unmade per two slices; collision of four published claims.
- **Main risk:** Boundary may be mushy (gradual degradation, no clean phase line) — report as
  dose-response curves instead; moderate scoop risk since the landscape names it (a
  differentiator is the two-sided, audited metric battery).

## Gap 8 — Late-training JEPA dynamics: the theory stops at the first epochs, and so does the data

- **Type:** stated-open-problem
- **Evidence:** The only quantitative JEPA dynamics theory is an early-phase linearization
  around the trivial fixed point (2610.02344), whose own limitations name late-stage dynamics
  as uncovered; slice 04: "Late-training dynamics are uncharted… feature competition, rank
  saturation, EMA schedules over full runs, and the interaction of dynamics with SIGReg-style
  regularizers are untouched." The At-Grok audit shows representation metrics read at the
  wrong time overstate effects 3–5× (2607.06639) — so even the descriptive record is suspect.
  Drive-vs-Decay also predicts EMA/masking/predictor-scale are *equivalent* knobs on μ — an
  equivalence never tested at the level of final downstream quality.
- **Why it matters:** "Training dynamics" appears in virtually every 2026 theory abstract
  (landscape thin-area #3); an empirical characterization of the late phase (when rank
  saturates, when the μ-boundary stops predicting, whether the knobs stay interchangeable to
  the end) is the dataset the next theory paper needs, and it directly tells practitioners
  whether early-stopping/selection on early signals is safe.
- **Why plausibly still open:** Slice 06 lists early-training collapse theory as taken
  (2610.02344) and nothing on the late phase; slice 04 notes a related ICLR 2026 paper also
  covers only the early phase.
- **Attack sketch:** Instrumented full-length runs (800-epoch CIFAR JEPA ≈ 20–30 h each per
  constraints.md) across the knob triplet {EMA rate, mask ratio, predictor scale} chosen to
  equalize early-phase μ, 3 seeds: if Drive-vs-Decay's equivalence holds, matched-μ runs
  should converge to matched rank/probe; divergence localizes where the linearization dies.
  Log per-mode spectra throughout (cheap SVDs on cached embeddings) and apply At-Grok-style
  read-time audits to every metric. ~12–15 full runs ≈ 250–350 h is over budget, so use 400
  epochs (≈ 10–15 h) and verify one pair at 800 → ≈ 180 h.
- **Feasibility:** 4 — full-length multi-config runs eat budget; feasible with trimmed epochs.
- **Novelty:** 4 — explicitly open, and it tests a published theory's untested equivalence prediction.
- **Main risk:** Descriptive-paper risk ("nice curves, no mechanism") — sharpen by
  pre-registering the knob-equivalence prediction as the falsifiable hypothesis; null
  (equivalence holds throughout) is itself a strong confirmation result for 2610.02344.

## Gap 9 — Is hierarchy redundant? The H-JEPA three-way contradiction has a CPU-cheap test

- **Type:** under-ablated-claim (theory vs empirics contradiction, explicitly unresolved)
- **Evidence:** Sample-complexity theory on hierarchical PCFG data calls explicit stacking
  "largely redundant" (2605.27734); H-JEPA reports 18%→73% on Visual AntMaze from exactly
  such stacking (2610.06805); Metro-WM shows learned subgoals are often unrealizable and
  retrieval beats them (2609.31868); T2G nearly matches hierarchy with everything frozen
  (2611.05847). Slice 06 open-problems: "Unresolved three-way contradiction," and its
  still-open list #2 proposes the test; landscape thin-area #1 calls H-JEPA "a four-year-old
  IOU with one data point."
- **Why it matters:** H-JEPA is the headline IOU of the 2022 position paper and the named
  future work of V-JEPA 2 (2506.09985) and LeWM (2603.19312); whether hierarchy earns its
  complexity decides the architecture roadmap for everyone attacking the horizon wall. Both
  the theory camp and the hierarchy camp must cite an adjudication.
- **Why plausibly still open:** All four papers are in the 2026 sweep, none runs the others'
  setting; the theory's PCFG world and the empirics' AntMaze have never been bridged.
- **Attack sketch:** Build a family of CPU-simulated environments with a controllable
  hierarchy-depth parameter L (PCFG-structured gridworld dynamics, bridging 2605.27734's
  data model to a plannable world). Train flat LeWM-class models vs 2-level hierarchical ones
  (both ≤30M total) across L, 3 seeds, measuring planning success and sample complexity vs L —
  the theory predicts flat models track hierarchy at every L given enough data; H-JEPA
  predicts a widening gap. Add the two cheap competitors (retrieval subgoals, learned temporal
  metric on frozen latents) as the slice-03 remedies ladder. ~20 runs × 4–8 h ≈ 100–160 h.
- **Feasibility:** 4 — hierarchical training doubles moving parts; environments are free, runs are LeWM-class.
- **Novelty:** 4 — explicitly flagged unresolved; the bridging testbed does not exist.
- **Main risk:** Construct validity (a PCFG-gridworld may satisfy neither camp's setting —
  mitigate by also running one standard maze task); result may be "depends on data coverage,"
  which is still the first quantitative statement of the boundary.

## Gap 10 — Probabilistic JEPAs: five incompatible fixes, zero comparisons, no branching-futures benchmark

- **Type:** structural-hole
- **Evidence:** Determinism-under-stochasticity is named a core flaw across slices
  (2610.05996, 2607.23531), and the published fixes — variational (2601.14354, 2603.20111),
  finite-support (2607.05238), mixture-density (2610.13956), flow-matching predictors
  (2610.05996) — "have never been compared, and no common branching-futures benchmark exists
  at any scale" (landscape thin-area #2; slice 06 still-open #5 says the same).
- **Why it matters:** Whoever defines the benchmark defines the subfield's scoreboard (the
  PLDM evaluation grid became a reusable protocol per slice 07; TwoRoom saturated). Each of
  the five fix papers becomes a citer, and the result decides which probabilistic mechanism
  the LeWM ecosystem adopts for partial observability.
- **Why plausibly still open:** All five approaches are in the 2026 sweep individually; the
  sweep's own gap list confirms no comparison or benchmark exists as of Nov 2026.
- **Attack sketch:** Build a MiniGrid/2D-physics suite with *controlled branching factor*
  (doors that open stochastically, occluded goals, forked corridors), CPU-simulated, with
  ground-truth future distributions. Implement the four cheapest predictor heads (variational,
  finite-support, mixture-density, flow-matching) on one frozen LeWM-class backbone — heads
  are small, so most compute is shared — and score calibrated multi-future coverage plus
  planning success under occlusion, 3+ seeds. Release the suite as the artifact (slice 05:
  the artifact is what gets cited). ~100–150 h including backbone training.
- **Feasibility:** 4 — four predictor implementations is real engineering; compute itself is modest.
- **Novelty:** 4 — a named, empty niche; first-mover benchmark value.
- **Main risk:** Implementation fidelity (a weak reimplementation of someone's fix invites
  rebuttal — mitigate by using released code where it exists); moderate scoop risk given how
  loudly the gap is named.

## Gap 11 — A text-JEPA target that preserves multiple completions — the explicit open call, testable at toy scale

- **Type:** stated-open-problem (verbatim open call in the diagnosis paper)
- **Evidence:** The JEPA Paradox paper proves deterministic latent regression fails when a
  masked span has many valid completions, reproduces the collapse cascade across 5 seeds, and
  states the open call: text-compatible objectives "must preserve multiple plausible
  completions rather than compress them into a single latent point" (2607.23531). The
  existing responses dodge rather than answer: paired views at 3× compute (2509.14252), a
  diffusion substrate (2606.00091), a geometric prior on one benchmark (2602.22617)
  (landscape thin-area #9).
- **Why it matters:** Text is the modality where JEPA's failure is best-diagnosed and
  least-answered; even a toy-scale demonstration that a set-valued/distributional target
  breaks the measured collapse cascade would be the first direct answer to the open call, and
  connects to Gap 10's mechanisms (same determinism root).
- **Why plausibly still open:** Slice 06 contains no paper answering the call; all 2026 text
  entries route around it (views, diffusion, trajectory geometry).
- **Attack sketch:** Use synthetic PCFG languages with a controllable number of valid
  completions per masked span (ground truth known), at the matched small-model scale
  2607.23531 itself used. Train vanilla T-JEPA as the failure baseline, then swap in
  distributional targets borrowed from Gap 10's menu (mixture-density and finite-support
  heads are the cheapest), tracking the paper's own cascade metrics (MI saturation →
  target-variance inflation → rank degeneration) plus completion-set recall, 5 seeds. The
  controlled branching knob makes the result a dose-response curve rather than a
  one-benchmark anecdote. ~60–100 h.
- **Feasibility:** 4 — compute-trivial; the bet is whether any cheap target actually works.
- **Novelty:** 4 — answering a verbatim open call that the field has only dodged.
- **Main risk:** High null risk (every tried target may still collapse) — but a clean negative
  with the cascade instrumented extends 2607.23531's result and is publishable; toy-language
  external validity will be questioned.

## Gap 12 — Is reconstruction really the culprit? The founding claim, retested beyond a toy

- **Type:** under-ablated-claim (the lineage's founding theoretical case, challenged once, on a toy)
- **Evidence:** The pro-JEPA cornerstone — reconstruction produces uninformative features
  (2402.11337, cited by the whole lineage per slice 01) — is directly challenged by a gated
  predictive autoencoder matching JEPA on a controlled LDS testbed, relocating the advantage
  from the objective to feature *selection* (2603.14131, self-limited to "toy testbed only").
  PiLaMIM separately suggests pixel-vs-latent is a false dichotomy (2501.03005). Landscape
  tension #6 lists the challenge as live and unresolved.
- **Why it matters:** If gated reconstruction matches JEPA at CIFAR/STL scale, the standard
  motivation paragraph of hundreds of JEPA papers needs rewriting, and reconstruction-based
  methods (more robust at small data per 2112.10740) come back into play exactly in the
  small-compute regime. If it fails outside the LDS toy, the founding claim gains its first
  adversarial confirmation.
- **Why plausibly still open:** 2603.14131 is in the sweep and stops at the toy; no 2026 paper
  extends the gated-AE-vs-JEPA comparison to real images; 2402.11337's own experiments are
  TinyImageNet-scale — i.e., the whole dispute already lives at our compute class.
- **Attack sketch:** Reproduce 2402.11337's subspace analysis on CIFAR-100/TinyImageNet
  (stated as small-scale), then port 2603.14131's gating mechanism to a conv/ViT-Tiny
  autoencoder and run gated-AE vs I-JEPA vs LeJEPA-style vs plain MAE under tuning parity,
  3 seeds, probe + k-NN + retrieval-bits. Add one noise-structure axis (high-entropy nuisance
  vs task-relevant-unpredictable, per the 2602.02603 vs 2610.13237 contrast in slice 08) to
  test the feature-selection account's prediction about *when* each side wins. ~120–180 h.
- **Feasibility:** 5 — all components are CIFAR-class; baselines are cheap at ≤30M params.
- **Novelty:** 3 — the dispute is published on both sides; the contribution is adjudication at the scale that matters.
- **Main risk:** Either confirmation outcome has lower novelty than a reversal; design the
  noise-structure axis so the paper delivers a boundary statement rather than a binary verdict.

## Gap 13 — LeWM's surprise-detection claim is unaudited at its own scale

- **Type:** under-ablated-claim
- **Evidence:** LeWM claims its latents support "surprise evaluation [that] flags implausible
  events" (2603.19312) — a claim the ecosystem repeats. Meanwhile prediction error is shown
  *not* to be a reliable physical-surprise signal on large video models — impossible events
  can yield lower error than possible ones (2611.01815) — and no studied latent world model
  passes the latent-rollout-consistency faithfulness test (2610.37588). Slice 06 still-open
  #6: "LeWM-scale end-to-end models' surprise and faithfulness … remain unaudited," and the
  pre-registered audit methodology is proven at ~70 consumer-GPU-hours (2611.05577).
- **Why it matters:** Surprise/VoE is the reward-free evaluation the whole lineage leans on
  (2502.11831 and its contested aftermath, slice 08); if the field's standard small substrate
  fails the audit, every LeWM-delta paper quoting surprise numbers inherits the correction.
  The audit genre is demonstrably the dominant 2026 small-lab lane (landscape compute table).
- **Why plausibly still open:** 2611.01815 audited large video models only; 2610.37588's LRC
  metric hasn't been applied to LeWM-class end-to-end models per slice 06 — but the sweep
  explicitly says "move fast."
- **Attack sketch:** Pre-register (2611.05577's template: sealed held-out data, one-shot
  tests) a surprise audit on the official released LeWM checkpoints: construct
  possible/impossible event pairs in its own environments (teleporting blocks, wall
  violations — trivial to script in the CPU simulators), test whether surprise localizes to
  violation frames and survives threshold choice (the 2611.01815 failure modes), and apply
  the LRC faithfulness metric. Near-zero training compute; retrain 2–3 seeds of LeWM only to
  check checkpoint-generality. ≤ 50 h total.
- **Feasibility:** 5 — checkpoint auditing, the cheapest genre in the corpus.
- **Novelty:** 3 — the methodology exists and the wave has visibly started; the specific target is open.
- **Main risk:** Highest scoop risk in this list (explicitly flagged "move fast"); null
  outcome (surprise works fine at LeWM scale) is a useful positive but modest; mitigate by
  bundling with Gap 3 or 5 infrastructure.

---

## Discarded candidates (and why)

- **Velocity/dynamics blind spots, action-insensitivity, fidelity-vs-planning decoupling,
  action-ranking audits, mask-geometry ablations within teacher frameworks, predictor-width
  effects, early-phase collapse theory, anisotropic/contrastive anti-collapse, trajectory
  straightening, learned temporal metrics, test-time training, hierarchical WM as a method** —
  all on slice 06's "already taken in 2026" list; only their explicitly-left-open residues
  appear above (Gaps 2, 3, 8, 9).
- **Action-free + reward-free world-model training** (landscape thin-area #6): real gap, but
  inferred-latent-action work has started (ACTS-WM, 2610.37963, for time series) and a
  credible attack likely needs data/scale for the inverse model; also weakest fit for the
  Hunter A lens (structural absence more than an admitted claim). Left to the structural-hole
  hunter.
- **Small-scale JEPA speedrun/leaderboard artifact** (slice 05 open problem): valuable but an
  artifact-engineering play, not a falsifiable question; novelty as *research* is low.
- **OOD-transfer replication of 2609.16551 at our scale**: the matched comparison exists; a
  second domain is incremental unless a mechanism is added.
- **Benign dimensional collapse for JEPA** (2210.00638 residue): admitted open, cheap, but
  low decision impact relative to the list above; cut at 13.

## Summary table (ranked by novelty × feasibility)

| # | Gap | Type | F | N | N×F |
|---|-----|------|---|---|-----|
| 1 | Teacher trilemma: EMA vs frozen vs none | stated-open-problem | 5 | 4 | 20 |
| 2 | Mask geometry without a teacher | under-ablated-claim | 5 | 4 | 20 |
| 3 | Imagination-error proxy across granularities | under-ablated-claim | 5 | 4 | 20 |
| 4 | SIGReg's stated failure modes unmapped | stated-open-problem | 5 | 4 | 20 |
| 5 | LeJEPA loss-as-selection claim stress test | under-ablated-claim | 5 | 4 | 20 |
| 6 | Predictability filtering: bug/feature boundary | structural-hole | 5 | 4 | 20 |
| 7 | Collapse-vs-size map, 0.4M–30M | missing-analysis | 5 | 4 | 20 |
| 8 | Late-training dynamics + knob equivalence | stated-open-problem | 4 | 4 | 16 |
| 9 | H-JEPA redundancy contradiction | under-ablated-claim | 4 | 4 | 16 |
| 10 | Probabilistic JEPA bake-off + branching benchmark | structural-hole | 4 | 4 | 16 |
| 11 | Text target preserving multiple completions | stated-open-problem | 4 | 4 | 16 |
| 12 | Reconstruction-culprit founding claim retest | under-ablated-claim | 5 | 3 | 15 |
| 13 | LeWM surprise claim audit | under-ablated-claim | 5 | 3 | 15 |

**Field-velocity caveat** (inherited from slice 06): ~10 JEPA papers/week; re-run the
post-cutoff sweep before committing to any gap above, especially Gaps 13, 3, and 10.
