# Research Question Candidates — Merged, Deduped, Ranked

**Compiled:** 2026-11-08 by the shortlist editor from 10 candidate questions produced by
two independent generators (lens A = null-robust science, lens B = high-upside), scored
against `research/constraints.md` (4 GB VRAM / ≤300 GPU-h total / ≤240 GPU-h planned after
the ≥20% failed-run reserve / ≤30M params / ≥3 seeds) and `research/gaps/gap-analysis.md`.

**Method.**
- **Dedupe:** 10 raw candidates → **6 merged**. Four questions were generated
  *independently by both lenses* — the same convergence signal the gap analysis used at
  hunter stage, and treated the same way here: a strong prior that the question is real,
  visible, and well-formed. For each converged pair the better-evidenced writeup is the
  base, with the other lens's unique instruments, thresholds, and evidence folded in.
- **Scoring:** novelty × feasibility × null-robustness, each on 1–5.
  - *Novelty* is anchored to the gap board's novelty scores (gap 4 is the board's only N5).
  - *Feasibility* is budget fit against the **240 planned-hour working cap**, single-run
    length vs the 96 h cap, VRAM fit, and engineering risk.
  - *Null-robustness* is this file's own axis: how citable the worst honest outcome is.
- **Tiebreakers:** (1) lens convergence in this round, (2) gap-stage double discovery,
  (3) scoop risk / time-to-first-defensible-result.
- **Citation rule honored:** every arXiv ID below already appears in
  `research/constraints.md`, `research/gaps/gap-analysis.md`, or
  `research/literature/00-landscape.md` (which carry only API-verified IDs). Where a
  generator reported a live arXiv check, it is attributed as *lens B's live check* — not
  re-verified by this editor.

## Dedupe table

| Merged slug | Lens A original | Lens B original | Converged? | Gaps |
|---|---|---|---|---|
| `mu-preflight-gauge` | mu-ratio-transplant-predictor | mu-preflight-gauge | **★ yes** | 4 |
| `cheap-signal-selection-audit` | cheap-signal-selection-audit | cheap-signal-verdict | **★ yes** | 2 + 7 (+12 touch) |
| `sigreg-failure-map` | sigreg-failure-map | sigreg-operating-envelope | **★ yes** | 1 (+12 shared instruments) |
| `mask-teacher-factorial` | mask-teacher-factorial | mask-oracle-cross-modal | **★ yes** | 6 + 9 (+5 partial) |
| `jepa-scaling-down-phase-diagram` | jepa-scaling-down-phase-diagram | — | no (A only; gap 3 was itself double-discovered A7+B6) | 3 |
| `predictor-carries-the-value` | — | predictor-carries-the-value | no (B only) | 8 (+10 touch) |

Four of six candidates are double-generated, and all six sit on top-8 gaps. The two
lenses disagreed only at the margin: A spent its fifth slot on the scaling-down map
(gap 3), B spent its fifth on the encoder/predictor decomposition (gap 8). Both survive
the merge as singletons.

## Scoreboard

| Rank | Candidate | Converged | N | F | NR | N×F×NR | GPU-h plan | Scoop risk |
|---|---|---|---|---|---|---|---|---|
| 1 | `mu-preflight-gauge` | ★ | 5 | 5 | 5 | **125** | ~150 | low-moderate (best on board) |
| 2 | `cheap-signal-selection-audit` | ★ | 4 | 4 | 5 | **80** | ~220 | high (highest on board) |
| 3 | `jepa-scaling-down-phase-diagram` | gap-stage ★ | 4 | 4 | 5 | **80** | ~215 | moderate |
| 4 | `predictor-carries-the-value` | — | 4 | 5 | 4 | **80** | ~140 | moderate |
| 5 | `sigreg-failure-map` | ★ | 4 | 4.5 | 4 | **72** | 150–210 staged | high |
| 6 | `mask-teacher-factorial` | ★ | 4 | 4 | 4.5 | **72** | ~210 | moderate, asymmetric |

Tiebreaks applied: at 80, `cheap-signal-selection-audit` > `jepa-scaling-down-phase-diagram`
(lens convergence this round) > `predictor-carries-the-value` (gap-stage double discovery
A7+B6 vs single-discovery B3). At 72, `sigreg-failure-map` > `mask-teacher-factorial`
(gap rank 1; minimal defensible result within ~35 GPU-h of starting; the mask candidate
carries research-grade basis-engineering risk inside its headline cross-modal arm).

---

## 1. `mu-preflight-gauge` — score 125 ★ both lenses

**Question.** Can the stability ratio μ = γ/σ of Drive-vs-Decay (arXiv:2610.02344),
computed on CPU from data-side spectra and predictor-side parametrization **before any
training**, predict the pre-registered sign and rank-ordering (Spearman ≥ 0.7) of
JEPA-pretraining benefit over matched from-scratch training across a backbone × dataset
grid spanning time series (UCR/UEA), audio (SpeechCommands), and tabular domains?

**Scores.** Novelty 5 (gap 4, the board's only N5: bridges two literatures with zero
cross-citation). Feasibility 5 (~150 h planned → ~90 h reserve under the 240 h cap;
longest run ~5 h; transplant pipelines are the cheapest verified JEPA pipelines in the
corpus, 0.34–3.64 GPU-h/dataset per 2410.05016, one-V100-class TS runs per 2509.25449;
the μ computation itself is all-CPU). Null-robustness 5 (pre-registered falsification;
the matched benefit grid survives any outcome).

**Gaps attacked.**
- Gap 4 (top-6 #4): the μ-ratio as a cross-domain predictor of when JEPA pretraining
  helps — highest novelty on the gap board.
- Landscape tension #8: "when does JEPA pretraining help at all?" — no predictive theory
  of domain fit exists (2609.31680, 2609.25541, 2610.29528, 2609.16551).
- First external-validity test of the field's only quantitative dynamics theory outside
  its home regime — feeds gap 12's theory-scoping agenda.

**Contributions (merged).**
- HEADLINE: a zero-GPU, pre-training-time go/no-go gauge for JEPA transplants — the
  number every X-JEPA paper (~620-hit genre) would compute before burning compute;
  works-before-training predictors are the rarest and most-cited instrument class.
- First bridge (or measured non-bridge) between the dynamics-theory camp (2610.02344)
  and the transplant-negatives camp (2609.31680, 2609.25541, 2610.29528, 2609.16551) —
  two literatures with zero cross-citation; 2609.31680 explicitly handed the mechanism
  to the community two months ago.
- Direct answer to the backbone-dependence puzzle of 2609.31680 (benefit is a property
  of the backbone, not the dataset): μ factorizes into data-side and predictor-side
  terms, so it predicts exactly this structure if it predicts anything.
- First controlled matched pretrain-vs-scratch benefit grid at small scale, 3 seeds,
  with predictions filed before any run — reusable baseline numbers for the transplant
  genre and the benchmark any future domain-fit predictor must beat.

**Run matrix (merged; grounded in constraints.md measured numbers).**
(a) μ computation: token/patch correlation spectra under chosen tokenizer+mask plus
predictor-side terms, all CPU, 0 GPU-h — done, pre-registered, and timestamped before
any training. (b) Transplant grid: 3 backbone families × 8 datasets (UCR/UEA ~10 series
sets collapsed to the grid, SpeechCommands, ~4 tabular) × 3 seeds = 72 matched
pretrain+probe cells at ~1.2 GPU-h avg = ~86 h, plus 72 matched scratch baselines
× 0.4 h = ~29 h. (c) CIFAR/STL anchor cell tying to the theory's validated regime:
2 backbones × 3 seeds × 5 h (200-epoch ViT-Tiny JEPA at 75–90 s/epoch from the measured
1,390 img/s and 2–2.5× JEPA overhead) = 30 h. Total ≈ 145–150 h. Lens A's leaner variant
(no anchor cell) bounds the floor at ~111 h if budget pressure appears.

**Null-result story.** The strongest null on the slate: "μ governs early-phase collapse
but not downstream transplant benefit" is a mechanism-level answer to a question three
repo-cited papers name as open, the first published test of the leading hypothesis for
the transplant-benefit puzzle, and a scoping of the field's only dynamics theory at
exactly its claimed factorization. Because predictions are pre-registered before
training, a failed prediction is a clean falsification, not a fishing expedition — and
the 72-config matched benefit grid stands as the largest controlled small-scale
measurement of when JEPA helps, citable by both camps regardless.

**Scoop risk.** Low-moderate — the best profile on the board. Executing it requires
simultaneously working two literatures that do not cite each other; the 2610.02344 group
iterates on μ and regularizers, not transplants, and the transplant camp publishes
negatives without theory. Lens B's live check (2026-11-08): the only "stability ratio"
JEPA hit is 2610.02344 itself; no bridge paper exists. The 2-month-old mechanism handoff
in 2609.31680 could attract other takers — the CPU-side μ pre-registration should be
done and timestamped in week one.

**Merge notes.** Lens B's writeup is the base (explicit Spearman ≥ 0.7 threshold,
anchor cell to the theory's home regime, live scoop check); lens A contributes the
leaner 111 h floor plan and the per-arm dataset split.

---

## 2. `cheap-signal-selection-audit` — score 80 ★ both lenses

**Question.** Is cheap-signal model selection for small JEPAs valid — does LeJEPA's
SIGReg-inclusive training loss retain its claimed ~0.99 Spearman with downstream quality
(arXiv:2511.08544) at ≤30M scale when scored beyond linear-probe classification (against
probes, planning success, and across read-times and budgets), and does any cheap signal
(total loss, prediction term, rank variants, intrinsic dimension, imagination error)
rank models correctly both across a model-size ladder and across checkpoints within
runs, as the RoboJEPA / One-Step-Fidelity contradiction (2610.10515 vs 2610.19375)
implies it might not?

**Scores.** Novelty 4 (gap 2 + gap 7, both N4; audit genre, but no 2026 paper touches
the SIGReg-inclusive total loss or the granularity reconciliation). Feasibility 4
(~220 h planned — the tightest fit on the slate, only ~20 h under the working cap;
all single runs short; ladder top ~30M is inside the envelope, probes sub-minute per
2501.18452, planning eval CPU-side). Null-robustness 5 (the deliverable IS the
correlation table; every cell of the outcome table is publishable).

**Gaps attacked.**
- Gap 2 (top-6 #2, double-discovered at hunter stage): LeJEPA loss-as-model-selection
  audit — never independently replicated at any scale; slice 07 flags the 0.99 figure
  "verify before quoting."
- Gap 7: imagination-error proxy valid across scales but invalid across checkpoints —
  landscape tension #3, unadjudicated; the gap file explicitly recommends bundling 2+7
  on the shared checkpoint ladder.
- Touches gap 12: read-time validity (2607.06639's 3–5× overstatement transplanted to
  JEPA selection).

**Contributions (merged).**
- HEADLINE (heads-I-win-tails-I-win): if the claim holds — the field's first
  independently verified cheap selection instrument, extended to planning, for every
  budget-capped JEPA project (including this one); if it fails outside linear-probe
  classification — a scope correction to the flagship claim of the year's anchor paper
  (328 citations), which every Le* descendant must cite.
- Granularity reconciliation of landscape tension #3 in one controlled family:
  correlation computed both across a size ladder (RoboJEPA's claim, 2610.10515) and
  within runs across checkpoints (2610.19375's r = −0.010, corroborated by 2608.10145).
  Whatever structure appears IS the reconciliation — or shows one claim is
  scale-dependent.
- First selection audit to include the SIGReg term: the metrics crisis attacked one-step
  fidelity and rank (2610.19375, 2608.20516, 2610.09647), never the SIGReg-inclusive
  total loss (2610.19375 tested only the prediction component).
- Adversarial boundary arm: configs engineered to produce healthy-looking degenerate
  solutions (2608.20516-style) locate where each signal silently breaks.
- Methodology transplant with shelf life: budget-conditional selection curves
  (1909.03004) + read-time audits (2607.06639) — the template every subsequent
  cheap-signal claim gets measured against.

**Run matrix (merged).** (a) Selection grid: 12–14 LeJEPA/EMA configs spanning a
realistic hyperparameter selection set on CIFAR-100/STL-10 × 3 seeds × 150–250 epochs
(staged promotion, 2606.11387) at ~3 h avg = ~126–135 h, with dense checkpointing (free)
for read-time curves. (b) World-model ladder (gap 7): 5 sizes 2M→30M × 3 seeds × ~4–6 h
on 2–3 LeWM environments (Push-T, FourRoom-style; env steps CPU-side on 20 cores)
= 60–90 h. (c) Adversarial degenerate arm: 4 configs × 3 seeds × 2 h = 24 h. (d) Eval:
probes sub-minute (2501.18452), kNN and planning CPU-side, ~0 GPU-h. Total ≈ 219 h; cap
the ladder at 4–6 h/run average to hold the plan at ~220 h.

**Null-result story.** Every cell of the outcome table is publishable. If loss-selection
simply holds: first independent verification of a never-replicated anchor-paper claim
plus its first extension to planning — quieter but the citation both camps of tension #3
need. If it fails outside linear-probe classification: a flagship claim of a 328-citation
paper gets a scope correction. The design is hedged so some cell almost surely breaks
(the metrics-crisis literature predicts failure at planning endpoints). Worst case
delivers validated budget-conditional selection curves for the 4 GB class — the practical
artifact this project itself needs for all subsequent work.

**Scoop risk.** High — the highest on the slate. Slice 06 flags the metrics-crisis
cluster as the fastest-moving lane, and the claim's visibility invites replication.
Defenses: no 2026 paper has audited the SIGReg-inclusive total loss; the across-size vs
within-run reconciliation requires training a ladder, which the audit-only genre
(evaluation on released checkpoints) structurally avoids. Lens B's live check
(2026-11-08): zero LeJEPA model-selection replications, no JEPA "training loss +
selection" entries. If chosen, run first; the ladder infrastructure is reusable by the
SIGReg and scaling-down candidates if scooped mid-stream.

**Merge notes.** Lens A's writeup is the base (cleaner arm structure, signal list);
lens B contributes the SIGReg-term-inclusion framing, the 2608.10145 corroboration, the
328-citation stakes, and the live scoop check.

---

## 3. `jepa-scaling-down-phase-diagram` — score 80 (lens A; gap 3 was double-discovered at hunter stage, A7+B6)

**Question.** Does JEPA self-sufficiency — stable non-collapsed training without a
teacher or distillation — switch off at a sharp model-size boundary within the 0.4M–30M
parameter band, and does the SIGReg objective shift that boundary downward relative to
EMA?

**Scores.** Novelty 4 (gap 3, N4; landscape thin-area #4 — "no JEPA collapse-vs-size map
published"). Feasibility 4 (~215 h planned, ~25 h slack; longest single run 24 h, well
under the 96 h cap; the 26–30M anchor column is the expensive end; EMA-free arms halve
VRAM). Null-robustness 5 (four published claims collide in exactly this band — the
design cannot produce an empty result).

**Gaps attacked.**
- Gap 3 (top-6 #3, double-discovered A7+B6): the scaling-down collapse map 0.4M–30M.
  Four published claims collide in the consumer-GPU band: sub-0.5M SSL collapse
  (2605.08241), model/data-ratio-dependent partial collapse (2209.15007), the 2021
  masked-vs-joint-embedding small-data ranking (2112.10740), and LeJEPA's small-data
  viability claim (2511.08544).

**Contributions.**
- The first JEPA collapse-vs-size phase diagram (model size × data size × objective):
  every tiny-JEPA paper — the fastest-growing 2026 genre — currently picks model sizes
  blind; this becomes the standard "why ViT-Tiny" citation.
- A go/no-go answer on sub-1M JEPA without a distillation teacher — the open handoff of
  2605.08241 — deciding whether MCU/edge JEPA is a viable research line.
- A retest of the still-quoted 2021 masked-vs-joint-embedding small-data ranking
  (2112.10740) after the LeJEPA recipe change (2511.08544), via the matched small-MAE arm.
- The first direct measurement of whether SIGReg moves the self-sufficiency boundary
  relative to EMA, with the model/data ratio crossed per 2209.15007.

**Run matrix.** Grounding: 90 s/JEPA epoch at 5.4M; epoch time scaled ~linearly in
params. (a) Screening ladder: 6 log-spaced sizes 0.4M–13M × 3 objectives (EMA
I-JEPA-style, SIGReg LeJEPA-style, small-MAE) × 1 seed × 150 epochs; per-objective
column sum ≈ 15.6 h, ×3 = 47 h. (b) Data-ratio arm: 3 boundary-bracketing sizes
× 3 objectives × 2 subsampled data scales × 1 seed × ~1.5 h = 27 h. (c) Promotion
(staged, 2606.11387): 10 boundary cells × 3 seeds × 300 epochs at ~3 h avg = 90 h.
(d) 26M anchor column: 2 objectives × 1 seed × 200 epochs at ~0.12 h/epoch = 48 h
(longest single run 24 h). Collapse battery (two-sided rank 2610.09647, retrieval-bits
2608.20516, probe + kNN) is forward-pass cheap. Total ≈ 212 h.

**Null-result story.** The design cannot produce an empty result: a sharp boundary
contradicts LeJEPA's small-viability claim somewhere; no boundary at all contradicts the
sub-0.5M collapse claim; a mushy gradual degradation converts the deliverable into
dose-response curves that still adjudicate all four colliding claims. "No clean phase
line exists" is itself the correction to how the band is currently discussed.

**Scoop risk.** Moderate. Named open in the landscape and two slices with no taker
through Nov 2026 — visible-but-untaken for about a year, which cuts both ways. A partial
map (one objective, no data-ratio axis) could appear any month out of the tiny-JEPA
genre; the full 3-objective × model/data-ratio crossing with a uniform collapse battery
is the harder-to-duplicate artifact and should be the framing.

---

## 4. `predictor-carries-the-value` — score 80 (lens B)

**Question.** At ≤30M scale, does a frozen non-JEPA encoder paired with a JEPA-trained
predictor recover at least 80% of full JEPA pretraining's downstream gain on both probe
and planning endpoints — implying the usually-discarded predictor, not the celebrated
encoder, carries JEPA's transferable value?

**Scores.** Novelty 4 (gap 8, N4; slice 08 calls "JEPA pretraining produces better
encoders" the weakest link in the field's chain of claims). Feasibility 5 (~140 h
planned → ~100 h reserve; frozen features precomputed once make multi-seed predictor
training nearly free, 2609.39235 pattern; all runs ≤10 h). Null-robustness 4 (three
graceful exits, but the confirmation branch — "the encoder carries the value after
all" — confirms the field's default belief and is the quietest branch; the pre-registered
interaction term restores a headline if value is non-decomposable).

**Gaps attacked.**
- Gap 8: encoder-or-predictor provenance decomposition.
- Landscape tension #7: where does JEPA's value live? (frozen DINOv2 + trained predictor
  beats V-JEPA at forecasting, 2507.19468, and underpins DINO-WM, 2411.04983; predictors
  transfer across encoder families, 2607.16274; design choices dominate the objective,
  2512.24497).
- Touches gap 10: predictor-capacity cells double as the real-data anchor for the
  sensitivity map (2610.32562's synthetic reversal).

**Contributions.**
- HEADLINE: "the field pretrains the wrong component" — if it holds, the default
  workflow of the ~620-paper transplant genre (pretrain encoder, discard predictor) is
  inverted, and the reusable artifact becomes the ported predictor.
- The full factorial nobody ran at any scale: encoder provenance {JEPA, contrastive,
  supervised, frozen-random} × predictor provenance {jointly trained, ported, freshly
  trained on frozen features} with matched training — 2607.16274 only ported between
  released large checkpoints.
- Settles tension #7 at the one scale where a matched factorial is runnable at all
  (flagship-scale factorials are economically impossible — a structural monopoly for
  small compute).
- Quantitative decomposition mirroring 2610.19375's error-decomposition style: endpoint
  differences split into encoder-borne, predictor-borne, and interaction terms,
  pre-registered — with occlusion-robustness transfer (2607.16274's effect) as a
  held-out confirmation endpoint.

**Run matrix.** (a) Encoder pretrains, 4 provenances × 3 seeds: 400-epoch ViT-Tiny JEPA
~10 h, contrastive ~6 h, supervised ~4 h (36 s/epoch measured), random free
= (10+6+4) × 3 = 60 h. (b) Frozen-feature precompute: minutes, once. (c) Predictor
factorial: 4 encoders × 3 predictor provenances × 3 seeds = 36 trainings × ~0.5 h
(predictors are the small half; 2609.39235 pattern) = 18 h. (d) Planning arm on the LeWM
suite: 4 key combos × 3 seeds × 5 h = 60 h; environments CPU-side. Total ≈ 138 h.

**Null-result story.** Three graceful exits. If the encoder carries the value: the
weakest-link claim gets its first controlled confirmation — the citation the entire
encoder-reuse workflow currently lacks. If value is non-decomposable: the pre-registered
interaction term is the headline ("component reuse claims are architecture-specific"),
directly correcting the extrapolation from 2607.16274's checkpoint ports. Every branch
produces the same reusable table — which component to freeze, port, or retrain at small
scale — so the practical contribution is branch-independent.

**Scoop risk.** Moderate. The 2607.16274 authors are the natural extenders, and FAIR's
component-study line (2512.24497) could descend in scale. Lens B's live check
(2026-11-08): recent JEPA predictor+transfer hits are applications (world-model
variants), not provenance factorials. The factorial design plus planning endpoints is a
defensible combination, and the 60 h encoder-pretrain phase is shared infrastructure
with the SIGReg and scaling-down candidates if the portfolio runs several.

---

## 5. `sigreg-failure-map` — score 72 ★ both lenses (first alternate)

**Question.** Does SIGReg — the default anti-collapse regularizer of the entire Le*
ecosystem — have a non-empty, mappable failure region in (embedding dimension × batch
size × projection count × data diversity) space at ≤30M scale, and does the boundary of
that region follow the μ = γ/σ phase-ratio prediction of arXiv:2610.02344?

**Scores.** Novelty 4 (gap 1, N4 — the board's top-ranked gap). Feasibility 4.5 (staged
plan ~150 h with ~90 h reserve, expandable to the full ~210 h matrix; minimal defensible
result — the synthetic grid — within ~35 GPU-h of starting; EMA-free objective halves
VRAM on the 4 GB card; longest run ~3.75 h). Null-robustness 4 (the robust-everywhere
null is publishable and decision-relevant, but both lenses concede it is less cited than
a boundary; the μ-boundary test adds a second two-sided axis).

**Gaps attacked.**
- Gap 1 (top-6 #1, double-discovered A4+B2): the SIGReg failure map — failure modes
  stated in print by both critics (vanishing gradients under collapse, 2606.02572) and
  authors (low-diversity weakness, 2603.19312), never mapped.
- Gap 12 (partial): shares the collapse instrumentation (two-sided spectral monitoring
  2610.09647, retrieval-bits 2608.20516) and bridges to the dynamics-theory thread via
  the μ phase-ratio test.
- Gives VISReg (2606.02572), KerJEPA (2512.19605), Sub-JEPA (2605.09241), and Action-NCE
  (2608.17542) their missing comparison target.

**Contributions (merged).**
- HEADLINE: an operating envelope for the field's default regularizer — "SIGReg is safe
  when (dim, batch, projections, diversity) ∈ R, and fails like THIS outside" — the
  missing practitioner citation for every Le*-descendant paper (~10 JEPA papers/week
  ride on it, slice 06).
- First direct test of the vanishing-gradient claim, currently unverified in one
  paragraph of 2606.02572: initialize at/near collapsed solutions, log SIGReg vs
  VICReg/Action-NCE (2608.17542) gradient norms through recovery — hours of compute for
  a definitive mechanism answer.
- First verification of LeWM's own stated limitation (low data diversity weakens SIGReg,
  2603.19312) in LeWM's own CPU-cheap environments.
- First external test of the μ = γ/σ early-dynamics theory (2610.02344) as a boundary
  predictor — if the empirical boundary tracks μ, practitioners get a closed-form safety
  check; if not, the theory's scope is bounded at the point of practical relevance.
- A fixed grid into which KerJEPA, Sub-JEPA, and VISReg can be dropped.

**Run matrix (merged, staged).** Stage 1 (~35 h): synthetic latent-world grid (minutes/run
per 2609.21656), ~192–324 cells × 3 seeds ≈ 25–29 h — a minimal defensible map exists
here. Stage 2: CIFAR-10 screening 27 cells × 1 seed × 50 epochs = 34 h (collapse onset
is early-training), then boundary promotion 10–12 straddling cells × 3 seeds × 100–300
epochs = 90–112 h. Stage 3: vanishing-gradient arm, 18–30 short runs ≈ 9–10 h; LeWM
low-diversity arm 6–12 runs ≈ 24 h. Staged total 150 h (lens B); full matrix 208 h
(lens A). Collapse instrumentation rides on cached embeddings, CPU-side.

**Null-result story.** If SIGReg never fails across the feasible grid, the paper becomes
"SIGReg is safe at small scale: a negative map" — it refutes the small-scale relevance
of the VISReg critique (vanishing gradients true-but-inconsequential: recovery happens
anyway), validates the field's migration off EMA at the scale where most 2026 papers
train, and still supplies the envelope table and gradient-norm instrumentation the
alternative-regularizer papers need. The μ test is two-sided regardless: μ failing to
predict the boundary is the first published counterexample to the theory's reach.

**Scoop risk.** High. The Balestriero-lab pipeline is the structural threat, and gap 1
is the most visible double-discovery on the board; assume a 3–6 month window at ~10
papers/week. Mitigations: lens B's live check (2026-11-08) found the 15 most recent
SIGReg-citing papers are applications and alternative regularizers — nobody has
published or signaled an envelope study; the critics build alternatives, not maps.
Front-load the cheap synthetic grid so a partial map exists within days.

**Merge notes.** Lens A's fuller five-arm matrix is the base; lens B contributes the
staged 150 h plan, the ~35 h minimal-result milestone, and the live scoop check.

**Why ranked 5th despite gap rank 1:** the lowest null-robustness on the slate under
this file's scoring axis, plus high scoop risk — and it would double the collapse-map
type with candidate 3 in the shortlist (see below). It is the designated **first
alternate** if adversarial review kills one of the top 4.

---

## 6. `mask-teacher-factorial` — score 72 ★ both lenses

**Question.** Does the CPU-precomputable mask-recoverability score of arXiv:2609.32481
predict, under pre-registration, the ranking of mask geometries by downstream probe
accuracy across images (CIFAR-100/STL-10), audio spectrograms (SpeechCommands), and time
series (UCR) — and does its predictive power (and the block-vs-random gap itself) vanish
when the EMA teacher is removed, marking principled mask design as an EMA-era artifact?

**Scores.** Novelty 4 (gaps 6 + 9, both N4; the cross-modal predictor arm is "cited as
open by nearly every slice yet attacked by almost nobody," landscape thin-area #5).
Feasibility 4 (~205–210 h planned; the cross-modal arm's per-modality basis choice —
wavelets for spectrograms, spline/Fourier atoms for UCR — is itself research-grade
engineering risk, flagged by the gap file). Null-robustness 4.5 (every factorial cell is
informative and the audio adjudication stands regardless of which barrel fires; slight
discount because "score fails off-images" alone, without the teacher-interaction result,
is a modest boundary statement).

**Gaps attacked.**
- Gap 6 (top-6 #6): does mask geometry matter at all without a teacher?
  (2609.32481's own 19→1.5 frozen-target control × LeVJEPA's random-dropping win,
  2608.27395.)
- Gap 9: mask unrecoverability as a cross-modal predictor — folklore to measurement.
- Standing three-paper audio contradiction: curriculum masks needed (2311.15830) vs
  random-is-fine (2507.02915) vs image choices fail on audio (2405.08679).
- Touches gap 5: the target-regime arms double as a partial teacher-regime comparison.

**Contributions (merged).**
- HEADLINE (two-barreled): either a cheap instrument — a CPU score practitioners run
  before pretraining, converting the "single most important ingredient" of I-JEPA
  (2301.08243) from trial-and-error into measurement for any modality — or a
  default-shown-wrong: block-mask orthodoxy and the principled-mask-design agenda scoped
  to the dying EMA regime, licensing cheap random dropping as the field's default.
- First test of the masking theory's generalizing part: 2609.32481 validated the score
  within images only; the cross-modal prediction is what makes it a theory rather than a
  curve fit, and its authors flag the port as open.
- The mask-family × target-regime factorial nobody ran (slice 06: all existing ablations
  are within teacher-based frameworks), reporting the interaction term 2609.32481 itself
  flags as unexplained as a first-class result.
- Adjudicates the audio mask contradiction at matched SpeechCommands scale with
  pre-registered predictions of which published claim should win.

**Run matrix (merged).** (a) Image factorial: 4 mask families (block / random / strip /
ratio-swept random) × 3 target regimes (EMA / frozen target / SIGReg-no-teacher)
× 3 seeds × 160–200 epochs ≈ 144 h (lens A's 3-regime version; lens B's 2-regime + 30 h
frozen-target replication ≈ 150 h — equivalent coverage). (b) STL-10 spot-check of the
two extreme cells: 24 h. (c) Cross-modal arm: recoverability scores in
modality-appropriate bases, CPU, 0 GPU-h; matched small pretrains 3–4 masks
× 2 modalities × 3 seeds ≈ 27–36 h (transplant pipelines 0.34–3.64 GPU-h/dataset per
2410.05016); frozen-target control in one modality ≈ 13 h. Total ≈ 205–210 h; staged
promotion (2606.11387) trims non-discriminating cells if over.

**Null-result story.** Informative in every cell: "mask geometry still matters without
EMA" rewrites masking theory's scope upward and rehabilitates the design agenda for the
Le* era; "it does not" scopes the agenda to a dead regime and licenses cheap random
dropping; the score failing off-images is direct evidence on the theory's scope, which
the theory paper itself names open. The audio contradiction gets adjudicated regardless.

**Scoop risk.** Moderate, and asymmetric. The 2609.32481 authors are best-placed for the
image factorial — their own control begs it — so partial-scoop risk on that arm is real.
The cross-modal predictor arm requires modality-specific basis engineering and is
unlikely to be scooped jointly; lens B's live check (2026-11-08) found no cross-modal
taker of the score. If the image half gets taken, lead with the cross-modal arm.

**Merge notes.** Lens A's 3-regime factorial is the base; lens B contributes the
pre-registration framing, the cross-modal-moat emphasis, and the live scoop check.

---

## Top 4 shortlist for adversarial review

Selection rule: ranking order, with diversity of type enforced — the four span four
distinct methodological families, one each, rather than four flavors of one idea:

| # | Slug | Type | Why it advances |
|---|---|---|---|
| 1 | `mu-preflight-gauge` | pre-registered theory test / compute-free predictor | Only N5 on the board × cheapest plan (~150 h, 90 h reserve) × strongest pre-registered null; best scoop profile; both lenses converged. |
| 2 | `cheap-signal-selection-audit` | measurement-validity audit | Converged double-discovery on the anchor paper's never-replicated flagship claim; the deliverable is the correlation table, so no outcome is uninformative; adjudicates landscape tension #3. |
| 3 | `jepa-scaling-down-phase-diagram` | empirical phase diagram / collapse map | Four published claims (2605.08241, 2209.15007, 2112.10740, 2511.08544) collide in exactly our hardware band — a bounded null by construction; gap double-discovered at hunter stage. |
| 4 | `predictor-carries-the-value` | component-provenance factorial | Cheapest high-upside candidate (~140 h); small compute holds a structural monopoly on settling tension #7; diversifies the slate away from collapse/metrics studies. |

**Excluded from the four, with reasons.**
- `sigreg-failure-map` (rank 5): would be a second collapse-boundary map alongside
  candidate 3 — the two share the entire collapse battery and differ mainly in which
  axes are swept. Lower null-robustness and higher scoop risk than candidate 3 under
  this file's scoring. **Designated first alternate:** if adversarial review kills any
  of the top 4, it enters, and its staged plan means a defensible partial result exists
  within ~35 GPU-h.
- `mask-teacher-factorial` (rank 6): a second pre-registered CPU-score-predictor design
  alongside candidate 1, with research-grade basis-engineering risk inside its headline
  arm and the highest asymmetric partial-scoop exposure (the theory's own authors).
  Second alternate.

**Portfolio notes for the review stage.**
- Budget: no two of the top 4 fit the 240 h working cap together at full size
  (150 + 220 + 215 + 140); the adversarial review is choosing ONE winner (or one winner
  plus a cheap arm of another). Shared infrastructure if a hybrid is considered:
  candidate 2's world-model ladder serves candidate 4's planning arm; candidate 4's
  encoder pretrains serve candidates 3 and 5.
- Scoop ordering if the winner is delayed: candidate 2 decays fastest (highest scoop
  risk), candidate 1 slowest.
- Field-velocity caveat carried over from the gap analysis (~10 JEPA papers/week):
  re-run the live sweep for the chosen question before committing compute — the lens-B
  live checks reported above date to 2026-11-08 and were performed by the generator, not
  re-verified by this editor.
