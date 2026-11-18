# Decision Memo — Research Question Selection

**Role:** selector (final stage of the question pipeline) · **Date:** 2026-11-09
**Inputs:** `research/question/candidates.md` (4-candidate shortlist), the four adversarial
reviews in `research/question/reviews/`, `research/constraints.md` (binding rubric),
`research/gaps/gap-analysis.md`, `research/literature/00-landscape.md`.
**Decision rule applied:** a candidate with verdict `kill` or `scooped=true` is out unless
the review's evidence is explicitly rebutted; `proceed-with-changes` changes are folded into
the winner's definition. Judged on: survives-the-attacks, novelty, null-robustness,
feasibility margin, would-be-cited.
**Citation discipline:** every arXiv ID in this memo appears in the repo's `research/`
files (candidates.md, the four reviews, the landscape, or the gap analysis). IDs that
entered the repo via the reviewers' live sweeps of 2026-11-09 are attributed to those
reviews; no ID below is cited from memory.

This decision is final for the autonomous pipeline. §6 states exactly what a human veto
should weigh and what the fallback is.

---

## 1. Decision

**Winner: `mu-preflight-gauge`** — the μ = γ/σ pre-training gauge for JEPA transplant
benefit — **with all eight of review 1's required changes folded in** (final definition
in §4; the reframed headline is theory-scoping + backbone mechanism, not compute savings).

**Runner-up / fallback: `jepa-scaling-down-phase-diagram`** in review 3's re-scoped form
(0.4M–13M band, dose-response-first headline). Switch triggers in §5.

**Out: `cheap-signal-selection-audit`** — the only candidate with `scooped=true`. The
evidence (arXiv:2610.35766, live-fetched abstract quoted in review 2) directly falsifies
its stated differentiator. I do not rebut it; under the decision rule the candidate is out.

---

## 2. Final ranking

| Rank | Candidate | Review verdict | Review score | Scooped | Standing |
|---|---|---|---|---|---|
| 1 | `mu-preflight-gauge` | proceed-with-changes | 7.5/10 | No | **WINNER** |
| 2 | `jepa-scaling-down-phase-diagram` | proceed-with-changes | 6.5/10 | No | Runner-up / fallback |
| 3 | `predictor-carries-the-value` | proceed-with-changes | 6/10 | No | Held in reserve; not fallback |
| 4 | `cheap-signal-selection-audit` | proceed-with-changes (as reframed) | 5.5/10 | **Yes (partial, direct)** | Out under the scooped rule |

### Why #1: `mu-preflight-gauge`

- **Survives the attacks best.** Highest review score on the slate; every fault found
  (A100-hours silently treated as 3050-hours, SpeechCommands tokenization unstated, the
  fragile global Spearman ≥ 0.7 gate, the forking-path μ pipeline) is fixable *before any
  GPU run*. No fault touches the question itself — they touch the plan, and the repairs
  are concrete and cheap.
- **Novelty.** The only N5 on the gap board (gap 4): bridges the dynamics-theory camp
  (2610.02344) and the transplant-negatives camp (2609.31680, 2609.25541, 2610.29528,
  2609.16551) — two literatures with zero cross-citation. Verified unscooped by the most
  thorough sweep of the four reviews (8 arXiv API queries + 2 web searches + a freshness
  sweep of all 44 JEPA papers Oct 20 – Nov 9; 2610.02344 still v1). Best scoop profile on
  the board: this lane moves slowest, and the week-one CPU-side μ pre-registration is
  cheap, timestampable scoop insurance that no other candidate has an analogue of.
- **Null-robustness.** With the mediator chain logged (μ → realized collapse/rank →
  benefit) and all three links pre-registered, *every* outcome localizes: the theory fails
  off-domain at link 1 (a scoping result for the field's only dynamics theory), or holds
  at link 1 and breaks at link 2 (the mechanism-level null three repo-cited papers name as
  open). The 24-cell (× 3 pretrain seeds = 72-run) matched pretrain-vs-scratch benefit
  grid is citable by both camps regardless of outcome. *(Red-team gloss 2026-11-09: the
  grid is 24 cells — 3 backbones × 8 datasets, per research-question §5 and
  experiment-design §6; "72" counts pretraining runs, and must not appear in the paper.)* This is the strongest honest-worst-case on the slate — but only
  after review 1's change 3; as originally written the mid-range null was a shrug.
- **Feasibility margin.** Review-corrected plan 155–200 h, re-budgeted to ≤ ~180 h, vs
  the 240 h working cap → a real 60–85 h reserve. Compare: candidate 2 busts the cap
  outright (245–345 h re-derived), candidate 3 needs 40–60 h of trims to survive its own
  thermal discount, candidate 4's advertised ~100 h reserve shrank to ~5–35 h on honest
  re-costing. VRAM trivial (2.18 GiB measured peak vs 3.3 usable); longest run ~5 h vs
  the 96 h cap; the only candidate whose corrected plan clears every MUST with margin.
- **Would-be-cited.** Three distinct constituencies: the theory camp (first
  external-validity test of 2610.02344 outside its home regime), the transplant-negatives
  camp (2609.31680 explicitly handed the backbone-dependence mechanism to the community),
  and — conditional on the controls — the ~620-hit X-JEPA transplant genre. The
  "CIFAR-scale, who cares" objection is structurally preempted: UCR/UEA, SpeechCommands,
  and small tabular are the *native* scales of the literature under test (147 tabular
  datasets in 2609.25541; 9 backbones × 11 TS benchmarks in 2609.31680).

### Why #2: `jepa-scaling-down-phase-diagram`

Not scooped (the size × objective collapse map verifiably does not exist; the band is
being circled by three groups but none has the map). Its null is bounded by construction —
four published claims (2605.08241, 2209.15007, 2112.10740, 2511.08544) collide in exactly
our hardware band, so no outcome is empty. Its defects are real but mechanical: the 26M
column violates the ≥3-seed MUST and must be dropped/demoted (re-scope to 0.4M–13M), the
thermal discount was silently unapplied (212 → ~265 h), the promotion arm's cost is
conditional on where the boundary lands (30–180 h), STL-10 at native 96² was never costed,
and the headline bets on the least-likely "sharp boundary" branch. All are fixed by
review 3's eight changes, after which it is a solid, genuinely unscooped paper. It ranks
below the winner because its central comparison (EMA vs SIGReg per size) is only
meaningful under tuning parity at every size — a trap 2610.32562 shows is live
(predictor-width alone reverses small-scale orderings at every seed) — so its headline
carries a residual rebuttable-by-either-camp risk the winner does not have.

### Why #3: `predictor-carries-the-value` (held, not fallback)

Unscooped on the exact factorial and cheap, with real demand (landscape tension #7,
gap 8). But review 4 shows the pre-registered headline — ported predictor recovers ≥80%
of full JEPA's gain — is a ratio of small seed-noisy differences whose denominator G may
be ~0 or sign-unstable at ViT-Tiny/CIFAR scale (2610.32562), giving a 95% CI of roughly
±0.25–0.8 on the recovery ratio at 3 seeds: **the modal outcome is a fourth, uncitable
"inconclusive" branch that none of its three advertised graceful exits covers.** The
planning direction is already half-published at scale by the DINO-WM line (2411.04983,
2507.19468, 2512.24497), and the "field pretrains the wrong component" framing is
logically broken (a JEPA predictor only exists as the output of a JEPA run). Salvageable
as a scope-the-claim factorial after a pilot-then-power-gate redesign, but its viability
is only knowable *after* a ~15 h pilot measures G — too contingent to be the fallback.

### Why #4 / out: `cheap-signal-selection-audit`

The scooped rule applies and I do not rebut the evidence: review 2 live-fetched
arXiv:2610.35766 ("Improving Signals, Declining Encoder," 2026-10-26, absent from the
repo's Nov-8 sweep), which audits the **SIGReg-inclusive LeJEPA total loss** plus ten
other label-free signals with known-answer ground truth and finds they rate declining
runs as healthy in 9/10 seeds. That falsifies verbatim the candidate's three stated
differentiators ("first selection audit to include the SIGReg term"; "the metrics crisis
never attacked the SIGReg-inclusive total loss"; the scoop-defense line). The within-run
arm is now answered three times over (2610.19375, 2608.10145, 2610.35766). What survives
(across-config validity, planning endpoints, granularity reconciliation) sits in the
fastest-moving lane measured anywhere in this round — six adjacent 2026 papers in four
months, four missing from our own sweep, residual window 3–6 months — on a plan that
re-derives to 245–345 h against a 240 h cap, failing the ≥20% margin MUST as written.
A partially-scooped headline + the thinnest feasibility margin + the fastest decay is
the weakest combination on the slate regardless of its (genuinely intact)
null-robustness. Out.

---

## 3. Scooping provenance (preserved per candidate)

This section preserves the reviewers' live-search records of 2026-11-09 — our provenance
for the novelty claims. Raw XML per the reviews is in their session scratchpads; the
summaries below are the citable trace.

### `mu-preflight-gauge` (review 1 — NOT scooped)

**Searched:** 8 arXiv API queries + 2 web searches (2026-11-09): `"stability ratio"+JEPA`;
`abs:"stability ratio"+cs.LG` 2026-only; JEPA+transferability (20 newest);
`"joint-embedding"+"when pretraining helps"`; JEPA+"before training" 2026;
JEPA+(time series|tabular) Sep–Nov 2026; JEPA+predict+benefit; full freshness sweep of
all 44 JEPA papers 2026-10-20 → 11-09. Plus a version check on 2610.02344.
**Found:** `"stability ratio"+JEPA` returns only 2610.02344 itself (still v1; abstract
confirms no transplant-benefit experiments — the bridge is open). The
when-pretraining-helps query: zero hits. JEPA+"before training": only 2609.32481. The
time-series/tabular window (11 papers) and the 44-paper freshness sweep contain no
benefit-prediction or μ-bridge paper. 2610.07540's "unstable modes" is control-theoretic
(controllability Gramian), not μ. **Near-neighbors to position against, not scoops:**
2609.32481 (the existing member of the pre-training-time-score instrument class —
different target), the transferability-estimation genre (2610.17573, 2602.23916 — needs
trained checkpoints, predicts model choice not pretrain-vs-scratch), and 2610.32067
(Oct 23: controlled pretrain-vs-random-init EEG grids — erodes only the "first controlled
benefit grid" subsidiary claim, which is re-scoped to "first *cross-domain* grid with
pre-registered predictions").

### `cheap-signal-selection-audit` (review 2 — PARTIALLY SCOOPED, direct)

**Searched:** 8 arXiv Atom queries + web searches (2026-11-09): LeJEPA+"model selection";
JEPA+"model selection"; `all:"SIGReg"` by date; JEPA+(Spearman|checkpoint selection);
"unsupervised model selection" 2026; all JEPA submissions 2026-10-20 → 11-10; full LeJEPA
listing; (imagination error|rollout error)+planning Jun–Nov 2026.
**Found — the scoop:** arXiv:2610.35766 (2026-10-26, absent from the repo's Nov-8 sweep,
plausibly because its title contains no "JEPA" token): known-answer audit of the
SIGReg-inclusive LeJEPA loss + ten label-free signals; signals keep improving while factor
readability collapses in 9/10 seeds; checkpoint selection by these signals picks
post-decline checkpoints. Kills the candidate's stated differentiators and largely covers
its within-run and adversarial-degeneracy arms. **Additional near-neighbors missing from
the repo:** 2608.11174 (VIScore), 2609.33595 (worse one-step error yet +10 pt planning),
2609.02811, 2609.36227, 2608.18746. **Verified NOT taken:** the across-config selection
validity of the LeJEPA loss (zero hits for LeJEPA+model-selection; no independent
replication anywhere), the planning/read-time extension, and the across-size-vs-within-run
reconciliation (2610.10515 vs 2610.19375). Review 2 also surfaced a quote-discipline flag:
LeJEPA v1's own figure reports Spearman 94.52% (ViT-base/8, IN-1k); the circulating ~0.99
is a secondary-summary transform — relevant to anyone reviving this candidate later.

### `jepa-scaling-down-phase-diagram` (review 3 — NOT scooped)

**Searched:** 5 arXiv API queries (2026-11-08/09) + 2 web searches: JEPA+collapse (30
newest); JEPA+(model size|scaling down|phase diagram|tiny); SIGReg|LeJEPA (30 newest);
date-filtered JEPA|joint-embedding 2026-10-20 → 11-10 (the post-sweep window, ~40 hits);
self-supervised+collapse+(model capacity|sub-million|capacity threshold).
**Found:** no model-size × objective (EMA vs SIGReg) collapse map anywhere. Nearest
neighbors, none a scoop: 2610.32562 (0.7M encoders, synthetic, single size, no SIGReg
arm); unreviewed non-arXiv tiny-jepa code-WM drafts (eren23.github.io, 1.1M params, EMA
collapse ceiling, one size, code domain); 2512.03862 [live] (5M MIM segmentation, single
size); 2502.18056 [live] (small-*data* MIM-JEPA, not small-model); 2609.07915 (JEPA-to-edge
distillation — assumes the teacher the question asks to escape); λ-JEPA 2609.35288 and
UR-JEPA 2606.01443 [live] (regularizers, not maps). LeJEPA v3's published floor is
ResNet-18/ConvNeXt-Nano (~11–15M), so the candidate's novelty lives below ~10M and is
intact. Three groups are circling the band; assume a 3–6 month window.

### `predictor-carries-the-value` (review 4 — NOT scooped)

**Searched:** 6 arXiv API queries + 2 web searches (2026-11-09): joint-embedding-predictive
+ predictor + frozen-encoder/provenance; JEPA+predictor+transfer (18 hits, newest-first);
JEPA with "predictor" in title (4 hits); which-component/provenance phrasings (13 hits);
ported/discarded-predictor phrasings (0 hits); date-filtered 2026-09 → 11 JEPA + frozen +
encoder + predictor (15 hits).
**Found:** no encoder-provenance × predictor-provenance factorial with matched training at
any scale; the only JEPA-titled predictor papers remain 2607.16274 and 2610.32562 (both in
repo). **Near-neighbors bounding novelty:** 2607.16274 (checkpoint ports, occlusion only),
2512.24497 v3 (FAIR: predictor over frozen encoder), 2507.19468/2411.04983 (frozen DINO +
predictor beats V-JEPA — the planning direction already answered at large scale), plus
live-fetched 2608.07409 (UniJEPA ablation: frozen encoder w/o predictor post-training drops
to 66.3%), 2608.20974 (encoder-family comparison), 2610.15556/2611.04392 (predictor-centric
applications). The probe/occlusion factorial cells are the moat; the planning-only version
is half-published.

---

## 4. The winner, stated precisely (required changes folded in)

### 4.1 Final research question

> **Does the stability ratio μ = γ/σ of Drive-vs-Decay (arXiv:2610.02344) — computed on
> CPU before any training, with the full μ pipeline (tokenizers, mask distributions,
> aggregation statistic = unstable-mode count primary) frozen, code-hashed, and
> timestamped before the first GPU run — predict, under pre-registration, the
> within-domain rank-ordering and within-domain balanced sign of JEPA-pretraining benefit
> over matched from-scratch training (plateau-stopped, total-compute-matched,
> equal-tuning-budget arms; frozen linear probe at a fixed layer as primary endpoint)
> across a 3-backbone × 8-dataset grid spanning time series (UCR/UEA, test n ≥ 1000),
> audio (SpeechCommands at pilot-fixed ≤32×32-equivalent tokenization), and cheap-end
> tabular (≤0.5 A100-h-class) datasets — with μ's incremental predictive power reported
> over trivial baselines (dataset size, spectral-decay slope, intrinsic dimension,
> side-ablated μ) and a one-epoch training diagnostic, every null localized by the
> pre-registered three-link mediator chain (μ → early rank/collapse trajectory → benefit),
> and μ's factorized data-side × predictor-side structure tested against a pre-registered
> variance decomposition of the benefit grid (backbone main + dataset main + interaction)?**

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "cheap-end tabular (≤0.5
> A100-h-class)" is replaced by the pilot-timing rule. T-JEPA's Table 11 (arXiv:2410.05016)
> gives every candidate classification set more than 0.5 A100-h: Adult 0.84, Helena 1.03,
> Jannis 1.27. So the three tabular IDs are fixed at gate 3 from measured pilot timing,
> among rows whose μ prediction was filed at gate 1
> (`docs/architecture/07-mu-estimator.md` §8 item 10).

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of the same
> day. The tabular domain may run **2** datasets instead of 3, by one pre-registered,
> outcome-blind route: the gate-3 degradation rule under §5 trigger 2 below. Every domain
> keeps ≥ 2 datasets. Record: `docs/architecture/07-mu-estimator.md` §8 item 13.

> **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of 2026-11-18 fix
> when that route is taken: only after SpeechCommands has been subsampled, and only if the
> gate-3 budget test still fails. The test needs both (i) the training matrix ≤ 180 h
> and (ii) the all-in projection ≤ 240 h (§4.2 change 1 and §5 trigger 2 glosses).

Headline framing (change 8): the paper leads as the **first external-validity test of the
field's only quantitative dynamics theory (2610.02344) outside its home regime, and the
first candidate mechanism for 2609.31680's backbone-dependence puzzle**. The zero-GPU
go/no-go gauge is the corollary, explicitly scoped to small-scale transplants, with a
related-work paragraph positioning against transferability estimation (2610.17573,
2602.23916) and the pre-training-score precedent (2609.32481). The global Spearman ≥ 0.7
gate is demoted to a secondary outcome (it is noise-fragile at n = 24: attenuation makes a
true ρ = 0.8 read as ~0.66–0.72).

### 4.2 The eight changes folded in (binding on the executor)

1. **Week-one pilot before freezing the grid.** One backbone × one seed per dataset slot,
   measured on the 3050. Replace every A100/V100-derived cell estimate with a measured
   one; fix SpeechCommands tokenization (32×32 spectrograms or subsample) and tabular slot
   selection (≤0.5 A100-h-class datasets only) in writing; re-budget and hold the plan
   **≤ ~180 h** (A100-hour citations are never 3050-hours; honest conversion ~3–8×).

   > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "≤0.5 A100-h-class
   > datasets only" is replaced by selection from measured pilot timing, because no
   > candidate meets 0.5 A100-h on T-JEPA's Table 11 (0.84 / 1.03 / 1.27). The ≤ ~180 h
   > re-budget is unchanged and is now at risk for P5: a linear extrapolation gives
   > ≈ 224–236 h planned (experiment-design §6 row 10 gloss). The pilot decides.

   > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of
   > the same day. "≤ ~180 h" is tested on the projected **total** spend: the matrix rows
   > plus the reserve-funded LR sweeps and fixed-horizon continuations (experiment-design
   > §6). Counted that way, the 224–236 h above is ≈ 244–264 h committed, over the 240 h
   > working cap. If the pilot projects more than 180 h, the pre-registered degradation
   > rule applies (§5 trigger 2 gloss). The all-in reading is the executor's and is marked
   > for the user's confirmation (`docs/architecture/07-mu-estimator.md` §8 item 13,
   > Flag 30).

   > **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decision of
   > 2026-11-18. It **supersedes** the gloss above, which tested "≤ ~180 h" on the all-in
   > spend. The user's 2026-11-09 words were "If the gate-3 pilot projects over 180 h …";
   > "total" was a paraphrase.
   > - "≤ ~180 h" is tested on the **training matrix** (experiment-design §6 rows 1–14).
   > - A second test is added: the **all-in** projection (the matrix plus the
   >   reserve-funded LR sweeps and fixed-horizon continuations) must be ≤ 240 h, the
   >   working cap.
   > - The re-budget passes only if both hold.
   > - At planning rates both do (176.9 h; 196.9–204.9 h). At T-JEPA's Table 11 rates
   >   neither holds at first, and the degradation rule decides (§5 trigger 2 glosses).
   > - Record: `docs/architecture/05-experiments.md` G3; ledger entry 3.
2. **Freeze and timestamp the full μ pipeline** (tokenizers, mask distributions,
   aggregation = unstable-mode count primary, listed secondaries) with a code hash before
   any GPU run. This is also the scoop insurance — a hard week-one milestone.
3. **Mediator logging + three-link pre-registration** (μ → realized rank/collapse
   trajectory; collapse → benefit; μ → benefit), logged for every pretraining run via
   cheap SVDs on cached embeddings. Non-negotiable: this is what makes every null citable.
4. **Power fix.** UCR datasets with test n ≥ 1000; ≥5 seeds on scratch arms;
   pre-registered disattenuated/hierarchical estimate alongside raw Spearman; primary
   outcomes = within-domain rank prediction + within-domain *balanced* sign accuracy with
   bootstrap CIs; global Spearman ≥ 0.7 secondary.

   > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of
   > the same day. The *balanced* sign accuracy is scored against a threshold θ\* that is
   > the **per-domain median `frac_unstable` of the primary cells**, computed from μ alone
   > and frozen at gate 1. A cell is predicted positive iff its fraction is ≥ its domain's
   > median.
   > - *Why.* The earlier calibration gave θ\* = 0, which predicted "positive" in every
   >   cell. A constant classifier scores balanced accuracy exactly 0.5, so the sign test
   >   was decided before any GPU run.
   > - *What it tests.* Within each domain, whether μ's upper half benefits and its lower
   >   half does not.
   > - *What does not change.* The power fix's other requirements and research-question
   >   §4's thresholds.
   > - Record: `docs/architecture/07-mu-estimator.md` D13, §8 item 12; research-question
   >   H2 gloss.
5. **Trivial-baseline + one-epoch-diagnostic controls.** μ must beat dataset size,
   spectral-decay slope, intrinsic dimension, data-side-only μ, predictor-side-only μ, and
   a 1-epoch training diagnostic; report incremental predictive power. (This defuses the
   "JEPA helps when it trains stably — a 5-minute probe tells me the same" rebuttal.)
6. **Pre-register the factorization/interaction test.** Variance-decompose the benefit
   grid (backbone main + dataset main + interaction). A factorized μ structurally cannot
   predict interactions — the sharpest theory-native prediction, and it costs nothing.
7. **Protocol pins.** Plateau-based stopping with matched total compute between arms
   (2609.25541's fixed-horizon trap); frozen linear probe primary with fixed layer
   (2610.32067's probe-selection reversal); kNN secondary; pinned dataset versions/splits
   (UCR splits; SpeechCommands v2, class-set stated); identical tuning budget per arm
   (2003.08505 discipline).
8. **Reframe as in §4.1**, including the scoped subsidiary claim "first *cross-domain*
   controlled benefit grid with pre-registered predictions" (2610.32067 took the
   single-domain version for EEG).

### 4.3 Corrected budget and gates

- Corrected realistic total: **155–200 h** (UCR 3–14 + tabular 54–90 + SpeechCommands
  25–45 + scratch 15–30 + CIFAR/STL anchor 24–30), re-budgeted to ≤ ~180 h after the
  pilot, vs the 240 h working cap → ≥ 60 h true reserve. VRAM: no issue (≤ 2.18 GiB
  measured peak vs 3.3 GiB usable). Longest run ~5 h ≪ 96 h cap. Seeds: 3 per cell
  pretrained arms, ≥5 scratch arms.
- **Week-one gates (in order):** (1) μ pipeline frozen + timestamped; (2) per-slot pilot
  measured; (3) grid composition fixed in the pre-registration from pilot numbers;
  (4) commit-time scoop re-sweep (re-run review 1's q1–q8; watch for any 2610.02344
  follow-up or μ-bridge entry). Only then does grid training start.

---

## 5. Fallback and switch triggers

**Fallback: `jepa-scaling-down-phase-diagram`**, entering in review 3's repaired form,
not as originally written: headline band re-scoped to 0.4M–13M (26M column dropped or a
1-seed no-claims appendix); dose-response curves + the SIGReg-vs-EMA boundary shift as the
primary deliverable with "sharp boundary" a pre-registered tested hypothesis; tuning-parity
protocol across sizes (per-size LR mini-sweeps, pre-registered predictor-proportion and
EMA-momentum policies, 2-size sensitivity check); collapse measured at the backbone
interface with label-based probes as the primary order parameter; 5 seeds in
boundary-straddling cells with the boundary reported as collapse probability; screening at
75–100 epochs and promotion capped at ≤6.5M so ≤225 h bench-rate survives a 25% throttle
inside the 240 h cap; STL-10 downsampled (48²/64²) or restricted to ≤6.5M cells and
actually costed; scoop sweep re-run at commit time.

**Switch to the fallback if any of these fires:**

1. **Scoop trigger:** the commit-time or any later sweep finds a μ-bridge / transplant-
   benefit-prediction paper (any work connecting 2610.02344-style dynamics quantities to
   pretrain-vs-scratch benefit), or 2610.02344 gains a revision or follow-up containing
   transplant-benefit experiments.
2. **Pilot-budget trigger:** the week-one pilot cannot bring the grid under ~180 h while
   keeping ≥2 datasets per domain and all of §4.2's power requirements (e.g. no viable
   ≤0.5 A100-h-class tabular slots; SpeechCommands infeasible even at 32×32/subsampled).

   > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "no viable ≤0.5
   > A100-h-class tabular slots" reads as "no tabular slots viable at the measured pilot
   > timing", because the A100-h class is replaced by the pilot-timing rule (§4.1 gloss).

   > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of
   > the same day. "Cannot bring the grid under ~180 h" is read **after** a
   > pre-registered, outcome-blind degradation rule:
   > 1. first drop to **2 tabular slots**, still ≥ 2 datasets per domain. The dropped slot
   >    is the tabular slot with the highest pilot-projected cost, ties to the slug first
   >    in byte order;
   > 2. then cut the LR sweep's breadth to {3e-4, 1e-3} for every cell and both arms.
   >
   > The SC subsample rule applies inside each step. The trigger fires only if no step
   > brings the projected total spend to ≤ ~180 h. Every input is pilot timing. Record:
   > `docs/architecture/05-experiments.md` G3; `docs/architecture/07-mu-estimator.md` §8
   > item 13.

   > **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of
   > 2026-11-18. They **supersede** two points of the gloss above: its test ("projected
   > total spend to ≤ ~180 h") and its order.
   > - *The user's words* (2026-11-09) were: "If the gate-3 pilot projects over 180 h,
   >   drop to 2 tabular slots first (still ≥ 2 datasets per domain), then cut LR-sweep
   >   breadth."
   > - *The test.* "Under ~180 h" means **both** (i) the projected training matrix
   >   ≤ 180 h and (ii) the all-in projection (the matrix plus the reserve-funded LR
   >   sweeps and fixed-horizon continuations) ≤ 240 h.
   > - *The order.* The steps are walked in order until both hold:
   >   1. SpeechCommands shrinks first (subsample rule A → B → C);
   >   2. then one tabular slot is dropped, with A → B → C again;
   >   3. then the LR sweep is cut to {3e-4, 1e-3}, with A → B → C again.
   > - The trigger fires only if no step passes both tests.
   > - The choice of tabular slot (the costliest, ties by byte order) is the executor's
   >   pin, accepted by the controller, not a user ruling.
   > - Record: `docs/architecture/05-experiments.md` G3; ledger entry 3.

3. **Pipeline trigger:** the μ computation itself fails to produce a stable, pre-specifiable
   statistic on the pilot data (e.g. the unstable-mode count is degenerate — all-zero or
   all-saturated — across the grid under every pre-listed secondary), making the
   pre-registration vacuous before any GPU run.

   > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "degenerate — all-zero or
   > all-saturated — across the grid under every pre-listed secondary" is read as follows.
   > - A primary grid cell is **saturated** iff its `frac_unstable` (the pre-listed
   >   secondary "fraction μ > 1") is ≥ 0.99. The comparison is `>=` on the mean over the
   >   64 predictor-init draws.
   > - A cell is **zero** iff its unstable-mode count is 0.
   > - The trigger **fires iff all 24 primary cells are saturated, or all 24 are zero.**
   > - *Why it was loosened.* Under the strict reading (every pair unstable in every draw,
   >   under every secondary) the trigger was unreachable at our init. Max μ has no
   >   saturated state. The worst-draw predictor factor t_min is 3.009 / 3.583 / 1.855 for
   >   the three backbones, all above 1, and the data factor's maximum is ≥ 1, so the count
   >   can never be 0.
   > - A report-only readout, μ with each predictor draw rescaled to the paper's
   >   equilibrium scale (App. I.8, s_max = 1), is filed beside it. It never enters the
   >   trigger or any hypothesis test.
   >
   > Record: `docs/architecture/07-mu-estimator.md` D9, §8 item 2.

The switch costs little if taken at week one: the anchor-cell infrastructure (CIFAR-scale
ViT-Tiny JEPA training loop, collapse instrumentation via cached-embedding SVDs,
probe/kNN eval) carries over to the phase-diagram's screening ladder.

**Not the fallback:** `predictor-carries-the-value` stays in reserve behind the phase
diagram — its viability is only knowable after its own ~15 h G-measuring pilot, which
makes it a conditional bet, not insurance. `sigreg-failure-map` (the slate's designated
first alternate, rank 5) was not adversarially reviewed this round; if both the winner and
the fallback die, it must get its own review (including a live scoop sweep — its lane
borders the one 2610.35766 just published in) before any compute is committed.

---

## 6. For the human veto

- **What you are approving:** ~180 GPU-h (cap 240) over roughly 3–4 weeks of intermittent
  24/7 laptop training, aimed at an arXiv cs.LG paper whose headline is a pre-registered
  external-validity test of Drive-vs-Decay's μ outside its home regime, across time
  series / audio / tabular transplants, with a zero-GPU go/no-go gauge as the corollary.
- **The honest worst case** (after the folded-in changes): "μ governs early-phase collapse
  but not downstream transplant benefit, and here is which link breaks" — a mechanism-level
  null plus the largest controlled small-scale pretrain-vs-scratch benefit grid, citable by
  both camps. The uninterpretable-shrug outcome is engineered away by change 3; the
  noise-driven false-falsification risk by change 4.
- **The main residual risks:** (1) reviewer 1's biggest-risk note stands — benefit spreads
  in tabular may be so small (~1 pt, flat-negative per 2609.25541) that even the repaired
  within-domain primaries are noise-limited in that one domain; the design tolerates this
  (the domain then contributes mostly to the sign/mediator analyses), but a skeptic may
  still discount the tabular column. (2) The gauge is validated where pretraining is
  hours-cheap; the paper must not imply upward extrapolation (change 8 handles the
  framing, not the limitation).
- **If you veto:** say so before the week-one gates complete; the fallback in §5 starts
  from the same anchor infrastructure with ~nothing wasted.

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on §4.3's
> "≥ 60 h true reserve" (line 339). This is superseded by the 2026-11-18 budget test
> (`research-question.md` §1 gloss, lines 55–69). After G3, the reserve is 240 h minus the
> all-in projection. At the closure register's central estimate that is ≈ 38 h, and ≈ 98 h
> to the 300 h budget. Both figures are estimates. Record: closure register A63.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q8):** on §4.3 "Switch to the fallback if any of these fires" (line 363). Every
> fallback switch is the **user's ruling**, recorded in the gate ledger. The triggers fire
> automatically, but the switch does not. This resolves the disagreement with
> `05-experiments.md`, which already called it the user's call. The late-trigger reading is
> in the `research/constraints.md` gloss (a phase-gate projection over 240 h is finished if
> it is ≤ 300 h; above 300 h the grid stops and the user rules). Record: closure register
> A64.

> **Gloss (pre-freeze closure, 2026-11-18, correction to the gloss above):** the line
> "Switch to the fallback if any of these fires" is in **§5** (Fallback and switch
> triggers), not §4.3 as the gloss above says. The content of that gloss is unchanged.
