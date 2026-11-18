# 04 — Evaluation: Endpoints, Benefit Metric, Mediators, Controls, Statistical Plan

**Role in the doc set:** the measurement system. Everything that turns checkpoints into
the numbers H1–H5 are scored on — and nothing else — is specified here.
**Binding upstream inputs:** `research/question/research-question.md` §4 (hypotheses and
all pre-registered thresholds — restated verbatim in §7.6 below),
`research/question/experiment-design.md` §4–§8 (arms, endpoints, mediator logging,
statistical plan — the source of truth this doc operationalizes),
`research/literature/07-evaluation-protocols.md` (the failure-mode evidence).
**Siblings:** `03-data.md` (splits, medprobe/μ subsets, leak rules), `01-model.md`
(backbone recipes, μ mathematics), `02-training.md` (stopping rules, which checkpoints
exist), `05-experiments.md` (when each measurement runs).
**Citation rule honored:** every arXiv ID below already appears in `research/` files.

---

## 0. Why the measurement system is frozen

The deepest lesson of literature slice 07 is that in self-supervised evaluation **the
protocol is part of the result**. The catalogued evidence, each item of which shaped a
pin below:

- Linear-probe and kNN results are "very sensitive to the hyperparameters involved," and
  feature batch-norm before the linear head removes most of that sensitivity
  (arXiv:2304.03456); BN in the probe is "critical" for unscaled features, and in-domain
  LP/kNN are valid for **ranking** methods but not for absolute numbers
  (arXiv:2407.12210).
- Validation-selected probe layers can **reverse** readings outright (arXiv:2610.32067) —
  the single scariest fragility for a study whose outcome *is* a ranking.
- Fine-tuning endpoints can fully reorder methods — the lung-ultrasound transplant study
  saw a complete ranking reversal across endpoints (arXiv:2609.16551). Our claims are
  therefore probe-scoped by construction, and "benefit" in this project always means
  *frozen-probe benefit*.
- Linear probes understate models trained with patch-local objectives — exactly JEPA's
  class (arXiv:2506.10178) — so we report an attentive-probe delta as context, while
  noting the probe-capacity confounder that paper itself warns about.
- A fixed training horizon **masked** the tabular negative result until plateau stopping
  removed it (arXiv:2609.25541): the stopping rule is part of the measurement, which is
  why the endpoint is defined on the plateau-stopped checkpoint with a fixed-horizon
  sensitivity re-read.
- Rank metrics are not endpoints: spectral metrics are "generally not reliable"
  (arXiv:2608.23182), rank can **rise** under degradation so one-sided monitors rate the
  worst checkpoint healthiest (arXiv:2610.09647), and probe + rank can both read healthy
  on a representation carrying zero retrievable instance information (arXiv:2608.20516).
  Hence: rank is a *mediator variable only*, measured two-sided, with a retrieval audit
  as the cheap gate.
- Unequal tuning manufactures orderings (arXiv:2003.08505); a cherry-picked seed is worth
  ~1 SD of fake improvement (arXiv:2109.08203); honest comparison under a budget means
  variance accounting (arXiv:2103.03098) and reporting at the compute actually spent
  (arXiv:1909.03004).

Every protocol parameter below is frozen in the pre-registration at gate 1 (two narrow,
explicitly-marked exceptions are instantiated at gate 3 by frozen *rules*: the H2
threshold θ\* in §7.3 and the audio tokenization candidate in `03-data.md` §6). After
gate 1, changing any of them is a reportable deviation, not a judgment call.

*Fix round 1 (user ruling 2026-11-09, second checkpoint).* θ\* is **no longer** a
gate-3 exception: it is the per-domain median `frac_unstable`, computed from μ alone and
frozen with the predictions at gate 1 (§7.3). The gate-3 exceptions are now the audio
candidate (`03-data.md` §6) and the outcome-blind budget degradation rule
(`05-experiments.md` G3), which may drop one tabular slot and may cut the LR sweep to
{3e-4, 1e-3} (`02-training.md` §4.2). All of them read pilot timing only. *Fix round 2
(2026-11-18):* gate 3 also applies the TAB ID rule (`05-experiments.md` G3;
`03-data.md` §1b.2), which swaps a tabular primary only if timing makes it infeasible.
That rule is an executor pin, for user confirmation at the G1 checklist.

---

## 1. The features under evaluation: the fixed-layer rule

**Rule (frozen):** every endpoint and every mediator instrument reads the encoder's
**terminal feature map** — the output of the final encoder block, after the encoder's
final normalization layer — and the vector endpoints (linear probe, kNN, retrieval
audit, SVD snapshots) use that map **mean-pooled over the token/position axis**. Per
backbone family (recipes in `01-model.md`): B1 ViT-class → final block output after the
final LayerNorm, mean over tokens; B2 conv/TCN → last stage's feature map, global average
pool over positions; B3 mixer → final block output, mean over tokens. The attentive-probe
secondary (§3.2) consumes the same layer's **un-pooled** token set. No layer search, no
pooling search, in any arm, ever.

**Why a fixed final layer and not the best layer.** Intermediate layers can genuinely
outperform the final one (arXiv:2609.28086), so fixing the layer costs us some absolute
accuracy. We pay that price deliberately: (i) validation-selected layers reverse readings
(arXiv:2610.32067), and a reversal-prone instrument is disqualifying for a study whose
primary outcomes are rankings; (ii) the quantity under study is a *contrast* — Arm P
minus Arm S at the **same layer of the same architecture** — so layer suboptimality
largely cancels in the difference; (iii) the EMA-teacher JEPA objective and μ's
derivation both live at the encoder output (arXiv:2610.02344), so the terminal layer is
the theory-relevant readout, not a convenience.

Features are extracted once per retained checkpoint — the **primary (plateau-stopped)
checkpoint** of every run and, for seed 0, the fixed-horizon H_fix checkpoint
(`02-training.md` §1.6) — encoder in eval mode, float32, over train/val/test splits as
defined in `03-data.md` §4, cached to disk, and consumed by all endpoints — so every
endpoint sees byte-identical features.

---

## 2. Primary endpoint: frozen linear probe (+BN)

**What "frozen" buys us, stated once.** The probe must be incapable of absorbing the
difference it is supposed to measure. A tuned probe (free layer, free architecture, free
schedule) is an extra model that can rescue a bad representation or sandbag a good one,
and slice 07 documents both failure directions (§0). So the probe is a fixed, tiny,
convex-ish readout with one symmetric, pre-registered degree of freedom (LR grid), and
the *layer* is not a degree of freedom at all.

**Exact protocol (frozen):**

| Component | Pin |
|---|---|
| Probe architecture | `BatchNorm1d(d, affine=False)` → `Linear(d, C)`; no dropout, no hidden layer |
| Why BN | removes feature-scale sensitivity that otherwise dominates probe variance (arXiv:2304.03456); "critical" for unscaled features (arXiv:2407.12210) |
| Input | cached mean-pooled terminal features (§1), train split; labels from `03-data.md` splits |
| Optimizer | AdamW, weight decay 0, cosine decay to 0, 100 epochs, batch 1024 |
| LR | chosen from the pinned symmetric grid **{3e-4, 1e-3, 3e-3}** by validation accuracy, independently per (cell, arm, training seed); identical grid and rule everywhere |
| Loss / metric | cross-entropy; endpoint = **top-1 test accuracy**, evaluated once, at the end |
| Probe seeds | 3 per training run (vary probe init + data order); endpoint per run = mean over probe seeds |
| Cost | sub-minute per fit at our scale (arXiv:2501.18452); the full ~250-fit eval phase is budgeted at 5 GPU-h (experiment-design §6 row 13) |

**Why a 3-point LR grid is not "tuning."** Optimal probe LR shifts with the pretraining
setup (arXiv:2501.18452), so a single global LR would systematically favor whichever arm
it happens to suit — an *asymmetric* bias. A 3-point grid selected on validation is a
deterministic, symmetric rule applied identically to Arm P, Arm S, and Arm R; it is
frozen as a *protocol*, which is what the experiment design means by "layer + LR protocol
frozen in prereg." The dangerous freedom slice 07 warns about is layer/architecture
selection (arXiv:2610.32067), which remains closed. (Flagged in §Flags for red-team
confirmation.)

**Which checkpoint gets probed.** Primary: the **plateau-stopped** checkpoint of each run
(stopping rule in `02-training.md`; plateau is primary because a fixed horizon masked the
tabular negative, arXiv:2609.25541). Sensitivity: the capped-horizon checkpoint is probed
with the identical protocol and reported as a sensitivity re-read; training must retain
both checkpoints (requirement on `02-training.md`).

---

## 3. Secondary endpoints and audits

### 3.1 kNN (no-knob companion)

Cosine similarity on L2-normalized cached features; gallery = train split, queries = test
split; k ∈ {10, 20, 200}; similarity-weighted vote with temperature 0.07 (pinned). No
training, no seeds, zero tunable optimization — which is exactly its value: a probe-free
cross-check that the LP ranking is not a probe artifact. Used for **ranks only**;
absolute kNN numbers are explicitly not comparable across settings (arXiv:2407.12210).

### 3.2 Attentive-probe delta (context, once per domain)

One pinned attentive probe (single cross-attention block: 4 learned queries, 4 heads,
width = encoder dim, concatenated query outputs → linear classifier; trained with the §2
recipe; parameter count reported alongside, since probe capacity is itself a confounder —
arXiv:2506.10178). Run on the **seed-0** primary checkpoint of every cell, 3 probe seeds
per fit; reported as the domain-mean of (attentive − linear) test accuracy. Purpose: quantify how much the linear
probe understates patch-local JEPA representations in each domain (arXiv:2506.10178) —
context for interpretation, never an input to H1–H5 scoring.

### 3.3 Arm R floor

Random-init encoder (3 init seeds) → identical frozen-probe protocol. Near-free, and it
contextualizes every benefit number against "any features at all" (the random-init
control pattern of arXiv:2610.32067). Reported per cell next to Arms P and S.

### 3.4 Retrieval-bits-vs-chance audit (the degeneracy gate)

Probe accuracy and healthy rank can coexist with **zero retrievable instance
information** (arXiv:2608.20516) — the one failure mode that would silently poison every
endpoint above. The audit, run on the primary checkpoint of every pretraining run
(Arm P grid cells + anchor; it needs a mask distribution, so supervised arms have no
analogue):

- Take the cell's 2,048-sample `medprobe` set (`03-data.md` §5.3). Embed each sample
  twice under two independently drawn masks from the cell's pinned mask distribution
  (mask seeds 1001/1002, frozen), mean-pooled terminal features, L2-normalized.
- Retrieval: for each view-1 embedding, rank all 2,048 view-2 embeddings by cosine;
  record top-1 accuracy and MRR.
- Null: 1,000 random permutations of the correspondence → permutation distribution of
  MRR. **Degenerate flag:** observed MRR below the null's 99.9th percentile.

A flagged cell is **not excluded** from any analysis. A collapsed representation is a
*legitimate outcome* — it is precisely what low μ predicts — so excluding degenerate
cells would amputate the dynamic range of the very prediction under test. The flag is
reported in the grid table and consumed by interpretation only ("degenerate cells
flagged, not silently kept" — experiment-design §7).

---

## 4. The benefit metric: Δ, d, CI, sign-resolvability

This is the quantity the entire study ranks and signs. Definitions are exact; estimator
code implements these formulas and nothing else.

**Per-run accuracy.** For training run r (one training seed of one arm of one cell):
acc(r) = mean over its 3 probe seeds of top-1 test accuracy (§2).

**Per-cell benefit (percentage points):**

```text
Δ_cell = mean_{3 P seeds} acc(P) − mean_{5 S seeds} acc(S)
```

Arm S runs 5 seeds because it is the noisier denominator of every benefit estimate and is
cheap (decision-memo change 4). Nothing is ever reported below 3 seeds, no seed is ever
dropped (`research/constraints.md`; a cherry-picked seed ≈ 1 SD of fake improvement,
arXiv:2109.08203).

**Effect size (the grid quantity):**

```text
d_cell = Δ_cell / s_pooled ,
s_pooled = sqrt( ((n_P−1)·s_P² + (n_S−1)·s_S²) / (n_P + n_S − 2) ),  n_P = 3, n_S = 5
```

where s_P, s_S are the SDs of per-run accuracies across training seeds (probe-seed
variance is nested inside per-run means). Why effect sizes and not raw Δ: raw accuracy
deltas are incommensurable across domains — a 2-point gain means different things on
FordA and Helena — and the within-domain ranks, the pooled estimate, and the H3 variance
decomposition all consume d (review 1 §4.3, folded into experiment-design §4). A
Hedges-style small-sample-corrected d (multiplying by J(n_P+n_S−2)) is reported as a
sensitivity column, since s_pooled at n = 3+5 is itself noisy; the primary d is exactly
the design's formula. (Flagged.)

**Confidence interval (frozen procedure).** Two-stage cluster bootstrap, B = 10,000:
resample 3 P training seeds and 5 S training seeds with replacement (clusters = training
seeds, the dominant variance unit); within each resampled run, resample its 3 probe-seed
accuracies; recompute Δ and d. Report percentile 95% CIs for both. Expected scale:
SE(Δ) ≈ √(σ²_P/3 + σ²_S/5) ≈ 0.9–1.5 pts at per-seed σ of 1–2 pts and test n ≥ 1000 —
which is why the power fixes (big test sets, 5 scratch seeds) exist (experiment-design
§8).

**Sign-resolvability (H2's gate).** A cell is **sign-resolvable** iff its 95% bootstrap
CI for Δ excludes 0. Cells with true |benefit| ≲ 1 pt are unresolvable *by design*, and
H2's resolvability rule handles that honestly instead of hiding it
(research-question §6.4).

---

## 5. Mediator-chain instruments (H4's measurement layer)

**Why these exist.** The mediator chain μ → realized early rank/collapse trajectory →
benefit is what converts any null into a which-link-broke statement (decision-memo
change 3, non-negotiable). The instruments below are logged for **every pretraining run**
at ~3% overhead (experiment-design §6 row 14).

**When.** Embedding snapshots of the fixed 2,048-sample `medprobe` set (`03-data.md`
§5.3), taken from the online encoder (eval mode, terminal layer, mean-pooled, float32):
at step 0 (init), every ¼ epoch for epochs 1–5, every 5 epochs thereafter, and at the
plateau checkpoint. SVDs run on CPU, asynchronously; snapshots are appended to the run's
log, never recomputed.

**Which metrics, and their known failure modes (slice 07), with mitigations:**

| Instrument | Definition (frozen) | Known failure mode | Mitigation |
|---|---|---|---|
| Effective rank, uncentred | RankMe: entropy of the normalized singular-value spectrum of the 2,048 × d embedding matrix (arXiv:2210.02885) | cannot separate task-relevant variance from noise; spectral metrics "generally not reliable" as quality scores (arXiv:2608.23182); never re-validated for predictive objectives (slice 04) | mediator variable only, **never an endpoint**; always reported alongside its centred twin |
| Effective rank, centred | same, after subtracting the column mean | centred vs uncentred variants can disagree across seeds (arXiv:2610.09647) | both logged; H4's trajectory summary pre-commits to the **centred** variant (frozen) |
| Two-sidedness rule | trajectories are read for *change in either direction* | rank can **rise** under degradation — a one-sided monitor rates the worst checkpoint healthiest (arXiv:2610.09647) | no analysis anywhere treats higher rank as better per se; L1/L2 use slopes and counts, interpretation uses the retrieval audit |
| Realized unstable-mode count | #{i : s_i(t) > κ·s_i(0)} on the centred spectrum, κ = 1, at the pinned early horizon t = end of epoch 5 | threshold/horizon are free parameters in principle | κ and t frozen at gate 1 with the μ pipeline; pre-listed secondaries (κ = 2; t = epoch 2) reported, never promoted |
| Early-rank slope (the L1 quantity) | OLS slope of centred RankMe over all snapshots in epochs 0–5, per run; per-cell value = mean over the cell's 3 pretrain seeds | early-training noise | ¼-epoch sampling density over the window; 3-seed mean |
| One-epoch diagnostic (H5's strongest competitor) | OLS slope of centred RankMe over the epoch-0→1 snapshots (5 points: 0, ¼, ½, ¾, 1) per run — the "epoch-1 rank slope" of experiment-design §4, exactly as `02-training.md` §6.3 logs it; per-cell value = mean over 3 pretrain seeds (a practitioner would have 1 run — noted in reporting) | same instrument family as the mediators, so it inherits their caveats | zero extra GPU cost by construction (read from logs); its H5 comparison is the pre-registered defense of the "before any training" headline |
| Retrieval-bits audit | §3.4, final checkpoints | probe + rank jointly insufficient (arXiv:2608.20516) | it *is* the audit |

**How H4's links consume these.** L1: within-domain Spearman between the μ unstable-mode
count and the realized early-rank slope. L2: within-domain Spearman between the realized
early-rank slope and d. L3 is H1 itself. The trajectory summary entering L1/L2 and the
mediation inequality (|ρ(trajectory, d)| ≥ |ρ(μ, d)| − 0.1) is the **early-rank slope**
(frozen choice; realized unstable-mode count is the pre-listed secondary summary).

---

## 6. H5 control predictors: exact definitions

**Why these controls.** μ's data-side term is a function of the token correlation
spectrum, which co-varies with mundane statistics; the theory's content is the specific
drive/decay competition (arXiv:2610.02344). If any trivial statistic matches μ's
predictions, the theory adds nothing here — and the most dangerous competitor is not
pre-computing at all but a 5-minute training probe (review 1 §3). Each control is
computed per cell (dataset-level controls take the same value for all 3 backbones of a
dataset — ties are handled by average ranks in Spearman):

| # | Control | Exact definition (frozen) | Level |
|---|---|---|---|
| C1 | Dataset size | log₁₀(n_train) (train-split sample count, `03-data.md` §4) | dataset |
| C2 | Spectral-decay slope | OLS slope of log λ_i vs log i over ranks i = 1…min(64, #nonzero), computed on **`lam_centred`**, as `c2_spectral_slope(ds.lam_centred)` and never on `ds.lam` (07 §7.1): the eigenvalues of the **centred (not standardized) covariance** of the identical flattened raw-token subsample the μ pipeline used for that cell (`07-mu-estimator.md` D2; `03-data.md` §5.2). "It's just the spectrum" is thus tested on literally the same data μ saw. μ's own data side stays uncentred (Eq. 2); C2 is centred so that the mean's rank-one term does not dominate λ₁ (user ruling 2026-11-09, 07 §8 item 9, glossed in experiment-design §5) | cell (tokenizer-dependent) |
| C3 | Intrinsic dimension | MST-based ID estimator (arXiv:2606.03338 — the most reliable label-free family per arXiv:2608.23182) on the raw tokenized representations of the 2,048-sample medprobe set (pre-encoder, flattened per sample), CPU | dataset×tokenizer |
| C4 | Data-side-only μ | unstable-mode count with the predictor-side factor replaced by its grid-wide geometric mean (exact construction in `01-model.md`; which side does the work?) | cell |
| C5 | Predictor-side-only μ | the mirror ablation: data-side factor replaced by its grid-wide geometric mean | cell |
| C6 | One-epoch diagnostic | §5's epoch-1 centred-RankMe slope | cell (requires 1 training epoch) |

Known caveat carried into interpretation: ID reliability is dataset-type-dependent
(arXiv:2608.23182) and C2-style log-log slope fits are sensitive to the fitted rank range
(the alpha-ReQ instability, arXiv:2608.23182) — which is why C2's rank range is pinned
here rather than fitted.

---

## 7. Statistical analysis plan, operationalized

Reporting rule for everything below: every cell = mean ± SD over seeds, all seeds, all
cells, in the released CSV; all curves at the compute actually spent, no extrapolated
claims (arXiv:1909.03004); variance accounting per arXiv:2103.03098.

```mermaid
flowchart TD
    accTitle: Analysis DAG from per-run accuracies to hypothesis scorecard
    accDescr: Per-run probe accuracies aggregate into per-cell benefit and effect size with bootstrap CIs. Effect sizes feed the within-domain Spearman estimates pooled hierarchically for H1, the balanced sign accuracy for H2, the variance decomposition for H3, and the paired control comparisons for H5. Mediator logs feed the link analyses for H4. Everything reports into the pre-registered scorecard.

    acc["per-run probe accuracies<br/>(3 probe seeds each)"] --> d["per-cell Δ and d<br/>+ 95% cluster-bootstrap CI (§4)"]
    d --> h1["H1: within-domain Spearman ρ(μ-count, d)<br/>+ hierarchical pooled estimate (§7.2)"]
    d --> h2["H2: balanced sign accuracy<br/>over resolvable cells (§7.3)"]
    d --> h3["H3: variance decomposition<br/>backbone + dataset + interaction (§7.4)"]
    d --> h5["H5: paired Δρ vs controls C1–C6 (§7.5)"]
    med["mediator logs (§5)"] --> h4["H4: L1, L2 link correlations<br/>+ mediation inequality (§7.5)"]
    mu["μ pipeline outputs<br/>(gate-1 frozen)"] --> h1
    mu --> h2
    mu --> h4
    mu --> h5
    h1 --> sc["pre-registered scorecard<br/>(thresholds in §7.6)"]
    h2 --> sc
    h3 --> sc
    h4 --> sc
    h5 --> sc

    classDef data fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef stat fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef out fill:#dcfce7,stroke:#16a34a,color:#14532d
    class acc,med,mu data
    class d,h1,h2,h3,h4,h5 stat
    class sc out
```

### 7.1 Units and uncertainty, once

- Cells: 24 = 3 backbones × 8 datasets; domains: TS 9 cells, audio 6, tabular 9.
- **If gate 3's degradation rule drops a tabular slot** (05 G3; user ruling 2026-11-09,
  second checkpoint): 21 = 3 × 7 cells; TS 9, audio 6, tabular 6. Every per-domain
  statistic then runs on that domain's actual cells, and every "24" that counts cells
  becomes 21:
  - H1's weights become w_dom = n_cells(dom) / Σ n_cells = (9, 6, 6)/21;
  - the global gate's Spearman is over 21 cells;
  - research-question §4's thresholds are unchanged, including H2's absolute "< 12
    resolvable cells → underpowered" (research-question §1 gloss). With 6 tabular cells,
    H2 scores the tabular domain only if all 6 are resolvable with both signs present;
  - θ\* is **not** recomputed (§7.3). The dropped slot's μ rows stay filed in
    `predictions-v1.csv` and are reported, but they enter no test.
- All Spearman correlations use average ranks for ties (dataset-level controls produce
  ties by construction).
- The generic uncertainty engine is the **cluster bootstrap**: datasets are the clusters
  for between-cell inference (resampling a dataset keeps its 3 backbone cells together —
  cells within a dataset share data and are not independent), training seeds are the
  clusters for within-cell inference, probe seeds are nested. B = 10,000 everywhere
  (B = 2,000 for the H3 re-decomposition, which refits a model per replicate).

### 7.2 H1 — within-domain rank transport (confirmatory)

- Per domain: Spearman ρ_dom between the μ unstable-mode count and d over the domain's
  cells (n = 9/6/9).
- **Pooled hierarchical estimate (the pre-registered estimator):**
  ρ_pooled = Σ_dom w_dom · ρ_dom with w_dom = n_cells(dom)/24, i.e.
  (9·ρ_TS + 6·ρ_AU + 9·ρ_TAB)/24 (or (9·ρ_TS + 6·ρ_AU + 6·ρ_TAB)/21 after a tabular drop,
  §7.1). CI: nested cluster bootstrap — resample datasets within
  each domain (with their backbone triplets), and training seeds within each cell
  (propagating benefit noise into the ranks); recompute ρ_dom and ρ_pooled per replicate;
  percentile 95% CI.
- Why hierarchical pooling instead of one global correlation: domains differ in endpoint
  units and tokenizer families, and at n = 24 a global Spearman is attenuation-fragile —
  measurement noise alone drags a true ρ = 0.8 down to an observed ~0.66–0.72
  (research-question §1), so a single global gate could fail on noise, not theory.
  Within-domain ranks + size-weighted pooling keep the comparison inside commensurable
  strata.
- **Leverage diagnostic (report-only, frozen here — red-team addition 2026-11-09):**
  because flagged-degenerate cells stay in the analysis (§3.4) and can exert single-cell
  leverage at n = 6–9 cells per domain, each ρ_dom is also reported as its
  leave-one-dataset-out range (min/max over dropping each dataset's backbone triplet).
  This never enters any pass/fail decision — H1's thresholds are scored on the full-data
  estimates only — it exists so a leverage-driven correlation is visible, not deniable.

### 7.3 H2 — balanced sign prediction (confirmatory)

- **Predictor (as ruled at the second checkpoint, 2026-11-09; 07 D13, §8 item 12):**
  sign(benefit) = positive iff the cell's `frac_unstable` **>=** θ\*_dom, where θ\*_dom
  is the **median `frac_unstable` of its domain's primary cells**. Both sides are the
  unrounded float64 64-draw means. The prediction is filed per cell as
  `h2_predicted_positive` next to `theta_star_domain` (07 D15, §7.1). The text below
  through "Consequence" is the first checkpoint's version, kept for the record.
- **Predictor (first checkpoint, superseded):** sign(benefit) = positive iff the cell's
  unstable-mode **fraction** `frac_unstable` > θ\*. θ\* is expressed in `frac_unstable`
  units, the fraction of
  non-excluded pairs with μ > 1 (user ruling 2026-11-09, 07 §8 item 5; glossed on
  research-question H2). *Why a fraction:* the pair count n_valid_data · L_valid differs
  across cells by orders of magnitude (N from tens of tabular features to 3,072 CIFAR
  coordinates; L_valid from 96 to 256), so a raw-count threshold calibrated on CIFAR would
  decide the small-N domains in advance.
- **θ\* provenance (two-stage, both stages frozen):** the *calibration rule* is gate-1
  frozen — θ\* is set to classify the theory's published home-regime phase boundary
  (arXiv:2610.02344) and the P1 CIFAR smoke-test pair (the two configs pinned to straddle
  that boundary, experiment-design §6 row 2); the resulting *numeric value* is computed
  and recorded at gate 3, **before any grid run**, and never revised. (The
  research-question's "frozen at gate 1" phrasing vs this two-stage instantiation is
  flagged below.)
  - *As ruled 2026-11-09 (07 §8 items 1, 5, 7).* "The published home-regime boundary" is
    the paper's **tabular** phase boundary (its Fig. 4, μ = 1). There is no published
    CIFAR boundary. "The P1 CIFAR smoke-test pair" is 07 D13's `-mulo` / `-muhi`, chosen
    from the pre-listed predictor init-gain grid: `-mulo` has `frac_unstable` = 0 and
    `-muhi` has `frac_unstable` > 0. In fraction units both are classified by
    "any unstable mode", so stage 1 gives **θ\* = 0** (positive iff `frac_unstable` > 0).
  - *Stage 2.* θ\* = 0 is recorded in the gate-3 amendment only if G2 passes (05 P1). If
    G2 does not pass, no θ\* is recorded and H2 follows G2's failure path.
  - *Consequence, noted at write-in and not ruled (Flag 9).* At the D6 init every primary
    cell has `frac_unstable` > 0 (07 D13 proof), so this classifier predicts "positive"
    in all 24 cells. Its balanced accuracy is then exactly 0.5 in every domain with both
    signs. H2 is decided in advance unless it is declared underpowered.
- **θ\* provenance as ruled at the second checkpoint (single stage, frozen at gate 1).**
  - *The rule.* θ\*_dom = `np.median` of `frac_unstable` over the domain's primary cells:
    TS `forda`, `elecdev`, `pendigits` × b1/b2/b3 (9 cells, median x₅); audio `sc35`,
    `audiomnist` × b1/b2/b3 (6 cells, median (x₃ + x₄)/2); tabular `adult`, `helena`,
    `jannis` × b1/b2/b3 (9 cells, median x₅). It reads μ only, no outcome data.
  - *When.* Computed at P0 and frozen with the predictions at gate 1. It is never
    recomputed: not after G2, not after a gate-3 swap, SC choice or tabular drop. A
    domain's grid cells therefore need not split evenly around θ\* after gate 3.
  - *Why `>=`.* A saturated cell has `frac_unstable` = 1.0 exactly. If more than half a
    domain's cells saturate, θ\* = 1.0, and a strict `>` would predict no positive cell,
    the constant classifier again. `>=` keeps both classes non-empty unless every cell of
    the domain has the same value (07 D13). *Scope (fix round 2):* that guarantee holds
    on the frozen 9 / 6 / 9 primary set that θ\* is computed from, and only there.
  - *When gate 3 changes a domain's cells, one predicted class can become empty (fix
    round 2, pinned).* θ\* stays frozen, but a tabular drop, a TAB swap or the SC choice
    changes which cells the domain scores. Example: θ\*_tab = 1.0 because six of the
    nine tabular cells saturate, and the only three cells below 1.0 belong to the slot
    gate 3 drops. Then every remaining tabular cell is predicted positive: the constant
    classifier, inside that domain only. A swap or SC variant can also empty the negative
    class. The pre-registered verdict is deterministic, and no new exclusion is added:
    1. The existing rules apply first and unchanged. A domain whose resolvable cells are
       all one sign is excluded (edge rule). Fewer than 12 resolvable cells in all makes
       H2 underpowered.
    2. Otherwise the domain is **scored as filed**. A one-sided prediction gives TPR = 1
       and TNR = 0 (or the reverse), so balanced accuracy is exactly 0.5. The stratified
       bootstrap CI is the single point 0.5.
    3. The domain therefore **cannot pass** (≥ 0.75). If it has ≥ 6 resolvable cells, it
       counts toward the falsification clause ("CI includes 0.5") exactly like any other
       scored domain.
    4. θ\* is **not** recomputed to rescue it. Recomputing after gate 3 would make the
       threshold depend on a gate-3 choice.

    *Why score it instead of excluding it.* The degeneracy follows from filed μ values
    and an outcome-blind gate-3 choice. Excluding the domain would let a timing decision
    remove an H2 domain, and scoring it is the conservative reading. Gate 3 can see the
    degeneracy before any grid run, so the G3 ledger entry records it. Its effect is then
    known in advance and cannot be discovered after outcomes.

    *Pending the user's decision at the G1 checklist (pre-G1 docs sync).* "Score as
    filed" is the executor's pin. The round-2 re-review recommends the alternative, and
    the user decides between them at G1 (ledger entry 4):
    - **Pin, score as filed.** BA = 0.5 and the CI is {0.5}, so the domain cannot pass and
      counts toward falsification.
    - **Recommended alternative, exclusion.** The domain is not scored, and is reported as
      *untestable after G3*, exactly as the edge rule treats a one-signed domain. The
      reason: a constant prediction carries no information about μ's ordering, so
      scoring it would let a gate-3 timing choice push H2 toward "falsified" without any
      test of μ.

    Either way θ\* is not recomputed, and gate 3 records the case before any grid run.
  - *What H2 now tests.* Within each domain, whether the cells μ places in the upper half
    have positive benefit and those in the lower half non-positive: "do higher-μ cells
    benefit more", scored on sign. It is a relative test, and it no longer tests the
    theory's absolute μ = 1 boundary, which every primary cell exceeds at the D6 init.
  - *The superseded fact, kept.* Under θ\* = 0, every primary cell was predicted
    positive. Balanced accuracy was then exactly 0.5 in every domain whose resolvable
    cells had both signs, and the stratified bootstrap CI below was the single point 0.5.
    H2 failed in every domain where it could be scored; the edge rule or the
    underpowered clause could only change which non-pass verdict it got. That is why the
    user replaced the calibration.
  - The G2 smoke pair no longer enters H2 at all. It remains the μ-collapse sanity check
    (05 P1).
- **Scoring:** per domain, over **sign-resolvable cells only** (§4), balanced accuracy
  = ½·(TPR + TNR), where the positive class is "benefit > 0." Balanced-within-domain
  scoring is mandatory: tabular is plausibly uniformly negative (arXiv:2609.25541), and a
  constant "negative" guess must earn zero credit, i.e. balanced accuracy 0.5.
- **Edge rule (frozen):** a domain whose resolvable cells are all one sign has undefined
  balanced accuracy → that domain is excluded from H2 scoring and reported as such (this
  is informative in itself, and the pre-specified rule prevents post-hoc score invention).
- **CI:** stratified bootstrap over resolvable cells within domain (resampling positives
  and negatives separately, preserving both strata), 95% percentile.

### 7.4 H3 — variance decomposition (secondary, theory-native)

- **Model:** d_bc = m + α_b + β_c + γ_bc + ε_bc over the 24-cell grid (b = backbone,
  c = dataset; β absorbs domain differences since d is in effect-size units), with the
  per-cell sampling variance v̂_bc (from §4's bootstrap) as the known error stratum —
  "seed replicates as error," the arXiv:2103.03098 variance-accounting pattern.
- **Estimation:** method-of-moments two-way decomposition — observed mean squares for
  backbone, dataset, and interaction, each debiased by the average v̂; negative component
  estimates truncate at 0 (standard). **Non-seed variance** := total between-cell
  variance minus mean v̂; reported shares = each component / non-seed variance.
- **Uncertainty:** full-pipeline cluster bootstrap (resample training seeds → rebuild the
  d grid → re-decompose), B = 2,000, percentile 95% CIs on the three shares.
- **Backbone-ordering test (H3b):** per domain, refit the decomposition on the domain's
  own grid (3 × 3, 3 × 2, 3 × 3); compare the fitted backbone main-effect ordering (rank
  of α̂_b) with the ordering of μ's predictor-side factor (`01-model.md`); exact 3-rank
  match, chance 1/6 per domain.

### 7.5 H4 and H5 — links and controls

- **H4 L1:** per domain, Spearman ρ(μ unstable-mode count, early-rank slope) with the
  §7.1 bootstrap CI. **L2:** per domain, Spearman ρ(early-rank slope, d). **Mediation
  inequality:** per domain, check |ρ(early-rank slope, d)| ≥ |ρ(μ-count, d)| − 0.1.
  μ beating its own realized trajectory by > 0.1 contradicts the mediation account — if
  observed, reported as exploratory and flagged (research-question H4).
- **H5 paired comparison:** for each control C1–C6, compute the pooled within-domain
  ρ_pooled(control) by §7.2's estimator; **paired** cluster bootstrap (same resampled
  datasets/seeds evaluated under μ and under the control in each replicate) yields the
  distribution of Δρ = ρ_pooled(μ) − ρ_pooled(control). Pass for a control requires
  **both**: point estimate Δρ ≥ 0.10 **and** one-sided 90% bootstrap CI for Δρ entirely
  above 0. H5 passes only if μ clears *every* control.

### 7.6 Pre-registered thresholds, restated verbatim (frozen at gate 1)

The authoritative text is `research/question/research-question.md` §4; this table is its
operational restatement and must never drift from it.

| Hyp. | Family | Pass requires | Falsified iff |
|---|---|---|---|
| H1 | **confirmatory** | within-domain ρ(μ-count, d) ≥ +0.5 in ≥ 2 of 3 domains, AND ρ_pooled > 0 with 95% bootstrap CI excluding 0 | pooled CI includes 0, OR domain ρ ≤ 0 in ≥ 2 of 3 domains |
| H2 | **confirmatory** | balanced sign accuracy ≥ 0.75 in each domain with ≥ 6 resolvable cells | balanced-accuracy 95% CI includes 0.5 in ≥ 2 domains with enough resolvable cells; OR < 12 of 24 cells resolvable → H2 declared **underpowered** (reported as such, never spun as support) |
| H3 | secondary | main effects jointly ≥ 60% of non-seed variance, AND predictor-side ordering matches fitted backbone ordering (exact 3-rank match) in ≥ 2 of 3 domains | interaction share exceeds combined main effects; OR ordering mismatch in ≥ 2 domains while H1 holds |
| H4 | secondary (localizing) | L1: ρ ≥ +0.7 in all 3 domains; mediation inequality holds per domain | L1 ρ < 0.4 or CI includes 0 in a domain → theory-scoping null for that domain; L1 holds + L2 fails → mechanism-level null |
| H5 | secondary | Δρ ≥ 0.10 vs **every** control, each with one-sided 90% CI above 0 | any control ties or beats μ (one-epoch parity specifically kills the "before any training" headline → pre-committed reframe, decision-memo change 8) |
| global gate | secondary (demoted) | global 24-cell Spearman ≥ 0.7, reported with disattenuated companion | — (never falsifies the headline on its own) |

**Disattenuated companion (frozen procedure):** ρ_disatt = ρ_obs / √R̂, with reliability
R̂ from split-seed benefit grids: for each of the 30 pinned disjoint seed splits (3 ways
to split P seeds 1-vs-2 × 10 ways to split S seeds 2-vs-3), build two independent d
grids, Spearman-correlate them, average the 30 correlations, Spearman–Brown-correct
(R̂ = 2r̄/(1+r̄); the unequal-half caveat is reported). This exists so a noise-attenuated
true ρ ≈ 0.8 cannot masquerade as a theory failure (experiment-design §8).

### 7.7 Multiplicity handling

- The **confirmatory family is exactly {H1, H2}**: both are scored against the fixed
  thresholds above and both results are stated pass/fail in the abstract, whatever they
  are. Decisions are threshold-based on pre-registered point criteria, not p-value-based,
  so no cross-hypothesis alpha spending is applied — the protection against forking paths
  is the gate-1 freeze plus the fixed decision rules, not post-hoc correction.
- H3–H5 are first-class but **labeled secondary** in every table and in the paper; they
  cannot rescue a failed confirmatory family and are interpreted as the outcome map in
  research-question §5 specifies.
- Anything not enumerated in this document is **exploratory and must be labeled so** in
  the paper — including any post-hoc aggregation statistic of μ (the pre-listed
  secondaries max μ and fraction μ > 1 are reported but never promoted; decision-memo
  change 2).
- Negative results are reported, not buried (`research/constraints.md`).

### 7.8 Deliverables of the measurement system

1. `results/grid.csv` — one row per (cell, arm, training seed, probe seed): accuracies,
   checkpoint ids, probe LR chosen, degeneracy flag. All seeds, no exclusions.
2. `results/benefit.csv` — per cell: Δ, d, CIs, resolvability, all endpoint variants
   (LP primary, kNN ranks, attentive delta, Arm R floor, fixed-horizon sensitivity).
3. `results/mediators/` — per run: snapshot-level rank trajectories + audit outputs.
4. `results/predictors.csv` — per cell: μ-count, secondaries, C1–C6.
5. `results/scorecard.md` — the H1–H5 table of §7.6 filled in, generated by code, with
   every number traceable to the CSVs.

---

## Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions). Key rulings: the 3-point probe-LR grid counts as frozen (flag 1);
θ\*'s two-stage freeze stands and must appear verbatim in the prereg (flag 2); the
early-rank slope stays H4's primary with the realized count as secondary (flag 5); this
doc's κ = 1 definition of the realized count supersedes 02's earlier τ-calibration; a
report-only leverage diagnostic is added to the prereg (flag 8).**

*Fix round 1 (2026-11-09):* the flag 2 ruling is superseded. The user's second checkpoint
made θ\* a single-stage freeze at gate 1, the per-domain median from μ alone (§7.3;
flags 2, 9, 10).

1. **Probe-LR grid vs "frozen LR protocol."** Experiment-design §4 says the probe "layer
   + LR protocol [is] frozen in prereg"; this doc operationalizes LR as a pinned,
   symmetric 3-point validation-selected grid (§2) rather than one global constant.
   Rationale given (asymmetric-bias avoidance, arXiv:2501.18452); red team should confirm
   this counts as "frozen" under review 1's forking-paths standard — the alternative
   (one global LR) is strictly more rigid but provably biased across domains.
2. **H2's θ\* timeline.** `research-question.md` §4 says all thresholds freeze at gate 1
   before any GPU run, but θ\* is calibrated on the home-regime boundary *plus the P1
   CIFAR smoke test* (a GPU run). §7.3 resolves this as rule-frozen-at-gate-1,
   value-instantiated-at-gate-3, before any grid run. The pre-registration text must
   state this two-stage freeze explicitly, or H2 is attackable.

   *Closed 2026-11-09 (second checkpoint, 07 §8 item 12):* θ\* is now the per-domain
   median of μ alone, frozen at gate 1 in a single stage. No GPU run enters it, so the
   timeline conflict no longer exists.
3. **d's noisy denominator.** The design's d = Δ/pooled-SD at n = 3+5 seeds has a noisy
   denominator that can inflate |d| in lucky-low-variance cells. We keep the design's d
   as primary and add a Hedges-corrected sensitivity column (§4). Red team: decide
   whether rank-based primaries make this moot (Spearman is invariant to monotone
   per-cell noise only if the noise doesn't reorder cells — it can).
4. **Arm P's plateau metric is not named in experiment-design.md** (only "validation
   metric, patience pinned"). This doc assumes `02-training.md` pins it (expected:
   validation JEPA prediction loss for Arm P, validation accuracy for Arm S) and requires
   both plateau and capped-horizon checkpoints to be retained (§2). Cross-check
   consistency; the endpoint definition depends on it.
5. **Mediator trajectory summary choice.** H4's links are scored on the early-rank slope
   (centred RankMe, epochs 0–5), with the realized unstable-mode count (κ = 1, epoch 5)
   as pre-listed secondary (§5). The experiment design logs both but does not rank them;
   if the red team prefers the count as primary (it is the theory's own statistic),
   that swap must happen before gate 1.
6. **kNN vote temperature (0.07) and the attentive-probe configuration (4 queries,
   4 heads) are pinned here without an upstream pin** — both are standard-practice
   values, used for secondary endpoints only, but they are new frozen content; confirm
   no sibling doc pins differently.
7. **Dataset-level controls produce tied ranks within a domain** (C1 ties across the 3
   backbones of each dataset; C3 likewise), which structurally caps their achievable
   within-domain Spearman below μ's. This is arguably the *point* (μ's predictor side is
   its claimed advantage), but H5's "beats every control by ≥ 0.10" partially embeds that
   structural advantage. The side-ablated controls C4/C5 are the honest comparison on
   this axis; red team should confirm the paper's H5 text distinguishes "beats
   dataset-level trivia" from "beats backbone-aware controls."
8. **Degenerate-cell policy** (§3.4: flag, never exclude) means a catastrophically
   collapsed Arm P cell contributes a large negative d to the grid. That is the intended
   behavior (collapse is the theory's prediction target), but it makes single-cell
   leverage on domain ρ possible at n = 6–9; the cluster bootstrap CIs carry this
   uncertainty, and no robust-correlation fallback is pre-registered. Confirm this is
   acceptable or pre-register a leverage diagnostic (report-only) before gate 1.

**Added 2026-11-09 (Phase 1, Task 3b: the gate-1 checkpoint rulings written in;
adjudication in `99-redteam-report.md` §6.4).**

9. **H2 under the rulings: θ\* = 0 in fraction units, and what that implies.** §7.3 now
   reads θ\* in `frac_unstable` units, calibrated on the tabular boundary (Fig. 4) plus
   07 D13's init-gain smoke pair, which gives θ\* = 0. Because the primary grid is
   computed at the D6 init, where every cell provably has `frac_unstable` > 0, the
   classifier is constant ("positive" everywhere). A constant classifier scores balanced
   accuracy 0.5 by construction. H2 therefore cannot reach 0.75, and it meets its own
   falsification clause in any two domains that have both signs. The same holds for any
   θ\* below the smallest primary-cell fraction.
   - This is recorded for the user and not re-decided.
   - The rulings that combine to produce it are 07 §8 items 1, 5 and 7.
   - Any remedy, such as a different calibration target or a different H2 statistic,
     would amend binding text and needs the user before gate 1.
   - C2 now uses the centred spectrum `lam_centred` (§6, 07 D2).

   *Settled 2026-11-09 (second checkpoint, 07 §8 item 12):* the user replaced the
   calibration with the per-domain median (Flag 10). The constant-classifier fact stays
   in §7.3 for the record.

**Added 2026-11-09 (Phase 1, Task 3b fix round 1: the user's second checkpoint;
adjudication in `99-redteam-report.md` §6.4).**

10. **H2's θ\* is the per-domain median, `>=`, frozen at gate 1 (§7.3); a tabular drop
    gives 21 cells (§7.1).**
    - The comparison is `>=`, where the first H2 gloss and the old §7.3 said "exceeds" /
      `>`. That is a knock-on of the median rule: ties at the top come from saturation,
      and `>` would empty the positive class whenever the median is 1.0. The second
      research-question H2 gloss records it.
    - H2 is now a within-domain median split. A pass means μ's ordering carries sign
      information inside a domain. It says nothing about the absolute μ = 1 boundary.
    - After a tabular drop the thresholds are unchanged, as the user's rule keeps ≥ 2
      datasets per domain. The tabular domain then has 6 cells, so H2 can score it only
      if all 6 are resolvable with both signs. That is a power cost of the rule, stated
      here so it is not discovered later.
    - *Fix round 2 (2026-11-18):* `>=`'s "both classes non-empty" holds only on the
      frozen 9 / 6 / 9 set. After a gate-3 drop, swap or SC choice a domain's prediction
      can become one-sided. §7.3 now pins that case: the domain is scored as filed,
      balanced accuracy is exactly 0.5, it cannot pass, and it counts toward
      falsification like any scored domain. θ\* is not recomputed.
    - *Pre-G1 docs sync (2026-11-18):* that verdict is the executor's pin. §7.3 now also
      presents the re-review's recommended alternative: the domain is not scored and is
      reported untestable after G3, like the edge rule. The user decides between them at
      the G1 checklist (ledger entry 4; `99-redteam-report.md` §6.4 line 47).
