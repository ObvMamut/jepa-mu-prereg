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
{3e-4, 1e-3} (the pretraining sweep only; the probe grid {3e-4, 1e-3, 3e-3} is never cut)
(`02-training.md` §4.2). All of them read pilot timing only. *Fix round 2
(2026-11-18):* gate 3 also applies the TAB ID rule (`05-experiments.md` G3;
`03-data.md` §1b.2), which swaps a tabular primary only if timing makes it infeasible.
That rule is an executor pin that the user confirmed at the G1 checklist (2026-11-18).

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
(`02-training.md` §1.6; H_fix = the epoch cap, and Arm S has no continuation) — encoder in
eval mode, float32, over train/val/test splits as
defined in `03-data.md` §4, cached to disk, and consumed by all endpoints — so every
endpoint sees byte-identical features.

**Which encoder (user decision, 2026-11-18, closure Q4).** Every endpoint reads the
**online** encoder, and for Arm P the EMA teacher is stored alongside it at every retained
checkpoint. No endpoint reads the teacher. Why: the mediators already read the online
encoder (§5), so one encoder for every instrument keeps the chain μ → realized rank →
benefit a statement about a single network. How the Arm P learning-rate sweep picks its
winner is 02's choice and is recorded there.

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
| Fits and LR selection | Each (run, checkpoint) gets **9 fits** (3 LRs × 3 probe seeds). The LR is chosen by the mean over the 3 probe seeds of val top-1 at epoch 100; ties go to the smaller LR. The endpoint is the mean over the 3 seeds of test top-1 at the chosen LR. *Why:* one LR per run, shared by its probe seeds, keeps the rule a single deterministic function of validation data, so no seed can pick a lucky LR for itself |
| Fit mechanics | `drop_last=False`; a reshuffle every epoch from the probe seed's generator; cosine stepped per step to 0 with no warmup; BN in train mode while fitting and in eval mode (running stats, momentum 0.1) at val and test. *Why:* each of these is a coin-flip a second implementer would otherwise make differently, and none of them favours either arm |
| Loss / metric | cross-entropy; endpoint = **top-1 test accuracy**, evaluated once, at the end |
| Probe seeds | 3 per training run (vary probe init + data order); endpoint per run = mean over probe seeds |
| Cost | sub-minute per fit in a published CIFAR protocol (arXiv:2501.18452, App. B.3); our fits run on CPU (§2 Device row); the eval phase: **2,664 linear fits** (296 probed checkpoints × 9) plus 216 attentive fits is budgeted at 5 GPU-h (experiment-design §6 row 13). The 296 checkpoints are 72 P primaries, 24 H_fix, 6 anchor primaries, 2 anchor H_fix, 120 S and 72 R. *As built (Phase 3; RD-D4):* only the GPU stage is charged (extraction, checkpoint load, the audit views, the attentive fits, the Arm R launches). G3 prices it per probed checkpoint; the linear and kNN fits are reported, never charged (§3.5) |
| Device | Linear probes and kNN on **CPU** in float32, with a thread count fixed at G3 and recorded in the env fingerprint. The attentive probe runs on the GPU. *Why:* floating-point results differ by device, and CPU probes cost 0 GPU-h. *As built (Phase 3, ruling X1; §3.5; Flag 17):* the thread count is `eval.protocol.CPU_PROBE_THREADS` = 4 (digest A G-A17: the fastest measured, and a bit-pin), and the fits run in a separate, GPU-hidden, uncharged CPU process |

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
both checkpoints (requirement on `02-training.md`). The sensitivity comparator is
Δ_fix = (P seed 0 at H_fix) − (the mean of the 5 S primaries). With n_P = 1, Δ_fix has no
seed CI and is reported as a point estimate.

---

## 3. Secondary endpoints and audits

### 3.1 kNN (no-knob companion)

Cosine similarity on L2-normalized cached features; gallery = the train split minus val,
queries = test split; k ∈ {10, 20, 200}; similarity-weighted vote with temperature 0.07
(pinned). The vote weights are exp(s/τ), with s the cosine similarity and τ = 0.07. Each
class scores the sum of its neighbours' weights, and ties go to the smallest class index.
kNN is computed on every probed checkpoint of every arm. No training, no seeds, zero
tunable optimization — which is exactly its value: a probe-free cross-check that the LP
ranking is not a probe artifact. Used for **ranks only**; absolute kNN numbers are
explicitly not comparable across settings (arXiv:2407.12210). "Ranks only" means it feeds
only the within-domain Spearman of a kNN-based benefit column, which is secondary.

### 3.2 Attentive-probe delta (context, once per domain)

One pinned attentive probe (single cross-attention block: 4 learned queries, 4 heads,
width = encoder dim, concatenated query outputs → linear classifier; trained with the §2
recipe; parameter count reported alongside, since probe capacity is itself a confounder —
arXiv:2506.10178). Run on the **seed-0** primary checkpoint of every cell, 3 probe seeds
per fit; reported as the domain-mean of (attentive − linear) test accuracy. Purpose: quantify how much the linear
probe understates patch-local JEPA representations in each domain (arXiv:2506.10178) —
context for interpretation, never an input to H1–H5 scoring.

*Pinned architecture and scope.* It runs on **Arm P's** seed-0 primary checkpoint of each
of the 24 grid cells. The block is LN on keys and values, then cross-attention from 4
learned queries (init N(0, 0.02)) with 4 heads at width d_fam. There is no MLP and no
residual. The concatenated query outputs go through BN(affine = False), then Linear. It
uses the §2 recipe (3 LRs × 3 seeds) and runs on the GPU. *Cost:* ≈ 1.5–3.5 GPU-h
(estimate). *Why:* every detail a second implementer could vary (the norm placement, the
query init, the extra layers) is fixed here, so the probe is one frozen object and its
parameter count is the one reported above.

### 3.3 Arm R floor

Random-init encoder (3 init seeds) → identical frozen-probe protocol. Near-free, and it
contextualizes every benefit number against "any features at all" (the random-init
control pattern of arXiv:2610.32067). Reported per cell next to Arms P and S.

*Pinned semantics.* The encoder is evaluated in eval mode at init, with BN running stats at
their init values and no recalibration. **The anchor has no Arm R.** *Why:* recalibrating
the BN statistics on data would give the floor a small piece of training, and then it would
no longer mean "any features at all".

### 3.4 Retrieval-vs-chance audit (the degeneracy gate)

Probe accuracy and healthy rank can coexist with **zero retrievable instance
information** (arXiv:2608.20516) — the one failure mode that would silently poison every
endpoint above. The audit, run on the **primary checkpoint** of every Arm P run and the
anchor (it needs a mask distribution, so supervised arms have no analogue), read with the
**online** encoder (the same encoder §5's mediators read):

- Take the cell's 2,048-sample `medprobe` set (`03-data.md` §5.3), n = 2,048. Embed each
  sample twice under two independently drawn masks from the cell's pinned mask
  distribution (mask seeds 1001/1002, frozen, drawn through the cell's own sampler),
  mean-pooled terminal features, L2-normalized.
- Retrieval: for each view-1 embedding, rank all 2,048 view-2 embeddings by cosine, ties
  broken by index; record top-1 accuracy and MRR.
- Null: 1,000 random permutations of the correspondence → permutation distribution of
  MRR. **Degenerate flag:** observed MRR below the null's 99.9th percentile.
- The statistics are MRR and top-1 accuracy, and nothing is expressed in bits. *Why:* MRR
  against a permutation null is what is actually computed, and a "bits" label would imply
  an information estimate that is never made.

A flagged cell is **not excluded** from any analysis. A collapsed representation is a
*legitimate outcome* — it is precisely what low μ predicts — so excluding degenerate
cells would amputate the dynamic range of the very prediction under test. The flag is
reported in the grid table and consumed by interpretation only ("degenerate cells
flagged, not silently kept" — experiment-design §7).

### 3.5 As built in Phase 3: where evaluation runs, and its numerics (Flag 17)

This section is the contract of the merged evaluation code (`src/jepa_mu/eval/`). The sources are
digest A (`docs/superpowers/phase3-prep/digests/A-eval-endpoints.md`) and rulings X1, X2 and X9.
Every reading named below is filed in `analysis.frozen.READINGS` and shown to the user on
`docs/superpowers/phase3-user-review.md`.

**Two stages (ruling X1).** *Why split at all:* the budget ledger charges whatever holds the GPU
slot (06 D22). If the linear fits ran inside the run child, 1.6 to 7 hours of CPU work would be
billed to the GPU budget, and "CPU probes cost 0 GPU-h" (§2) would become false (digest A §0).

| Stage | What it does | Where, and whether it is charged |
|---|---|---|
| GPU stage (`eval.stage.gpu_stage`) | pooled extraction of every retained checkpoint; the audit's two masked views (Arm P primaries); the attentive probe on tokens held in RAM (the P seed-0 grid primary); a P sweep point's train + val extraction | inside the run child, between `evaluating` and `done`, on the run's device; charged through the attempt's `wall_s` (plan ruling R5) and reported in `eval/gpu_stage.json` |
| CPU stage (`python -I -m jepa_mu.eval.stage cpu RUN_DIR`) | the linear probes, kNN, the audit's permutation null and flag, Arm S's own-head number, a sweep point's record, the sidecars, then the staged rows | a queue action (`RE_EVAL`, then `COMMIT_STAGED`, then `GC`; 06 §8.1) in a subprocess with `CUDA_VISIBLE_DEVICES=""`, 4 threads and `nice -n 10`; **uncharged** |

The two stages meet on disk only.

- **The feature cache** (`eval.cache`; digest A G-A5) is `runs/{id}/features/{checkpoint}/`:
  - `{train,val,test}.npy` as float32 C-order and `*_y.npy` as int64;
  - for Arm P primaries, `audit.npz` and `audit.json`;
  - **`meta.json`, written last**. A cache without it is incomplete. It holds the weights' and
    each array's sha256 and the non-finite counts.

  A rewrite swaps whole directories atomically (temporary directory, old one aside,
  `os.replace`), so a crash never leaves half a cache. Tokens are never written. After a crash
  they are re-extracted, and the re-extraction must reproduce the pooled bytes the cache recorded,
  or the stage refuses (`DeterminismFailure`). *Why:* the disk budget (SC35-b3's tokens alone are
  6.94 GB), and a changed weights sha exposes a stale cache. After the rows verify, `GC` deletes
  the arrays and keeps `audit.npz`, `meta.json` and the sidecars (≈ 1–2 MB per run).
- **The sidecar** `eval/{checkpoint}.json` (digest A G-A15) holds what the results schema has no
  column for: each LR's and probe seed's `val_correct`, `chosen_lr`, `n_val`, `test_correct`, the
  audit (MRR, top-1, p99.9, `null_degenerate`, n), Arm S's own-head test top-1, the attentive
  `n_params`, the threads, the eval commit and the cache meta's sha256. The rows stay
  authoritative (X5).
- **Sweep points (ruling X9).** A P sweep point's CPU stage runs
  `run_protocol(..., probe_seeds=(0,), use_test=False)` on its truncation features and writes
  `eval/sweep_point.json`. An S sweep point needs no features: its count is the head's own
  `val_metric` over the `n_val` the GPU stage recorded. Neither writes rows (02 §4.2).

**kNN numerics (§3.1; digest A G-A10).** Every step is a fixed function of the cache, so kNN
has no seed:

1. both sides are L2-normalized in float32;
2. similarities are one float32 SGEMM per chunk of `KNN_CHUNK` = 1,024 queries (GEMM blocking
   can change bits, so the chunk is pinned);
3. neighbours are ordered by `np.lexsort((gallery_idx, -s))`;
4. votes are `exp(s / 0.07)` in float32, summed per class in neighbour order;
5. the winner is the first maximum, so a tie goes to the smallest class.

One top-max(k) pass serves k = 10, 20 and 200.

**The attentive probe (§3.2; RD-A7, digest A G-A6).**

- *Internals:* one `LayerNorm(d)` on the token set, feeding keys and values (queries are not
  normalized); the `nn.MultiheadAttention(d, 4, bias=True)` parameterization;
  `BatchNorm1d(4d, affine=False)`; then `Linear(4d, C)`.
- *Init order,* from the probe seed's CPU generator: the queries N(0, 0.02), `in_proj_weight`
  Xavier-uniform, `out_proj.weight` Kaiming-uniform (a = √5), then the head.
- *Parameter count:* every parameter, b_k included: 4d + 2d + (4d² + 4d) + (4dC + C), from
  84,771 to 367,204 per cell.
- *The forward is folded:* each query is projected through W_k once, the attention-weighted mean
  of the normalized tokens is taken, and W_v is applied once. This is an exact rewrite of the same
  function, at ≈ d/16 of the FLOPs. It runs in float32 with plain matmul and softmax, no fused
  SDPA, whose backward need not be deterministic. *Why it matters:* the full form would cost
  2.5–5 GPU-h against 0.2–0.5 h folded (digest A G-A6).

**Arm R (§3.3; ruling X2).** Arm R is an **eval-only child**: kind `rand`, in-phase run id
`p{n}-{ds}-{bb}-rand-s{k}`. Its `primary.pt` is built from `init_seed(cell, rand, k)`, its
`train_summary.json` records 0 epochs and 0 GPU-s, and its extraction runs on the GPU like the
other arms'. *Why a child of its own:* one run gives one directory and one set of expected rows,
and keeping the same device keeps the same protocol. Its launch overhead is priced in row 13.

**The retrieval audit (§3.4).**

- **n = len(medprobe)** (RD-A4). It is 2,048 for the 24 frozen cells, and smaller (900 or 1,075)
  for four alternates.
- **Every MRR, observed and null, is `math.fsum(1.0 / ranks) / n`** (RD-A2). `fsum` is correctly
  rounded, so all permutations of one multiset give the same double. Flagged =
  `mrr < np.percentile(null, 99.9, method="linear")`, and the strict `<` is kept.
  `null_degenerate = (null.max() == null.min())` is recorded as an exploratory diagnostic.
  *Why:* under exact collapse the observed MRR equals every permuted one, so the strict test can
  never fire, and the diagnostic is what makes that case visible.
- **Pooling on B2/B3** (RD-A9) is the mean over every position the encoder returns, mask-filled
  ones included.
- **The views must be unit-norm** (ruling T8). The audit refuses views whose row norms are not
  1 within 1e-5 (zero rows allowed) and never re-normalizes them, because re-normalizing moves
  bits. *A correction:* digest A's test vectors "V1 = V2 = X" describe raw views. The code takes
  L2-normalized ones.
- **The CIFAR-100 anchor's views** keep 6–15 of its 64 tokens (Task 8 measured {6, 7, 8, 9, 10,
  13, 15}), not the "6–8" digest A first stated (`02de6f9`).

### 3.6 The flags and notes on rows (Phase 3; Flag 17)

`eval.rows` writes a checkpoint's rows. The schema is 05 §6.2.

- **One run's audit flags its own primary rows** (RD-A3). A flagged audit sets
  `status=flagged_degenerate`, `note=retrieval_flag` on every row of that run's primary
  checkpoint (linear, kNN, attentive, retrieval). H_fix rows stay `ok`, because the audit reads
  the primary only. The *cell* flag (at least 1 of its 3 Arm P runs, k/3 reported) is derived in
  the analysis and never stored, so no row is ever rewritten.
- **Non-finite features** (RD-A8). If any value in any split of a checkpoint's cache, **or in its
  audit views**, is non-finite, no probe is fit:
  - linear, kNN and attentive report the train-majority class's share (ties to the smallest
    index);
  - retrieval is empty (NaN) and flagged;
  - every row carries `note=nonfinite_features`.

  *Why:* "probed like any other" read literally lets one NaN poison batch norm. A BN+Linear probe
  on a constant representation converges to exactly this predictor, and the seed is kept rather
  than lost.
- **A diverged seed-0 continuation** (RD-C2; 02 §1.6) leaves no `hfix.pt`. Exactly 6 `hfix` rows
  are staged: the linear test rows of probe seeds 0–2 and knn10/20/200, each with `value=""`,
  `stopped_by=diverged` and `note=hfix_diverged`. There are no val rows. Δ_fix for that cell is
  missing and reported.
- **One note per row, by precedence:** `hfix_diverged` > `nonfinite_features` >
  `retrieval_flag` > `""`. `excluded_prereg` is never written, because no pre-registered
  exclusion rule produces it yet.
- **The run facts** (05 cols 17–29) are one set per (run, checkpoint).
  - An Arm P primary's columns are the primary's own: `primary_stopped_by`; `plateau_epoch` if
    the plateau fired; `primary_gpu_s / 3600` (ruling R-T17a). A seed-0 primary row therefore
    reads like seed 1's.
  - `config_hash`, `code_commit` and `env_fingerprint` are the launch values, never the
    evaluation's HEAD.
  - The mediator columns 23–26 are Arm P's snapshot at the evaluated checkpoint's step, and empty
    for Arms S and R.
  - The thermal columns 20–22 are empty for Arm R, which has no training window. A trained run
    with no busy GPU sample also has empty thermal cells, and such rows are accepted (R-T17b). The
    weekly report and the gate blocks count those rows, so they are never hidden.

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
Hedges-style small-sample-corrected d (multiplying by J(n_P+n_S−2), with
J(m) = Γ(m/2) / (√(m/2) · Γ((m − 1)/2)), the exact gamma form, and m = n_P + n_S − 2 = 6,
giving J = 0.8686, where the approximation would give 0.8696) is reported as a
sensitivity column, since s_pooled at n = 3+5 is itself noisy; the primary d is exactly
the design's formula. (Flagged.)

**Confidence interval (frozen procedure).** Two-stage cluster bootstrap, B = 10,000:
resample 3 P training seeds and 5 S training seeds with replacement (clusters = training
seeds, the dominant variance unit); within each resampled run, resample its 3 probe-seed
accuracies; recompute Δ and d. Report percentile 95% CIs for both. Expected scale:
SE(Δ) ≈ √(σ²_P/3 + σ²_S/5) ≈ 0.9–1.5 pts at per-seed σ of 1–2 pts and test n ≥ 1000 —
which is why the power fixes (big test sets, 5 scratch seeds) exist (experiment-design
§8).

**Sign-resolvability (H2's gate; user decision, 2026-11-18, closure Q3).** A cell is
**sign-resolvable** iff its 95% **hybrid interval** for Δ excludes 0, strictly (an interval
with 0 on its boundary is not resolvable). The percentile CIs above are still reported;
only the resolvability call uses the hybrid:
- the two-stage cluster bootstrap above is kept exactly as specified, but used only for its
  standard error: per arm, the variance of the bootstrap arm means is rescaled by
  n/(n − 1) (n_P = 3, n_S = 5), and SE(Δ̂) is the square root of the two rescaled
  variances' sum;
- the interval is Δ̂ ± t₀.₉₇₅,df · SE, with df from Welch–Satterthwaite on the per-run
  means: df = (s_P²/n_P + s_S²/n_S)² / [ (s_P²/n_P)²/(n_P − 1) + (s_S²/n_S)²/(n_S − 1) ].

*Why.* A percentile bootstrap over 3 and 5 runs treats the observed runs as the whole
population and uses normal quantiles where a t with about 4 degrees of freedom is honest.
In the closure register's simulation (2,000 synthetic cells per row) it called a true-zero
cell resolvable 13.5–15.9% of the time, against the nominal 5%. The hybrid does so 2.9–4.5%
of the time. Under the calibrated interval, the unresolvable band is wider than 1 pt: at a
per-run SD of 1.5 pts, only about half of the cells with a true 3-pt benefit resolve.
H2's underpowered verdict is the honest outcome when benefits are small. (This replaces
the earlier sentence that cells with true |benefit| ≲ 1 pt are unresolvable "by design";
research-question §6.4 carries the old wording and is glossed to match.)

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
| Effective rank, uncentred | RankMe = **exp**(−Σ p_i log p_i), with p_i = s_i/Σ s_j over all min(2048, d_fam) singular values of the 2,048 × d embedding matrix; 0·log 0 = 0 and no ε is added (the paper's Eq. 2 adds a small ε to p_i; we do not, and use 0·log 0 = 0 instead); **not** normalized by d_fam (arXiv:2210.02885) | cannot separate task-relevant variance from noise; spectral metrics "generally not reliable" as quality scores (arXiv:2608.23182); never re-validated for predictive objectives (slice 04) | mediator variable only, **never an endpoint**; always reported alongside its centred twin |
| Effective rank, centred | same, after subtracting the column mean | centred vs uncentred variants can disagree across seeds (arXiv:2610.09647) | both logged; H4's trajectory summary pre-commits to the **centred** variant (frozen) |
| Two-sidedness rule | trajectories are read for *change in either direction* | rank can **rise** under degradation — a one-sided monitor rates the worst checkpoint healthiest (arXiv:2610.09647) | no analysis anywhere treats higher rank as better per se; L1/L2 use slopes and counts, interpretation uses the retrieval audit |
| Realized unstable-mode count | #{i : s_i(t) > κ·s_i(0)} on the centred spectrum, κ = 1, at the pinned early horizon t = end of epoch 5. The count is strict (>), and i indexes the descending-sorted singular values at both times. The per-cell value is the mean over the 3 seeds, a float | threshold/horizon are free parameters in principle | κ and t frozen at gate 1 with the μ pipeline; pre-listed secondaries (κ = 2; t = epoch 2) reported, never promoted |
| Early-rank slope (the L1 quantity) | OLS slope of centred RankMe over all snapshots in epochs 0–5, per run; per-cell value = mean over the cell's 3 pretrain seeds | early-training noise | ¼-epoch sampling density over the window; 3-seed mean |
| One-epoch diagnostic (H5's strongest competitor) | OLS slope of centred RankMe over the epoch-0→1 snapshots (5 points: 0, ¼, ½, ¾, 1) per run — the "epoch-1 rank slope" of experiment-design §4, exactly as `02-training.md` §6.3 logs it; per-cell value = mean over 3 pretrain seeds (a practitioner would have 1 run — noted in reporting) | same instrument family as the mediators, so it inherits their caveats | zero extra GPU cost by construction (read from logs); its H5 comparison is the pre-registered defense of the "before any training" headline |
| Retrieval audit | §3.4, primary checkpoints | probe + rank jointly insufficient (arXiv:2608.20516) | it *is* the audit |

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
| C2 | Spectral-decay slope | OLS slope of log λ_i vs log i over ranks i = 1…min(64, #nonzero), with #nonzero = #{λ_i > 10⁻¹²·λ_max} (implementation pins below the table), computed on **`lam_centred`**, as `c2_spectral_slope(ds.lam_centred)` and never on `ds.lam` (07 §7.1): the eigenvalues of the **centred (not standardized) covariance** of the identical flattened raw-token subsample the μ pipeline used for that cell (`07-mu-estimator.md` D2; `03-data.md` §5.2). "It's just the spectrum" is thus tested on literally the same data μ saw. μ's own data side stays uncentred (Eq. 2); C2 is centred so that the mean's rank-one term does not dominate λ₁ (user ruling 2026-11-09, 07 §8 item 9, glossed in experiment-design §5) | cell (tokenizer-dependent) |
| C3 | Intrinsic dimension | MST-based ID estimator (arXiv:2606.03338 — the most reliable label-free family per arXiv:2608.23182) on the raw tokenized representations of the 2,048-sample medprobe set (pre-encoder, flattened per sample), CPU. The estimator is quoted verbatim and every free choice pinned (P1–P13) in §6.1, with one deliberate deviation from Algorithm 1 (P5: 8 subsamples per size, averaged in log). C3 files the log-log slope m **always** (`c3_mst_slope`) and d = 1/(1 − m) only when m < 1 (`c3_mst_id`, empty otherwise); **H5 ranks C3 by m** (§6.1 P12, §7.5) | dataset×tokenizer |
| C4 | Data-side-only μ | unstable-mode count with the predictor-side factor replaced by its grid-wide geometric mean (exact construction in `01-model.md`; which side does the work?) (07 D10: the predictor-side factor is one grid-wide constant, so the count varies only with the data side) | dataset |
| C5 | Predictor-side-only μ | the mirror ablation: data-side factor replaced by its grid-wide geometric mean | cell |
| C6 | One-epoch diagnostic | §5's epoch-1 centred-RankMe slope | cell (requires 1 training epoch) |

Known caveat carried into interpretation: ID reliability is dataset-type-dependent
(arXiv:2608.23182) and C2-style log-log slope fits are sensitive to the fitted rank range
(the alpha-ReQ instability, arXiv:2608.23182) — which is why C2's rank range is pinned
here rather than fitted.

**C1 and C2 as implemented** (Task 12, `src/jepa_mu/mu/controls.py` [FROZEN, gate 1];
Flag 11).

- **C1:** `c1_log_size(n_train)` returns `math.log10(n_train)` for an int n_train ≥ 1. A bool
  or a float is rejected, because a count that arrives as a float has been computed
  somewhere it should not have been.
  *n_train as built (07 §7.1, "C1 and C2, as built"):* the caller passes the row count of the
  processed `train.npz` array `x` (`int(arrays["x"].shape[0])` in `predict.load_train`).
  `mu/reader.py` has already checked that it equals the manifest's `split_counts.train`,
  so the two sources cannot disagree.
- **C2, the floor:** "#nonzero" means #{λ_i > 10⁻¹²·λ_max}, with a strict `>`. It is 07 D7's
  relative floor, imported from the frozen `spectrum.py` as `EXCLUDE_REL` rather than
  restated, so the two cannot drift apart. Why: on the null space, `eigh` returns rounding-level values of
  about 10⁻¹⁶·λ_max, of either sign. On a log axis those values would be the most extreme
  points of the fit, and they measure nothing.
- **C2, the input:** one descending float64 spectrum. An ascending one is rejected, not
  sorted, because it most likely means `eigh`'s output was passed without the reversal.
  Fewer than 2 ranks above the floor raise an error. The OLS is the closed form of §6.1 P10.
- **C2, the arithmetic (07 §7.1, "C1 and C2, as built"):** the logs are natural
  (`np.log(np.arange(1, k + 1, dtype=np.float64))` for the ranks and `np.log(lam[:k])` for
  the eigenvalues). The OLS is P10's closed form with every sum taken by `math.fsum`:
  ū = fsum(u)/k, v̄ = fsum(v)/k, slope = fsum((u_i − ū)(v_i − v̄)) / fsum((u_i − ū)²).
  Why pin the base and the function: the slope does not depend on the log base in exact
  arithmetic, but it does in float64, and `math.log` and `np.log` can differ in the last
  bit.
- **Why the argument is `lam_centred`, shown by a test:** X has covariance eigenvalues
  ∝ i⁻². C2 on `lam_centred` is −2.009, and adding a mean of 10³ to every coordinate leaves
  it unchanged to 2·10⁻¹⁵. C2 on `lam` of the shifted X is −4.16: the mean's rank-one term
  becomes λ₁ and drags the fitted line down.

### 6.1 C3: the MST intrinsic-dimension estimator, quoted and pinned

*Added 2026-11-18 (Phase 1, Task 12). Code: `src/jepa_mu/mu/controls.py` [FROZEN, gate 1].
Tests: `tests/mu/test_controls.py`. Flag 11.*

**Source, and how it was read.** arXiv:2606.03338v1: J. Mordacq, V. Kalogeiton and
S. Oudot, "IdEst: Assessing Self-Supervised Learning Representations via Intrinsic
Dimension" (ICML 2026, cs.LG).
- The title and abstract were confirmed through the arXiv Atom API
  (`http://export.arxiv.org/api/query?id_list=2606.03338`) on 2026-11-18.
- The definitions below were read from the paper's LaTeXML HTML,
  `https://arxiv.org/html/2606.03338` (v1).
- The equations are copied from that HTML's own LaTeX source (its `alttext`), so they are
  verbatim, not re-typed. The prose quotes are verbatim up to whitespace.

**The idea, before the formulas.** Join n points by the shortest possible tree, the
minimum spanning tree (MST).
- If the points fill a d-dimensional region, n of them share a fixed d-volume, so the
  distance between neighbours scales like n^(−1/d).
- The tree has n − 1 edges, so its total length grows like n · n^(−1/d) = n^((d−1)/d).
- Measure the length L at several n, fit the slope m of log L against log n, and solve
  m = (d − 1)/d for d. That gives d = 1/(1 − m).
- A curve (d = 1) gives m = 0, a surface gives m = 1/2, and a 5-dimensional blob gives
  m = 4/5.

Nothing is learned and no label is used, which is what makes this a "trivial" control: it
asks whether the raw data's geometry alone predicts the JEPA benefit as well as μ does.

**The definition, verbatim.**

1. *The MST length, §3.2.2, Eq. (2).* "Given a point cloud Z in ℝ^D, the Minimum Spanning
   Tree (MST) is the acyclic connected graph G=(V,E), with vertex set V=Z, that minimizes
   the total edge length:"

   ```latex
   L(G)=\sum_{(z,z^{\prime})\in E}\|z-z^{\prime}\|_{2}.   (2)
   ```

2. *The scaling law, §3.2.2, Eq. (3).* "Costa and Hero (2006) studied the growth rate of the
   length of the minimum spanning tree for random point clouds in Riemannian manifolds.
   Given an i.i.d. n-sample X_n drawn from a fixed probability measure P_X supported on a
   compact Riemannian d-manifold M with density f_X w.r.t. the Hausdorff measure, there
   exists a constant C′ independent of f_X and of M such that, almost surely:"

   ```latex
   n^{-\frac{d-1}{d}}\cdot L\left(\mathrm{MST}{}{\left(X_{n}\right)}\right)\xrightarrow[n\to\infty]{}{C^{\prime}\int f_{X}^{\frac{d-1}{d}}}\mathrm{d}\mathcal{H},   (3)
   ```

   "where ℋ denotes the Hausdorff measure on M."

3. *Definition 3.2 (an unnumbered display).* "Given a bounded metric space M, the MST
   dimension of M, denoted by dim_MST(M), is the infimal exponent d∈ℕ such that
   L(MST(X))/|X|^((d−1)/d) is uniformly bounded for all finite subsets X⊆M:"

   ```latex
   \begin{split}\mathrm{dim}_{\text{MST}}{}(M):=\mathrm{inf}\Big\{d:\exists C\text{ s.t. }\frac{L\left(\mathrm{MST}(X)\right)}{|X|^{\frac{d-1}{d}}}\leq C\,\\
   \textnormal{ for every finite subset }X\textnormal{ of }M\Big\}.\end{split}
   ```

4. *The regression form (§3.2.2, the unnumbered display after Definition 3.2).* "In
   practice, the ID is estimated via log-log linear regression (Birdal et al., 2021; Binnie
   et al., 2025). Specifically, given subsamples X_{n_i} with increasing sizes n_i, we fit:"

   ```latex
   \log(L(\mathrm{MST}{}(X_{n_{i}})))\approx\frac{d-1}{d}\log(n_{i})+\log(C).
   ```

   "The resulting slope m yields the intrinsic dimension via the relation d=1/(1−m)."

5. *Algorithm 1 (Appendix A), verbatim; its LaTeX math is transliterated to plain symbols.*

   ```text
   Algorithm 1 Computation of dim_MST
   Input: The set of representations Z={z_1,…,z_N}, minimum sample size n_min, skip size Δ
   Output: The estimated dimension: dim_MST(Z)
   Initialize n ← n_min, E ← []
   while n < N do
     Z_n ← sample(Z, n)      # random sampling of n points
     E[i] ← L(MST(Z_n))      # computation of the minimum spanning tree
     n ← n + Δ
   end while
   m, b ← linear regression(log(n_min:Δ:N), log(E))   # linear regression of the log-log plot
   dim_MST(Z) ← 1/(1 − m)
   ```

6. *Appendix A, the remaining settings.* "We follow the implementation of Adams et al.
   (2020); Dupuis et al. (2023) for dim_MST." "Preprocessing (distance matrix computation
   and sorting) dominates in practice and is optimized via Ripser (Tralie et al., 2018;
   Bauer, 2021), which implements an efficient sparse distance pipeline. To keep
   computation tractable, IdEst operates on a subsample of size N≪N_D, where N_D denotes
   the full dataset size; we set N=50,000 throughout."

**What the paper fixes, and what it leaves open.**
- *Fixed:* Euclidean ℓ₂ edge lengths (Eq. 2); an arithmetic size grid n_min:Δ:N; one random
  subsample per size (P5 deviates from this; see the P5 row); a linear fit of log L on log n; d = 1/(1 − m); N = 50,000.
- *Open:*
  - n_min and Δ: no value is given anywhere in the paper;
  - whether N itself is in the grid: the loop runs `while n < N`, but the regression uses
    `n_min:Δ:N`;
  - sampling with or without replacement, and the seed;
  - the fit's weighting and the log base;
  - ties, and points that coincide;
  - what happens when m ≥ 1.
- *No numeric accuracy is reported.* The only synthetic check is Fig. 2's helix, shown as a
  plot. So our test tolerances cannot come from the paper. They come from the measured
  table below.
- *Not consulted:* the two implementations the paper defers to (Adams et al. 2020; Dupuis
  et al. 2023). Its bibliography gives no arXiv ID or DOI for either, and the project's rule
  forbids citing from memory. The pins below are therefore ours, and each states its own
  reason.

**The pins (frozen at gate 1).** The input is
`x_flat = tokenizers.flatten(tokenize(spec, x_medprobe))`: the medprobe rows (03 §5.3),
pre-encoder, C-contiguous float64, of shape (2,048, N_coord) with N_coord ≤ 3,072. The
four small alternates use their whole train split (900 or 1,075 rows). *Notation:* in this
subsection N is Algorithm 1's number of points, not the coordinate count that 07 calls N.

| # | Free choice | Pin | Why |
|---|---|---|---|
| P1 | The point set Z | The **distinct** rows of `x_flat`. Row j is dropped iff its Euclidean distance to some earlier row is exactly 0. The rest keep their order, and N is their count | Algorithm 1's input is "the set of representations", and Definition 3.2 counts \|X\| over subsets, so a repeated row is one point. This is not cosmetic: counting every row twice halves the estimate (table F). Repeats do occur here, since every constant z-normed series maps to the zero row (03 §3.1). Two consequences, both recorded in `C3Result` as `n_distinct` and `n_sizes`: a **single** repeat makes N = 2,047, so the grid loses its n = 2,048 point (15 sizes) and every subsample is redrawn; and the zero row can act as a **hub** (see "Reading the table") |
| P2 | n_min | 128 | The grid then spans a factor of 16 in n at N = 2,048, a long lever arm for the slope. The smallest tree still has 127 edges. Table B: across five grids the 5-cube's mean moves by ≤ 0.03 at R = 8 (≤ 0.11 at R = 1, mostly seed noise), so this choice is not load-bearing |
| P3 | Δ | 128 (= n_min) | The sizes become the multiples k·128, which end exactly at N = 2,048: 16 sizes |
| P4 | The grid's endpoint | Sizes n_min:Δ:N in the inclusive colon sense: {128k : k ≥ 1, 128k ≤ N}. At n = N the "subsample" is Z itself | Algorithm 1's loop and its regression vector disagree. We follow the regression vector, because the estimate is computed from it and it keeps E and log n the same length. The n = N point is also the most informative size |
| P5 | Sampling | *Fix round 2, controller ruling, and the one deviation from Algorithm 1:* **R = 8** independent subsamples for every size n < N (`C3_REPEATS = 8`); at n = N the full set, once. Each draw is without replacement, `rng.choice(N, size=n, replace=False)`, then sorted ascending | Algorithm 1 draws **one** subsample per size. With one draw, the same data give d̂ with a seed CV of up to 16% at high d̂ (table H, R = 1 column). H5 claims that μ beats trivial baselines, and a control handicapped by its own seed noise is a strawman that reviewers would rightly reject. Averaging 8 draws makes the control as strong as we reasonably can, which is the conservative choice against our own hypothesis. It cuts the SD of m by the expected ≈ 1/√8 (table H). At n = N every repeat would be the same tree, so it is computed once. "sample(Z, n)" of a set is a subset: with replacement would create coincident points. Sorting gives each submatrix a canonical order. *Cost:* about 4× the CPU of one draw per call (15 s against about 4 s at 2,048 × 3,072, measured), about 10 minutes in all; reverting is one constant before the freeze |
| P6 | Seeding and draw order | A fresh `numpy.random.default_rng(0)` created inside each `c3_mst` call. It is consumed in one pinned order: sizes ascending, and within a size, repeats r = 0…7 in turn. The n = N point draws nothing. The global RNG is never used | `rng(0)` is the project's subsample convention (01 §6.2). A per-call generator makes C3 a pure function of `x_flat`, as the masks' per-row generator does (07 D3), so pool order cannot change any value |
| P7 | Computing distances | `scipy.spatial.distance.pdist(x_flat, "euclidean")` once, in float64, then `squareform`. Each subsample reads its submatrix | This is Eq. 2's ‖·‖₂. `pdist` evaluates each pair as √Σ(x − y)² directly, so identical rows give exactly 0, with no ‖x‖² + ‖y‖² − 2x·y cancellation. It calls no BLAS, so the thread count cannot change it. A submatrix is bit-identical to recomputing the subsample's distances (checked) |
| P8 | Passing the graph to scipy | `scipy.sparse.csgraph.minimum_spanning_tree` on a CSR upper triangle with **every pair stored explicitly**. An exact 0 is stored as the smallest positive float and summed as 0. The tree must have n − 1 edges | scipy's **dense** input path treats every entry within about 10⁻⁸ of 0 as "no edge". Measured on scipy 1.17.1: two coincident points plus a third at distance 1 give a length of 2.0 instead of 1.0, and a pair at 10⁻⁹ is dropped the same way. The sparse path has no such tolerance (a test compares it with an independent Prim's algorithm) |
| P9 | Ties | No tie-break is needed. L is the `math.fsum` of the tree's edge weights | Every MST of a graph has the same multiset of edge weights, so L is unique even when the tree is not. `fsum` is correctly rounded, so the order in which scipy lists the edges cannot matter. L is the same to the bit whichever tied tree comes back |
| P10 | The fit | Unweighted OLS with an intercept, of y_n = (1/R_n) Σ_r ln L_{n,r} (the mean of ln L over the size's subsamples; R_n = 8 for n < N, 1 at n = N) on x = ln n, one point per size (16 at N = 2,048), in closed form: m = Σ(x − x̄)(y − ȳ) / Σ(x − x̄)², every sum by `math.fsum` | This is the paper's "linear regression of the log-log plot", with each size's point averaged. Averaging **ln L**, not L, keeps the fit on the log scale the model is linear in, and one point per size keeps the weights unchanged from Algorithm 1. The slope does not depend on the log base. The closed form needs no BLAS |
| P11 | The output | `C3Result(slope_m, id_d, n_distinct, n_sizes)`: the slope m always; `id_d` = d = 1/(1 − m) as a float, not rounded, when m < 1 | d is the paper's relation. Definition 3.2's d ∈ ℕ is the population quantity, while the regression estimate is real-valued. Rounding would also create artificial ties in H5's Spearman |
| P12 | m ≥ 1 | *Fix round 1, controller ruling:* **file m; file d only when m < 1.** At m ≥ 1, `id_d` is `None` (JSON null, an empty CSV field) and nothing raises. H5 ranks C3 by m (§7.5) | d = 1/(1 − m) is negative or infinite at m ≥ 1, because Eq. 3's exponent (d − 1)/d is below 1 for every finite d; so d cannot be filed there, but m can. Ranking by m loses nothing: 1/(1 − m) is strictly increasing on m < 1, so the ranks agree wherever d exists, and a cell with m ≥ 1 simply takes the top rank, with no sentinel and no extra rule. **m ≥ 1 is not rare** (table G): a few far outliers produce it, seed-dependently. Each outlier at distance R adds an edge of about R to a size-n subsample with probability about n/N, a term linear in n on top of the bulk's n^((d−1)/d), which steepens the log-log line past 1 when the outliers happen to be drawn at the large sizes. *(The first version raised here and called m ≥ 1 an extreme case. That was false.)* |
| P13 | The input contract | 2-D, float64, C-contiguous (as `spectrum.data_side_from_x`) and finite; pairwise distances finite; at least 3 grid sizes, i.e. N ≥ 384 distinct rows. Anything else raises `ValueError`, and so does a non-finite m | With two sizes any line fits exactly. Every pool row has at least 900 medprobe rows (03 §5.3). Finite coordinates of order 10²⁰⁰ overflow √Σ(x − y)², and an infinite L would give a NaN m, which must never be filed |

```mermaid
flowchart LR
  A["x_flat<br/>(rows × N_coord) float64"] --> B["pdist → distance matrix<br/>P7"]
  B --> C["drop rows at distance 0<br/>from an earlier row → N points<br/>P1"]
  C --> D["sizes 128, 256, …, ≤ N<br/>P2–P4"]
  D --> E["default_rng(0): 8 sorted choice(N, n)<br/>per size n < N; full set at n = N<br/>P5–P6"]
  E --> F["L = MST length<br/>explicit sparse edges, fsum<br/>P8–P9"]
  F --> G["OLS slope m of<br/>mean ln L on ln n<br/>P10"]
  G --> H{"m < 1 ?"}
  H -- yes --> I["id_d = 1/(1 − m)<br/>P11"]
  H -- no --> J["id_d = None<br/>P12"]
  I --> K["C3Result: slope_m (always; H5 ranks by it),<br/>id_d, n_distinct, n_sizes"]
  J --> K
```

**Measured accuracy: the basis of the test tolerances.** The paper reports no numeric
accuracy for dim_MST, so we measured one.
- *When and how:* 2026-11-18, in the project's uv env, with the final `controls.c3_mst`
  (fix round 2, R = 8). The "R = 1" columns are the same function with `C3_REPEATS` set to 1.
  That reproduces the round-1 module (commit 26b8d55, one subsample per size) bit for bit on
  five test inputs, so they are the old numbers re-run, not a second implementation.
- *Data:* each manifold is sampled uniformly (Gaussian for the Gaussian row) and embedded by
  a random orthonormal map, so the embedding is an isometry.
- *Settings:* N = 2,048, C3 seed 0, data seeds 1000–1009.

*Table A: the pinned grid at R = 8, 10 data draws per row.* The last column is the round-1
value (R = 1) for comparison.

| Manifold (ambient space) | true d | mean | SD | min | max | bias | R = 1: mean ± SD |
|---|---|---|---|---|---|---|---|
| [0,1]¹ (ℝ⁶⁴) | 1 | 1.004 | 0.001 | 1.003 | 1.005 | +0.004 | 1.003 ± 0.002 |
| [0,1]² (ℝ⁶⁴) | 2 | 1.963 | 0.016 | 1.940 | 1.995 | −0.037 | 1.950 ± 0.034 |
| [0,1]³ (ℝ⁶⁴) | 3 | 2.857 | 0.017 | 2.832 | 2.887 | −0.143 | 2.851 ± 0.047 |
| [0,1]⁵ (ℝ⁶⁴) | 5 | 4.584 | 0.053 | 4.483 | 4.659 | −0.416 | 4.611 ± 0.138 |
| [0,1]⁸ (ℝ⁶⁴) | 8 | 6.969 | 0.116 | 6.773 | 7.109 | −1.031 | 7.024 ± 0.133 |
| [0,1]¹⁰ (ℝ⁶⁴) | 10 | 8.535 | 0.106 | 8.368 | 8.694 | −1.465 | 8.499 ± 0.350 |
| circle (ℝ¹⁰) | 1 | 1.013 | 0.001 | 1.011 | 1.014 | +0.013 | 1.012 ± 0.002 |
| swiss roll (ℝ¹⁰) | 2 | 1.955 | 0.014 | 1.929 | 1.973 | −0.045 | 1.966 ± 0.023 |
| sphere S² (ℝ¹⁰) | 2 | 2.007 | 0.008 | 1.995 | 2.021 | +0.007 | 2.012 ± 0.026 |
| Gaussian, d = 5 (ℝ⁶⁴) | 5 | 5.227 | 0.114 | 5.025 | 5.448 | +0.227 | 5.379 ± 0.260 |

Table A's SD mixes two sources: a new data draw for each row, and the C3 subsamples.
Averaging removes only part of the second, which is why the drop is uneven (0.138 → 0.053 at
d = 5, but only 0.133 → 0.116 at d = 8). The biases move by at most 0.15, within the R = 1
noise, as they should: averaging leaves the expectation of each size's ln L unchanged (table H).

*Tables B–F at R = 8, in brief.*
- *B, grid sensitivity (5 data draws).* For (n_min, Δ) = (64, 64), (128, 128), (256, 128),
  (256, 256) and (512, 512), the 5-cube's mean is 4.571, 4.574, 4.576, 4.556 and 4.584 (a
  spread of 0.03; at R = 1 it was 4.552–4.662, so most of that 0.11 was seed noise), and the
  circle's is 1.015, 1.012, 1.009, 1.009 and 1.007.
- *C, seed spread (one data draw, C3 seeds 0–9).* Now the first two rows of table H.
- *D, the small alternates (03 §5.3; the 5-cube, 5 draws).* N = 900 gives 4.537 ± 0.128, and
  N = 1,075 gives 4.502 ± 0.113 (R = 1: 4.516 ± 0.147 and 4.494 ± 0.076).
- *E, isotropic Gaussian noise, 2,048 points.* ℝ⁶⁴ gives d̂ = 36.2 (m = 0.97238), ℝ²⁵⁶ gives
  89.7 (m = 0.98886), and ℝ³⁰⁷² gives 766.2 (m = 0.99869). At R = 1 they were 37.1, 79.3 and
  966.9. Close to m = 1, d = 1/(1 − m) magnifies small moves: 966.9 → 766.2 is a change of
  0.0003 in m.
- *F, repeated rows.* 1,024 distinct 5-cube points give 4.672 (R = 1: 4.443). The same points
  listed twice and counted as 2,048 points, that is without P1, gave 2.445 at R = 1 (not
  re-run: the halving is structural, since every second edge has length 0). With P1, the
  doubled set gives exactly the distinct set's value, which a test checks.

*Tables G and H (fix rounds 1 and 2, 2026-11-18, measured with the final `c3_mst`).* The Task
12 review supplied the constructions (its scripts `p12.py`, `dedup.py` and `adultlike.py`).
The numbers below were re-run here at R = 8, with the round-1 values (R = 1) alongside.

*Table G: m ≥ 1 is still reached, but it is now a property of the data more than of the
seed.* 2,048 rows; C3 seeds 0–3. The 5-cube rows move 3 rows by a Gaussian offset of norm
about R.

| Input | seed 0 | seed 1 | seed 2 | seed 3 | R = 1, seeds 0–3 |
|---|---|---|---|---|---|
| 5-cube (ℝ⁶⁴) + 3 outliers, R ≈ 10 | m 0.788 (d 4.72) | 0.807 (5.18) | 0.799 (4.97) | 0.790 (4.75) | 0.800, 0.814, 0.809, 0.750 |
| 5-cube (ℝ⁶⁴) + 3 outliers, R ≈ 100 | 0.894 (9.42) | 0.992 (126.7) | 0.936 (15.6) | 0.898 (9.79) | **1.031, 1.042, 1.019**, 0.664 |
| 5-cube (ℝ⁶⁴) + 3 outliers, R ≈ 1,000 | **1.381** (null) | **1.626** (null) | **1.447** (null) | **1.375** (null) | **1.777, 1.749, 1.724**, 0.723 |
| Cauchy coordinates (Student t, 1 df), ℝ⁶⁴ | 0.950 (20.2) | 0.951 (20.3) | 0.981 (51.2) | **1.009** (null) | 0.802, 0.711, **1.090, 1.104** |
| Gaussian ℝ²⁵⁶, 5 rows scaled ×50 | 0.993 (133.0) | **1.015** (null) | 0.982 (54.6) | 0.994 (163.2) | **1.027, 1.022**, 0.995, 0.943 |

*Table G′ (fix round 2): how many outliers, how far.* The test construction: the table-A
5-cube at data seed 1000, with its first k rows moved by exactly ρ along random unit directions
(direction seed 0); C3 seed 0, R = 8. Cells give m.

| k \ ρ | 100 | 1,000 | 10,000 |
|---|---|---|---|
| 3 | 0.913 | **1.398** | **2.122** |
| 10 | 0.985 | **1.237** | **1.495** |
| 30 | 0.914 | 0.933 | 0.935 |
| 100 | 0.974 | 0.982 | 0.983 |

The pinned test case (`test_c3_files_the_slope_when_m_reaches_1`) is the k = 3, ρ = 1,000
cell: m = 1.3981 at C3 seed 0, and 1.39810–1.39815 for six different directions. Round 1
used ρ = 100 (m = 1.0665 at R = 1). At R = 8 that input gives 0.913, and C3 seeds 0–7 give
0.882–0.9994, none of them ≥ 1. Re-pinning a seed would select a tail event a hair above 1,
so the test moved to ρ = 1,000, which clears 1 by 0.4 for every direction tried.

*Table H: seed variance, before (R = 1) and after (R = 8).* The same data, with only the C3
seed changed.

| Input (2,048 rows) | C3 seeds | R = 1: d̂ mean ± SD (CV) | R = 8: d̂ mean ± SD (CV) | SD of m, R = 1 → R = 8 | ratio |
|---|---|---|---|---|---|
| 5-cube (ℝ⁶⁴), data seed 1000 | 0–9 | 4.620 ± 0.103 (2.2%) | 4.627 ± 0.037 (0.8%) | 0.00481 → 0.00171 | 0.36 |
| circle (ℝ¹⁰), data seed 1000 | 0–9 | 1.013 ± 0.0021 (0.2%) | 1.012 ± 0.0005 (0.05%) | 0.00207 → 0.00050 | 0.24 |
| Gaussian ℝ²⁵⁶ (rng 5) | 0–9 | 98.6 ± 10.2 (10.3%) | 90.2 ± 2.7 (3.0%) | 0.00105 → 0.00032 | 0.31 |
| Adult-like synthetic table, draw 0 | 0–5 | 14.94 ± 1.30 (8.7%) | 14.66 ± 0.30 (2.1%) | 0.00550 → 0.00142 | 0.26 |
| Adult-like synthetic table, draw 1 | 0–5 | 15.88 ± 1.41 (8.9%) | 14.49 ± 0.46 (3.2%) | 0.00557 → 0.00218 | 0.39 |
| Adult-like synthetic table, draw 2 | 0–5 | 14.34 ± 0.78 (5.4%) | 14.61 ± 0.37 (2.6%) | 0.00376 → 0.00176 | 0.47 |
| Gaussian ℝ¹⁰²⁴ (rng 6), round 1 only | 0–4 | 281.4 ± 44.2 (15.7%) | not re-run | 0.00064 → — | — |

- *What averaging should buy.* Every subsample is an independent draw, and the n = N point
  has no seed variance under either rule. So averaging 8 draws divides the variance of each
  size's ln L by exactly 8, and since the OLS slope is linear in those values, it divides the
  variance of m by 8 too. In expectation the SD ratio is 1/√8 = 0.354.
- *What it bought.* The measured ratios on m are 0.24–0.47, with a geometric mean of 0.33. An
  SD estimated from 6–10 seeds has a relative standard error of about 24–32%, so this is the
  expected reduction, not a shortfall.
- *The means agree.* The expectation does not change either. The largest gap in the table,
  m 0.98976 → 0.98890 on Gaussian ℝ²⁵⁶, closes with more seeds: 50 R = 1 seeds give
  0.98899 ± 0.00017. The d̂ means differ more than the m means because d = 1/(1 − m) is
  steep near m = 1.

The Adult-like table is the review's synthetic stand-in for Adult's tokenization: 6
standardized numeric columns with Adult-like marginals plus 8 one-hot blocks of R6 widths.
It is not the real dataset.

*The zero-row hub (P1).* One row set to 0, against the same data without it (C3 seed 0, R = 8;
the R = 1 values of round 1 in brackets):

| Input (2,048 rows) | without | with one zero row |
|---|---|---|
| Gaussian ℝ²⁵⁶ | m 0.9886 (d 87.5) [0.9909, d 109.3] | m 0.9355 (d 15.5) [0.9289, d 14.1] |
| z-normed white noise, T = 128 | m 0.9846 (d 64.7) [0.9839, d 62.3] | m 0.9411 (d 17.0) [0.9317, d 14.6] |
| z-normed random walks, T = 128 | m 0.9299 (d 14.3) [0.9213, d 12.71] | m 0.9297 (d 14.2) [0.9214, d 12.72] |

**Reading the table.**
- *Accurate at low d, biased low at high d.* The estimator is within 0.15 for d ≤ 3, then
  falls short as d grows: −0.42 at d = 5 and −1.5 at d = 10. That is the expected
  small-sample boundary effect. At n ≤ 2,048, a large share of a cube's points lie near a
  face, where half the neighbours are missing, so edges are longer than the interior
  scaling predicts. The paper works at N = 50,000, and its Fig. 2 shows the estimate
  converging as n grows. We are capped at the medprobe's 2,048 rows. Averaging (P5) cannot
  fix this, because it is a bias, not noise.
- *The order survives.* The bias grows steadily with d, and the dimensions stay ordered
  (2 < 5 < 8, with gaps far larger than the SD). That is what H5 needs, because C3 enters
  only through ranks, the ranks of m (§7.5). It is also why C3 should be read as a rank, never as a
  dimension.
- *Noise reads as dimension.* Isotropic noise gives a very high estimate that grows with
  the ambient dimension. Raw tokens with a large noise floor will therefore get large C3
  values. That is a property of the estimator, and the analysis should read it that way.
- *The alternates are biased a little more* (−0.46 and −0.50 at d = 5, against −0.42 at 2,048
  rows). A C3 comparison that includes a swapped-in alternate carries that offset.
- *Outliers can still make m ≥ 1 (tables G and G′), now mostly for a reason in the data.* A
  size-n subsample holds each outlier with probability n/N, so it holds about k·n/N of the k
  outliers, and each one it holds adds an edge of about ρ.
  - *Few, far outliers (k·n_min/N well below 1).* With k = 3, k·n_min/N = 0.19: most small
    subsamples hold none, so ln L at the small sizes is the bulk's alone, while the large
    sizes always hold them. That jump steepens the line past 1. It is a property of the
    expectation of ln L, so averaging keeps it: k = 3 at ρ ≥ 1,000 gives m 1.38–2.12 on every
    seed and direction tried.
  - *Many outliers (k·n_min/N near 1 or above).* Every subsample holds some, the outlier term
    is about ρ·k·n/N, linear in n, and m sits just below 1 (k = 30 and 100: 0.91–0.98).
  - *In between* (3 outliers at R ≈ 100), whether they are drawn at the small sizes still
    varies with the seed (m 0.89–0.99). At R = 1 the same rows gave 1.04 on one seed and 0.66
    on another; averaging narrows that, but does not remove it.
  - This is why d is not filed at m ≥ 1, and why H5 ranks C3 by m (P12, §7.5).
- *Seed noise, before and after P5 (table H).* With one subsample per size (R = 1), the seed
  CV of d̂ was about 2% at d̂ ≈ 5, 5–9% on the Adult-like table and 10–16% at d̂ ≈ 100–300. A
  noisy control correlates less with anything, so it is easier for μ to beat by H5's
  Δρ ≥ 0.10: the noise favoured μ. Fix round 2 averages 8 subsamples per size (P5). That cuts
  the SD of m by the expected ≈ 1/√8, to a CV of 0.8% at d̂ ≈ 5 and 2–3% on the Adult-like
  table and on Gaussian ℝ²⁵⁶. The remaining noise still favours μ slightly, and the paper
  should report it when it reports H5 against C3.
- *The zero-row hub (P1).* After P1, every constant z-normed series is the single zero row
  (03 §3.1). It lies at distance about √T from every other z-normed series (each has mean 0
  and variance about 1, so its norm is about √T; the +1e-8 in 03's denominator makes it
  "about"), while two series with correlation ρ lie about √(2T(1 − ρ)) apart. When series are
  weakly correlated (ρ small, noise-like), the zero row is closer to every point than the
  points are to each other: a hub that shortens many edges whenever it is drawn, which
  lowers m. One constant series moves z-normed white noise from d 64.7 to 17.0, but leaves
  correlated random walks unchanged. That survives averaging unchanged in kind, because it is
  a property of the data, not of the seed. `n_distinct` < the row count flags that a repeat
  exists; whether the pool has constant series is a data question for P0.
- *One repeat moves the grid (P1, P4).* A single repeated row makes N = 2,047, so the grid
  ends at 1,920 (`n_sizes` = 15) and every subsample is redrawn. The change is resampling
  noise, not a bias. On Gaussian ℝ²⁵⁶ at R = 8, m goes from 0.9886 to 0.9888 (d 87.5 → 89.3),
  a change of about 0.00023, which is about 0.7 of table H's R = 8 SD of m (0.00032). At
  R = 1, the review measured 109.3 → 87.7 (`dedup.py`).

**The test tolerances (pinned here, re-derived at R = 8 in fix round 2).**
- `test_c3_linear_subspace`: 2,048 points uniform in [0,1]⁵, isometrically embedded in ℝ⁶⁴,
  must satisfy |d̂ − 5| ≤ 0.7.
  - The band is |bias| + 4 SD from table A, 0.416 + 0.212 = 0.63, rounded up. At R = 1 it
    was 0.389 + 0.552 = 0.94, so 1.0.
  - The realized value is 4.659.
  - An implementation that sums squared edge lengths (d̂ ≈ d/2) falls far outside it.
- `test_c3_circle`, the second known-dimension manifold (d = 1 in ℝ¹⁰): |d̂ − 1| ≤ 0.02.
  - The band is |bias| + 4 SD from table A, 0.013 + 0.004 = 0.017, rounded up. At R = 1 it
    had been widened to 0.05.
  - The realized value is 1.011.
- `test_c3_orders_dimensions`: d̂(2-cube) < d̂(5-cube) < d̂(8-cube) at the same seed, in m
  as well as in d. The realized values are 1.962 < 4.659 < 7.037.
- `test_c3_files_the_slope_when_m_reaches_1` records P12. The table-G′ test case (k = 3,
  ρ = 1,000) gives m = 1.398 with `id_d` None and no error (asserted: 1.35 < m < 1.45, leaving
  room for BLAS in the test's QR embedding). The regular simplex `eye(512)` gives m > 1.
- `test_c3_reproduces_the_pinned_procedure` re-implements the averaged procedure
  independently (Prim's MST, 8 draws per size n < N in the pinned order, the full set once,
  polyfit). Three mutants of P5 fail it: averaging L instead of ln L, swapping the draw
  order (repeats outer, sizes inner), and R = 7.

**Cost.** At the largest input (2,048 × 3,072), one call takes about 15 s on the laptop's CPU
(15.1 and 15.7 s in two runs; R = 1 took 3.7 and 4.4 s in the same session). Of that,
`pdist` takes 2.0 s; the other 12.8 s is the 8 × 15 + 1 = 121 trees, whose cost grows as n²
and does not depend on the row width. Peak RSS is about 280 MB: a 32 MB distance matrix,
plus one submatrix of at most 32 MB at a time. C3 is computed once per dataset × tokenizer,
so the 37 pool rows take about 10 minutes of CPU. That is 0 GPU-h against the 300 GPU-h budget.

---

## 7. Statistical analysis plan, operationalized

Reporting rule for everything below: every cell = mean ± SD over seeds, all seeds, all
cells, in the released CSV; all curves at the compute actually spent, no extrapolated
claims (arXiv:1909.03004); variance accounting per arXiv:2103.03098.

**Bootstrap mechanics (frozen).** Every analysis draws from its own
`np.random.SeedSequence([20261118, 900, analysis_id])`: `SeedSequence` accepts integers
only, so 900 is the fixed namespace tag for analysis streams and `analysis_id` is the
integer below, fixed here so that scoring code written after the freeze cannot choose it:

| analysis_id | Analysis that draws randomness |
|---|---|
| 1 | §4 per-cell two-stage bootstrap (Δ, d, the SE behind the hybrid interval) |
| 2 | §7.2 H1 nested cluster bootstrap (ρ_dom and ρ_pooled) |
| 3 | §7.3 H2 stratified bootstrap of balanced accuracy |
| 4 | §7.4 H3 full-pipeline bootstrap (B = 2,000), including the H3b refits |
| 5 | §7.5 H4 links (L1, L2 and the mediation inequality share one set of replicates) |
| 6 | §7.5 H5 paired bootstrap (μ and C1–C6 share one set of replicates) |
| 7 | §7.5 exploratory `frac_unstable_eq` CI |
| 8 | §3.4 retrieval-audit permutation null (one per run) |
| 9 | §7.5 anchor-OK CI (each anchor cell's early-rank-slope CI, resampling its P seeds) |

Analyses 1 and 9 run once per cell and append the cell's integer position in
`results/cells.csv` as a fourth element. Analysis 8 runs once per run and appends that
position and the run's `seed_index`, so its key is
`[20261118, 900, 8, cell_position, seed_index]`. These keys cannot collide with 06 §6.2's
5-element training keys `[20261118, cell_id, arm_id, seed_index, stream_id]`, because the
second element is 900 here and a cell id (0–25) there. Every other analysis draws one
stream, in a fixed order: replicates 0…B − 1 outermost, and inside each replicate the
domains in the order TS, audio, tabular. This holds for every pooled estimate. The
disattenuation splits (§7.6) and the leave-one-out ranges (§7.2) draw nothing.

Percentiles use `np.percentile(…, method="linear")`. B = 10,000 everywhere, except the H3
re-decomposition (B = 2,000, §7.1 and §7.4). In a nested replicate, a dataset drawn twice
gets independent seed resamples. **Every CI is conditional on the fixed test sets**: no
test example is resampled, so the estimand is "benefit on these pinned test sets". *Why:*
a CI that silently depended on a shared stream or on numpy's default percentile rule would
change when someone reorders the analyses, and the test sets are fixed by the freeze, so
the intervals can only speak to them.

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
  ties by construction). Spearman = the Pearson correlation of average ranks (ties
  averaged), never the 1 − 6Σd² shortcut, which is exact only without ties. μ is read from
  `predictions-v1.csv` as filed.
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
  In a 2-dataset domain (audio), dropping one dataset leaves 3 cells, so the leave-one-out
  Spearman takes only values in {−1, −½, ½, 1} (when no ties occur). It is reported, not
  interpreted.
- **Readings (user decisions, 2026-11-18, closure Q2 and Q6).**
  - "CI includes 0" is read as "CI lower bound ≤ 0", so a pooled CI lying entirely below 0
    (μ significantly backwards) falsifies H1. H1 is **falsified** iff the pooled CI's lower
    bound ≤ 0 **or** ρ_dom ≤ 0 in ≥ 2 of 3 domains. It **passes** as §7.6 states. Otherwise
    it is **not supported** (neither clause met), the same third verdict H2 has.
  - *The pass and falsification clauses cannot both hold (executor reading — for user
    confirmation at G1).* Pass needs ρ_dom ≥ 0.5 in ≥ 2 of 3 domains and a pooled CI
    excluding 0 (ρ_pooled > 0, so its lower bound is > 0). Falsification needs ρ_dom ≤ 0 in
    ≥ 2 of 3 or a pooled lower bound ≤ 0.
  - An undefined ρ_dom inside a bootstrap replicate (for example a constant μ count in the
    resampled datasets) drops that domain from that replicate's pooled estimate, with the
    weights renormalized over the remaining domains (the paired drop of §7.5).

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
    round 2; the verdict is **exclusion**, decided by the user at the G1 checklist,
    2026-11-18, and narrowed to an outcome-blind trigger by the controller the same day;
    Flag 13).* θ\* stays frozen, but a tabular drop, a TAB swap or the SC choice
    changes which cells the domain scores. Example: θ\*_tab = 1.0 because six of the
    nine tabular cells saturate, and the only three cells below 1.0 belong to the slot
    gate 3 drops. Then every remaining tabular cell is predicted positive: the constant
    classifier, inside that domain only. A swap or SC variant can also empty the negative
    class. The pre-registered verdict is deterministic:
    1. The existing rules apply first and unchanged. A domain whose resolvable cells are
       all one sign is excluded (edge rule). Fewer than 12 resolvable cells in all makes
       H2 underpowered.
    2. Otherwise, a domain is **excluded** iff **its filed predictions over its post-G3
       grid cells are all one class**: `h2_predicted_positive` is true on every cell the
       domain has after gate 3's drop, swap or SC choice, or false on every one. ("Its
       post-G3 grid cells" are all the domain's cells in the post-G3 grid, resolvable or
       not. This set is not Q1's "scored" domains, which is a different thing.) The domain is not scored, it gets no balanced accuracy and no CI, and it is
       reported as **untestable after G3**, as the edge rule treats a one-signed domain. The
       trigger reads only filed predictions and the gate-3 cell set, never an outcome, so
       gate 3 can evaluate it, and **the G3 ledger entry records it before any grid run**.
    3. Its consequences are those of the edge rule, stated here because the edge rule
       leaves them implicit:
       - *Falsification.* "CI includes 0.5 in ≥ 2 domains" counts only domains that have a
         CI. An excluded domain has none, so it counts toward neither side of that test.
       - *Underpowered.* "< 12 of 24 (or 21) cells resolvable" counts sign-resolvable
         *cells*, which is a property of the cells and not of the scoring. An excluded
         domain's resolvable cells therefore still count toward the 12.
       - *Pass.* "Balanced accuracy ≥ 0.75 in each domain with ≥ 6 resolvable cells" is
         read over the **scored** domains. "Scored" means **not excluded and ≥ 6
         resolvable cells** (user decision, 2026-11-18, closure Q1; the verdict block below). An excluded domain neither passes nor fails,
         and the verdict is reported together with the number of domains that were scored
         and the name of each excluded one.
       - *Minimum scored domains (user decision, G1 checklist, 2026-11-18).* **H2 needs at
         least 2 scored domains.** If fewer than 2 domains are scored after the edge rule
         and the one-sided exclusion, H2 is declared **underpowered**: it is reported as
         underpowered and never as support. Why: it mirrors the falsification clause's
         "≥ 2 domains", which cannot fire with fewer than 2 CIs, and it closes a vacuous
         pass: with no scored domain, "every scored domain has balanced accuracy ≥ 0.75"
         is true by default. It also stops a pass resting on one domain alone. Without it
         H2 could pass on one scored domain, or on none when all three are excluded.
    4. θ\* is **not** recomputed to rescue the domain. Recomputing after gate 3 would
       make the threshold depend on a gate-3 choice.
    5. **The other case is scored as filed.** A domain whose post-G3 predictions are
       two-sided, but whose *resolvable* cells all happen to carry one predicted class, is
       scored (not excluded, ≥ 6 resolvable). Its prediction is one-sided there, so TPR = 1 and TNR = 0 (or the reverse),
       balanced accuracy is exactly 0.5 and the stratified bootstrap CI is the single point
       0.5. It cannot pass, and with ≥ 6 resolvable cells it counts toward the falsification
       clause like any scored domain.

    *Why exclusion, and why the trigger is outcome-blind (user decision at the G1
    checklist, 2026-11-18; the trigger is the controller's reading of it, the same day).*
    A constant prediction scores balanced accuracy 0.5 by construction, whatever μ's
    ordering is, so the number carries no evidence about μ. Scoring it would let a gate-3
    timing choice push H2 toward "falsified" without any test of μ having taken place.
    That is the case the user's question asked about: a gate-3 choice leaves the
    *prediction* one-sided. Exclusion treats such a domain the way the edge rule treats a
    one-signed domain: undefined, not a failure. The trigger is limited to the filed
    predictions for two reasons.
    - *The two rules are not symmetric.* In the edge rule a **true** class is empty, so
      balanced accuracy is undefined (a recall over no cases). When the **predicted** class
      is empty among the resolvable cells, balanced accuracy is defined, and it is 0.5.
    - *An outcome-dependent trigger is a one-directional rescue.* Which cells are
      resolvable is an outcome. A trigger that fired on it could only ever remove a domain
      that would have scored 0.5, that is, one that would fail. It could never remove a
      domain that would have passed. The rule is fixed here, at gate 1, before any outcome
      exists, and the outcome-blind trigger keeps it so.

    *The rejected alternative: score as filed everywhere.* A domain with an all-one-class
    post-G3 prediction would be scored too: TPR = 1 and TNR = 0 (or the reverse), balanced
    accuracy exactly 0.5, the CI {0.5}. It could not pass, and with ≥ 6 resolvable cells it
    would count toward falsification like any scored domain. This was the executor's pin
    before the checklist, and the round-2 re-review recommended against it. The user chose
    exclusion. Item 5 keeps that treatment for the outcome-dependent case only.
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
- **Scored, and the verdict order (user decisions, 2026-11-18, closure Q1 and Q2).** These
  are marked readings beside the §7.6 row, which is not rewritten.
  - *Scored.* A domain is **scored** iff it is not excluded (the edge rule, and the
    one-sided exclusion of item 2) **and** has ≥ 6 resolvable cells. "Enough resolvable
    cells" in the falsification clause is the same set. A domain with fewer than 6
    resolvable cells has a defined balanced accuracy but is not scored: it cannot pass,
    cannot count toward falsification, and its resolvable cells still count toward the
    absolute 12. *Why:* read literally, a 5 / 5 / 2 split of resolvable cells could pass H2
    although no domain reaches the 6-cell bar that the prediction itself states, and in the
    closure register's simulation a null study then passed 5–25% of the time, against ≤ 2%
    under this definition.
  - *Order.* The verdicts are checked in this fixed order, and the first that applies is
    reported: (1) **underpowered** if fewer than 12 cells are resolvable or fewer than 2
    domains are scored; (2) **falsified** if the balanced-accuracy CI "includes 0.5" in
    ≥ 2 scored domains; (3) **pass** if every scored domain has balanced accuracy ≥ 0.75;
    (4) otherwise **not supported**, reported as no support, never as falsification. *Why
    the order:* the stratified bootstrap gives a perfect stratum zero variance, so a
    balanced accuracy of 0.83 can sit next to a CI touching 0.5; checking falsified before
    pass makes that case a stated falsification, and not a pass chosen by the order.
  - *"Includes".* "CI includes 0.5" is read as "**CI lower bound ≤ 0.5**": a scored domain
    counts toward falsification iff its balanced-accuracy CI's lower bound is ≤ 0.5. A CI
    lying wholly below 0.5 (μ significantly backwards) therefore falsifies. The pass rule
    is untouched, so its type-I error is unchanged.
  - *Missing cells.* A cell without a complete seed set at analysis time is **not
    resolvable** and stays in the 24 (or 21) denominator. The thresholds are unchanged.

```mermaid
flowchart TD
  accTitle: H2 verdict order
  accDescr: The edge rule and the outcome-blind one-sided exclusion are applied first. A scored domain is one that is not excluded and has at least six resolvable cells. Underpowered is checked first, then falsified, then pass. Anything else is not supported.
  s["resolvable cells, signs,<br/>filed predictions"] --> e["edge rule +<br/>outcome-blind exclusion"]
  e --> q["scored := not excluded<br/>AND ≥ 6 resolvable"]
  q --> u{"< 12 resolvable OR<br/>< 2 scored domains?"}
  u -- yes --> U["UNDERPOWERED"]
  u -- no --> f{"≥ 2 scored domains with<br/>BA CI lower bound ≤ 0.5?"}
  f -- yes --> F["FALSIFIED"]
  f -- no --> p{"every scored domain<br/>BA ≥ 0.75?"}
  p -- yes --> P["PASS"]
  p -- no --> N["NOT SUPPORTED"]
```

### 7.4 H3 — variance decomposition (secondary, theory-native)

- **Model:** d_bc = m + α_b + β_c + γ_bc + ε_bc over the 24-cell grid (b = backbone,
  c = dataset; β absorbs domain differences since d is in effect-size units), with the
  per-cell sampling variance v̂_bc (from §4's bootstrap) as the known error stratum —
  "seed replicates as error," the arXiv:2103.03098 variance-accounting pattern.
- **Estimation (user decision, 2026-11-18, closure Q5; replaces the earlier "each debiased
  by the average v̂" wording):** the expected-mean-squares random-effects estimator on the
  backbone × dataset grid of cell d values, with n_B = 3 backbones and n_D datasets (8, or
  7 after a tabular drop):
  - σ²_B = (MS_B − MS_BC)/n_D, σ²_D = (MS_D − MS_BC)/n_B and σ²_BC = MS_BC − v̄, where v̄ is
    the mean within-cell seed variance of d (the mean of the v̂_bc above);
  - a negative component is set to 0 and reported;
  - **non-seed variance** := σ²_B + σ²_D + σ²_BC, and each reported share is a component
    over that sum, so the three shares add to 1 and "main effects" are σ²_B + σ²_D;
  - if all three components are ≤ 0, H3 is **not estimable**;
  - inference is conditional on the grid's 8 (or 7) datasets: they are the fixed set the
    study measures, not a sample from a population of datasets.
- **Uncertainty:** full-pipeline cluster bootstrap (resample training seeds → rebuild the
  d grid → re-decompose), B = 2,000, percentile 95% CIs on the three shares.
- **Backbone-ordering test (H3b):** per domain, refit the decomposition on the domain's
  own grid (3 × 3, 3 × 2, 3 × 3); compare the fitted backbone main-effect ordering (rank
  of α̂_b) with the ordering of μ's predictor-side factor (`01-model.md`); exact 3-rank
  match, chance 1/6 per domain. *Reading (user decision, 2026-11-18, closure Q5):* H3b is a
  **match** iff the descending order of T_b (the backbone's predictor-side scalar, 07 D11)
  equals the descending order of α̂_b. Exact float ties count as a mismatch. "While H1
  holds" in H3's falsification clause means H1's pass verdict.

### 7.5 H4 and H5 — links and controls

- **H4 L1:** per domain, Spearman ρ(μ unstable-mode count, early-rank slope) with the
  §7.1 bootstrap CI. **L2:** per domain, Spearman ρ(early-rank slope, d). **Mediation
  inequality:** per domain, check |ρ(early-rank slope, d)| ≥ |ρ(μ-count, d)| − 0.1.
  μ beating its own realized trajectory by > 0.1 contradicts the mediation account — if
  observed, reported as exploratory and flagged (research-question H4).
  - **Readings (user decisions, 2026-11-18, closure Q5, with Q2 for "includes").**
    - *L1.* The failure test is checked first: L1 **fails** in a domain iff ρ < 0.4 or its
      CI's lower bound ≤ 0. L1 **holds** iff ρ ≥ 0.7 and it has not failed. Anything else is
      **indeterminate**.
    - *L2.* L2 **fails** iff ρ(trajectory, d) < 0.4 or its CI's lower bound ≤ 0, the mirror
      of L1. "L1 holds and L2 fails" is the mechanism-level null.
    - *Mediation.* The inequality is **uninformative** in a domain where |ρ(μ, d)| < 0.1,
      because |ρ(μ, d)| − 0.1 is then negative and the inequality holds automatically. "μ
      consistently beats the trajectory" means it does so in every informative domain, with
      at least 2 informative domains. Sign agreement of ρ(μ, d) and ρ(trajectory, d) is
      reported alongside.
    - *Anchor OK* (the qualifier in 05's outcome table) means both anchor cells'
      early-rank-slope CIs lie above 0. If the ladder drops `b3`, the one remaining cell
      decides.
- **H5 paired comparison:** for each control C1–C6, compute the pooled within-domain
  ρ_pooled(control) by §7.2's estimator; **paired** cluster bootstrap (same resampled
  datasets/seeds evaluated under μ and under the control in each replicate) yields the
  distribution of Δρ = ρ_pooled(μ) − |ρ_pooled(control)| (user decision, 2026-11-18,
  closure Q6: a practitioner can flip a control's sign for free, so a strongly inverse
  control is as strong a competitor as a positive one). Pass for a control requires
  **both**: point estimate Δρ ≥ 0.10 **and** one-sided 90% bootstrap CI for Δρ entirely
  above 0. H5 passes only if μ clears *every* control. The one-sided 90% bound is the 10th
  percentile of the paired-bootstrap Δρ. C6 (the one-epoch diagnostic) is recomputed inside
  each replicate from the same resampled P seeds as d, so the pairing holds for it too.
  - **H5 verdicts (user decision, 2026-11-18, closure Q6).** **Falsified** iff, for at
    least one control, the one-sided 90% CI's lower bound of Δρ is ≤ 0, meaning μ is not
    shown to beat it ("ties or beats"). **Pass** iff, for every control, Δρ̂ ≥ 0.10 and the
    lower bound is > 0. Otherwise **not supported**. The first two cannot both hold.
  - **An undefined Spearman.**
    - *In a replicate (user decision, 2026-11-18, closure Q6, bundle B21).* A domain whose
      Spearman is undefined for a control (a control constant within the domain) is dropped
      for both μ and that control in that replicate (a paired drop), with the domain
      weights renormalized. The same paired drop applies to H1's pooled estimate (§7.2).
    - *On the full data (controller ruling, 2026-11-18, a reading of B21 — for user
      confirmation at G1).* A domain whose
      Spearman is undefined for a control is dropped **for both μ and that control** in
      that comparison, as in a replicate, and the report says so. This will fire: C4 is
      constant (1024) in every audio cell.
    - *A replicate with no defined domain (controller ruling, 2026-11-18, a reading of B21 —
      for user confirmation at G1).* A bootstrap
      replicate in which no domain is defined for a comparison is discarded. The CI uses
      the remaining replicates, and the number discarded is reported.
    - *H4 (executor reading — for user confirmation at G1).* For H4's per-domain CIs there
      are no weights to renormalize: the percentile is taken over the replicates in which
      the correlation is defined, and the number dropped is reported.
  - **A full-data undefined Spearman in H1 or H4 (controller ruling, 2026-11-18).** That
    domain is reported as "undefined" and meets neither that hypothesis's pass clause nor
    its falsification clause, and the scorecard discloses it.
- **C3 enters H5's Spearman ranking through `c3_mst_slope` (m)**, never through
  `c3_mst_id` (d). Why: 1/(1 − m) is strictly increasing on m < 1, so the two give identical
  ranks wherever d exists, and m stays defined where d does not (m ≥ 1, §6.1 P12; Task 12
  fix round 1, controller ruling).
- **Exploratory secondary: `frac_unstable_eq` (user decision, 2026-11-18, after P0).** The
  I.8 readout of 07 D9 (μ with the predictor factor at the theory's equilibrium scale,
  s_max = 1 in every draw) is reported as its within-domain Spearman with benefit d, with
  the §7.1 bootstrap CI alongside (the statistic and its CI are an executor reading — for
  user confirmation at G1; the user decided only that the readout is reported). It has **no confirmatory status and no threshold**: it
  enters no H1–H5 verdict and is never promoted. *Why:* at the D6 init μ is near-saturated
  on real data. At P0 the primary `frac_unstable` ran 0.71–1.0, and the count tracked
  n_modes with ρ 0.96–1.00 (disclosed in the prereg), so the readout that removes the init
  scale is the one place the grid could show a different ordering.

### 7.6 Pre-registered thresholds, restated verbatim (+ the G1 clauses, marked; frozen at gate 1)

The authoritative text is `research/question/research-question.md` §4; this table is its
operational restatement and must never drift from it. The one clause the research question
carries only in a G1 gloss, not in its body, is the H2 minimum of 2 scored domains (user
decision, 2026-11-18); it is marked in the H2 row.

| Hyp. | Family | Pass requires | Falsified iff |
|---|---|---|---|
| H1 | **confirmatory** | within-domain ρ(μ-count, d) ≥ +0.5 in ≥ 2 of 3 domains, AND ρ_pooled > 0 with 95% bootstrap CI excluding 0 | pooled CI includes 0, OR domain ρ ≤ 0 in ≥ 2 of 3 domains |
| H2 | **confirmatory** | balanced sign accuracy ≥ 0.75 in each domain with ≥ 6 resolvable cells | balanced-accuracy 95% CI includes 0.5 in ≥ 2 domains with enough resolvable cells; OR < 12 of 24 cells resolvable → H2 declared **underpowered** (reported as such, never spun as support); OR fewer than 2 domains scored after the edge rule and the one-sided exclusion → H2 declared **underpowered** (user decision, 2026-11-18; §7.3 item 3, "Minimum scored domains"); **scored** = not excluded and ≥ 6 resolvable cells, the same set as "enough resolvable cells" (user decision, 2026-11-18, closure Q1; §7.3) |
| H3 | secondary | main effects jointly ≥ 60% of non-seed variance, AND predictor-side ordering matches fitted backbone ordering (exact 3-rank match) in ≥ 2 of 3 domains | interaction share exceeds combined main effects; OR ordering mismatch in ≥ 2 domains while H1 holds |
| H4 | secondary (localizing) | L1: ρ ≥ +0.7 in all 3 domains; mediation inequality holds per domain | L1 ρ < 0.4 or CI includes 0 in a domain → theory-scoping null for that domain; L1 holds + L2 fails → mechanism-level null |
| H5 | secondary | Δρ ≥ 0.10 vs **every** control, each with one-sided 90% CI above 0 | any control ties or beats μ (one-epoch parity specifically kills the "before any training" headline → pre-committed reframe, decision-memo change 8) |
| global gate | secondary (demoted) | global 24-cell Spearman ≥ 0.7, reported with disattenuated companion | — (never falsifies the headline on its own) |

**Marked readings of the table (user decisions, 2026-11-18, closure Q1–Q6; the rows
above are not rewritten).**
- "CI includes v" means "CI lower bound ≤ v": v = 0 for H1's pooled CI and for L1 and L2,
  v = 0.5 for H2's balanced accuracy (§7.2, §7.3, §7.5).
- H1 reports **pass**, **falsified** or **not supported** (neither clause met). H2 reports,
  in this order, **underpowered**, **falsified**, **pass**, **not supported** (§7.3).
- H3: the expected-mean-squares estimator, shares over the component sum, "not estimable"
  when all components are ≤ 0, and the H3b descending-order match (§7.4).
- H4: L1 failure is checked before L1 holds, L2 fails iff ρ < 0.4 or its CI's lower bound
  ≤ 0, and the mediation inequality is uninformative where |ρ(μ, d)| < 0.1 (§7.5).
- H5: Δρ = ρ_μ − |ρ_control|, falsified iff some control's one-sided 90% lower bound is
  ≤ 0, pass iff Δρ̂ ≥ 0.10 and the lower bound is > 0 for every control, otherwise not
  supported; an undefined Spearman is a paired drop (§7.5).

**Disattenuated companion (frozen procedure):** ρ_disatt = ρ_obs / √R̂, with reliability
R̂ from split-seed benefit grids: for each of the 30 pinned disjoint seed splits (3 ways
to split P seeds 1-vs-2 × 10 ways to split S seeds 2-vs-3), build two independent d
grids, Spearman-correlate them, average the 30 correlations, Spearman–Brown-correct
(R̂ = 2r̄/(1+r̄); the unequal-half caveat is reported). The split halves pair the 1-P half
with the 3-S half, 1P+3S | 2P+2S (4 runs each), for example A = {P0; S0, S1, S2} and
B = {P1, P2; S3, S4}. R̂ is the Spearman–Brown-corrected between-half correlation of d.
R̂ ≤ 0 means "not estimable". |ρ_disatt| > 1 is reported as is and flagged. This exists so a noise-attenuated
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
- **Power statements (register A53; user decisions, 2026-11-18, closure Q1 and Q3).**
  - H1 power at σ = 1.5 pts: 0.44 at a true within-domain ρ ≈ 0.6, 0.80–0.93 at 0.66–0.81,
    and ≥ 0.995 above 0.86. H1 is weak below about 0.6.
  - H2, under the Q1 and Q3 readings, is most likely declared underpowered unless benefits
    are ≳ 3 pts in most cells of at least two domains.
  - The abstract claims a positive result only if H1 **and** H2 both pass, the positive
    branch of the experiment-design §9 tree. Everything else is reported as mixed.

### 7.8 Deliverables of the measurement system

1. `results/grid.csv` — one row per (cell, arm, training seed, probe seed): accuracies,
   checkpoint ids, probe LR chosen, degeneracy flag. All seeds, no exclusions.
2. `results/benefit.csv` — per cell: Δ, d, percentile CIs, the hybrid interval's SE, df and
   bounds (`delta_se`, `delta_df`, `delta_hybrid_lo`, `delta_hybrid_hi`, §4), resolvability,
   all endpoint variants (LP primary, kNN ranks, attentive delta, Arm R floor,
   fixed-horizon sensitivity with the point estimate `delta_fix`), and the budget-censored
   flag (prereg §10.7, 02 §2.2) under both readings of "the cap": `budget_censored_cap` (every
   Arm S seed stopped at `compute_cap`) and `budget_censored_cap_or_ceiling` (at `compute_cap`
   or `hard_ceiling`). "Every" means all 5 planned seeds (`S_SEEDS`). A flag is `True` only when
   all 5 have a stop and each counts as the cap. It is `False` as soon as one seed stopped
   otherwise. It is empty (undetermined) while a planned seed has no rows and every stop present
   counts. A disclosure only: no statistic and no verdict reads it (Flag 18).
3. `results/mediators/` — per run: snapshot-level rank trajectories + audit outputs.
4. `results/predictors.csv` — per cell: μ-count, secondaries (including `frac_unstable_eq`,
   §7.5), C1–C6, H4's early-rank slope, and the realized unstable-mode count (§5: κ = 1 at the
   end of epoch 5) with its pre-listed secondaries κ = 2 and t = epoch 2, each the mean over the
   3 Arm P seeds: `realized_unstable_count`, `realized_unstable_count_k2_t5`,
   `realized_unstable_count_k1_t2`. Reported, never promoted: no verdict reads them (Flag 19).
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
    - *Pre-G1 docs sync (2026-11-18):* that verdict was the executor's pin, and §7.3
      presented the re-review's alternative beside it.
    - *Superseded by the user's G1-checklist decision (2026-11-18; Flag 13; ledger entry
      5):* the domain is **excluded**, not scored as filed. See §7.3.

**Added 2026-11-18 (Phase 1, Task 12: the H5 controls; adjudication in
`99-redteam-report.md` §6.5 lines 13–14).**

11. **C3's estimator is quoted from arXiv:2606.03338, and its free choices are the
    executor's pins (§6.1, P1–P13).**
    - *What the paper leaves open.* It defines dim_MST (Eq. 2, Eq. 3, Definition 3.2, the
      regression display and Algorithm 1) but gives no n_min or Δ. Its loop and its
      regression vector disagree about the endpoint. It defers its implementation to two
      works that it does not cite by ID, so they were not consulted. P1–P13 fill every gap,
      and §6.1 table B shows that the grid choice moves the 5-cube estimate by at most 0.03
      at R = 8 (0.11 at R = 1, mostly seed noise).
    - *P1 departs from a naive reading.* Repeated rows count as one point. Without that, a
      dataset with many repeated rows would get a much lower C3: doubling every row halves
      it (table F).
    - *Small-n bias.* At 2,048 rows the estimator underestimates d ≥ 5 (−0.42 at d = 5,
      −1.5 at d = 10, at R = 8). It stays monotone, and H5 uses only ranks. The alternates, at 900 or
      1,075 rows, carry a slightly larger bias.
    - *A scipy pitfall, recorded so nobody "simplifies" P8 away.* The dense input path to
      `minimum_spanning_tree` drops every entry within about 10⁻⁸ of 0 as a non-edge. That
      silently lengthens the tree whenever rows coincide.
    - *m ≥ 1 (P12).* The first version raised there, claiming that only an extreme input
      such as a regular simplex reaches m ≥ 1. The Task 12 review showed this was false:
      three outliers at distance ≈ 100 in a 5-cube, Cauchy coordinates and five Gaussian rows
      scaled ×50 all give m ≥ 1 on some seeds (§6.1 table G).
      *Fix round 1 (2026-11-18), controller ruling:* C3 files m always and d only when
      m < 1 (otherwise null), and H5 ranks C3 by m (§7.5). It costs one CSV column:
      Task 13 adds `c3_mst_slope`, leaves `c3_mst_id` empty when m ≥ 1, and puts
      `n_distinct` in the cell JSON. The docs batch, not this task, updates 07 §7's column
      list.
    - *Seed noise at high d̂ (table H, fix round 1).* With one subsample per size (P5), the
      same data give d̂ with a coefficient of variation of about 5–16% across C3 seeds,
      growing with d̂. A noisier control has a lower |ρ|, which makes it easier for μ to beat.
      **So this noise favours μ in H5**, and a pass against C3 is the weaker for it.
      *Superseded in fix round 2 by Flag 12:* P5 was changed to average 8 subsamples per
      size, which cut this noise by the expected ≈ 1/√8.
    - *The zero-row hub (P1, fix round 1).* After P1, all constant z-normed series are one
      point, and that point is equidistant from every z-normed series. It moves C3 a lot when
      it is closer to the data than the data are to each other, as with white-noise-like
      rows, and hardly at all for smooth, correlated series (§6.1). `n_distinct` records
      whether a repeat occurred.
    - *C2's "#nonzero" is now written out* as #{λ_i > 10⁻¹²·λ_max}, strict, which is 07 D7's
      floor. Plan Task 12 already used it; the §6 table said only "#nonzero".
    - *Red team:* confirm P1 (set semantics) and P4 (the inclusive endpoint) before gate 1.
      P12 is now the controller's ruling.

12. **C3 averages 8 subsamples per size (P5, fix round 2), a deliberate deviation from the
    paper's Algorithm 1.**
    - *The ruling (controller, 2026-11-18).* Every size n < N gets R = 8 independent
      subsamples (`C3_REPEATS`), drawn from the one pinned generator in a fixed order: sizes
      ascending, and repeats 0…7 within a size. At n = N the full set is used once, because
      every repeat would be the same tree. The fit is the OLS of each size's **mean ln L** on
      ln n, one point per size, so the weights are unchanged, and d = 1/(1 − m) as before.
    - *Why.* H5 claims that μ beats trivial baselines. Algorithm 1's single draw left C3 with
      a seed CV of up to 16% (table H), and a control that noisy is handicapped: reviewers
      would rightly call it a strawman. Making the control as strong as we reasonably can is
      the conservative choice against our own hypothesis.
    - *What it bought (table H).* The SD of m fell by the expected factor: measured ratios of
      0.24–0.47 (geometric mean 0.33) against 1/√8 = 0.354, which is within the sampling
      error of an SD from 6–10 seeds. The means did not move beyond noise: averaging leaves
      the expectation of ln L unchanged, so the bias of table A is untouched.
    - *Side effect on m ≥ 1 (tables G and G′).* m ≥ 1 is now mostly a property of the data
      (a few far outliers), no longer a coin flip of the seed. The round-1 test input (3
      outliers at 100) now gives m = 0.913, so the P12 test moved to 3 outliers at 1,000
      (m = 1.398). P12 itself is unchanged and still needed: Cauchy coordinates and scaled
      Gaussian rows still reach m ≥ 1 on some seeds.
    - *Cost if wrong.* C3 becomes "paper-adjacent" rather than literal Algorithm 1. Each call
      costs about 4× the CPU: about 15 s at 2,048 × 3,072, about 10 minutes for the pool, and
      0 GPU-h. The controls test file now takes about 100 s (98 s measured). Reverting is
      the one constant `C3_REPEATS = 1`, which reproduces the round-1 module bit for bit, and
      must happen before the freeze.
    - *Red team:* the paper's text must say that C3 is dim_MST with 8 subsamples per size,
      not Algorithm 1 verbatim.

**Added 2026-11-18 (the user's G1-checklist decision; adjudication in
`99-redteam-report.md` §6.4 line 47 and §6.5 line 25).**

13. **§7.3 — a domain whose filed predictions are all one class after a gate-3 drop,
    swap or SC choice is excluded, not scored as filed (user decision; trigger narrowed
    below).** This
    **replaces** the pin of fix round 2 ("scored as filed: BA = 0.5, cannot pass, counts
    toward falsification"), which Flag 10 records.
    - *The ruling.* Exclusion, worded like the edge rule: the domain is not scored and is
      reported as untestable after G3. θ\* is not recomputed.
    - *What the edge rule left silent, now stated (§7.3 item 3).* An excluded domain has no
      CI, so it counts toward neither side of "≥ 2 domains" in the falsification clause.
      Its resolvable cells still count toward the absolute 12 of "underpowered". The pass
      test runs over the scored domains, and the verdict is reported with their number.
      These three readings are the executor's statement of what the edge rule's text
      already implies. They apply to the edge rule itself, so they change no past reading.
    - *The minimum (user decision, G1 checklist, 2026-11-18).* H2 needs at least 2 scored
      domains. Fewer than 2 after the edge rule and the one-sided exclusion makes H2
      **underpowered** (reported as such, never as support). It mirrors the falsification
      clause's "≥ 2 domains" and closes a vacuous pass (with no scored domain, "every
      scored domain passes" is true by default) and a pass resting on one domain alone
      (§7.3 item 3). The report still states the number of scored domains and names each
      excluded one.
    - *What "scored" means (user decision, 2026-11-18, closure Q1).* A domain is scored iff
      it is not excluded and has ≥ 6 resolvable cells, the same set as "enough resolvable
      cells". The minimum of 2 therefore counts such domains only. The verdict order is
      underpowered, falsified, pass, not supported (§7.3, with its flowchart).
    - *What does not change.* The frozen θ\*, `>=`, the 9 / 6 / 9 set, the 21-cell
      arithmetic, and the absolute 12 (user-confirmed at the same checklist).
    - *Narrowed by controller ruling, 2026-11-18, interpreting the user's G1 decision.* The
      exclusion trigger is outcome-blind: the domain's **filed predictions over its post-G3
      grid cells** are all one class, recorded in the G3 ledger entry before any grid run.
      A domain that is two-sided post-G3 but one-class only among its resolvable cells is
      scored as filed (BA = 0.5, CI {0.5}, cannot pass, counts toward falsification with
      ≥ 6 resolvable cells). Why: the user's question was "if a gate-3 choice leaves the
      prediction one-sided", and an outcome-dependent trigger could only remove domains that
      would fail. §7.3 items 2 and 5 carry the wording. Adjudication: `99-redteam-report.md`
      §6.5 line 28.

**Added 2026-11-18 (the clean-room review of 07; adjudication in `99-redteam-report.md`
§6.5 line 27).**

14. **§6, C1 and C2 as implemented — the input and arithmetic are now mirrored from 07
    §7.1 (07 Flag 38, F11).** C1's `n_train` is the row count of `train.npz`'s `x`, and C2
    uses natural logs and the `math.fsum` closed-form OLS. These were implemented that way
    already, so no value and no rule changes. This is documentation only.

**Added 2026-11-18 (the verbatim table's pointer; adjudication in
`99-redteam-report.md` §6.5 line 31).**

15. **§7.6 — H2's row now points at the scored-domains minimum.** The row restates
    `research-question.md` §4 "verbatim", and it had only the "< 12 of 24 cells" underpowered
    condition. The user's minimum (H2 needs at least 2 scored domains, §7.3 item 3 and Flag
    13) is a second route to "underpowered", so the row now names it. Without the pointer a
    reader who checks only the table would think H2 can pass on one scored domain. No rule
    changes. The research-question gloss of 2026-11-18 already carries the minimum.

**Added 2026-11-18 (pre-freeze closure; the work orders are in
`docs/superpowers/phase2-prep/closure-register.md` §3.3).**

16. **Pre-freeze closure, 2026-11-18: class A executor pins applied to this file.** The
    register collects the places where two careful implementers would write different
    code, and pins each one before the freeze. Applied here: A37 (probe device), A38 (probe
    LR selection, fit mechanics and the fit count), A39 (bootstrap seeds, percentiles,
    conditioning on the fixed test sets), A40 (the Spearman formula), A41 (G3's LR cut
    leaves the probe grid alone), A42 (kNN), A43 (retrieval audit), A44 (attentive probe),
    A45 (Arm R), A46 (Hedges J), A47 (RankMe), A48 (realized unstable count), A49
    (disattenuation), A50 (H5's CI mechanics), A51 (leverage note) and the 04 half of A52
    (C4 is dataset-level per 07 D10).
    - *Not applied here.* The order's other files (02, 05, ED, prereg) belong to other work
      orders. A53 was held for Q1 and Q3 and is applied in part 2 below. The
      first-checkpoint paragraph in §7.3, which cites N up to 3,072, is marked superseded
      and is left as history.
    - *Consequence for Flag 7.* Flag 7 calls the side-ablated controls C4/C5 the
      backbone-aware comparison. With C4 at dataset level it ties across the 3 backbones of
      a dataset, so only C5 is backbone-aware.
    - *Two wording changes beyond the register text.* `SeedSequence` rejects strings, so
      A39's `"analysis"` became the integer tag 900. A39's "B = 10,000 everywhere" keeps the
      existing B = 2,000 for the H3 re-decomposition (§7.1, §7.4).
    - *One clause rested on a pending answer.* A43 reads the retrieval audit through the
      online encoder, the reading register item B12 carries under Q4. The user chose that
      reading (part 2, Q4), so the clause stands.
    - **Part 2 (2026-11-18): the user answered register Q1–Q8 with option 1 (recommended),
      and every §2 bundle reading B01–B21 applies as written.** Applied in this file:
      A53 (power statements, §7.7) and A59's body sentence (§4, replacing "≲ 1 pt by
      design"); Q1 (scored, verdict order, flowchart; §7.3, §7.6 row, Flag 13; B01–B05); Q2
      ("includes" as lower bound ≤ v, H1's third verdict; §7.2, §7.3, §7.5, §7.6; B06–B08);
      Q3 (the hybrid resolvability interval; §4; B09, B10); Q4 (the online encoder, §1;
      B11, B12 — the sweep metric is 02's); Q5 (L1 and L2, mediation, anchor OK, the H3
      estimator and H3b; §7.4, §7.5; B13–B18); Q6 (Δρ with |ρ_control|, the H5 verdicts,
      the paired drop for an undefined Spearman, also for H1 and H4; §7.2, §7.5; B19–B21).
      Q7 and Q8 are budget and gate questions and change nothing in 04. The threshold rows
      of §7.6 are not rewritten: the readings sit beside them as marked clauses.
    - **Review r1 fixes (2026-11-18, docs batch 5).** R-a: a full-data undefined Spearman
      drops the domain for both μ and that control, and a replicate with no defined domain
      is discarded and counted (controller ruling, a reading of the user's Q6 bundle B21 —
      for user confirmation at G1; §7.5). Relabelled as executor readings
      for G1 confirmation: H1's pass/falsification exclusivity argument (§7.2), H4's
      replicate rule (§7.5) and the statistic chosen for the `frac_unstable_eq` readout
      (§7.5). §7.3 item 5 now says what "scored" means, and "post-G3 scored cells" is
      renamed "post-G3 grid cells" so Q1's term has one meaning. A27's Δ_fix comparator is
      added to §2 and §1. The nine `analysis_id` values are enumerated (§7), with the anchor-OK CI as id 9, the
      permutation null keyed per run, and the draw order fixed (replicate outer, domain
      inner). The hybrid
      interval's bounds are columns of `benefit.csv` (§7.8). G1 confirmations from this
      file: R-a, the three executor readings above and the `analysis_id` table.
    - *New, user decision after P0:* `frac_unstable_eq`, the 07 D9 I.8 readout, is an
      exploratory secondary with no threshold (§7.5, §7.8).

**Added 2026-11-19 (Phase 3, Task 25: the docs re-read against the merged evaluation code;
adjudication in `99-redteam-report.md` §10).** Sources: the merged modules' docstrings
(`eval/stage.py`, `eval/cache.py`, `eval/knn.py`, `eval/attentive.py`, `eval/retrieval_audit.py`,
`eval/rows.py`), digest A, rulings X1, X2, X5 and X9, and the Phase-3 ledger rulings. No prereg
file, threshold or μ byte changes. The readings named here are filed in `analysis.frozen.READINGS`
and put to the user on `docs/superpowers/phase3-user-review.md`.

17. **The evaluation stack as merged (§2's Device and Cost rows, new §3.5 and §3.6).**
    - *Two stages (X1):* the GPU stage runs inside the run child and is charged with its
      attempt; the CPU stage (linear, kNN, the audit null, the sidecars, the rows) is an uncharged
      queue action at 4 pinned threads. "CPU probes cost 0 GPU-h" now holds by construction.
      Cost if wrong: the GPU idles, uncharged, while each CPU stage runs. Ruling X1 puts that at
      < 1% of grid wall time. *Check it against the bounds:* the stage runs synchronously, before
      the next launch. Its grid total is ≈ 2 h at the central estimate (the RD-D4 ruling's
      linear and kNN fits), with an upper estimate of ≈ 7 h, the figure behind
      `P7_REEVAL_TIMEOUT_S` (R-T22b).
      P2–P6 are ≈ 191.4 GPU-h at scenario H, and the idle time adds to the wall clock. So the
      idle share is 2 / 193.4 ≈ 1% to 7 / 198.4 ≈ 3.5% of grid wall time, idle included, not
      "< 1%". It is wall-clock time only, never budget.
    - *Numerics pinned:* the kNN steps (float32, chunked SGEMM, lexsort ties, first maximum);
      the attentive internals and folded forward (RD-A7); the audit's `fsum` MRR and
      `null_degenerate` (RD-A2), n = len(medprobe) (RD-A4), the pooling (RD-A9), and unit-norm
      views enforced rather than re-normalized (ruling T8). Two digest texts were wrong and are
      corrected in §3.5: raw "V1 = V2 = X" views, and the anchor's "6–8" kept tokens (measured
      6–15).
    - *Arm R is an eval-only child* (X2), with in-phase run ids. This supersedes digest B's
      "p7-…" ids.
    - *Rows (§3.6):* the per-run audit flag and the derived cell flag (RD-A3); non-finite
      features, audit views included (RD-A8, controller ruling, Task 17); a diverged H_fix's 6
      empty rows (RD-C2); the note precedence; the Arm P primary's own run facts (R-T17a); the
      thermal-cell rule (R-T17b), with empty thermal rows counted in the weekly report.

**Added 2026-11-30 (Task X102: the analysis code aligned with the pre-registration).** Source:
`analysis/scorecard.py` on `fix/analysis-prereg`, and the results-template report's §2 (items A1
and A2). No prereg file, threshold, filed prediction or frozen reading changes, and no verdict
reads anything added here.

18. **§7.8 item 2, the budget-censored flag (A1).** Prereg §10.7 (pr:2031-2032) promises that "a
    cell where every S seed hits the cap is flagged as budget-censored", and 02 §2.2 puts the
    flag "in the analysis export". No module computed it. The scorecard now reads each Arm S
    run's primary `stopped_by` from `results.csv`, prints a per-cell table of Arm S stops, and
    exports the flag in `benefit.csv`, under two readings:
    - `budget_censored_cap`: every Arm S seed stopped at `compute_cap`;
    - `budget_censored_cap_or_ceiling`: every Arm S seed stopped at `compute_cap` or
      `hard_ceiling`.

    *Missing seeds (X102 review I1).* "Every S seed" means all 5 seeds the frozen design plans
    (`g3_cost.S_SEEDS`), not the runs that happen to have rows. A queue outage can leave a cell
    with 3 of its 5 seeds, all at the cap, and those 3 cannot say what the other 2 would have
    done. So each reading gives one of three values:
    - `True` when all 5 seeds have a stop and each counts as the cap;
    - `False` as soon as one present seed stopped otherwise (a plateau, say), whatever the
      missing seeds would have done;
    - undetermined otherwise: some seed has no rows and every stop present counts. This is
      exported empty, printed "—" and listed under "Undetermined", never `True` and never a
      silent `False`.

    The readings decide separately. One seed at `hard_ceiling` with others missing gives `False`
    for the cap reading and leaves the inclusive one undetermined. The printed tally counts the
    missing seeds ("compute_cap 3, no rows 2").

    *Why two.* The text names cap_S: the prereg's own sentence lists "plateau stop, cap, 3 × the
    Arm-P epoch cap" as three separate stops, and 02 §2.2 calls the hard ceiling a runaway guard
    "that should never bind". But neither text says what a cell whose Arm S runs did hit the
    ceiling is. Ruling X4 (05 §6.2 row 18) reads `hard_ceiling` as censored wherever `epoch_cap`
    is, and `epoch_cap` is not part of this flag. So the text does not settle the case, and
    both are reported rather than one chosen silently. Red-team / controller: rule which reading
    the paper reports. Cost if wrong: one column. A cell with no Arm S run has neither flag
    (empty, by the missing-seed rule).

19. **§7.8 item 4, the realized unstable-mode count (A2).** Prereg §10.5 (pr:1835-1839) and this
    file's §5 table promise the per-cell realized count (κ = 1, t = epoch 5) and its pre-listed
    secondaries κ = 2 and t = epoch 2 as "reported and never promoted". `trajectory_summary`
    already computed all of them from each Arm P run's `mediators.jsonl` (the logged spectra), but
    no report or export carried them. The scorecard now takes them from the same call that gives
    it the slopes, prints a per-cell section and adds three `predictors.csv` columns. No new
    measurement: the eval stage writes `results.csv`'s `realized_unstable_count` from that same
    call. Like `rank_slope_e1`, the scorecard checks that column on every Arm P row with
    mediators against the count it recomputes, and refuses a mismatch. Without that check, a
    row from a stale eval stage or a hand-repaired row could leave `results.csv` and
    `predictors.csv` quoting two different counts for one cell (X102 review M2).
    *Choices:* a cell's value is the mean over its 3 Arm P seeds, a float (A48), and empty
    when a seed's count is undefined (a run that stopped before epoch t, or a non-finite
    spectrum). `trajectory_summary`'s fourth count, κ = 2 at t = epoch 2, is not pre-listed and
    is not reported. Cost if wrong: report columns only.

20. **§7.6, the scorecard header's as-implemented rules (X103; audit #29, #33, #56, N4).** The
    scorecard header (`scorecard.AS_IMPLEMENTED`) now states four rules the code applies that
    the prereg and the RD-* readings do not. No behaviour changed and no verdict reads them.
    (a) *#29:* H3b's descending-order test uses `stats.above`, so a gap <= 1e-9 between two
    backbone effects is a tie and a tie is a mismatch. The prereg says "exact float ties"; RD-B9
    covers a statistic against a frozen threshold, not two statistics, so this reaches past its
    scope (`secondary._backbone_order`). (b) *#33:* H3 leaves out a complete cell whose pooled SD
    is exactly 0 and discards a bootstrap replicate in which a resampled layout cell has pooled SD
    0, both under the Task 14 controller ruling, which is not among amendment 1's frozen
    readings (`secondary.h3`). (c) *#56:* the mediator slope skips a snapshot whose centred
    RankMe is not finite; `early_rank_n_points` logs the count but the scorecard does not print
    it (`snapshots.trajectory_summary`). (d) *N4:* `realized_unstable_count_k2_t2` (κ = 2, t =
    epoch 2) is computed but is not one of the pre-listed secondaries (item 19) and is not
    reported. *Why disclosure and not a change:* each is rare or unreachable on the frozen grid,
    and changing any of them would be a behaviour change after the freeze. Red-team /
    controller: either file them in an amendment or keep the disclosure. Cost if wrong: header
    text only. Separately, the H4 mediation label for ρ(μ, d) < 0.1 with a NaN ρ(slope, d) now
    reads `undefined`, as RD-B7 says (audit #38); H4's verdict is unchanged because L1 is NaN
    there too. An H2 domain excluded by the one-sided rule prints "untestable after G3" (#24).
