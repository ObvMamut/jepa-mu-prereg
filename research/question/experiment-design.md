# Experiment Design — The μ Pre-Flight Gauge

**Role:** hypothesis & experiment designer · **Date:** 2026-11-09
**Binding inputs:** `research-question.md` (hypotheses H1–H5 and all pre-registered
thresholds), `decision-memo.md` §4.2 (the eight folded-in changes) and §4.3 (gates),
`research/constraints.md` (measured throughput: **1,390 img/s** ViT-Tiny-class 5.4M @ 32×32
supervised AMP bf16; JEPA ≈ 2–2.5× cost; peak VRAM 1.12 GiB @ b256 / 2.18 GiB @ b512;
usable 3.3 GiB; plan at 8–9 TFLOPS bf16 sustained).
**Budget law:** planned total **≤ 240 GPU-h** (this plan: **≈ 177 h**, honoring the
decision memo's ≤ ~180 h re-budget); longest single run ≪ 96 h; every headline number ≥ 3
seeds; scratch arms 5 seeds.

Pedagogical convention: every design choice carries a **Why** — the user is learning, and
the pre-registration document will reuse these justifications verbatim.

---

## 0. Design philosophy in four sentences

1. **Predictions are filed before compute is burned** — the μ pipeline is frozen,
   code-hashed and timestamped before the first GPU run, because a post-hoc-tunable
   predictor (tokenizer, mask, aggregation each a free knob) can always be bent to "predict"
   any grid (review 1 §4.4), and because the timestamp is our scoop insurance in a
   ~10-papers/week field.
2. **The comparison is matched or it is meaningless** — plateau stopping (a fixed horizon
   *masked* the tabular negative until 2609.25541 removed it), total-compute matching
   (otherwise "benefit" is partly "extra compute"), and equal tuning budget per arm
   (2003.08505: unequal tuning manufactures orderings).
3. **Mediators are logged for every run** — cheap SVDs on cached embeddings cost ~nothing
   and convert any null from a shrug into a which-link-broke statement (decision-memo
   change 3, non-negotiable).
4. **The cheapest decisive experiment runs first** — zero-GPU μ computation, then a ~10 h
   pilot that re-derives every cost on *this* GPU (A100-hours are never 3050-hours; honest
   conversion 3–8×, review 1 §2), then the time-series grid (~14 h) as the first
   pre-registered benefit test.

---

## 1. Datasets (all free, auto-downloadable, pinned; total ≈ 7 GB ≪ 30 GB cap)

The grid has **8 dataset slots: 3 time series + 2 audio + 3 tabular** (≥ 2 per domain, as
required by the decision memo's pilot-budget trigger), plus one anchor dataset outside the
grid. Primary slots below are the pre-registration defaults; **slot membership is finalized
at week-one gate 3 from pilot measurements** (the only thing the pilot may change is which
named candidate fills a slot — never the count, domains, or thresholds).

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of the same
> day. "Never the count" has one pre-registered exception. If the gate-3 pilot projects
> total spend above 180 h, an outcome-blind degradation rule may drop **one tabular slot**,
> leaving 7 slots (3 TS + 2 audio + 2 tabular, still ≥ 2 per domain) and 21 grid cells.
> - *Which slot.* The tabular slot with the highest pilot-projected cost; ties go to the
>   slug first in byte order. It reads timing only, like the SC rule.
> - *What does not change.* The domains and the thresholds. Every μ prediction stays
>   filed, and H2's θ\* is not recomputed.
> - The full rule is under §6 (the budget gloss) and in
>   `docs/architecture/05-experiments.md` G3. Record: `docs/architecture/07-mu-estimator.md`
>   §8 item 13.

> **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of 2026-11-18. This
> supersedes the 2026-11-09 gloss above where it says "projects total spend above 180 h".
> - *The user's words* (2026-11-09) were: "If the gate-3 pilot projects over 180 h, drop
>   to 2 tabular slots first (still ≥ 2 datasets per domain), then cut LR-sweep breadth."
>   "Total spend" was a paraphrase, not the user's word.
> - *The test* (decided 2026-11-18). The exception is triggered when the gate-3 budget
>   test fails. That test needs both (i) the projected training matrix (§6 rows 1–14)
>   ≤ 180 h and (ii) the all-in projection (the matrix plus the reserve-funded LR sweeps
>   and fixed-horizon continuations) ≤ 240 h.
> - *The order* (decided 2026-11-18). SpeechCommands shrinks first (the A → B → C
>   subsample rule). Only then is the tabular slot dropped, and only then is the LR sweep
>   cut.
> - *Status of the slot choice.* "The tabular slot with the highest pilot-projected cost;
>   ties … byte order" is the executor's pin, accepted by the controller. It is not a
>   user ruling.
> - At planning rates the plan passes as designed: matrix 176.9 h, all-in 196.9–204.9 h,
>   so no slot is dropped. Record: `docs/architecture/07-mu-estimator.md` §8 item 13;
>   `docs/architecture/05-experiments.md` G3.

| Slot | Dataset (pinned version) | Size / split | Why this one |
|---|---|---|---|
| TS-1 | **FordA** — UCR Archive 2018 (`UCRArchive_2018.zip`, timeseriesclassification.com, free) | 3,601 train / 1,320 test, len 500, 2 classes | Test n ≥ 1000 (power fix, change 4); the classic "sensor" UCR benchmark |
| TS-2 | **ElectricDevices** — UCR 2018 | 8,926 train / 7,711 test, len 96, 7 classes | Largest-test-n cheap UCR slot; short series → near-free epochs |
| TS-3 | **PenDigits** — UEA 2018 multivariate (`Multivariate2018` archive, same host) | 7,494 train / 3,498 test, 2 ch × len 8, 10 classes | Honors the "UCR/UEA" scope with one multivariate slot; big test set |
| AU-1 | **SpeechCommands v2** (`speech_commands_v0.02`, CC-BY-4.0, torchaudio auto-download, ~2.4 GB) | 84,843 train / 11,005 test (official lists), **35-class** variant pinned | The binding question names it; v2 + 35-class pinned in writing (review 1 §4.7 pin 4) |
| AU-2 | **AudioMNIST** (github soundata mirror, pinned release/commit, ~1 GB) | 30,000 clips, 10 classes; pinned speaker-disjoint 80/20 split (seed 0) | Cheap second audio slot so audio has ≥ 2 datasets; spoken digits = different label structure than SC keywords |
| TAB-1..3 | **3 cheap-end tabular sets from T-JEPA's benchmark list (arXiv:2410.05016), restricted to the ≤ 0.5 A100-h class** (candidates: Adult, Helena, Jannis, California-Housing-class sets via OpenML, pinned by OpenML dataset ID + 80/20 split seed 0) | each ≤ ~100k rows | The ≤ 0.5 A100-h restriction is **load-bearing** (review 1 §2: mid-range T-JEPA sets at 5× conversion = 10 h/cell = instant death); exact 3 IDs fixed at gate 3 from pilot timing |
| Anchor | **CIFAR-100** (torchvision, 170 MB) — *outside the grid* | 50k/10k | Ties our μ implementation to the theory's validated home regime (2610.02344 ran ViT-S/4 on CIFAR); if link 1 fails *here*, our code is wrong, not the theory |

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** the TAB row's "restricted to
> the ≤ 0.5 A100-h class" cannot be met as written. T-JEPA's own Table 11 (arXiv:2410.05016)
> puts every candidate classification set above 0.5 A100-h: Adult 0.84, Helena 1.03,
> Jannis 1.27. The restriction is therefore **replaced by the pilot-timing rule already in
> this row**: the exact 3 IDs are fixed at gate 3 from pilot timing, choosing only among
> tabular rows whose μ prediction was filed at gate 1 (`docs/architecture/03-data.md`
> §1b). The rationale (review 1 §2: mid-range sets would be "instant death") still holds
> and is now checked by measurement rather than by a class label. The budget risk this
> creates for P5 is stated under §6 row 10. Record: `docs/architecture/07-mu-estimator.md`
> §8 item 10.

**Why these and not more:** every published train/test count above is re-verified at
download time and recorded in the pre-registration (dataset conventions are one of the four
documented fragility channels — review 1 §4.7). UCR/UEA defaults splits are used as-is; no
split re-rolling. Alternates (pre-listed, used only if a pilot measurement or download
fails): StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian (UCR);
SpokenArabicDigits (UEA); SC-v2 12-class view (audio, weaker — flagged as same-source);
next-cheapest T-JEPA sets (tabular).

**Storage/IO:** everything but SC and AudioMNIST lives in RAM (31 GB); spectrograms are
precomputed once to disk (float16) so epochs are GPU-bound, not IO-bound.

---

## 2. Tokenizers and masks (inputs to the frozen μ pipeline — gate 1 artifacts)

μ's data-side term is computed from the token correlation spectrum **under the chosen
tokenizer and mask distribution**, so these are part of the predictor being tested and must
be frozen first (change 2). One pinned recipe per domain, deliberately boring — mask-design
science is explicitly out of scope (that is gap 6/9's paper, not this one):

| Domain | Tokenizer | Mask distribution (pinned) |
|---|---|---|
| Time series | Non-overlapping patches: len-500 → patch 16 (31 tok); len-96 → patch 8 (12 tok); PenDigits: per-channel patches + channel embedding | Contiguous-span masking, ratio 0.5, mean span 4 tokens |
| Audio | 32×32 log-mel spectrogram (32 mel bins × 32 frames per 1 s clip), patch 4 → 64 tokens — the **pilot-fixed ≤ 32×32-equivalent tokenization** the question mandates (review 1 §2: 64×64 would cost 17–21 h/cell and kill the plan) | Time×freq block masks, ratio 0.5, 4×4-token blocks |
| Tabular | One token per feature (FT-Transformer-style numerical/categorical embedding) | Random feature-subset masking, ratio 0.5 (T-JEPA semantics, 2410.05016) |
| Anchor (CIFAR-100) | 32×32 RGB, patch 4 → 64 tokens | I-JEPA-style multi-block (2301.08243 defaults at our scale) |

> **Gloss (gate-1 checkpoint, 2026-11-18, executor reading — for user confirmation at G1):** "mean span 4
> tokens" in the time-series row is honoured as the **geometric parameter p = 1/4**, whose
> nominal mean 1/p is 4.
> - `docs/architecture/01-model.md` §3.2 draws the span length ℓ ~ Geometric(1/4)
>   truncated to [1, 8]. "Truncated" means conditioned: P(ℓ = k) ∝ (3/4)^(k−1)·(1/4) for
>   k = 1…8, and the sampler redraws while ℓ > 8.
> - The realized mean is therefore ≈ 3.11, not 4. That is the mean after truncation,
>   before overlap rejection and the trim of the final span.
> - This is the controller's ruling on the ambiguity Task 5 flagged. It is an executor
>   reading and **not** a user ruling, so the user confirms it at the G1 checklist.
> - If the user wants the realized mean to be 4, p or the truncation must change before
>   the freeze. Every time-series row's mask, and hence its μ, would then change.
> - Record: `docs/architecture/01-model.md` §3.2 and Flag 19; ledger entry 4.

> **Gloss (G1 confirmation, 2026-11-18, user decision):** the user **confirmed** the
> time-series span reading of the gloss above at the G1 checklist. "Mean span 4 tokens" is
> honoured as the geometric parameter p = 1/4 (nominal mean 4), the span length is
> ℓ ~ Geometric(1/4) conditioned to [1, 8], and the realized mean is ≈ 3.11. p and the
> truncation stay as written and are frozen at gate 1.
> - Record: `docs/architecture/01-model.md` §3.2 and Flag 19; `docs/architecture/99-redteam-report.md`
>   §6.4 line 47 (item 4); ledger entry 5.

> **Gloss (G1 confirmation, 2026-11-18, qualifier to the gloss above):** the "realized mean
> ≈ 3.11" in the span gloss and in its confirmation is the mean of the conditioned
> distribution. The spans actually placed differ further, because overlap rejection and the
> trim of the final span change them (`docs/architecture/01-model.md` §3.2). The confirmed
> rule is the distribution, ℓ ~ Geometric(1/4) conditioned to [1, 8], not the number 3.11.

> **Gloss (clarification, 2026-11-18, executor; correcting the label of the gloss above):**
> the gloss above is headed "G1 confirmation", but it is **not** a user decision. It was
> written by the executor (docs agent) at the controller's direction. The user confirmed
> only the rule, ℓ ~ Geometric(1/4) conditioned to [1, 8], with p = 1/4 and the realized
> mean ≈ 3.11 (the gloss before it). This clarifies what the user confirmed. It does not
> change it. The user's confirmation covers p and the truncation, and it says nothing
> about the overlap rejection or the trim of the final span, whose effect on the placed
> spans is described in `docs/architecture/01-model.md` §3.2. The earlier glosses are left
> as written.

**μ computation:** transcribed from the Drive-vs-Decay released code (`jose-melo/
drive-vs-decay`, slice 04), adapted only for our tokenizers; per-cell data-side spectra ×
predictor-side term; **primary aggregation = unstable-mode count**; pre-listed secondaries
(max μ, fraction μ > 1) reported but never promoted. The whole pipeline is code-hashed and
timestamped at gate 1 — before any GPU run.

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "transcribed from the
> Drive-vs-Decay released code" reads as **"specified from the paper's equations
> (arXiv:2610.02344); released code used as a test oracle"**. The released image estimator
> differs from the paper's validated eigenvector-paired form (Eq. 51), and `image/` is
> CC BY-NC 4.0, so it is executed as an oracle on an exact fixture and never copied
> (`docs/architecture/07-mu-estimator.md` D14, §6; §8 item 6).

---

## 3. Model configs (fit to the measured VRAM numbers)

Three **backbone families** = three complete pinned recipes (encoder + embedding dim +
predictor proportions). Why recipes and not bare encoders: μ's predictor-side term sees the
predictor parametrization; practitioners adopt whole recipes; and 2609.31680's
backbone-dependence was reported at recipe resolution. All predictors stay in the theory's
parametrization class (narrow transformer predictors, I-JEPA-style) so the predictor-side μ
term is well-defined.

| Family | Encoder | Params | Predictor (narrow ViT-style) | Params | Why in the grid |
|---|---|---|---|---|---|
| B1 Transformer | ViT-Tiny-class: dim 192, depth 12, heads 3 | ~5.4 M | depth 6, dim 96 | ~0.71 M | **The measured reference config** (constraints.md: 1,390 img/s, 1.12 GiB @ b256) — every wall-clock estimate anchors here |
| B2 Conv/TCN | 4-stage conv (2D for spectrograms/images, 1D TCN for TS, 1D conv-over-feature-tokens for tabular), width 128 | ~4 M | depth 3, dim 128 | ~0.64 M | The family 2609.31680-style studies report *opposite-sign* benefit for; convolutional inductive bias |
| B3 Mixer/MLP | all-MLP token mixer, dim 256, depth 8 | ~5 M | depth 2, dim 256 | ~1.73 M | Attention-free extreme; widest predictor-side μ spread across families |

*Red-team correction (2026-11-09): predictor parameter counts recomputed exactly from the
pinned depth/dim (MLP ratio 4, biases, input/output projections, mask query, positional
table); the original ~1.3 / ~0.9 / ~1.1 M figures did not match their own depth/dim
arithmetic. **Depth/dim are binding; counts follow.** Derivation:
`docs/architecture/01-model.md` §4 + §8; adjudication: `docs/architecture/99-redteam-report.md`.*

**Training objective (fixed across the grid):** EMA-teacher masked-latent JEPA
(I-JEPA-class), EB-JEPA reference stack (2602.03604). Why EMA and not SIGReg: μ is derived
in the EMA/predictor regime — testing the theory outside its objective class would confound
the external-validity question. One objective, held fixed, is also 2609.31680's design.
AdamW, AMP bf16, batch 256, cosine LR; checkpoint/resume every 10 min (constraints.md:
assume crashes).

**VRAM accounting (against 3.3 GiB usable):** measured 1.12 GiB (b256, supervised ViT-Tiny).
JEPA adds the EMA copy (+~11–22 MB weights, *no* grads/optimizer) and the predictor
(+~1 M params trained) → projected peak **≤ ~2.3 GiB at b256** for the largest (B1, 64-token)
cells; the review's independent check agrees ("VRAM: no issue… 2.18 GiB measured peak;
all transplant backbones smaller"). TS/tabular cells use ≤ 54 tokens (Jannis; every other
TS/tabular slot ≤ 32 — red-team correction 2026-11-09, the original "≤ 32" overlooked
Jannis' 54 features) → still below the 64-token reference envelope. Fallback
at any OOM: b128 (halves activations; throughput cost ~10–20%). No gradient checkpointing
needed at these sizes.

---

## 4. Arms, endpoints, mediator logging

**Arm P (pretrain):** JEPA-pretrain the encoder unsupervised on the slot's train split →
freeze → linear probe. **3 seeds.**
**Arm S (scratch):** same encoder trained supervised from scratch. **5 seeds** (change 4 —
scratch arms are the noisier denominator of every benefit estimate and are cheap).
**Arm R (floor control):** random-init encoder + frozen probe (near-free; contextualizes
Arm P against "any features at all," cf. 2610.32067's random-init controls).

**Matching rules (all pre-registered, review 1 §4.7):**
- **Stopping:** plateau-based (validation metric, patience pinned) **primary**;
  fixed-horizon re-read as sensitivity analysis. Why: 2609.25541's fixed horizon *masked*
  the negative result — the stopping rule is itself part of the measurement.
- **Compute matching:** Arm S's compute is *capped* at Arm P's total (pretrain + probe);
  both arms may plateau earlier. Why: otherwise benefit confounds with budget.
- **Tuning parity:** each arm gets the identical budget — a 3-point LR sweep on seed 0,
  winner reused for all seeds. Why: 2003.08505 — undertuned baselines manufacture gaps,
  and μ would get credit for predicting an artifact.

  > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of
  > the same day. The sweep may be cut, **at gate 3 only**, to the 2 points {3e-4, 1e-3}
  > of the pinned grid {3e-4, 1e-3, 3e-3}.
  > - *When.* Either the measured 3-point sweep estimate exceeds 25 GPU-h
  >   (`docs/architecture/05-experiments.md` §5.3, pre-registered earlier), or the
  >   degradation rule reaches its second step (§6 budget gloss).
  > - *Parity is unchanged.* The cut applies identically to every cell and both arms, and
  >   each arm still gets the identical budget, now 2 truncated runs. The winner is still
  >   reused for all seeds.
  > - Record: `docs/architecture/07-mu-estimator.md` §8 item 13;
  >   `docs/architecture/02-training.md` §4.2.

  > **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of
  > 2026-11-18. The 2-point grid {3e-4, 1e-3} is user-approved as the last step of the
  > degradation order: SpeechCommands first, then one tabular slot, then this sweep cut.
  > "Its second step" in the gloss above now means that last step. It is taken only if
  > no SpeechCommands variant passes the gate-3 budget test with one tabular slot
  > dropped. That test needs (i) the training matrix ≤ 180 h and (ii) the all-in
  > projection ≤ 240 h. The sweeps are not matrix rows, so the cut can only help (ii).
  > Record: `docs/architecture/05-experiments.md` G3.

**Primary endpoint:** frozen linear probe (+BN in the probe head — 2304.03456, 2407.12210)
at a **fixed, pre-registered layer** (final encoder block output, mean-pooled over tokens),
3 probe seeds. A probe fit is cheap: a published CIFAR-10/100 protocol (500 epochs of linear classification on frozen ResNet-18 features) reports under one minute on one GPU (2501.18452, App. B.3), and ours run on CPU (04 §2). *[Wording corrected 2026-11-30 after a full-text check: the source gives no figure "at our scale".]* Why fixed:
validation-selected probe layers reverse readings (2610.32067).
**Secondary endpoints:** kNN (k ∈ {10, 20, 200}, cosine — no tunable training, 2407.12210);
attentive-probe delta reported once per domain (linear probes understate patch-local models
— 2506.10178).
**Benefit:** Δ = acc(P) − acc(S); **effect size d = Δ / pooled seed SD** is the grid
quantity (review 1 §4.3: raw accuracy deltas are incommensurable across domains; effect
sizes are what within-domain ranks and the variance decomposition consume).

**Mediator logging (every pretraining run, change 3):** cached-embedding SVDs on a fixed
2,048-sample probe set every ¼ epoch for the first 5 epochs, then every 5 epochs: effective
rank (RankMe, 2210.02885) **and** centred variant — two-sided, because rank can *rise*
under degradation (2610.09647); realized unstable-mode count; final-checkpoint
retrieval-bits-vs-chance audit (2608.20516 — probe+rank can both read healthy on an empty
representation; this is the cheap gate that catches it). The **one-epoch diagnostic** for
H5 is the epoch-1 rank slope — read from these same logs, zero extra GPU cost.

---

## 5. Baselines run at our scale (named)

| Baseline | What it is | Cost |
|---|---|---|
| Matched scratch training (Arm S) | The benefit comparator itself, 5 seeds, plateau/compute/tuning-matched | in matrix |
| Random-init probe floor (Arm R) | Untrained-encoder frozen probe | ~0 (probe only) |
| Dataset size n | trivial μ-competitor (H5) | CPU |
| Spectral-decay slope | slope of token-correlation eigenspectrum — "it's just the spectrum" control | CPU |
| Intrinsic dimension | MST estimator on raw token embeddings (2606.03338; most reliable label-free family per 2608.23182) | CPU |
| Side-ablated μ | data-side-only and predictor-side-only μ (which factor works?) | CPU |
| One-epoch diagnostic | epoch-1 rank-trajectory slope from mediator logs | 0 extra |

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** the spectral-decay slope's
> "token-correlation eigenspectrum" is computed from the eigenvalues of the **centred, not
> standardized, covariance** of the same flattened raw-token subsample μ uses (field
> `lam_centred`). The μ data side itself stays uncentred, per the paper's E[xxᵀ] (Eq. 2).
> Centring removes the mean's rank-one term, which would otherwise dominate λ₁ for raw
> pixels. Not standardizing keeps the coordinates weighted as μ's data side weights them.
> This is a ruling against the literal word "correlation"
> (`docs/architecture/07-mu-estimator.md` D2, §8 item 9).

**Not rerun, quoted only (constraints.md rule):** published-scale I-JEPA/LeJEPA/V-JEPA
numbers (2301.08243, 2511.08544, …) — comparisons to them appear only as framing, clearly
labeled as 1000× our compute.

---

## 6. The run matrix

Throughput planning numbers are derived from the measured anchor (1,390 img/s supervised
ViT-Tiny @ 32×32/64 tokens; JEPA ÷ 2.5 ≈ 560 img/s) **with a further 20–25% thermal
discount** for multi-hour runs (constraints.md: short benches hide throttling) → plan at
**~470 img/s JEPA / ~1,100 img/s supervised** for 64-token cells; ≤ 32-token cells scale
≈ 2× faster. B2/B3 are assumed B1-cost (they are smaller; conservative). **Every per-cell
number below is replaced by a measured one at the week-one pilot (gate 2) and the grid is
re-budgeted ≤ 180 h (change 1) before any grid run starts.**

| # | Phase | Runs | Config | Epochs (cap, plateau may stop earlier) | Est. wall-clock/run | Seeds | GPU-h |
|---|---|---|---|---|---|---|---|
| 0 | P0 μ-freeze + pre-registration | 0 | full μ pipeline on all 24 cells + controls, CPU only; code hash + timestamp | — | — | — | **0** |
| 1 | P1 pilot: per-slot timing | 8 | 1 backbone (B1) × 1 run per dataset slot, short (≤ 30 ep) | 30 | ~0.75 h avg | 1 | 6.0 |
| 2 | P1 pilot: μ-boundary smoke test | 2 | CIFAR-100, B1, two configs pinned to straddle the published μ boundary (mask-ratio knob) | 75 | ~1.7 h | 1 | 3.4 |
| 3 | P1 pilot: thermal re-bench | — | 1 h sustained-load re-run of `tools/bench_gpu.py` | — | — | — | 1.0 |
| 4 | P2 TS pretrain (Arm P) | 27 | 3 backbones × 3 TS slots | 300 | ~0.35 h | 3 | 9.5 |
| 5 | P2 TS scratch (Arm S) | 45 | same cells, supervised | compute-capped | ~0.10 h | 5 | 4.5 |
| 6 | P3 AudioMNIST pretrain | 9 | 3 backbones × AU-2 | 100 | ~1.2 h | 3 | 11.0 |
| 7 | P3 AudioMNIST scratch | 15 | same | compute-capped | ~0.30 h | 5 | 4.5 |
| 8 | P4 SpeechCommands pretrain | 9 | 3 backbones × AU-1 @ 32×32 | 80 (pilot-fixed) | ~3.7 h | 3 | 33.0 |
| 9 | P4 SpeechCommands scratch | 15 | same | compute-capped | ~0.80 h | 5 | 12.0 |
| 10 | P5 tabular pretrain | 27 | 3 backbones × 3 TAB slots (≤ 0.5 A100-h class ⇒ ≤ ~1.6 3050-h at 5× conversion) | pilot-fixed | ~1.6 h | 3 | 43.0 |
| 11 | P5 tabular scratch | 45 | same | compute-capped | ~0.25 h | 5 | 11.0 |
| 12 | P6 anchor cell | 6 | CIFAR-100, B1 + B3 | 200 | ~5.0 h | 3 | 30.0 |
| 13 | P7 eval: probes, kNN, attentive delta, retrieval audits, Arm R floors | ~250 fits | all cells, frozen features | — | ~1–2 min | 3 probe seeds | 5.0 |
| 14 | Mediator-logging overhead | — | SVD snapshots inside all training runs (~3%) | — | — | — | 3.0 |
| | **TOTAL (planned)** | **~208 runs** | | | | | **≈ 177 h** |

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** row 2: the two smoke configs
> vary the **predictor init scale** (the paper's Eq. 9 / Mechanism 1), not the mask-ratio
> knob.
> - *Why.* At our D6 init (std 0.02), mask ratio provably cannot reach |U| = 0 on any data
>   (`docs/architecture/07-mu-estimator.md` D13), so it cannot straddle the theory's
>   boundary.
> - *The pair.* `-mulo` and `-muhi` are selected at P0 from a pre-listed init-gain grid:
>   gains 1 to 500, std 0.02 to 10.0, upstream's own tabular phase-grid scales. `-mulo` is
>   the closest setting with |U| = 0 and `-muhi` the closest with |U| > 0 (07 D13).
> - *What else changes.* Nothing. The 24-cell grid and the anchor keep std 0.02, and the
>   2 runs × 75 epochs and 3.4 GPU-h are unchanged.
> - *"The published μ boundary"* means the paper's tabular phase boundary (its Fig. 4,
>   μ = 1) plus this pair. There is no published CIFAR boundary.
> - *Caveat.* The predictor re-equilibrates during training (paper App. I.8:
>   λ_max(W_pᵀW_p) → 0.80–1.10 from inits spanning 500×), so collapse is not guaranteed
>   even at |U| = 0.
> - The 7 mask-ratio settings stay in the μ pool as report-only rows. Record: 07 §8
>   items 1 and 7.

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** row 10: "≤ 0.5 A100-h class ⇒
> ≤ ~1.6 3050-h" does not hold for any candidate (see the §1 gloss: Table 11 gives 0.84 /
> 1.03 / 1.27 A100-h). The slots are fixed at gate 3 from pilot timing instead.
> - *P5 budget risk.* Scaling this row linearly by Table 11's mean (1.05 against 0.5
>   A100-h) gives ≈ 90 GPU-h instead of 43, which is +47 h and a planned total of
>   ≈ 224 h. If row 11's compute-capped scratch runs scale the same way, it adds +12 h,
>   for ≈ 236 h.
> - Both are above the 180 h re-budget target, but within the 240 h working cap and the
>   300 GPU-h budget.
> - This is an extrapolation, not a measurement. The gate-3 pilot replaces it, and the
>   pilot-budget trigger (decision-memo §5 trigger 2) decides.
> - Record: `docs/architecture/07-mu-estimator.md` §8 item 10.

**Budget verdict:** 177 h planned ≤ 180 h (decision-memo re-budget) ≤ **240 h working cap**,
leaving a **63 h reserve** for failed runs, re-runs, and the held-out confirmation option in
§9 — honoring constraints.md's ≥ 20% margin. Longest single run ≈ 5 h (anchor) ≪ 96 h cap.
Seeds: 3 on every pretrained arm, 5 on every scratch arm, 3 probe seeds on every fit —
nothing reported below 3 seeds.

*Red-team addition (2026-11-09) — reserve-funded items, named:* two costs mandated by §4
but absent from the matrix rows are charged to the 63 h reserve, not the 177 h plan:
(a) the equal-tuning **LR sweeps** (3 points × seed 0 × both arms × all cells, truncated
at 25% of the arm's budget) ≈ **15–20 GPU-h**, re-estimated at gate 3 — full-length sweeps
were never the intent (they would add ~50–70 h and buy nothing: LR failures express early);
(b) the seed-0 **fixed-horizon sensitivity continuations** past the plateau ≈ **5–8 GPU-h**.
Both leave ≥ ~35 h of true reserve for failures and §9's held-out option. Operational specs:
`docs/architecture/02-training.md` §1.6/§4.2, `05-experiments.md` §5.3.

> **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** second checkpoint, user ruling of the same
> day, and a correction of the row 10 gloss above.
> - *Correction.* The row 10 gloss says the 224 h / 236 h extrapolation is "within the
>   240 h working cap". That holds for the matrix rows only. The two reserve-funded items
>   in the paragraph above, LR sweeps 15–20 h and continuations 5–8 h, come out of the
>   same 240 h. The headroom is then 16 h (224 h) or 4 h (236 h) before them, and the
>   committed spend is ≈ 244–252 h or 256–264 h. Both are **over** the 240 h cap that
>   holds constraints.md's ≥ 20% margin, though under the 300 h budget. At those rates the
>   gate-3 test "≤ 180 h" fails as planned, and the pilot-budget trigger would fire.
> - *The degradation rule (user ruling).* If the gate-3 pilot projects **total spend**
>   above 180 h, the grid is degraded in a pre-registered, outcome-blind order:
>   1. first drop to **2 tabular slots**, still ≥ 2 datasets per domain. The dropped slot
>      is the tabular slot with the highest pilot-projected cost, ties to the slug first
>      in byte order;
>   2. then cut the LR sweep to **{3e-4, 1e-3}** for every cell and both arms (§4 gloss);
>   3. if neither brings the total to ≤ 180 h, the pilot-budget trigger fires
>      (decision-memo §5 trigger 2).
>
>   The SC rule (A → B → C, `docs/architecture/03-data.md` §6) is applied inside each
>   step. Every input is pilot timing; no μ value or outcome enters.
> - *Executor pinning, inside the ruling.* "Total spend" is read as the matrix rows
>   **plus** the two reserve-funded items above. That matches the ruling's words and
>   decision-memo §4.3's "≥ 60 h true reserve". The SC nesting and the slot-cost
>   definition are executor pins too. All three are marked for the user's confirmation
>   (`docs/architecture/07-mu-estimator.md` Flag 30).
> - *The budget with the rule applied* (planning arithmetic; the pilot replaces it). Each
>   entry is the all-in projection, with the reserve items at their planning values:
>
>   | Rates | Rule's choice | Projected total spend |
>   |---|---|---|
>   | planning (row 10 = 43 h) | 3 tabular slots kept, SC-B (or SC-C at the top of the reserve range) | 174.4–182.4 h at SC-B, 163.2–171.2 h at SC-C |
>   | Table 11 for row 10 (≈ 90 h) | drop Jannis (the costliest at 1.27 A100-h), SC-C | 170.1–178.1 h |
>   | Table 11 for rows 10 and 11 | drop Jannis, SC-C, plus the 2-point sweep at the top of the range | 176.5–184.5 h without the sweep cut, 171.5–177.8 h with it |
>
>   Even the original 177 h plan is 197–205 h all-in at SC-A. The full 9-row table is in
>   `docs/architecture/05-experiments.md` G3.
> - Record: `docs/architecture/07-mu-estimator.md` §8 item 13; ledger entry 2.

> **Gloss (gate-1 checkpoint, 2026-11-18, user-approved):** the user's decisions of 2026-11-18. This
> **supersedes** the 2026-11-09 gloss above in three places: its reading of "total spend",
> its "executor pinning" bullet and its budget table. Its correction bullet (the 240 h
> headroom) stands.
> - *The user's words* (2026-11-09) were: "If the gate-3 pilot projects over 180 h, drop
>   to 2 tabular slots first (still ≥ 2 datasets per domain), then cut LR-sweep breadth."
>   The gloss above put "total spend" in bold and said its reading "matches the ruling's
>   words". It did not. "Total spend" was a paraphrase in the executor's brief. The
>   all-in reading came from the checkpoint question, which had framed the overspend
>   all-in.
> - *The budget test* (decided 2026-11-18). Gate 3 passes iff **both** hold:
>   - (i) the projected **training matrix**, rows 1–14 of the table above, is ≤ 180 h.
>     This is the decision memo's ≤ ~180 h re-budget, on the quantity this table has
>     always summed;
>   - (ii) the **all-in** projection, the matrix plus the reserve-funded LR sweeps and
>     fixed-horizon continuations, is ≤ 240 h, the working cap that keeps constraints.md's
>     ≥ 20% margin on the 300 h budget.
> - *The degradation order* (decided 2026-11-18). The steps are walked in order until
>   both tests hold:
>   1. SpeechCommands shrinks first, by the A → B → C subsample rule
>      (`docs/architecture/03-data.md` §6);
>   2. then one tabular slot is dropped, still ≥ 2 datasets per domain, and the A → B → C
>      search runs again;
>   3. then the LR sweep is cut to {3e-4, 1e-3} (§4 glosses), and the search runs again.
>
>   If nothing passes both tests, the pilot-budget trigger fires (decision-memo §5
>   trigger 2). Every input is pilot timing. Which tabular slot is dropped (the highest
>   pilot-projected cost, ties to the slug first in byte order) is the executor's pin,
>   accepted by the controller, not a user ruling.
> - *The budget with the decided rule applied* (planning arithmetic; the pilot replaces
>   it).
>   - The matrix is a single number. The all-in figure is a range because the reserve
>     items are planning ranges: its low end uses sweeps 15 h + continuations 5 h, and
>     its high end 20 h + 8 h.
>   - A 2-point sweep is 2/3 of the sweep cost.
>   - At gate 3 the pilot projects one value. In all three cases below the choice is the
>     same at both ends of the range.
>
>   | Rates | Rule's choice | (i) matrix ≤ 180 h | (ii) all-in ≤ 240 h |
>   |---|---|---|---|
>   | planning (row 10 = 43 h) | as designed: 3 tabular slots, full SpeechCommands, 3-point sweep | 176.9 h ✓ | 196.9–204.9 h ✓ |
>   | T-JEPA Table 11 for row 10 (≈ 90 h) | drop Jannis (the costliest, 1.27 A100-h), SpeechCommands at 50% (SC-B), 3-point sweep | 161.3 h ✓ (183.8 h with full SC ✗) | 181.3–189.3 h ✓ |
>   | Table 11 for rows 10 and 11 | drop Jannis, SC-B, 3-point sweep | 167.7 h ✓ (190.2 h with full SC ✗) | 187.7–195.7 h ✓ |
>
>   The full 9-combination table, with both tests for each, is in
>   `docs/architecture/05-experiments.md` G3. It supersedes the table above, which
>   tested the all-in figure against 180 h.
> - Record: `docs/architecture/07-mu-estimator.md` §8 item 13 and Flag 30; ledger
>   entry 3.

**Why this phase order (cheapest decisive first):**
- **P0 before everything** — zero GPU, decisive twice over: it is the falsifiable-prediction
  filing *and* the pipeline trigger test (if the unstable-mode count is degenerate across
  the grid — all-zero/all-saturated under every pre-listed secondary — we switch to the
  fallback having spent ~nothing).

  > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** the trigger reads as
  > follows.
  > - A primary cell is "saturated" iff its `frac_unstable` (the fraction of pairs with
  >   μ > 1, a pre-listed secondary) is ≥ 0.99 on the 64-draw mean.
  > - A cell is "zero" iff its unstable-mode count is 0.
  > - The trigger fires iff all 24 primary cells are saturated, or all 24 are zero.
  > - The strict reading (every pair unstable in every draw, under every secondary) could
  >   never fire, because max μ has no saturated state.
  > - A report-only I.8 readout, μ with each W_p rescaled to s_max = 1, is filed and never
  >   enters the trigger.
  >
  > Record: `docs/architecture/07-mu-estimator.md` D9, §8 item 2.
- **P1 before the grid** — the review found two silent hardware assumptions worth > 100 h of
  swing (SC tokenization; tabular slot class); 10 h of pilot retires both and re-derives
  every number on this GPU. The smoke test (#2) checks link 1 in the theory's home regime
  with our code: if our μ implementation can't reproduce the published boundary on CIFAR,
  every later reading would be uninterpretable — better to learn that for 3.4 h.

  > **Gloss (gate-1 checkpoint, 2026-11-09, user-approved):** "the published boundary on
  > CIFAR" reads as **the paper's tabular phase boundary (Fig. 4) plus the
  > `docs/architecture/07-mu-estimator.md` D13 smoke pair**. The paper publishes its
  > boundary on tabular data and calls the init-time quantity null on images (App. K). The
  > smoke test checks that our code's |U| = 0 / |U| > 0 init-gain pair moves training in
  > the theory's direction, with the I.8 caveat in the row-2 gloss (07 §8 item 7).
- **P2 (TS) is the first decisive grid block** — ~14 h buys the first complete within-domain
  rank + sign test, in the domain that directly engages 2609.31680.
- **P3 → P4 (audio)** completes a second domain cheaply (AudioMNIST first — 4× cheaper than
  SC), so a two-domain interim analysis exists before the two most expensive blocks.
- **P5 (tabular)** last of the transplant domains: it is the noise-limited-risk domain
  (decision memo residual risk 1) — if it proves sign-unresolvable, the two-domain core is
  already banked.
- **P6 (anchor)** last: it is reporting/tie-in, not go/no-go (the smoke test already carried
  the go/no-go weight in week one).

**Week-one gates (decision memo §4.3, in order):** (1) μ pipeline frozen + timestamped;
(2) per-slot pilot measured; (3) grid composition fixed in the pre-registration from pilot
numbers; (4) commit-time scoop re-sweep (re-run review 1's q1–q8; watch for 2610.02344
revisions/follow-ups — still v1 as of this session's live check). Only then does grid
training start. Switch triggers (scoop / pilot-budget / pipeline) and the fallback are as
in decision-memo §5.

---

## 7. Metrics and eval protocol (standard protocols + their slice-07 failure modes)

| Instrument | Standard source | Known failure mode (slice 07) | Our mitigation |
|---|---|---|---|
| Frozen linear probe + BN | 2304.03456, 2407.12210 | hyperparameter-sensitive; layer selection reverses readings (2610.32067); understates patch-local models (2506.10178) | BN pinned in head; layer + LR protocol frozen in prereg; attentive-probe delta reported |
| kNN (10/20/200, cosine) | 2407.12210 | ranking-valid, absolute-numbers-invalid | used for ranks only, secondary |
| Effective rank (RankMe) | 2210.02885 | one-sided monitors misrank — rank can *rise* under degradation (2610.09647); probe+rank jointly insufficient (2608.20516) | centred + uncentred, two-sided; mediator variable only, never an endpoint |
| Retrieval-bits-vs-chance | 2608.20516 | — (it *is* the audit) | run on every final checkpoint; degenerate cells flagged, not silently kept |
| Intrinsic dimension (MST) | 2606.03338, 2608.23182 | dataset-type-dependent reliability | control variable in H5 only |
| Plateau stopping | 2609.25541 | fixed horizons mask negatives | plateau primary, fixed-horizon sensitivity |

Protocol-fragility note: the literature's catastrophic 84%→8% collapse came from
undocumented *planning* conventions (2608.10145); this design has no planning arm, and the
four surviving fragility channels (stopping rule, probe/layer, endpoint type, dataset
conventions) are each pinned above — review 1 judged the pinned design "*less* fragile than
the field's norm."

---

## 8. Statistical plan

- **Reporting:** every cell = mean ± SD over seeds (3 pretrain × 5 scratch × 3 probe seeds);
  no seed is ever dropped (constraints.md; a cherry-picked seed is worth ~1 SD, 2109.08203).
- **What counts as an effect:** a cell's benefit is **sign-resolvable** iff its 95% cluster
  bootstrap CI (resampling seeds within arm) excludes 0 — with SE(Δ) ≈ √(σ²ₚ/3 + σ²ₛ/5) ≈
  0.9–1.5 pts at per-seed σ of 1–2 pts and test n ≥ 1000, this is why the power fixes
  (big test sets, 5 scratch seeds) exist (review 1 §4.1).
- **Primary outcomes (H1, H2):** within-domain Spearman between unstable-mode count and d
  (per domain: n = 9/6/9 cells), pooled by a pre-registered hierarchical estimate
  (cell-weighted mean of domain ρ's with cluster-bootstrap CI over datasets-within-domain);
  within-domain **balanced** sign accuracy over resolvable cells. Exact thresholds and
  falsifiers live in `research-question.md` §4 and are frozen at gate 1.
- **Secondary:** global Spearman (with the ≥ 0.7 gate, demoted) + a disattenuated companion
  (observed ρ ÷ √R̂, reliability R̂ estimated from split-seed benefit estimates) — so a
  noise-attenuated true ρ ≈ 0.8 cannot masquerade as a theory failure.
- **H3:** two-way random-effects decomposition of the d grid (backbone main + dataset main +
  interaction; seed replicates as the error stratum — the 2103.03098 variance-accounting
  pattern instantiated for JEPA), variance shares with bootstrap CIs.
- **H5:** paired bootstrap on pooled within-domain ρ, μ vs each control; one-sided 90% CIs.
- **Multiplicity:** H1+H2 are the confirmatory family (both must be stated pass/fail);
  H3–H5 first-class but labeled secondary; everything else exploratory and marked so.
- **Budget-conditional honesty:** all curves reported at the compute actually spent
  (1909.03004 discipline); no extrapolated "with more epochs this would…" claims.

---

## 9. Outcome decision tree

```mermaid
flowchart TD
    accTitle: Outcome decision tree for the mu pre-flight gauge study
    accDescr: The tree branches on the three mediator links and the hypothesis outcomes, mapping every result, including nulls and mixed outcomes, to a specific paper framing and next action.

    start["Grid + mediator logs complete"] --> l1{"L1: does μ rank realized\nearly collapse off-domain?"}
    l1 -- "no (in ≥1 domain)" --> scope["Theory-scoping null:\n'where Drive-vs-Decay breaks'\n+ benefit grid as artifact\n(anchor cell proves our code is sound)"]
    l1 -- "yes" --> l2{"L2: does realized collapse\ntrajectory rank benefit?"}
    l2 -- "no" --> mech["Mechanism-level null:\nearly stability ≠ benefit bottleneck —\neliminates the lead candidate for\n2609.31680's puzzle"]
    l2 -- "yes" --> h12{"H1+H2: within-domain\nrank + balanced sign pass?"}
    h12 -- "yes" --> h5{"H5: μ beats the\n1-epoch diagnostic?"}
    h12 -- "mixed (e.g. tabular\nunresolvable)" --> mixed["Scoped-validity map +\nvariance-decomposition reading;\ntabular contributes to sign/mediator only"]
    h5 -- "yes" --> win["Full positive: external validity +\nzero-GPU gauge corollary.\nOptional: spend ≤10h reserve on a\npre-registered 2-dataset held-out confirmation"]
    h5 -- "no" --> demote["Honest demotion: 'collapse diagnostics\npredict benefit' — mediator chain is\nthe headline, gauge dropped"]
    h12 -.-> h3{"H3: interaction-dominated grid?"}
    h3 -- "yes" --> structural["Theory-native negative:\nfactorized μ structurally insufficient\nfor the backbone puzzle"]

    classDef pos fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef null fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    classDef mid fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    class win pos
    class scope,mech,structural null
    class mixed,demote,h12,h5,h3,l1,l2,start mid
```

Plus the standing non-scientific branches: **scoop trigger / pilot-budget trigger /
pipeline trigger** → switch to the fallback (`jepa-scaling-down-phase-diagram` in review 3's
repaired form) per decision-memo §5; the anchor-cell infrastructure (JEPA loop, SVD
instrumentation, probe/kNN eval) carries over at ~no loss.

---

## 10. Risk register (abbreviated; mitigations already in the matrix)

| Risk | Likelihood | Mitigation |
|---|---|---|
| Thermal throttling > 25% on multi-hour runs | medium | discount already applied; P1 #3 re-bench; 63 h reserve |
| SC at 32×32 underpowers audio benefit spread | medium | AudioMNIST second slot; pilot may subsample SC (pre-listed option) instead of re-tokenizing |
| Tabular sign-unresolvable (~1 pt spreads, 2609.25541) | medium-high | tolerated by design — domain feeds sign/mediator analyses; disclosed as decision-memo residual risk 1 |
| μ degenerate on pilot data | low | pipeline trigger → fallback at ~zero sunk GPU cost |
| Download/format breakage on a slot | low | pre-listed alternates per domain (§1), swap logged in prereg |
| Scoop during the 3–4 week run window | low-moderate | gate-1 timestamp = insurance; gate-4 + weekly re-sweeps (review 1 q1–q8) |

---

## 11. Deliverables checklist (what the paper ships)

1. Pre-registration document (frozen thresholds + μ-pipeline hash + timestamp) — week one.
2. The 24-cell benefit grid with all seeds, both arms, floors, and mediator logs (CSV/JSON,
   local tracking per constraints.md).
3. μ values + all control predictors per cell, with the H1–H5 scorecard.
4. The variance decomposition and mediator-chain analysis.
5. Code: μ pipeline, training/eval harness, exact dataset manifests (versions, hashes,
   splits) — everything needed for a $0-API, single-GPU reproduction.

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** three
> clarifications of budget and operations text, none of which changes a design choice.
> 1. *Line 204, "checkpoint/resume every 10 min".* Read as "at the first epoch boundary at
>    least 10 min after the previous checkpoint", per `docs/architecture/99-redteam-report.md`
>    §2.3 row 19 (06 §6.3, 02 §8).
> 2. *Row 13 (line 332), "~250 fits … 5.0".* The row is 2,664 linear fits plus 216
>    attentive fits (04 §2–§3). Its GPU-h is ≈ 2.6–4.6: extraction ≈ 1 h, attentive
>    1.5–3.5 h, retrieval ≈ 0.05 h, and linear/kNN on CPU, 0 GPU-h. This is an estimate,
>    and G3 projects it.
> 3. *Reserve item (a) (line 376), "≈ 15–20 GPU-h".* The LR sweeps cost ≈ 29–48 GPU-h at
>    planning rates by 02 §4.2's formula, and the 25 h rule makes the sweep 2-point
>    (≈ 29–32 h). Item (b)'s continuation cost waits for the user's budget answer (Q7).
> Record: closure register A60, A61 and A62(a).

> **Gloss (G1 checklist, 2026-11-18, executor reading — for user confirmation at G1):** on
> "Fallback at any OOM: b128" (line 214). Read as a *micro*-batch of 128 inside the binding
> effective batch of 256 (gradient accumulation; `docs/architecture/02-training.md` §1.2),
> with LR and schedule unchanged. A literal batch of 128 would change the binding batch and
> the anchor's filed 256-sample mask draw. Record: closure register A21.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q7):** three readings of budget text.
> 1. *Row 10 (line 329), "pilot-fixed … ~1.6 h".* The tabular epoch cap is a rule:
>    floor(1.6 GPU-h ÷ the mean, over the three backbone families, of the dataset's measured
>    full-protocol epoch time, validation included). All families of a dataset get the same
>    epoch count. A cap below 50 epochs makes the slot infeasible, and the TAB ID rule then
>    swaps it. This is the row's own "~1.6 h" per run, turned into a rule, and the row's
>    43.0 h holds in every case. (`02-training.md` §1.2.)
> 2. *Reserve item (b) (line 379), the fixed-horizon continuations.* Rows are projected at
>    the epoch cap, so seed 0's run to H_fix = cap is already in the row, and the
>    continuations add 0 GPU-h. (The 5–8 GPU-h in the paragraph above is superseded.)
> 3. *The projection.* The gate-3 projection counts Arm P at its epoch cap, test (ii) counts
>    every GPU-h spent including reserve spent before G3, and validation runs as written
>    (every epoch, full validation split, no subset). The closure register's estimate
>    puts the plan at about 175 h matrix and 202 h all-in with SpeechCommands at 50%. That
>    is an estimate, and G3 decides from measured rates.

> **Gloss (pre-freeze closure, 2026-11-18, user decision — Q4):** **tuning parity, lines 234–236 ("a 3-point LR sweep on seed 0, winner reused
> for all seeds").** The sweep's selection metric is the same *kind* of number for both
> arms. Arm P picks the LR by validation linear-probe top-1 at the truncation checkpoint
> (probe seed 0, ties to the lower LR), and Arm S by its validation top-1. A collapsed
> encoder can reach a low JEPA loss, so selecting by JEPA loss could pick a collapsed run
> in exactly the cells where μ predicts collapse. Every endpoint reads the online encoder,
> and the EMA teacher is stored alongside. The plateau-stop metric is unchanged.
> (`02-training.md` §4.2.)

> **Gloss (pre-freeze closure, 2026-11-18, executor reading — for user confirmation at G1):** two notes.
> 1. *Row 10 and the thermal discount.* The tabular time-cap (the gloss on row 10 above)
>    divides 1.6 GPU-h by the **projected** epoch time G3 uses, measured ÷ D, so row 10
>    projects to ≈ 1.6 h × slots at any D (controller ruling R-b).
> 2. *Lines 273 and 527 (the retrieval audit).* "Final-checkpoint" and "run on every final
>    checkpoint" are read as the **primary (plateau) checkpoint**, and "bits vs chance" as
>    MRR against a permutation null (`04-evaluation.md` §3.4). Record: closure register A43.

> **Gloss (pre-freeze closure, 2026-11-18, correction and three readings, for user confirmation at G1):**
> 1. *The row-10 note's unit.* The note above says row 10 projects to "≈ 1.6 h × slots".
>    The unit is "≈ 1.6 h **per run** (× the slot's runs)". Its words "controller ruling
>    R-b" mean the **executor reading** R-b, as the header of that gloss says.
> 2. *"63 h reserve" (lines 369, 375, 604).* Read as: the reserve is 240 h − the all-in
>    projection (≈ 38 h at the central estimate, closure register §4; an estimate).
> 3. *"Switch to the fallback" (line 594).* The triggers fire automatically, but the switch
>    is the user's ruling (decision-memo §5 gloss; closure Q8).

> **Gloss (pre-freeze closure, 2026-11-18, correction to the A62a gloss above):** the A62a gloss above
> says the LR sweeps cost "≈ 29–48 GPU-h at planning rates". Its lower end is the 2-point
> figure and its upper end is the 3-point one, so the range mixes two grids. The figures are:
> the 3-point sweep is ≈ 43–48 GPU-h at planning rates (Arm S using 80% to 100% of cap_S) by
> `02-training.md` §4.2's own formula, which is above `05-experiments.md` §5.3's 25 h rule,
> so that rule selects the **2-point** grid, at ≈ 29–32 GPU-h at L0-A (≈ 26.7 h at the L0-B
> choice). The sweep enters test (ii) only. All of these are estimates, from the closure
> register §4 and 05's current sweep text, and gate 3 replaces them with measured values.
> The gloss above is left as written.
