# 01 — Model Architecture Spec: Backbones, JEPA Wrapper, μ Pipeline, VRAM

**Role:** architecture spec (implementation stage) · **Date:** 2026-11-09
**Binding inputs:** `research/question/experiment-design.md` (source of truth for datasets,
arms, budgets, endpoints), `research/question/research-question.md` (H1–H5),
`research/question/decision-memo.md` §4 (the eight folded-in changes),
`research/constraints.md` (source of truth for hardware numbers).
**Companion:** `docs/architecture/02-training.md` (both arms, schedules, checkpointing).
**Citation discipline:** every arXiv ID here already appears in `research/` files; nothing
is cited from memory.
**Consistency rule honored:** where this doc believes a binding input contains an error, it
does **not** silently diverge — see `## Flags for red-team` at the end.

This document is written to be implemented by a future session that has read nothing but
the binding inputs above. Every numbered choice is a **pin**: it goes into the gate-1
pre-registration freeze (μ-pipeline-relevant pins) or the gate-3 freeze (grid/analysis
pins) exactly as written here, unless red-team overturns it first.

---

## 0. How to read this document

The study trains 24 cells (3 backbone families × 8 datasets) in two matched arms and asks
whether a CPU-computed number — the unstable-mode count derived from μ = γ/σ of
Drive-vs-Decay (arXiv:2610.02344) — predicts where pretraining beats scratch. That puts
four components in scope here:

1. **Domain tokenizers** (§2) — the family-agnostic token interface. These are *part of
   the predictor being tested*: μ's data-side term is a function of the token statistics
   under the tokenizer and mask, so they freeze at gate 1, before any GPU run.
2. **Mask distributions** (§3) — same status: frozen μ-pipeline inputs.
3. **The three backbone families and the JEPA wrapper** (§4–§5) — the GPU-side models.
   The *predictor parametrization* inside each recipe is also a μ-pipeline input (the
   predictor-side term), so predictor dims/depths freeze at gate 1 too.
4. **The μ pipeline as a software component** (§6) — CPU-only, deterministic, code-hashed.

§7 does the VRAM arithmetic per config against the measured **3.3 GiB usable** budget
(`research/constraints.md`).

A convention used throughout: **[PIN:G1]** marks a value frozen at week-one gate 1 (μ
pipeline freeze — anything μ can see), **[PIN:G3]** marks a value frozen at gate 3 (grid
composition / analysis parameters, after the pilot). The distinction matters because gate
1 happens before any GPU run and gate 3 after the ~10 h pilot; nothing marked G1 may be
touched by pilot results.

---

## 1. Design principles (why the architecture looks like this)

**One token interface for everything.** μ's factorization test (H3) requires a clean
split: a *data-side* term that depends only on (dataset, tokenizer, mask) — identical for
all three families in a grid row — and a *predictor-side* term that depends only on the
recipe. If each backbone tokenized the data its own way, the data-side term would become
family-dependent and the factorization test would be unfalsifiable by construction. So the
tokenizer produces **raw, un-learned token vectors** (patch values, standardized), shared
by all families; each family then applies its own learned linear embedding. μ's data-side
spectrum is computed on the raw tokens, never on learned embeddings.

**Backbone family = whole recipe.** Per the research question §3, a family is encoder
architecture + embedding dim + predictor proportions — the unit a practitioner adopts, and
the resolution at which 2609.31680 reports its backbone-dependence puzzle. We never mix a
B1 encoder with a B2 predictor; side-ablated μ variants (§6.5), not architectural
recombination, tell us which side of μ does the work.

**One objective, held fixed.** EMA-teacher masked-latent JEPA (I-JEPA-class, 2301.08243),
implemented against the EB-JEPA reference stack (2602.03604). μ is derived in the
EMA/predictor regime; testing it under SIGReg-style training (2511.08544) would confound
the external-validity question (scope limit 2 of the research question).

**Deliberately boring everywhere the theory doesn't look.** Mask-design science is
explicitly out of scope (experiment-design §2). Tokenizers are non-overlapping patches,
masks are the simplest pinned distribution per domain, positional embeddings are learned
everywhere. Every exotic choice we avoid is one fewer knob a reviewer can accuse of being
tuned to make μ look good — the forking-paths critique (review 1 §4.4) that the gate-1
freeze exists to kill.

---

## 2. Domain tokenizers (family-agnostic, [PIN:G1])

### 2.1 Why tokenizers come first

Everything downstream — the mask, μ's data-side spectrum, every encoder's input layer,
the predictor's target positions — is defined on the token grid. A token here is a
**raw vector of input values** (not an embedding): for a length-500 series with patch 16,
token *t* is simply the 16 standardized samples in window *t*. The μ pipeline consumes
exactly these vectors; the training stack embeds them. One implementation of the
tokenizer is shared by both paths and covered by the gate-1 code hash (§6.6), so there is
no way for the μ computation and the training runs to quietly see different data.

### 2.2 Per-domain spec

The patch sizes and token counts below are binding from experiment-design §2; the
remainder rules, standardizations, and the PenDigits patch length are pinned here (two of
them are under-specified upstream — see Flags 2 and 3).

| Domain | Input | Tokenization | Tokens T | Raw dim D_raw | Standardization |
|---|---|---|---|---|---|
| TS: FordA | univariate, len 500 | **center-crop to 496** [PIN:G1], non-overlapping patch 16 | 31 | 16 | per-series, per-channel z-norm (UCR convention — `03-data.md` §3.1, canonical) |
| TS: ElectricDevices | univariate, len 96 | patch 8 | 12 | 8 | same |
| TS: PenDigits | 2 channels × len 8 | **per-channel patch length 1** [PIN:G1]; token index = 8·c + t; learned channel embedding added at the (family-side) embedding layer | 16 | 1 | per-series, per-channel z-norm |
| Audio: SpeechCommands v2 (35-class), AudioMNIST | waveform | resample 16 kHz mono, pad/crop to 1.0 s; log-mel per `03-data.md` §3.2 (canonical): n_fft 1024, win 1024 (Hann), hop 512, center=True, 32 mel bins (f_min 0 Hz, f_max 8 kHz), power 2.0, log(mel + 1e-6); → 32 mels × 32 frames; patch 4×4 on the spectrogram | 64 (8×8 grid) | 16 | per-mel-bin z-score, train-split stats, frozen |
| Tabular (3 slots, OpenML IDs fixed at gate 3) | F features | one token per feature (FT-Transformer-style slot structure, per T-JEPA semantics 2410.05016); numerical → standardized scalar; categorical → stored as integer codes (`03-data.md` §3.3), expanded by the tokenizer to **one-hot raw tokens**, cardinality capped at 16 with rare levels (and eval-time unseen categories) pooled into one bucket [PIN:G1] | F (≤ ~64) | 1 (num) / ≤16 (cat) | per-feature z-score (numerical), train stats |
| Anchor: CIFAR-100 | 32×32 RGB | patch 4×4×3 | 64 (8×8 grid) | 48 | per-channel mean/std, train stats |

Why these specific low-level audio numbers: hop 512 with center=True gives exactly
n_frames = 1 + ⌊16000/512⌋ = 32 frames per 1.0 s clip under torchaudio's convention,
which lands the pilot-fixed "≤ 32×32-equivalent" tokenization the binding question
mandates; 32 mel bins is the matching frequency resolution. (Red-team note: an earlier
draft of this row pinned win 400 / hop 500 / f_min 50 Hz, which contradicts `03-data.md`
§3.2 and yields 33 frames under center=True; `03-data.md`'s parametrization is canonical
and is what the table above now states.) The result is deliberately the same
8×8×(patch 4) token geometry as the CIFAR anchor, so the audio cells reuse the measured
VRAM/throughput envelope of the reference config (constraints.md) with no new unknowns.

Why precomputed and cached: spectrograms are computed once to disk in float16
(experiment-design §1), and dataset standardization statistics are computed once from the
train split, written into the dataset manifest, and hashed. Train/test counts are
re-verified at download time and recorded (experiment-design §1's fragility rule).

### 2.3 What the tokenizer does NOT include

No learned parameters, no augmentation, no family-specific logic. The learned pieces —
linear embedding to family width, positional embeddings, channel embeddings, mask
vectors — all live in §4/§5 on the family side, because μ's data-side term must not see
them.

---

## 3. Mask distributions (frozen μ-pipeline inputs, [PIN:G1])

### 3.1 Why masks are pinned this hard

μ's drive term γ measures the predictable structure a mask leaves across the
visible/masked boundary; change the mask and you change μ. The mask distribution is
therefore *part of the instrument under test*, and the exact sampling algorithm — not a
prose description — must be identical in three places: the μ pipeline's Monte-Carlo
estimates, Arm P's training loop, and the pretrain-validation loss. One module
(`src/jepa_mu/data/masks.py`), imported by all three, covered by the gate-1 hash; the training harness
verifies the hash at startup and refuses to run on mismatch (02-training §7).

### 3.2 Per-domain algorithms

All ratios 0.5 and shape parameters are binding from experiment-design §2; the concrete
sampling algorithms are pinned here.

**Time series — contiguous spans, ratio 0.5, mean span 4.**
With T tokens, target masked count M = round(0.5·T) (FordA 16, ElectricDevices 6,
PenDigits 8). Repeat: draw span length ℓ ~ Geometric(p = 1/4) truncated to [1, 8]
(mean ≈ 4), draw a start position uniformly in the valid range, reject on overlap with
already-placed spans; stop when the masked count reaches M, trimming the final span to
hit exactly M. For PenDigits, spans are drawn over the 8 **timesteps** and applied to
**both channels simultaneously** (M = 8 tokens = 4 masked timesteps × 2 channels) —
time-aligned cross-channel masking, canonical per `03-data.md` §3.1: masking one
channel's timestep while the co-located other channel stays visible would let the model
copy the visible channel instead of learning temporal structure. Why spans and not
i.i.d. tokens: with patch tokens, i.i.d. masking leaves
every masked token adjacent to a visible one and the task degenerates to interpolation —
the span structure is what makes the TS cells informative about γ at all.

**Audio — time×frequency blocks, ratio 0.5, 4×4-token blocks.**
On the 8×8 token grid, draw two non-overlapping 4×4 blocks (top-left corners uniform on
the 5×5 valid grid; rejection-sample overlap). 2 × 16 = 32 tokens = exactly ratio 0.5,
every draw. Why exact: a deterministic masked count removes one source of per-batch loss
variance for free and makes the μ-side Monte Carlo cheaper to converge.

**Tabular — random feature subset, ratio 0.5.**
Uniformly choose exactly round(0.5·F) feature tokens (T-JEPA semantics, 2410.05016).

**Anchor (CIFAR-100) — I-JEPA multi-block (2301.08243 defaults at 8×8 scale).**
4 target blocks, each a rectangle covering 0.15–0.2 of the grid (10–13 tokens on 64),
aspect ratio in [0.75, 1.5]; context block at scale 0.85–1.0 minus the union of targets.
The exact constants are transcribed from the EB-JEPA reference implementation
(2602.03604) at implementation time and frozen at gate 1; this doc pins the structure,
not from-memory constants. Why the anchor keeps the home-regime mask while the grid uses
simpler ones: the anchor cell's entire job is to tie our μ implementation to the regime
where 2610.02344 validated it — it must look like the theory's home turf, not like our
transplants.

---

## 4. The three backbone families

### 4.1 Why these three, and what "family" fixes

B1 is the measured reference config — every wall-clock and VRAM number in
constraints.md anchors to it. B2 is the convolutional family because 2609.31680-style
studies report opposite-sign benefit for conv backbones — the backbone-dependence puzzle
this study exists to probe. B3 is the attention-free extreme and carries the widest
predictor-side μ spread (experiment-design §3). Each family fixes: the embedding layer
shape, the trunk, the output dim (= probe feature dim), and the predictor proportions.
All predictors are narrow ViT-style transformers — the parametrization class μ's
predictor-side term is defined for; making B2/B3's predictors convolutional would move
them outside the theory and silently break the predictor-side estimator.

### 4.2 Shared input stage (per family, per domain)

Every family consumes the tokenizer output identically:

```
raw tokens (T × D_raw)
  → Linear(D_raw → d_fam)                 # per-domain weights (D_raw varies)
  → + learned positional embedding (T × d_fam)
  → + learned channel embedding (PenDigits only; 2 × d_fam)
  → [B2/B3 only] masked positions replaced by a learned mask vector (d_fam)
  → trunk
```

Why learned positional embeddings everywhere: one mechanism across 1D, 2D, and set-like
(tabular) token geometries; for tabular, the positional embedding *is* the column
identity embedding, so no special case. Why the mask vector lives here and not in the
tokenizer: it is a learned, family-side parameter; μ must not see it.

### 4.3 Context-interface rule (important, read before the tables)

- **B1 (ViT)** processes **visible tokens only** in the context encoder — the canonical
  I-JEPA interface (2301.08243): masked tokens are dropped from the sequence, and the
  predictor re-inserts learned mask queries at target positions. This also means B1's
  context forward costs ~50% of a full forward.
- **B2 (conv) and B3 (mixer)** cannot drop tokens — convolution needs its lattice and the
  mixer's token-mixing MLP has a fixed input length. They run the **full-length sequence
  with masked positions replaced by the learned mask vector** (§4.2).

This is an architecturally forced asymmetry: "backbone family" in this study therefore
includes the masking interface, an acknowledged extension of scope limit 6
(backbone-vs-predictor entanglement). It does not contaminate the benefit comparison —
compute matching is within-cell (Arm P vs Arm S of the *same* family) — but it is part of
what "family" means when H3 attributes variance to backbone main effects. Flag 4.

### 4.4 B1 — Transformer (ViT-Tiny-class) [PIN:G1 for predictor dims; trunk dims fixed too]

Exactly the benchmarked `tools/bench_gpu.py` trunk, so all measured numbers transfer.

| Component | Spec |
|---|---|
| Trunk | pre-norm ViT: dim 192, depth 12, heads 3, MLP ratio 4, GELU, LayerNorm, biases on, no dropout, no CLS token |
| Readout | final-block output, mean-pooled over tokens (the pre-registered fixed probe layer) |
| Trunk params | **5,338,752** (12 × 444,864 + final LN 384); + embedding stage ≤ 0.03 M per domain → ≈ 5.4 M total, matching the measured 5.4 M |
| Predictor | pre-norm ViT: dim 96, depth 6, heads 3, MLP ratio 4; input proj 192→96, output proj 96→192, learned mask query (96), learned predictor positional embedding (T × 96) |
| Predictor params | **≈ 0.71 M** (6 × 111,840 + projections + extras) — see Flag 1: experiment-design §3 says "~1.3 M", which does not match depth 6 / dim 96 arithmetic |

### 4.5 B2 — Conv/TCN family

**Interpretation pin:** B2 convolves over the **embedded token grid**, not over raw
input. Why: (a) all families then consume the identical tokenizer output and the mask is
the identical token-level operation; (b) μ's data-side statistics describe exactly the
grid the encoder sees; (c) VRAM stays trivially inside the measured envelope (§7).
Experiment-design's "2D for spectrograms/images" admits a raw-input reading too — Flag 11.

| Component | Spec |
|---|---|
| Trunk | width 128 constant; **4 stages × 3 residual blocks**, each block = [GroupNorm(8) → GELU → Conv → GroupNorm(8) → GELU → Conv] + identity skip; 24 convs total |
| Conv kernels | 2D variant (audio 8×8 grid, anchor): 3×3, padding 1. 1D variant (TS): kernel 9, "same" padding, TCN-style dilation per stage = 1, 2, 4, 8. 1D tabular variant: kernel 9 over feature tokens in **dataset-manifest column order** [PIN:G1] (Flag 10), dilation 1, 1, 2, 2 (feature counts are small) |
| Why kernel 9 in 1D | 9 taps = the same per-conv parameter count as a 3×3 2D kernel (128·128·9), so the 1D and 2D variants of B2 have near-identical capacity — otherwise per-domain param counts would silently diverge within one family |
| Why GroupNorm, not BatchNorm | batch-size-independent (the pinned b128 OOM fallback would otherwise change normalization statistics mid-study) and no running-stats state to checkpoint |
| Readout | final feature map, mean-pooled over the token lattice (dim 128) |
| Trunk params | 24 × 147,584 + norms ≈ **3.55 M**; + embedding ≤ 0.02 M (design's "~4 M" nominal) |
| Predictor | ViT-style: dim 128, depth 3, heads 4, MLP ratio 4; projections 128↔128; mask query + positional |
| Predictor params | **≈ 0.64 M** (design table "~0.9 M" — Flag 1) |

### 4.6 B3 — Mixer/MLP family

| Component | Spec |
|---|---|
| Trunk | MLP-Mixer-style: dim 256, depth 8; per block: LN → token-mixing MLP (T → 128 → T, GELU) → LN → channel MLP (256 → 1024 → 256, GELU), residual around each |
| Token-mix hidden | fixed 128 for every domain [PIN:G1] — a single constant rather than a function of T, so the recipe is one pinned object across the grid (T varies 12–64) |
| Readout | final-block output, mean-pooled (dim 256) |
| Trunk params | T = 64: 8 × 543,168 + final LN ≈ **4.35 M**; T = 12: ≈ 4.24 M (token-mix params scale with T; channel MLPs dominate) |
| Predictor | ViT-style: dim 256, depth 2, heads 8, MLP ratio 4; projections 256↔256; mask query + positional |
| Predictor params | **≈ 1.73 M** (design table "~1.1 M" — Flag 1) |

### 4.7 Arm-S variant and probe head (shared across families)

Arm S (from-scratch supervised, 02-training §2) uses the identical embedding + trunk with
a linear head `Linear(d_fam → n_classes)` on the mean-pooled readout — the same feature
the probe reads, so trunk shapes and the probe layer are bit-identical across arms.

---

## 5. The JEPA wrapper

### 5.1 Data flow, one training step

```mermaid
flowchart LR
    accTitle: JEPA wrapper data flow and the shared frozen modules
    accDescr: The tokenizer and mask module are shared between the CPU mu pipeline and GPU training. In training, visible tokens go through the online context encoder, the full sequence goes through the EMA target encoder, the predictor regresses masked-position latents, and the loss is MSE against layer-normalized teacher targets.

    subgraph FROZEN["gate-1 frozen, code-hashed modules"]
        tok["data/tokenizers.py<br/>raw tokens (T × D_raw)"]
        msk["data/masks.py<br/>mask draw m"]
    end

    subgraph GPU["GPU training step (02-training)"]
        ctx["context encoder f_θ<br/>B1: visible tokens only<br/>B2/B3: mask-filled full sequence"]
        tgt["target encoder f_θ̄ (EMA, no grad)<br/>full unmasked sequence"]
        prd["predictor g_φ (narrow ViT)<br/>inputs: visible features + mask queries"]
        loss["L = MSE at masked positions<br/>targets = LayerNorm(teacher latents)"]
    end

    subgraph CPU["μ pipeline (CPU, §6)"]
        mu["γ̂, σ̂ estimators (transcribed)<br/>→ μ_i, unstable-mode count"]
    end

    tok --> ctx
    tok --> tgt
    msk --> ctx
    msk --> prd
    tok --> mu
    msk --> mu
    ctx --> prd
    tgt --> loss
    prd --> loss
```

### 5.2 Component spec

**Context encoder f_θ (online, trained).** The family trunk per §4, with the
context-interface rule of §4.3.

**Target encoder f_θ̄ (EMA, frozen per step).** Same architecture; weights are an
exponential moving average of the online weights (schedule in 02-training §1.4 — the EMA
rate is a μ knob per 2610.02344 and is therefore itself [PIN:G1]). Always sees the
**full, unmasked** token sequence; runs under `no_grad` in fp32 master weights (§7 for
memory). Targets are its final-block token latents at masked positions.

**Target normalization.** Teacher latents are LayerNorm-ed per token (no affine) before
the loss. Why: it removes the trivial "shrink the target scale" direction and stabilizes
the loss scale across domains; it is the I-JEPA-class convention in the EB-JEPA stack
(2602.03604), from which the exact form is transcribed at implementation time.

**Predictor g_φ.** Narrow ViT per family (§4). Input sequence = (projected) features at
visible positions + [mask query + predictor positional embedding of the target position]
at each masked position; full self-attention over the concatenation; output projection
back to d_fam; loss read only at masked positions. This is the uniform predictor
interface for all three families — for B2/B3, trunk outputs at masked (filled) positions
are **discarded**, and fresh mask queries are used, so the predictor never gets to copy
the trunk's own guess.

**Loss.** Mean squared error between predictor outputs and normalized teacher latents,
averaged over masked tokens, then over the batch. Pre-registered as the only pretraining
loss; no auxiliary regularizers (no VICReg/SIGReg terms — scope limit 2).

### 5.3 What is shared vs per-domain vs per-family

| Piece | Shared | Per-domain | Per-family |
|---|---|---|---|
| Tokenizer, standardization | — | ✔ (frozen, §2) | — |
| Mask distribution | — | ✔ (frozen, §3) | — |
| Wrapper logic, EMA mechanics, loss, target LN | ✔ (one implementation) | — | — |
| Embedding layer (Linear D_raw → d_fam, pos/channel emb, mask vector) | — | shapes | weights/width |
| Trunk | — | 1D/2D variant selection (B2); T (B3 token-mix) | ✔ |
| Predictor dims/depth | — | T (positional table length) | ✔ [PIN:G1] |
| Probe layer definition (final block, mean-pool) | ✔ | — | feature dim |

Why this split is worth writing down: it is the implementation-level mirror of H3. The
data-side μ term may only depend on the first two rows; the predictor-side term only on
the last three. If an implementation detail leaks across this line (e.g., a tokenizer
that normalizes per-family), the factorization test stops being a test.

---

## 6. The μ pipeline as a component (CPU-only, frozen at gate 1)

### 6.1 What it is and is not

A pure, deterministic CPU program that maps
`(dataset manifest, tokenizer config, mask config, recipe config, seed)` to
`(per-mode μ list, unstable-mode count, secondaries, side-ablated variants)` for each of
the 24 grid cells plus the anchor. It is the falsifiable-prediction generator: its
outputs, its code hash, and a timestamp are filed at gate 1 **before any GPU run**. It is
*not* a reimplementation from memory of 2610.02344's math: the γ and σ estimators are
**transcribed from the released Drive-vs-Decay code** (`jose-melo/drive-vs-decay`,
literature slice 04), per experiment-design §2, with our adaptation strictly limited to
input adapters for our tokenizers. This document pins the interfaces, the transcription
discipline, and the determinism contract — the numerical core arrives by transcription,
and its correctness gate is the anchor smoke test (P1 #2: reproduce the published CIFAR
phase boundary with our code; if that fails, every later reading is uninterpretable).

### 6.2 Inputs

| Input | Source | Notes |
|---|---|---|
| Token data matrix: N × T × D_raw | tokenizer (§2) on the **train split only** | N = min(train_n, 20,000) samples, drawn uniformly with `rng(0)`, index list hashed [PIN:G1] — canonical values per `03-data.md` §5.1; float64 |
| Mask sampler | `masks.py` (§3) — the same module training imports | Monte-Carlo draws: **1,024 mask draws** with dedicated generator `rng(12345)` [PIN:G1] — per `03-data.md` §5.1 |
| Recipe config | §4 predictor parametrization (dims, depth, heads, projections) + EMA schedule parameters (02-training §1.4) | the predictor-side inputs |
| Seeds | fixed integers in the frozen config | three dedicated, explicitly-passed PCG64 generators: data subsample `rng(0)`, mask draws `rng(12345)`, predictor-init ensemble `rng(0)`-seeded sequence — no global RNG state anywhere |

### 6.3 Estimators (as the experiment design fixes them)

- **Data-side term.** From the token correlation spectrum under the chosen tokenizer and
  mask distribution: the transcribed estimator consumes (i) the token covariance/
  correlation statistics of the raw token matrix and (ii) visible↔masked cross-statistics
  averaged over the 1,024 Monte-Carlo mask draws, and returns per-mode drive-side (γ̂ᵢ) and
  decay-side (σ̂ᵢ) data components. This is CPU linear algebra on at-most
  (T·D_raw)-dimensional spectra — seconds per cell.
- **Predictor-side term.** Computed from the pinned predictor parametrization **at
  initialization** — no training, no gradients. Where the released code evaluates
  init-dependent quantities by sampling initializations, we pin an ensemble of **64 init
  draws** [PIN:G1], seeded, and use the ensemble mean; where it uses closed-form init
  statistics, we transcribe the closed form.
- **Composition.** μᵢ = γ̂ᵢ / σ̂ᵢ per mode, with the factorized data-side × predictor-side
  structure of 2610.02344 preserved exactly as released — the factorization is a *claim
  under test* (H3), so our code must not re-derive or "fix" it.

**Transcription discipline [PIN:G1]:** the numerical core is copied into
`src/jepa_mu/mu/` (the transcribed core: `spectrum.py`, `predictor_side.py` — layout per
`06-engineering.md` §2.1), each file with a header recording the upstream repo, commit
hash, and file paths;
every deviation lives in named adapter functions (`adapt_timeseries`, `adapt_tabular`,
…) so a reviewer can diff core-vs-upstream mechanically. No constant in the core may be
edited.

### 6.4 Outputs (per cell, canonical JSON)

| Field | Definition | Role |
|---|---|---|
| `mu_modes` | full sorted list of μᵢ | provenance; allows recomputation of all aggregates |
| `unstable_count` | #{i : μᵢ > 1}, strict inequality | **primary statistic** (binding) |
| `unstable_count_eps` | counts at thresholds 1 ± 1e-6 | numerical-insensitivity audit |
| `mu_max`, `frac_unstable` | max μᵢ; fraction μᵢ > 1 | pre-listed secondaries, reported, never promoted |
| `data_side_only`, `pred_side_only` | side-ablated unstable counts: one factor replaced by its grid-wide geometric mean | H5 controls (experiment-design §5) |
| `degeneracy_report` | distribution of `unstable_count` across all 24 cells, flags all-zero / all-saturated under every pre-listed aggregation | feeds the decision-memo §5 **pipeline trigger** at gate 1 |

### 6.5 Side ablations and trivial baselines

The μ pipeline also emits, per cell, the H5 competitor values that are spectrum-derived —
spectral-decay slope (slope of the log token-correlation eigenspectrum) and intrinsic
dimension (MST estimator, 2606.03338; chosen as the most reliable label-free family per
2608.23182) — so that every CPU-side predictor in H5 shares the same frozen inputs, hash,
and timestamp. Dataset size n is read from the manifest. (The one-epoch diagnostic is
GPU-side and comes from mediator logs, 02-training §6.)

### 6.6 Determinism contract (what "code-hashed" must mean)

The point of the hash is that anyone — including a hostile reviewer — can re-run the
pipeline later and get **bit-identical** outputs on the same machine. Requirements, all
[PIN:G1]:

1. **No GPU, float64 throughout.** `torch` is not imported by the μ core; numpy/scipy
   only.
2. **Single-threaded numerics.** `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` set inside the
   entrypoint (not left to the environment): multi-threaded BLAS reductions reorder
   floating-point sums.
3. **Explicit RNGs only.** The named, fixed-seed `numpy.random.Generator(PCG64)`
   instances of §6.2 (subsample `rng(0)`, masks `rng(12345)`, init ensemble), each
   threaded through explicitly; no global seeding, no `random` module.
4. **Deterministic iteration.** Dataset files iterated in sorted path order; dict
   iteration only over sorted keys.
5. **Symmetric eigensolver.** `scipy.linalg.eigh` on explicitly symmetrized matrices
   (`(A + A.T)/2`); eigenvalues sorted; no iterative/randomized solvers.
6. **Canonical output.** JSON with sorted keys and `%.12g` float formatting; one file per
   cell plus a manifest.
7. **The hash manifest** covers: all source files under `src/jepa_mu/mu/` and the shared
   `src/jepa_mu/data/tokenizers.py`/`masks.py` (sorted, SHA-256 each, plus a top-level SHA-256), the
   frozen config files, the `uv.lock`-resolved versions of numpy/scipy/python, and the
   SHA-256 of every dataset manifest. The manifest plus all outputs are committed, and
   the gate-1 timestamp is the commit time plus an external timestamp (mechanism — e.g.,
   push to a public remote — is the engineering doc's call; the requirement here is only
   that it is free, keyless, and third-party-verifiable, per constraints.md tooling
   rules).
8. **Verification command.** `python -I -m jepa_mu.mu.verify` re-runs everything and diffs
   against committed outputs; CI-style exit code. The training harness runs the hash
   check (not the full re-run) at every run start and refuses on mismatch.

Why this much ceremony: the entire scoop-insurance and pre-registration story
(decision-memo change 2) rests on the claim "these predictions could not have been tuned
after seeing results." A pipeline that is only *approximately* reproducible leaves that
claim contestable for the price of a forum post.

---

## 7. VRAM arithmetic, step by step, against 3.3 GiB

### 7.1 Method: scale from the measured anchor, then add a safety factor

constraints.md gives two measured points for the exact B1 trunk (supervised, AMP bf16,
AdamW, 64 tokens, 32×32): **1.12 GiB peak at batch 256** and **2.18 GiB at batch 512**.
Two points let us split static from per-sample memory:

- Activation cost: (2.18 − 1.12) GiB per extra 256 samples → **A₀ = 1.06 GiB per 256
  samples** at the reference shape (64 tokens × 12 blocks × dim 192).
- Static cost (weights + grads + Adam states + allocator overhead at peak):
  1.12 − 1.06 = 0.06 GiB measured. Theory says fp32 params+grads+2 Adam states =
  16 B/param = 0.086 GiB for 5.4 M params; the measured peak evidently doesn't stack all
  of these simultaneously. We use the *larger* (theoretical) static number per component
  below — conservative.

Scaling rule for transformer-ish activations (attention's T² term is negligible at
T ≤ 64: for B1, B·heads·T² at b256 is ~6 MB):

> act(config) ≈ A₀ × (batch/256) × (T_processed/64) × (depth/12) × (dim/192)

Conv activations (B2) are computed from first principles instead, since the rule above is
calibrated on a ViT. Every total below then gets a **×1.3 safety factor** for allocator
fragmentation and transient autocast copies before comparison to the budget.

### 7.2 Worst-case cell per family (batch 256, T = 64 — the audio/anchor cells; every TS/tabular cell has T ≤ 54 and is strictly cheaper)

**B1, Arm P (JEPA):**

| Component | Arithmetic | GiB |
|---|---|---|
| Context encoder (visible only, T = 32) | 1.06 × (32/64) × (12/12) × (192/192) | 0.53 |
| Predictor (T = 64, depth 6, dim 96) | 1.06 × 1 × (6/12) × (96/192) | 0.27 |
| EMA teacher forward (`no_grad`: nothing retained; peak = per-block workspace + output latents 256×64×192 fp32 ≈ 12.6 MB) | bounded allowance | 0.10 |
| Static: encoder 5.4 M × 16 B + predictor 0.71 M × 16 B + EMA copy fp32 5.4 M × 4 B | 0.086 + 0.011 + 0.022 | 0.12 |
| Subtotal | | **1.02** |
| × 1.3 safety | | **1.33** |

**B3, Arm P** (mask-fill → full T through the trunk — the most expensive config in the grid):

| Component | Arithmetic | GiB |
|---|---|---|
| Trunk (T = 64, depth 8, dim 256; mixer block ≈ ViT block in stored activations: channel-MLP dominates, token-mix is smaller than attention) | 1.06 × 1 × (8/12) × (256/192) | 0.94 |
| Predictor (T = 64, depth 2, dim 256) | 1.06 × (2/12) × (256/192) | 0.24 |
| EMA forward allowance | | 0.10 |
| Static: 4.35 M × 16 B + 1.73 M × 16 B + EMA 4.35 M × 4 B | 0.070 + 0.028 + 0.017 | 0.12 |
| Subtotal | | **1.40** |
| × 1.3 safety | | **1.82** |

**B2, Arm P** (conv over the 8×8 token grid):

| Component | Arithmetic | GiB |
|---|---|---|
| Trunk: 24 convs; stored input per conv per sample = 64 tokens × 128 ch × 2 B = 16 KB; ×2 for norm/act saves | 24 × 16 KB × 2 × 256 / 2³⁰ | 0.19 |
| Predictor (T = 64, depth 3, dim 128) | 1.06 × (3/12) × (128/192) | 0.18 |
| EMA forward allowance | | 0.08 |
| Static: 3.55 M × 16 B + 0.64 M × 16 B + EMA 3.55 M × 4 B | 0.057 + 0.010 + 0.014 | 0.08 |
| Subtotal | | **0.53** |
| × 1.3 safety | | **0.69** |

**Arm S** (supervised, full T, no EMA, no predictor): B1 is the *measured* 1.12 GiB;
B3 scales to ≈ 0.94 + 0.07 static → ×1.3 ≈ **1.31 GiB**; B2 ≈ 0.19 + 0.06 → ×1.3 ≈
**0.33 GiB**.

### 7.3 Verdict and fallback

| Config (worst cell) | Projected peak (×1.3) | vs 3.3 GiB usable | vs design's own projection |
|---|---|---|---|
| B1 Arm P | 1.33 GiB | 2.0 GiB headroom | consistent with (well under) experiment-design §3's conservative "≤ ~2.3 GiB" |
| B2 Arm P | 0.69 GiB | 2.6 GiB headroom | ✔ |
| B3 Arm P | 1.82 GiB | 1.5 GiB headroom | largest config in the study |
| any Arm S | ≤ 1.31 GiB | ≥ 2.0 GiB headroom | B1 point is measured, not projected |

Every config clears the budget with ≥ 1.5 GiB of headroom; no gradient checkpointing
anywhere (matching experiment-design §3). **Fallback, pinned:** on any OOM, batch 128
with LR scaled by 0.5 (02-training §7), which halves every activation row above;
GroupNorm (§4.5) makes this normalization-safe. The fallback is logged in the run
manifest, never silently applied.

Why we show the arithmetic instead of just citing the review's "VRAM: no issue": the
review checked B1; B3's mask-fill full-sequence trunk is the actual worst case and nobody
had computed it. It still clears by 1.5 GiB — but now that is a shown number, not a vibe.

---

## 8. Parameter-count summary (exact, worst-case domain)

| Family | Trunk | Embedding stage (≤) | Predictor | Total (T = 64 cell) | Arm-S head (100 cls) |
|---|---|---|---|---|---|
| B1 | 5,338,752 | ~0.03 M | ~0.71 M | **≈ 6.08 M** | 19,300 |
| B2 | ~3.55 M | ~0.02 M | ~0.64 M | **≈ 4.21 M** | 12,900 |
| B3 | ~4.35 M | ~0.03 M | ~1.73 M | **≈ 6.11 M** | 25,700 |

All ≪ the 30 M constraints.md ceiling; JEPA's EMA copy adds parameters but no gradients
or optimizer state (constraints.md). Exact per-domain tables are generated by
`src/jepa_mu/models/param_report.py` at gate 1 and committed next to the μ outputs, so the frozen
recipe is auditable as numbers, not prose.

---

## Flags for red-team

**Resolved 2026-11-09 — every flag below is adjudicated in
`docs/architecture/99-redteam-report.md` (§Flag resolutions); body text above already
reflects the rulings.**

1. **Predictor param counts in experiment-design §3 do not match the stated depth/dim.**
   Computed exactly (MLP ratio 4, biases, projections): B1 ≈ 0.71 M (table says ~1.3 M),
   B2 ≈ 0.64 M (~0.9 M), B3 ≈ 1.73 M (~1.1 M). This doc treats **depth/dim as binding**
   and corrects the counts. If the param counts were meant to be binding instead, dims
   must change (e.g., B1 predictor dim 128 ⇒ ~1.25 M) — adjudicate before gate 1, since
   predictor parametrization is a μ input.
2. **PenDigits tokenization under-specified upstream.** "Per-channel patches + channel
   embedding" has no patch length. Pinned here: patch length 1 → 16 tokens of raw dim 1.
   Must enter the gate-1 freeze either way.
3. **FordA length 500 is not divisible by patch 16.** Experiment-design says "31 tok"
   with no remainder rule. Pinned here: center-crop to 496. Gate-1 item.
4. **Context-interface asymmetry.** B1 is visible-only (canonical I-JEPA); B2/B3 must
   mask-fill. "Family" therefore bundles the masking interface with the architecture —
   an extension of scope limit 6 that the paper should state. Confirm the framing.
5. **B2 interpreted as convolution over the embedded token grid, not raw input** (§4.5),
   so all families share one tokenizer/mask interface and μ's data-side term stays
   family-independent. Experiment-design's "2D for spectrograms/images" could be read as
   raw-spectrogram convolution — confirm this interpretation.
6. **B2's tabular variant convolves over an arbitrary feature order** (pinned to
   dataset-manifest column order). This is the design's stated choice
   ("1D conv-over-feature-tokens") but the inductive bias is dubious; worth one sentence
   in the paper's limitations.
7. **Mixer token-mix hidden (128) and B2 GroupNorm are pinned here without upstream
   guidance** — low-stakes, but they are μ-adjacent (recipe definition) and should be
   acknowledged as executor-pinned, not design-derived.
