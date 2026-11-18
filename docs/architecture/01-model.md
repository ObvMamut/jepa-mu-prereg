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
| TS: FordA | univariate, len 500 | **keep the first 496 samples, drop the trailing 4** [PIN:G1], non-overlapping patch 16 | 31 | 16 | per-series, per-channel z-norm (UCR convention — `03-data.md` §3.1, canonical) |
| TS: ElectricDevices | univariate, len 96 | patch 8 | 12 | 8 | same |
| TS: PenDigits | 2 channels × len 8 | **per-channel patch length 1** [PIN:G1]; token index = 8·c + t; learned channel embedding added at the (family-side) embedding layer | 16 | 1 | per-series, per-channel z-norm |
| TS: pool alternates (`03-data.md` §1b) | univariate or multichannel, length L (fixed per dataset by R4) | **Generic rule R3:** p = the largest of {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L); T = ⌊L/p⌋ tokens per channel; trailing remainder dropped; multichannel token index = T·c + t. StarLightCurves p 16 (64 tok), Wafer 8 (19), TwoPatterns 8 (16), Crop 2 (23), MelbournePedestrian 2 (12; NaN rule R4a first), SpokenArabicDigits 4 (23 per channel × 13 channels = 299; L = max train length, right zero-pad after z-norm, R4b) [PIN:G1] | T·C | p | same (z-norm over valid samples, then pad) |
| Audio: SpeechCommands v2 (35-class), AudioMNIST | waveform | resample 16 kHz mono, pad/crop to 1.0 s; log-mel per `03-data.md` §3.2 (canonical): n_fft 1024, win 1024 (Hann), hop 512, center=True, 32 mel bins (f_min 0 Hz, f_max 8 kHz), power 2.0, log(mel + 1e-6); → 32 mels × 32 frames; patch 4×4 on the stored spectrogram `(n, 32 mel, 32 frame)`; token index 8·i_mel + j_frame (row-major over the 8×8 grid, mel block first); inside a token, coordinate 4·a + b = x[:, 4·i + a, 4·j + b] (row-major in (mel, frame)) | 64 (8×8 grid) | 16 | per-mel-bin z-score, train-split stats, frozen |
| Tabular (3 slots, OpenML IDs fixed at gate 3) | F features | one token per feature (FT-Transformer-style slot structure, per T-JEPA semantics 2410.05016); numerical → standardized scalar; categorical → stored as integer codes (`03-data.md` §3.3), expanded by the tokenizer to **one-hot raw tokens**, width **min(n_levels_train, 15) + 1**: the 15 most frequent train levels keep their own slots (ties by code order), the last slot pools rare and eval-time unseen levels (`03-data.md` §1b.1 R6) [PIN:G1]. **Token order (controller ruling, 2026-11-18; Flag 18):** the numeric columns first, then the categorical columns, each in manifest order (`manifest["tabular"]["numeric_columns"]`, then `["categorical_columns"]`) | F (primaries ≤ 54; pool alternates Higgs 28, ALOI 128) | 1 (num) / ≤16 (cat) | per-feature z-score (numerical), train stats |
| Anchor: CIFAR-100 | 32×32 RGB | patch 4×4×3 on the stored channel-first array `(n, 3, 32, 32)`; token index 8·i + j (row-major over the 8×8 grid); inside a token, coordinate 12·r + 3·s + c = x[:, c, 4·i + r, 4·j + s], i.e. the patch flattened as (row, col, channel) → 48 | 64 (8×8 grid) | 48 | per-channel mean/std, train stats |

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

No learned parameters, no augmentation, no family-specific logic, and no normalization: every standardization in §2.2's last column is applied once at prep (`03-data.md` §3) and is already in the processed arrays, so `tokenize` is a pure layout map. It neither re-normalizes nor checks for NaN (03 §3.1's guard runs at prep). Interface: `tokenize(spec, x)` returns `Tokens(values (n, T, D_max) in the input's dtype, zero beyond each token's width; width (T,) int64)`, with tabular input `x = (num (n, Fn) float, cat (n, Fc) integer codes)`; `flatten` returns (n, N) C-contiguous float64; `coord_token_index` returns (N,) int64. The learned pieces —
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
With T tokens, target masked count M = round_half_up(0.5·T) (FordA 16, ElectricDevices 6,
PenDigits 8). *Summary; the bullets below are binding, and for C > 1 the loop counts
timesteps (M_t), not tokens (M = C·M_t).* Repeat: draw span length ℓ ~ Geometric(p = 1/4) truncated to [1, 8]
(mean ≈ 4), draw a start position uniformly in the valid range, reject on overlap with
already-placed spans; stop when the masked count reaches M, trimming the final span to
hit exactly M.

*The span-length distribution and the loop, as pinned here; `data/masks.py` implements
exactly this (controller ruling, 2026-11-18; Flags 19 and 27).*
- **"Truncated" means conditioned, not clipped.** P(ℓ = k) ∝ (3/4)^(k−1)·(1/4) for
  k = 1…8, and 0 above 8. The sampler draws ℓ = `int(rng.geometric(0.25))` (numpy's
  Geometric on {1, 2, …}) and redraws while ℓ > 8. It never replaces an ℓ > 8 by 8.
- **"Mean ≈ 4" is the nominal mean 1/p = 4.** The realized mean is ≈ 3.11 after
  truncation, before overlap rejection and the final trim. Both of those shift the
  lengths actually placed further. The computation: the eight weights sum to
  1 − (3/4)^8 ≈ 0.8999, and Σ k·P(k) ≈ 3.110.
- **The loop, per sample.** S is the number of timesteps and M_t = round_half_up(0.5·S)
  the target count. Repeat while fewer than M_t timesteps are covered:
  1. draw ℓ as above;
  2. draw the start as `int(rng.integers(0, S − ℓ + 1))`, i.e. uniformly on {0, …, S − ℓ};
  3. if [start, start + ℓ) shares any timestep with a span already placed, reject it
     and go back to step 1. **Both ℓ and the start are redrawn**, not the start alone;
  4. otherwise place it. If it would cover more than the M_t − count timesteps still
     needed, keep only its **first** M_t − count timesteps. This is the trim of the
     final span. The overlap test in step 3 used the full span.
- **Why both are redrawn.** Once placed spans fragment the sequence, a fixed ℓ may fit
  nowhere, and the loop would never end. ℓ = 1 always fits while a timestep is free, so
  redrawing ℓ makes the loop end with probability 1.
- **Channels.** The resulting timestep mask is applied to all C channels; token index =
  S·c + t.
- Every draw uses the passed `numpy.random.Generator` sequentially, in the order written
  here (per attempt: ℓ, then start), so one call for n draws equals n calls for one draw
  (07 D3). The exact stream is that of these numpy calls under the `uv.lock` numpy (2.3.5,
  PCG64). A re-implementation outside numpy reproduces the distribution, not the stream.

For PenDigits, spans are drawn over the 8 **timesteps** and applied to **both channels
simultaneously** (M = 8 tokens = 4 masked timesteps × 2 channels). In general, for C
channels and T tokens per channel, M_t = round_half_up(0.5·T) timesteps are masked in all
C channels at once, so the masked count is C·M_t and p_tgt = M_t/T (`03-data.md` §1b.1
R5; SpokenArabicDigits: 12 of 23 steps, 156 of 299 tokens). This is time-aligned
cross-channel masking, canonical per `03-data.md` §3.1: masking one channel's timestep
while the co-located other channel stays visible would let the model copy the visible
channel instead of learning temporal structure. Why spans and not i.i.d. tokens: with
patch tokens, i.i.d. masking leaves every masked token adjacent to a visible one and the
task degenerates to interpolation — the span structure is what makes the TS cells
informative about γ at all.

**Audio — time×frequency blocks, ratio 0.5, 4×4-token blocks.**
On the 8×8 token grid (raster index 8·r + c), draw two non-overlapping 4×4 blocks: block
1's top = `rng.integers(0, 5)`, then its left = `rng.integers(0, 5)`, then block 2's top
and left the same way. If the blocks share a token, redraw the **whole pair**. Redrawing
block 2 alone never ends when block 1's corner lies in {1, 2, 3}². The union is uniform
over the 48 non-overlapping unordered pairs. 2 × 16 = 32 tokens = exactly ratio 0.5,
every draw. Why exact: a deterministic masked count removes one source of per-batch loss
variance for free and makes the μ-side Monte Carlo cheaper to converge.

**Tabular — random feature subset, ratio 0.5.**
Uniformly choose exactly k = round_half_up(0.5·F) feature tokens (T-JEPA semantics,
2410.05016): the target is the first k entries of `rng.permutation(F)`, one call per sample
(`rng.choice(F, k, replace=False)` has the same distribution but a different stream):
Adult 7, Helena 14, Jannis 27, and the pool alternates Higgs 14 and ALOI 64.

**Anchor (CIFAR-100) — I-JEPA multi-block, as Drive-vs-Decay's own collator implements it
at 8×8 scale.** The mask has these parts:

- 4 target blocks at nominal scale 0.15–0.2. Upstream's integer sizing makes them h×w =
  3×3 or 4×3 (rows × columns), i.e. 9 or 12 tokens on 64 (0.141 or 0.1875 of the grid),
  with P(4×3) = 17/33.
- Target aspect ratio in [0.75, 1.5].
- A context block at scale **0.8–0.9**, minus the union of the targets. Its aspect is
  fixed at 1 by upstream, so at 8×8 it is always 7×7.

The exact algorithm and constants are pinned in `07-mu-estimator.md` D13. They are the
`MaskCollator` semantics of `jose-melo/drive-vs-decay` @ `3176215b2d16`
(`image/src/masks/multiblock.py`), the collator the paper's CIFAR runs trained with,
including its batch-level size draws (two separate draws, target first) and its
batch-minimum context crop. Task 5
re-implements them without copying code (07 D14). This replaces the earlier plan to
transcribe EB-JEPA (2602.03604) constants (Flag 8).

Why the anchor keeps the home-regime mask while the grid uses simpler ones: the anchor
cell's entire job is to tie our μ implementation to the regime where 2610.02344 validated
it. It must look like the theory's home turf, not like our transplants.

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
  → Linear(D_raw → d_fam)                 # ts, spec, img: ONE Linear shared by every token
                                          # tab: one Linear(width_t → d_fam) PER TOKEN, bias kept
  → + learned positional embedding (T × d_fam)
  → + learned channel embedding (every multichannel TS row: C × d_fam;
                                 PenDigits C = 2, SpokenArabicDigits C = 13)
  → [B2/B3 only] masked positions replaced by a learned mask vector (d_fam)
  → trunk
```

Three pins on this stage (Flag 20; none of them is read by μ):

- **Channel embedding for every multichannel TS row.** This was written as "PenDigits only"
  before the pool gained alternates. It now covers PenDigits (2 channels) and the alternate
  SpokenArabicDigits (13 channels). Token T_c·c + t belongs to channel c, so the table is
  indexed by `token // steps`. A univariate row has no channel table. Why: the positional
  table is per token, so on its own it would have to learn separately, for every token, that
  tokens 0–7 belong together and tokens 8–15 belong together. The channel table gives all of a
  channel's tokens one shared vector, a cheap (C × d_fam) statement of "same channel".
- **The tabular per-token Linear keeps its bias.** Feature *t* has its own
  `Linear(width_t → d_fam)` with its own bias, as in the FT-Transformer's feature tokenizer.
  Why: the bias is that feature's learned "column offset" and costs only (T × d_fam)
  parameters. It also makes the tabular embedding a stack of ordinary `nn.Linear` layers,
  which is what the init rule below assumes.
- **Learned tables use `trunc_normal_(std 0.02, a = −2, b = 2)`; every other module keeps
  torch's default init.** The tables are the positional table, the channel table, the mask
  vector (B2/B3) and the predictor's positional table and mask query (02 §1.8). This
  follows the I-JEPA convention for its learned position and mask-token parameters. The
  tabular per-token Linear reproduces `nn.Linear`'s default per token (U(±1/√width_t) for
  weight and bias). Why this is safe: μ reads only `init.pred_proj` (the predictor's two
  projections, 07 D5–D6), so nothing above can move a filed prediction. The pin is the
  controller's ruling on an executor choice (`configs/backbones/b*.yaml`, key
  `init.tables`; `init.modules: torch_default`). It is in the hashed YAML so the
  built network and the file the recipe was read from cannot disagree.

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

*A difference to know about (Flag 23).* The benchmark used `nn.TransformerEncoderLayer`'s
defaults, so its activation was **ReLU** and it had **no final LayerNorm**. The table below
pins GELU and a final LayerNorm, which is what `src/jepa_mu/models/encoders.py` builds. The
measured wall-clock and VRAM in `research/constraints.md` therefore come from a slightly
different network. The difference is negligible: the final LayerNorm adds 384 parameters
and one elementwise pass, and ReLU against GELU changes the cost of one elementwise
activation, not the matmuls or the attention that dominate both numbers. The envelope in §7
is not re-derived for it.

| Component | Spec |
|---|---|
| Trunk | pre-norm ViT: dim 192, depth 12, heads 3, MLP ratio 4, GELU, LayerNorm, biases on, no dropout, no CLS token |
| Readout | final-block output, mean-pooled over tokens (the pre-registered fixed probe layer) |
| Trunk params | **5,338,752** (12 × 444,864 + final LN 384); + the embedding stage → ≈ 5.4 M total, matching the measured 5.4 M. The embedding stage is **21,696** at the 64-token cells (CIFAR-100) and **31,104** at Jannis (54 tokens: 54 × 2 × 192 per-token Linear + 54 × 192 positional). The earlier derived bound "≤ 0.03 M" was an estimate and Jannis exceeds it (Flag 21); the component rows are the spec |
| Predictor | pre-norm ViT: dim 96, depth 6, heads 3, MLP ratio 4; input proj 192→96, output proj 96→192, learned mask query (96), learned predictor positional embedding (T × 96); a **final LayerNorm(96)** over the whole sequence after the last block and before the output proj [PIN:G1]. The final norm is the I-JEPA convention, and upstream has it too (`predictor_norm`, `vision_transformer.py:228`, applied at 284 before `predictor_proj` at 287). It is why the smoke runs' init gain changes the realized output scale by ≈ g (07 D6; Flag 17) |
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
| Conv kernels | 2D variant (audio 8×8 grid, anchor): 3×3, padding 1. 1D variant (TS): kernel 9, "same" padding, TCN-style dilation per stage = 1, 2, 4, 8. 1D tabular variant: kernel 9 over feature tokens in **dataset-manifest column order** [PIN:G1] (Flags 6, 18: numeric columns, then categorical, each in manifest order), dilation 1, 1, 2, 2 (feature counts are small) |
| 1D convolution and channels | For a multichannel TS row the 1D convolution runs over the **flat token sequence, across the channel boundary** (PenDigits: tokens 7 → 8; SpokenArabicDigits: every multiple of 23). It does not restart at each channel. Why: all families consume the same tokenizer output (§4.2), so B2 sees one sequence, not a channel-by-length array; and dilation 8 over PenDigits' 16 tokens spans the two channels anyway, so "convolve per channel" would not even be well defined for the last stage. It has no effect on μ (Flag 22) |
| Why kernel 9 in 1D | 9 taps = the same per-conv parameter count as a 3×3 2D kernel (128·128·9), so the 1D and 2D variants of B2 have near-identical capacity — otherwise per-domain param counts would silently diverge within one family |
| Why GroupNorm, not BatchNorm | batch-size-independent (the pinned micro-batch OOM fallback would otherwise change normalization statistics mid-study) and no running-stats state to checkpoint |
| Readout | final feature map, mean-pooled over the token lattice (dim 128) |
| Trunk params | 24 × 147,584 + norms ≈ **3.55 M** (3,548,160 built); + embedding 14,592 at the 64-token cells (CIFAR-100), 20,864 at Jannis (which also exceeds the old "≤ 0.02 M" bound; Flag 21) (design's "~4 M" nominal) |
| Predictor | ViT-style: dim 128, depth 3, heads 4, MLP ratio 4; projections 128↔128; mask query + positional; the same structure as B1's predictor, pre-norm blocks and a final LayerNorm(128) before the output proj |
| Predictor params | **≈ 0.64 M** (design table "~0.9 M" — Flag 1) |

### 4.6 B3 — Mixer/MLP family

| Component | Spec |
|---|---|
| Trunk | MLP-Mixer-style: dim 256, depth 8; per block: LN → token-mixing MLP (T → 128 → T, GELU) → LN → channel MLP (256 → 1024 → 256, GELU), residual around each |
| Token-mix hidden | fixed 128 for every domain [PIN:G1] — a single constant rather than a function of T, so the recipe is one pinned object across the grid (T varies 12–64) |
| Readout | final-block output, mean-pooled (dim 256) |
| Trunk params | T = 64: 8 × 543,168 + final LN ≈ **4.35 M**; T = 12: ≈ 4.24 M (token-mix params scale with T; channel MLPs dominate) |
| Predictor | ViT-style: dim 256, depth 2, heads 8, MLP ratio 4; projections 256↔256; mask query + positional; the same structure as B1's predictor, pre-norm blocks and a final LayerNorm(256) before the output proj |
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
        mu["r ⊗ t estimator (07-mu-estimator)<br/>→ μ_kℓ, unstable-mode count"]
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
exponential moving average of the online weights (schedule in 02-training §1.4). The
schedule is a frozen recipe pin [PIN:G1] but **not** a μ input: for a real drive, the EMA
rate sets how fast a mode escapes or collapses, not whether it does (2610.02344
Mechanism 3; `07-mu-estimator.md` D12; Flag 10). Always sees the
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
`(per-mode factors r and t, unstable-mode count, secondaries, side-ablated variants)` for each of
the 24 grid cells plus the anchor. It is the falsifiable-prediction generator: its
outputs, its code hash, and a timestamp are filed at gate 1 **before any GPU run**.

It is *not* a reimplementation from memory of 2610.02344's math. The estimator is
specified equation by equation in **`07-mu-estimator.md`**, which reconciles three things:

- the form the paper validated against rank (its Eq. 51);
- the released Drive-vs-Decay code (`jose-melo/drive-vs-decay` @ `3176215b2d16`,
  literature slice 04);
- our pins.

The released code is **not transcribed**. Its image estimator differs from the validated
form, and its licence is non-commercial. It serves instead as an executable test oracle
(07 D14, §6; Flag 9).

This document pins the interfaces and the determinism contract. Correctness has two gates:

1. the oracle test (07 §6);
2. the anchor smoke test, P1 #2: the μ-boundary smoke pair of 07 D13 must behave as the
   theory's home regime mandates. If that fails, every later reading is uninterpretable.
   Since the user's 2026-11-09 ruling (07 §8 item 1), the pair comes from a pre-listed
   **predictor init-gain** grid on CIFAR-100 B1, not from the mask ratio. `-mulo` is a
   setting with |U| = 0 and `-muhi` one with |U| > 0 (Case 1). The 24-cell grid keeps the
   D6 init.

The paper publishes its phase boundary on tabular data, not on CIFAR (Flag 12). As ruled,
"the published boundary" in the binding files means that tabular boundary (Fig. 4) plus
07 D13's pair.

### 6.2 Inputs

| Input | Source | Notes |
|---|---|---|
| Token data matrix: N × T × D_raw | tokenizer (§2) on the **train split only** | N = min(train_n, 20,000) samples, drawn uniformly with `rng(0)`, index list hashed [PIN:G1] — canonical values per `03-data.md` §5.1; float64 |
| Mask sampler | `masks.py` (§3) — the same module training imports | Monte-Carlo draws: **1,024 mask draws** with dedicated generator `rng(12345)` [PIN:G1] — per `03-data.md` §5.1; context-keep moments and p_tgt per `07` D3/D5 |
| Recipe config | §4 predictor parametrization: the two linear maps' dims (d_fam, d_pred) and their init distribution (`07` D5–D6); for the 10 smoke init-gain rows only, the gain g on that init (`07` D6, D13) | the predictor-side inputs. Predictor depth/heads and the EMA schedule (02-training §1.4) are frozen recipe pins but do **not** enter μ (`07` D5, D12) |
| Seeds | fixed integers in the frozen config | three dedicated, explicitly-passed PCG64 generators: data subsample `rng(0)`, mask draws `rng(12345)`, predictor-init ensemble `rng(0)` per backbone (`07` D6) — no global RNG state anywhere |

### 6.3 Estimators (binding definition: `07-mu-estimator.md`)

This is a summary only. 07 is canonical, and every symbol below is defined there.

- **Data-side term (07 D2–D4).**
  - Σ = XᵀX/n on flattened raw tokens, uncentred, float64.
  - The 1,024 mask draws give exact context-keep moments ρ = E[m₁] and P = E[m₁m₁ᵀ], so
    that Σ₁₁ = Σ ⊙ P and Σ_X1 = Σ·diag(ρ).
  - a_k, v_k = eigh(Σ₁₁); c_k = v_kᵀΣ_X1v_k; data factor r_k = |c_k|/a_k.
  - This is CPU linear algebra on at most (T·D_raw)-dimensional matrices: seconds per cell.
- **Predictor-side term (07 D5–D6).**
  - Computed from the pinned predictor parametrization **at initialization**: no
    training, no gradients.
  - W_p = W_out·W_in for each of the **64 init draws** [PIN:G1], with entries N(0, 0.02²).
  - s_ℓ = singular values of W_p; predictor factor t_ℓ = p_tgt/s_ℓ.
- **Composition (07 D1, D7, D8).**
  - μ_kℓ = r_k·t_ℓ: the eigenvector-paired, absolute-value form that the paper validated
    against rank (its Eq. 51).
  - Modes with a_k or s_ℓ ≤ 1e-12 × max are excluded and never counted.
  - The count is |{(k, ℓ) : μ_kℓ > 1}| per draw, averaged over the 64 draws.
  - The factorized data-side × predictor-side structure is a *claim under test* (H3).
    The code computes the two factors separately and never re-couples them.

**Provenance discipline [PIN:G1]** (replaces the earlier "transcription discipline";
07 D14; Flag 9):

- The core in `src/jepa_mu/mu/` (`spectrum.py`, `predictor_side.py`, `aggregate.py`;
  layout per `06-engineering.md` §2.1) is written from the paper's equations.
- Each file header records the equations it implements and the upstream file, function
  and commit it mirrors.
- Fidelity to upstream is checked by executing upstream as an oracle on a fixture that is
  exact in float32 (07 §6), not by reading a diff.
- Every intended difference from upstream is listed, with its reason, in 07 §5.
- No constant in the core may be edited after gate 1.

### 6.4 Outputs (per cell, canonical JSON)

| Field | Definition | Role |
|---|---|---|
| `r_modes`, `t_modes_per_draw`, `p_tgt` | data factor r_k (non-excluded, desc-a order); 64 × L predictor factors t_ℓ (JSON `null` = excluded) | provenance; μ = r ⊗ t, so every aggregate is recomputable to about 1e-11 (07 D15 — replaces the earlier `mu_modes`, Flag 11) |
| `unstable_count` | #{(k, ℓ) : fl(r_k·t_ℓ) > 1}, strict, exact float64 product (07 D1, §7), mean over the 64 draws; plus `_sd`, `_min`, `_max`, `counts_per_draw` | **primary statistic** (binding; 07 D1, D8) |
| `unstable_count_eps_lo`, `unstable_count_eps_hi` | mean counts at thresholds 1 − 1e-6 and 1 + 1e-6 | numerical-insensitivity audit |
| `mu_max`, `frac_unstable` | max μ_kℓ (mean of per-draw maxima, plus `_min`, `_max`); fraction of non-excluded pairs with μ > 1 (mean, plus `_sd`) | pre-listed secondaries (experiment-design §2), reported, never promoted (07 D1, D8) |
| `r_tight_tilde`, `frac_unstable_rayleigh` | min(\|π_ℓU\|, \|π_kU\|, d, N) (paper Eq. 52); the fraction under the Rayleigh alternative t^R | report-only, not pre-listed secondaries (07 D1, D5, D15) |
| `unstable_count_eq`, `frac_unstable_eq`, `mu_max_eq` | the I.8 readout: the same statistics with each draw's W_p rescaled to s_max = 1 (`s_eq = s / s[:, :1]`, `t_eq = p_tgt / s_eq`) | report-only; never the trigger, never a hypothesis test (07 D9) |
| `upstream_sorted_count`, `_total`, `_frac` | upstream's independently sorted count on our factors (anchor row only) | report-only; isolates V1 (07 D1) |
| `lam_centred` | eigenvalues of the centred covariance of the μ subsample | the C2 input (07 D2; §6.5) |
| `pred_init_gain` | the init gain g (1.0 except the smoke init-gain rows) | provenance (07 D6) |
| `theta_star_domain`, `h2_predicted_positive` | H2's per-domain threshold θ\*_dom (the median `frac_unstable` of the domain's primary cells) and the cell's prediction `frac_unstable >= θ*_dom`; `null` on anchor-domain rows | H2's pre-registered prediction, frozen at G1 (07 D13, D15; user ruling of 2026-11-09, second checkpoint) |
| `n_excluded_data`, `n_excluded_pred`, `n_negative_c`, `decoupling_residual` | 07 D4, D7 diagnostics | report-only |
| `data_side_only`, `pred_side_only`, `pred_factor_scalar` | C4 = #{k : r_k·t̄ > 1}; C5 = #{ℓ : r̄·t_ℓ > 1}; H3b scalar = geometric mean of t_ℓ per backbone | H5 controls (experiment-design §5) and H3b (07 D10, D11) |
| `degeneracy_report` | run-level file `degeneracy_report.json` over the 24 primary cells: per cell `saturated` (`frac_unstable >= 0.99`) and `zero` (`unstable_count == 0.0`); `n_saturated`, `n_zero`, `all_saturated`, `all_zero`, `trigger_fires`; report-only `n_distinct` and ranges (full field list in 07 D9) | feeds the decision-memo §5 **pipeline trigger** at gate 1. As ruled 2026-11-09, it fires iff all 24 cells are saturated or all are zero (07 D9, §8 item 2) |
| `smoke_pair` | run-level file `smoke_pair.json`: the init-gain grid's zero / positive / mixed classes, the selected `-mulo` / `-muhi` or `null` with a reason, and the report-only mask-grid readout | P1 #2's pair (07 D13) |

### 6.5 Side ablations and trivial baselines

The μ pipeline also emits, per cell, the H5 competitor values that are spectrum-derived —
spectral-decay slope (slope of the log token-correlation eigenspectrum; as ruled
2026-11-09, computed on `lam_centred`, the centred, not standardized, covariance of the
same flattened subsample, while μ itself stays uncentred — 07 D2) and intrinsic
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
7. **The hash manifest** covers the **computed import closure**, not a hand-written list:
   the transitive in-repo closure of every module under `src/jepa_mu/mu/` (predict, verify,
   reader, spectrum, predictor_side, aggregate, controls) plus `data/tokenizers.py` and
   `data/masks.py` (sorted, SHA-256 each, plus a top-level SHA-256), together with every
   file under `configs/mu/` and `configs/backbones/`, the `uv.lock`-resolved versions of
   numpy/scipy/python, and the SHA-256 of every dataset manifest. The set is computed by
   `jepa_mu.mu.verify.frozen_paths()` (Task 13), which walks the imports with `ast`, and
   `verify` fails on any file of the closure that the manifest does not list (Flag 24). μ
   reads its training data through the frozen `src/jepa_mu/mu/reader.py` (Flag 25), so
   `data/registry.py`, `data/splits.py` and sklearn are **not** in the closure, which is 21
   files.

   Why computed: `models/recipes.py` turns the hashed YAML into μ's d_fam, pred_dim and
   init std, so it is part of what μ depends on. A hand list that omitted it would let the
   recipe loader change after the freeze, and the "hostile re-run" claim below would fail.

   The manifest plus all outputs are committed, and the gate-1 timestamp is the commit
   time plus an external timestamp (mechanism — e.g., push to a public remote — is the
   engineering doc's call; the requirement here is only that it is free, keyless, and
   third-party-verifiable, per constraints.md tooling rules).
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
anywhere (matching experiment-design §3). **Fallback, pinned:** on any OOM,
gradient accumulation in micro-batches of 128 inside the binding batch of 256, with LR
unchanged (02-training §1.2), which halves every activation row above; GroupNorm (§4.5)
makes this normalization-safe. The fallback is logged in the run
manifest, never silently applied.

Why we show the arithmetic instead of just citing the review's "VRAM: no issue": the
review checked B1; B3's mask-fill full-sequence trunk is the actual worst case and nobody
had computed it. It still clears by 1.5 GiB — but now that is a shown number, not a vibe.

---

## 8. Parameter-count summary (exact, built: the 64-token cell and the largest primary)

| Family | Trunk | Embedding stage (T = 64 cell; Jannis) | Predictor | Total (T = 64 cell) | Arm-S head (100 cls) |
|---|---|---|---|---|---|
| B1 | 5,338,752 | 21,696; 31,104 | ~0.71 M | **≈ 6.08 M** | 19,300 |
| B2 | ~3.55 M | 14,592; 20,864 | ~0.64 M | **≈ 4.20 M** | 12,900 |
| B3 | ~4.35 M | 29,184; 41,728 | ~1.73 M | **≈ 6.10 M** | 25,700 |

*Built numbers (Flag 21).* The figures above are what `param_report.py` reads off the built
modules (CIFAR-100 is the T = 64 anchor cell). They correct two earlier values. The derived
"embedding stage ≤ 0.03 M" was an estimate, not a spec, and the tabular rows break it:
Jannis (54 tokens, so one bias-carrying Linear and one positional row per token) has 31,104
(B1) and 41,728 (B3) embedding parameters. The totals for the 64-token cell are 6,075,072
(B1), 4,199,168 (B2) and 6,103,296 (B3), so B2 is 4.20 M and B3 is 6.10 M, not 4.21 M and
6.11 M. The component rows in §4.4–§4.6 are the spec. This table is a derived summary of
them.

*Which rows the table shows (Flag 25).* The second figure in each embedding cell is Jannis,
which has the largest embedding stage of any **primary**. It is not the worst case over the
whole pool: the alternates are larger. SpokenArabicDigits (299 tokens, 13 channels) has 60,864
(B1), 40,704 (B2) and 81,408 (B3) embedding parameters, and ALOI (128 tokens) has 73,728,
49,280 and 98,560. Every one of them is far below the 30 M ceiling, and `recipes-v1.csv` lists
them all.

All ≪ the 30 M constraints.md ceiling; JEPA's EMA copy adds parameters but no gradients
or optimizer state (constraints.md). Exact per-domain tables are generated by
`src/jepa_mu/models/param_report.py` at gate 1 and committed next to the μ outputs, so the frozen
recipe is auditable as numbers, not prose.

**What the report does not contain.** `prereg/recipes-v1.csv` has one row per (dataset ×
backbone) with the columns `embed_params`, `trunk_params`, `predictor_params` and
`total_params`. It has **no Arm-S head column**, although the table above does. Why: the head,
(d_fam + 1) · n_classes (§4.7), is not part of the JEPA recipe that μ and the freeze concern,
and it depends only on the class count, so it is derived from the table's formula. The report's
code is unchanged and its docstring says the same (Flag 21).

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

**Added 2026-11-09 (Phase 1, Task 2) — the executor's proposed adjudications are in
`99-redteam-report.md` §6 "Phase-1 implementation findings"; details in
`07-mu-estimator.md` §Flags.**

8. **Anchor mask source (§3.2).** The source changes from EB-JEPA constants to
   Drive-vs-Decay's own `multiblock.py` semantics (07 D13), quirks included: batch-level
   sizes, an exclusive upper bound on positions, and the batch-minimum context crop.
   - The enc scale is **(0.8, 0.9)**, as the paper's CIFAR runs used it (`run.sh:35`),
     not the shipped yaml's (0.85, 1.0). At 8×8 both give an always-7×7 context block.
   - "10–13 tokens" is corrected to 9 or 12.
9. **Oracle instead of transcription (§6.1, §6.3).** The released image estimator sorts
   the drive and decay lists independently, which the paper itself says can miscount. The
   validated estimator is not in the release, and `image/` is CC BY-NC.
   - 07 therefore specifies the estimator from the paper's equations and runs upstream as
     a test oracle (07 D14, §6).
   - experiment-design §2's "transcribed from the released code" needs a marked gloss.
10. **EMA is not a μ input (§5.2, §6.2).** Mechanism 3 of 2610.02344 says this, and
    upstream's `compute_mu_at_init` takes no EMA argument. The schedule stays a frozen
    recipe pin. Upstream's `ema: [0.996, 1.0]`, linear, matches ours (07 D12).
11. **`mu_modes` → `r_modes` + `t_modes_per_draw` (§6.4).** This avoids up to about 50 M
    floats per cell and keeps the factor structure H3 tests. `r_tight_tilde` (Eq. 52) is
    filed report-only: experiment-design §2 pre-lists only max μ and fraction μ > 1
    (07 D1, D15; revised in 07 fix round 1).
12. **"Published CIFAR phase boundary" (§6.1).** 2610.02344 confirms its phase boundary on
    Tabular-JEPA (abstract: "across more than 800 Tabular-JEPA configurations"). For
    images it states that the initialisation-time quantity "is null" (App. K).
    - The smoke test is re-anchored to 07 D13's pre-listed mask-ratio grid and
      selection rule.
    - 07 D13 proves that |U| = 0 is unreachable via mask ratio at our init, on any data
      (max_k r_k ≥ 1 by a trace identity, and t_min > 1). The smoke pair is therefore
      ordinal (Case 2) unless the user chooses the predictor-scale lever (07 §8 item 1).
    - *Ruled 2026-11-09:* the user chose the predictor-scale lever (option B). The pair
      comes from 07 D13's init-gain grid (Case 1), and the binding "published boundary"
      wording is glossed as the tabular boundary (Fig. 4) plus that pair.

**Added 2026-11-09 (Phase 1, Task 3: the candidate pool) — proposed adjudications in
`99-redteam-report.md` §6.3; rules and flags in `03-data.md` §1b and its Flags 11–24.**

13. **FordA crop side (§2.2, flag 3 above).** The table and flag 3 said "center-crop to
    496"; `03-data.md` §3.1, the plan's Task 4 test and the new generic patch rule all drop
    the *trailing* 4 samples. §2.2 now says trailing drop (03 Flag 12). Flag 3's own text
    is left as the historical record.
14. **Generic time-series tokenizer (§2.2) and multichannel masks (§3.2).** The six pool
    alternates are tokenized by one rule (`03-data.md` §1b.1 R3, R4, R5). Two of them leave
    the 64-token envelope this doc's VRAM arithmetic (§7) assumes: SpokenArabicDigits at 299
    tokens and, in the tabular row, ALOI at 128. They are pool members for μ only; gate 3's
    timing rule decides whether either is ever trained.
15. **Tabular one-hot width (§2.2).** "Capped at 16" is restated as the exact rule
    min(n_levels_train, 15) + 1 with code-order tie-breaks (03 R6). It is the same
    behavior as before for ≥ 15 levels; for fewer levels the earlier text did not say whether
    the pool slot exists, and it now does (empty in train).

**Added 2026-11-09 (Phase 1, Task 3b: the gate-1 checkpoint rulings written in;
adjudication in `99-redteam-report.md` §6.4).**

16. **§6.1, §6.2, §6.4, §6.5 follow the rulings.**
    - §6.1: the smoke pair is the init-gain pair (Case 1).
    - §6.2: the recipe input gains the smoke rows' init gain.
    - §6.4: the outputs gain the I.8 readout, the anchor-only upstream sorted count,
      `lam_centred`, `pred_init_gain` and the run-level `smoke_pair.json`.
      `degeneracy_report` now carries the ruled trigger fields.
    - §6.5: C2 reads the centred spectrum.

    07 is canonical for every field; this document only summarizes.

**Added 2026-11-09 (Phase 1, Task 3b fix round 1: the user's second checkpoint and the
review's findings; adjudication in `99-redteam-report.md` §6.4).**

17. **§4.4–§4.6: the predictor's final LayerNorm is now pinned.** The predictor tables
    did not say whether a LayerNorm sits between the last block and `out_proj`. It does,
    in every family: pre-norm blocks, then LayerNorm(d_pred) over the whole sequence, then
    the output projection. This is a recipe fact. It is the I-JEPA convention, and upstream
    `vision_transformer.py:228`/284/287 builds and applies it the same way. Its
    consequence for the G2 smoke runs is that the realized output scale is ≈ g where μ's
    linear path scales as g² (07 D6, Flag 22). It adds 2·d_pred parameters per
    family (192, 256, 512), which leaves the ≈ 0.71 M / 0.64 M / 1.73 M counts unchanged
    at their stated precision. §6.4 gains the two H2 fields
    (07 D13, §8 item 12).

**Added 2026-11-18 (pre-G1 docs sync; adjudication in `99-redteam-report.md` §6.5).**

18. **Tabular token order (§2.2, §4.5).** "Dataset-manifest column order" is now exact:
    the numeric columns first, then the categorical columns, each in the order the
    manifest lists them (`numeric_columns`, `categorical_columns`). This was a
    controller ruling after Task 9 defined the manifest.
    - *Why this order.* The OpenML frame interleaves the two kinds, but the manifest does
      not record that interleaving. The two arrays `x` and `cat` are stored separately
      (03 §7), so "manifest order" is the only order the frozen tokenizer can reproduce
      from the manifest alone.
    - *What it affects.* μ is invariant to a consistent permutation of the tokens: the
      data-side spectrum and the mask (a uniform feature subset) are both
      permutation-equivariant. Only B2's tabular 1D convolution sees the order, as its
      kernel-9 neighbourhood. Helena, Jannis, Higgs and ALOI are all numeric, so the
      order is their column order and nothing changes. Adult has 6 numeric and 8
      categorical columns, and its B2 neighbourhoods are the only ones that differ from
      the frame's interleaved order. Flag 6's limitation sentence covers it. The pointer
      "(Flag 10)" in the §4.5 conv row was stale (Flag 10 is the EMA flag) and now reads
      "Flags 6, 18".
19. **TS span length (§3.2).** The text said ℓ ~ Geometric(p = 1/4) "truncated to
    [1, 8] (mean ≈ 4)".
    - *The ruling.* The controller ruled, after Task 5 flagged the ambiguity, that
      "truncated" means conditioned: P(ℓ = k) ∝ (3/4)^(k−1)·(1/4) on 1…8.
    - *The mean.* "Mean ≈ 4" is the nominal 1/p. The realized mean is ≈ 3.11 after
      truncation, before overlap rejection and the final trim.
    - *The loop.* §3.2 now spells out `masks.py`'s loop: both ℓ and the start are
      redrawn on overlap, and the final span is trimmed to its first M_t − count steps.
    - *Consistency.* 03 §3.1's "clipped to the sequence" refers to the sequence boundary
      (the start range), not to [1, 8], so it does not conflict. This document is the
      authority for mask algorithms (the precedent is `99-redteam-report.md` §2.1 row 6).
    - *For the user.* experiment-design §2's binding "mean span 4 tokens" gets a marked
      gloss. It is honoured as the geometric parameter p = 1/4 (nominal mean 4), with a
      realized mean ≈ 3.11. This was an **executor reading, for user confirmation at
      G1**, and the user **confirmed it at the G1 checklist (2026-11-18)**. Had the user
      wanted a realized mean of 4 instead, p and the truncation would have had to change
      before the freeze, and every TS row's mask, and hence its μ, would have changed.

**Added 2026-11-18 (pre-G1 docs batch 2: the Task 10 model and recipe rulings and the
frozen-set ruling; adjudication in `99-redteam-report.md` §6.5).**

20. **Input-stage pins: the learned tables' init, the channel embedding, the tabular bias
    (§4.2).** The built models (`encoders.py`, `predictors.py`) forced three choices that
    this document had left open or had stated too narrowly.
    - *Table init.* The positional, channel and mask vectors, and the predictor's
      positional table and mask query, are drawn `trunc_normal_(std 0.02, a = −2, b = 2)`.
      Every other module keeps torch's default init. This was an executor pin (01 gave
      none), and the controller ruled it, because it follows the I-JEPA convention.
    - *Why it cannot move a prediction.* μ reads only `init.pred_proj`, the predictor's
      two projections (07 D5–D6), and the recipe YAML keeps `init.tables` as a separate
      key from it. The tables do change the trained network's starting point, identically
      in both arms.
    - *Channel embedding.* §4.2 said "PenDigits only". It predates the alternates. The
      rule is now "every multichannel TS row": PenDigits (2 × d_fam) and the alternate
      SpokenArabicDigits (13 × d_fam).
    - *Tabular bias.* The per-token `Linear(width_t → d_fam)` keeps its bias, in the
      FT-Transformer style. That bias is why Flag 21's embedding counts are what they are.
21. **Embedding-stage figures, §8 totals, and the parameter report (§4.4, §4.5, §8).**
    - *The estimate was wrong, the components were right.* "Embedding stage ≤ 0.03 M" was
      derived, not specified. Jannis (54 tokens) has 31,104 (B1), 20,864 (B2) and 41,728
      (B3) embedding parameters, so all three exceed their old bounds (≤ 0.03, ≤ 0.02 and
      ≤ 0.03 M). The §8 title's "worst-case domain" was also wrong: the alternates
      SpokenArabicDigits and ALOI are larger still (Flag 25). The component rows are
      the spec. The §4.4 row and the §8 table now carry the built numbers.
    - *Totals.* For the 64-token cell the built B2 is 4.20 M (4,199,168) and B3 is 6.10 M
      (6,103,296), not 4.21 M and 6.11 M. B1's 6.08 M (6,075,072) stands.
    - *The report has no Arm-S head column.* `prereg/recipes-v1.csv` is written by
      `param_report.py`, which lists the JEPA recipe only. The §8 table's head column is the
      formula (d_fam + 1) · n_classes. The code is unchanged, by ruling. The user-visible
      consequence is that the CSV's `total_params` omits the head.
22. **B2's 1D convolution crosses the channel boundary (§4.5).** It runs over the flat token
    sequence. For PenDigits that means tokens 7 → 8 sit in one kernel window. The ruling's
    reason is that all families consume one tokenizer output (§4.2), and a per-channel
    convolution would still be crossed by dilation 8 over 16 tokens. It has no effect on
    μ, which does not see the trunk. It falls under Flag 6's limitation sentence: B2's
    inductive bias on multichannel TS rows is "adjacent in the flat token order", which is
    not the same as "adjacent in time" at a channel boundary.
23. **The benchmark network differs from the pinned one (§4.4).** `tools/bench_gpu.py` used
    `nn.TransformerEncoderLayer`'s default ReLU and no final LayerNorm. §4.4 pins GELU and a
    final LayerNorm (and `encoders.py` builds them). The wall-clock and VRAM in
    `constraints.md` come from the benchmark's network. The ruling is that the difference is
    negligible: 384 LayerNorm parameters and the choice of one elementwise activation. The
    benchmark script itself was not changed.
24. **The frozen set is the computed import closure (§6.6 item 7; 05 §4.2 item 1).** The
    gate-1 hashed set was "everything under `src/jepa_mu/mu/` plus the tokenizer and mask
    files". It is now the transitive in-repo import closure of `jepa_mu.mu.*`, plus
    `configs/mu/**`, `configs/backbones/**`, `data/tokenizers.py` and `data/masks.py`,
    computed by `jepa_mu.mu.verify.frozen_paths()` (Task 13) and not hand-listed.
    - *Why.* `models/recipes.py` turns the hashed YAML into μ's d_fam, pred_dim and std. If
      it were outside the set, it could change after the freeze while every hashed file
      stayed identical, and the claim "a hostile reviewer re-runs the pipeline and gets the
      same bytes" would fail.
    - *Consequence to watch.* A new in-repo import added to μ's code joins the closure
      silently, and `verify` then reports the new file as UNLISTED until the manifest is
      regenerated. After the freeze, that is a deviation, by design.
    - *For the user.* The closure is larger than the old list, and what it contains is
      computed, so the manifest is the record of it.

**Added 2026-11-18 (pre-G1 docs batch 3: the reader path and the batch-2 review's polish;
adjudication in `99-redteam-report.md` §6.5 line 26).**

25. **The reader path, and polish to Flag 21 and the §8 table (§6.6 item 7, §8).**
    - *The reader (controller ruling, Task 13 fix round 1; commit `71d63f4`).* μ reads
      training data through the frozen `src/jepa_mu/mu/reader.py`: train split only
      (it has no path to val, test or the split files), numpy and the standard library only, and
      it checks every file's sha256 against the dataset manifest before using it. Why:
      reading through `data/registry.py` had pulled the registry, `splits.py` and sklearn
      into the frozen closure, so any later data-layer fix would have failed Phase 2's
      `verify --hash-only`. The bytes μ reads are pinned by the manifest's sha256 values,
      and the manifests are themselves in the freeze. The computed closure is now 21 files
      (Flag 24's mechanism is unchanged).
    - *Polish (no rule changes).* B2's Jannis embedding (20,864) also exceeded the old
      ≤ 0.02 M bound, so Flag 21 and §4.5 now say so. §8's "worst-case domain" title was
      wrong because SpokenArabicDigits (60,864 / 40,704 / 81,408) and ALOI are larger than
      Jannis, so the title and a note under the table now say what the rows are. A
      hand-wrapped line in §6.6 item 7 was re-wrapped.

**Added 2026-11-18 (clean-room tokenizer clarifications; adjudication in
`99-redteam-report.md` §6.5 line 29).**

26. **Clean-room tokenizer clarifications, 2026-11-18 (§2.2, §2.3).** An independent
    implementation of `tokenizers.py`, written from 01 §2, 03 §1b, §3 and §7, 07 D2 (lines
    585–664), the data manifests and the real train arrays (opened read-only; no μ computed),
    matched production byte for byte on all 37 pool slugs
    (`docs/audits/cleanroom-tokenizers-2026-11-18.md`, Phase A). It found
    that the spec left the image and spectrogram layouts, and the tokenizer's interface,
    open. They were pinned only in the Phase-1 plan and the module docstring. This round
    writes what production already does into the spec.
    - *Image (§2.2, anchor row).* Stored `(n, 3, 32, 32)`, channel-first. Token 8·i + j over
      the 8×8 grid. Inside a token the 48 values run (row, col, channel). Why it matters: the
      grid order decides which pixels the multiblock mask covers, and the order inside a
      token permutes x and changes the subsample hash. A natural CHW reshape would give
      (channel, row, col) instead.
    - *Spectrogram (§2.2, audio row).* Stored `(n, 32 mel, 32 frame)`. Token
      8·i_mel + j_frame. Inside a token, row-major in (mel, frame). Transposing the grid
      would send the same `rng(12345)` block corners to different tokens.
    - *§2.3.* The tokenizer does no normalization (the processed arrays are already
      standardized at prep), so re-z-scoring, which is not bit-idempotent in float32,
      never happens. The `tokenize`, `flatten` and `coord_token_index` interface and dtypes
      are stated.
    - No rule changes and no μ byte changes.

**Added 2026-11-18 (clean-room mask clarifications; adjudication in
`99-redteam-report.md` §6.5 line 31).**

27. **Clean-room mask clarifications, 2026-11-18 (§3.2).** An independent implementation of
    `masks.py`, written from the specs alone, matched production on all 37 `MASK_SPECS`
    rows: 32 rows bit-exact under `rng(12345)` × 1,024 μ-mode draws, and the 5 tabular rows
    bit-exact once the oracle used `rng.permutation(F)[:k]` (`docs/audits/cleanroom-masks-2026-11-18.md`,
    §7 fixes 1 to 8). It found no defect. It found 19 ambiguities, and for 8 of them the
    spec fixed the distribution but not the numpy call, so the exact stream was open. Each
    edit writes down what production already does. No rule changes and no μ byte changes.
    - *The calls (§3.2).* TS: ℓ = `int(rng.geometric(0.25))` redrawn while > 8, then
      start = `int(rng.integers(0, S − ℓ + 1))`. Audio: top then left, each
      `rng.integers(0, 5)`, block 1 then block 2. Tabular: the first k entries of
      `rng.permutation(F)`. Why it matters: `choice(F, k, replace=False)` is just as
      uniform but consumes the generator differently, so the pinned moments and
      `mask_moments_sha256` would change.
    - *The audio overlap rule.* The whole pair is redrawn. Redrawing block 2 alone never
      ends when block 1's corner lies in {1, 2, 3}² (probability 9/25), so only the pair
      reading is well defined. The union is uniform over the 48 unordered pairs.
    - *The stream's reproducibility (§3.2).* The stream is that of these numpy calls under
      the `uv.lock` numpy (2.3.5, PCG64). The distribution can be re-implemented from the
      spec, and the oracle shows it. The exact stream, and so the pinned values, need the
      hashed module under that numpy. 01 §6.6's hostile re-run is a re-*run*, so it is
      unaffected.
    - *Wording.* The TS lead paragraph is marked a summary (the bullets win, and for C > 1
      the loop counts timesteps, not tokens). The "implements them" line says the spec
      pins the code, not the reverse. The multiblock target blocks are h×w = 3×3 or 4×3
      with P(4×3) = 17/33 and the realized fractions 0.141 and 0.1875, because 9/64 is
      below the nominal 0.15.
    - *Not in this doc.* Fixes 12 to 17 of the report (D13's call order, the 07 §7 API row,
      the t_min bound) are 07's, and are carried by 07 Flag 40.

**Added 2026-11-18 (pre-freeze closure; adjudication in `99-redteam-report.md` §6.5
line 32).**

28. **Pre-freeze closure, 2026-11-18 (class A pin A21; §4.1).** The OOM fallback said "batch
    128 with LR scaled by 0.5 (02-training §7)". That pointed at the wrong section and,
    under the closure register's order, at the wrong rule. The fallback is now gradient
    accumulation in micro-batches of 128 inside the binding batch of 256, LR unchanged, as
    02 §1.2 pins. Why: b128 with LR × 0.5 would change the binding batch and the anchor's
    filed 256-sample mask draw. The pointer is also corrected from §7 to §1.2. The
    GroupNorm row now says "micro-batch" for the same reason. The register gives only the
    pointer fix, so rewording the sentence is the intent applied, not its letter. No rule
    in this doc, and no μ byte, changes.
