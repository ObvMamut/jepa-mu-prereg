# 03 — Data: Datasets, Preprocessing, Tokenization, Splits, Caching, Integrity

**Role in the doc set:** the single source of implementation truth for everything between
"a URL on the internet" and "a tensor entering the model or the μ pipeline."
**Binding upstream inputs:** `research/question/experiment-design.md` §1–§2 (dataset slots,
tokenizers, masks — the source of truth for *what* is in the grid),
`research/constraints.md` (disk ≤ 30 GB for data, 31 GB RAM, 20 CPU cores),
`research/question/research-question.md` (test n ≥ 1000 for time series; pilot-fixed
≤ 32×32-equivalent audio tokenization; frozen μ pipeline).
**Siblings:** `01-model.md` (backbone recipes, μ-pipeline mathematics), `02-training.md`
(arms, stopping, budgets), `04-evaluation.md` (endpoints, medprobe consumers),
`05-experiments.md` (run matrix), `06-engineering.md` (env, uv lock, checkpointing).
**Citation rule honored:** every arXiv ID below already appears in `research/` files.

---

## 0. Why this document is this paranoid

Three facts drive every choice below; they are worth internalizing before reading the specs.

1. **Dataset conventions are a documented fragility channel.** The literature's worst
   protocol disaster (an 84% → 8% result swing) came from *undocumented conventions*, and
   review 1 lists dataset versions/splits as one of the four surviving fragility channels in
   our own design (`experiment-design.md` §7, arXiv:2608.10145). The defense is boring and
   mechanical: pin a version, pin a split, hash everything, assert counts at every load.
   A future session implementing from this doc must never face a judgment call about data.

2. **The data pipeline is inside the thing being tested.** μ's data-side term is a function
   of the token correlation spectrum *under our tokenizer and mask distribution*
   (arXiv:2610.02344). If the tokenizer changed after μ was computed, the pre-registration
   would silently be about a different predictor. So this doc distinguishes sharply between
   parameters frozen at **gate 1** (everything the μ pipeline consumes: tokenizers, masks,
   sample caps, seeds — frozen, code-hashed, timestamped before the first GPU run) and
   choices finalized at **gate 3** (slot membership and the audio tokenization candidate,
   selected by *timing-only* rules from the pilot — never by looking at μ values or any
   benefit signal). Section 6 spells out why that split does not reopen the forking-paths
   hole review 1 warned about.

3. **Leakage is cheap to prevent and fatal to discover late.** Every dataset gets exactly
   three disjoint index sets — train / val / test — with pinned membership files. The rules,
   stated once here and never re-litigated: JEPA pretraining (Arm P) sees **train only**
   (no labels); scratch training (Arm S) sees train + labels; plateau stopping reads **val
   only**; probes train on train features, select their LR on val, and report **test** once;
   the μ pipeline and all H5 control predictors read **train only**; nothing ever reads test
   before the final endpoint fit. The medprobe mediator subset (§5.3) is drawn from train.

```mermaid
flowchart LR
    accTitle: Data flow from raw downloads to the three consumers
    accDescr: Raw archives are downloaded once, hashed into manifests, deterministically preprocessed into tokenized tensors, and consumed by three paths - the CPU mu pipeline before any GPU run, the training arms on GPU, and the evaluation and mediator instruments. The test split is only ever read by the final endpoint fits.

    raw["data/raw/<br/>immutable downloads<br/>(sha256 in manifest)"] --> prep["data/processed/<br/>deterministic preprocessing<br/>(prep_version, hashed)"]
    prep --> mu["μ pipeline + H5 controls<br/>CPU only, P0 / gate 1<br/>train split only"]
    prep --> train["Arms P / S / R<br/>GPU training<br/>train (+labels for S), val for stopping"]
    prep --> eval["Eval + mediators<br/>probes, kNN, SVD snapshots<br/>test read once, at the end"]

    classDef disk fill:#f1f5f9,stroke:#64748b,color:#0f172a
    classDef cpu fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef gpu fill:#dcfce7,stroke:#16a34a,color:#14532d
    class raw,prep disk
    class mu cpu
    class train,eval gpu
```

---

## 1. The grid at a glance

8 dataset slots (3 time series + 2 audio + 3 tabular) plus one out-of-grid anchor, exactly
as `experiment-design.md` §1 fixes them. Slot membership is finalized at gate 3 from pilot
*timing* measurements; the only permitted change is swapping a named candidate for a
pre-listed alternate (never the count, the domains, or any threshold).

| Slot | Dataset (pinned version) | Train / Val / Test (samples) | Shape per sample | Classes | Test n ≥ 1000 | Disk (approx.) |
|---|---|---|---|---|---|---|
| TS-1 | FordA — UCR Archive 2018 | 3,241 / 360 / 1,320 | 1 ch × 500 | 2 | ✓ (1,320) | ~30 MB |
| TS-2 | ElectricDevices — UCR 2018 | 8,033 / 893 / 7,711 | 1 ch × 96 | 7 | ✓ (7,711) | ~15 MB |
| TS-3 | PenDigits — UEA 2018 | 6,745 / 749 / 3,498 | 2 ch × 8 | 10 | ✓ (3,498) | ~3 MB |
| AU-1 | SpeechCommands v2 (35-class) | 84,843 / 9,981 / 11,005 | 1 s @ 16 kHz → 32×32 log-mel | 35 | ✓ (11,005) | ~2.4 GB archive + ~3.8 GB extracted + ~220 MB spectrograms |
| AU-2 | AudioMNIST (speaker-disjoint) | 20,000 / 4,000 / 6,000 | 1 s @ 16 kHz → 32×32 log-mel | 10 | ✓ (6,000) | ~1 GB + ~65 MB spectrograms |
| TAB-1 | Adult (OpenML, expected id 1590) | ~35,167 / ~3,907 / ~9,768 | 14 feature tokens | 2 | ✓ | ~10 MB |
| TAB-2 | Helena (OpenML, expected id 41169) | ~46,941 / ~5,216 / ~13,039 | 27 feature tokens | 100 | ✓ | ~30 MB |
| TAB-3 | Jannis (OpenML, expected id 41168) | ~60,288 / ~6,699 / ~16,746 | 54 feature tokens | 4 | ✓ | ~60 MB |
| Anchor | CIFAR-100 (torchvision) — outside the grid | 45,000 / 5,000 / 10,000 | 32×32 RGB | 100 | ✓ | ~170 MB |

Total on disk including retained raw archives and all processed tensors: **≈ 8–9 GB**
(the design memo's "≈ 7 GB" excludes retained archives; see Flags). Hard caps from
`research/constraints.md`: datasets ≤ 30 GB, everything ≤ 60 GB — margin is enormous.

**Why train/val/test and not the published two-way splits.** UCR/UEA and CIFAR ship only
train/test. Plateau-based stopping (the *primary* stopping rule — a fixed horizon masked
the tabular negative result until arXiv:2609.25541 removed it) needs a validation set that
is neither the training signal nor the endpoint. We therefore carve val out of the
published train split with a pinned seed, and **never touch the published test split for
anything but the final endpoint**. The published train/test boundary is preserved exactly
as downloaded — no re-rolling (experiment-design §1: "UCR/UEA default splits are used
as-is").

**Pre-listed alternates** (used only if a download breaks or a gate-3 timing rule ejects a
slot; any swap is logged in the pre-registration as a deviation):
StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian (UCR);
SpokenArabicDigits (UEA); SC-v2 12-class view (audio — weaker, flagged as same-source);
the remaining *classification* datasets on T-JEPA's benchmark list (arXiv:2410.05016),
cheapest first by pilot timing (named candidate: ALOI, ~108k rows — borderline vs the
~100k-row guideline, see Flags).

---

## 2. Acquisition: sources, loaders, licenses, pinning

**Why keyless-only sources.** `research/constraints.md` forbids paid/metered APIs and new
credentials. Every source below is plain keyless HTTPS, auto-downloadable from code, and
every byte that lands on disk is hashed into a manifest (§8) on first download
(trust-on-first-use, then pinned forever — a later re-download that hashes differently is a
hard failure, not a silent refresh).

### 2.1 Time series — UCR/UEA 2018 archives

- **Loader (pinned):** `aeon.datasets.load_classification(name, extract_path="data/raw/ucr_uea")`,
  which fetches the per-dataset zip from `https://timeseriesclassification.com` over HTTPS.
  Why aeon and not the monolithic `UCRArchive_2018.zip`: the per-dataset zips need no
  archive password, download only the ~50 MB we use, and aeon returns the archive's
  **default train/test split exactly as published** — which we must preserve. The
  monolithic zip (password published on the archive's own page) is the pre-listed fallback
  if the per-dataset endpoint breaks.
- **Version pin:** the "2018" archive versions of FordA, ElectricDevices, PenDigits (the
  only published versions on that host). The raw `.ts` files are kept immutable in
  `data/raw/`; their sha256 goes in the manifest.
- **License note:** the archive is free for research use; it carries no OSI license text.
  We record the archive's citation request in the manifest and cite the archive in the
  paper per its page (no arXiv ID is cited for it here, per the citation rule: only IDs
  already in `research/`).
- **Published counts to assert at download** (from experiment-design §1, re-verified at
  download and recorded in the pre-registration): FordA 3,601/1,320, len 500, 2 classes;
  ElectricDevices 8,926/7,711, len 96, 7 classes; PenDigits 7,494/3,498, 2 ch × len 8,
  10 classes. A mismatch aborts the pipeline and triggers the alternate-slot procedure.

### 2.2 Audio

- **SpeechCommands v2** — loader: `torchaudio.datasets.SPEECHCOMMANDS(root="data/raw/", download=True)`
  (fetches `speech_commands_v0.02.tar.gz`, ~2.4 GB; torchaudio verifies its built-in
  checksum — we additionally record our own sha256). **`AUDIO_BACKEND = "torchaudio"`
  (decided 2026-11-09, 06 §1.2): the class is used for the download/extract and for
  enumerating files, but never for decoding.** Since torchaudio 2.9, `torchaudio.load`
  (called by `SPEECHCOMMANDS.__getitem__`) requires TorchCodec, which we deliberately do
  not install; clips are read with `scipy.io.wavfile.read` and scaled by 1/32768, which
  gives the same float samples as `torchaudio.load(normalize=True)` for int16 PCM. Why
  not add the dependency: it needs system FFmpeg libraries to do what scipy does in two
  lines. **License: CC-BY-4.0** (stated in the
  archive's README; re-verified and recorded at download). **The 35-class variant is
  pinned in writing** here, as review 1 required: all 35 keyword folders are classes; the
  official `validation_list.txt` (9,981 clips) and `testing_list.txt` (11,005 clips) inside
  the archive define val and test; train = the remaining 84,843 clips. The two list files
  are themselves hashed into the manifest — they *are* the split.
- **AudioMNIST** — 30,000 WAV clips, 60 speakers × 10 digits × 50 repetitions. Loader:
  shallow clone of the canonical GitHub repository (expected `soerenab/AudioMNIST`; final
  URL verified at download) at a **pinned commit hash recorded in the manifest at gate 3**
  (experiment-design §1: "pinned release/commit"). License: the repository ships a license
  file; its identity is re-verified and recorded at download rather than asserted here from
  memory (see Flags). **Split (pinned):** speaker-disjoint — shuffle the 60 speaker IDs
  with `numpy.random.default_rng(0)`, assign the first 12 speakers to test (6,000 clips =
  the 80/20 split the design pins), the next 8 to val (4,000), the remaining 40 to train
  (20,000). Why speaker-disjoint: speaker identity is a shortcut feature; a random
  clip-level split would let the probe read speakers, not digits, and inflate every arm.

### 2.3 Tabular — OpenML, pinned by dataset id

- **Loader (pinned):** `sklearn.datasets.fetch_openml(data_id=<id>, as_frame=True, data_home="data/raw/openml")`
  — keyless HTTPS, cached under `data/raw/`. The three primary slots are the cheap end of
  T-JEPA's benchmark list (arXiv:2410.05016), restricted to **classification** sets (the
  primary endpoint is probe *accuracy*; regression sets like California Housing are a
  compute-class reference in the design memo, not slot candidates — see Flags) and to the
  ≤ 0.5 A100-h class, which review 1 showed is load-bearing (mid-range T-JEPA sets at the
  honest 3–8× A100→3050 conversion would cost ~10 h/cell and kill the budget).
- **Expected OpenML ids — verified at download against name, row count, and feature
  count, then frozen in the manifest:** Adult = 1590 (48,842 rows, 14 features: 6
  numerical + 8 categorical, 2 classes); Helena = 41169 (65,196 rows, 27 numerical
  features, 100 classes); Jannis = 41168 (83,733 rows, 54 numerical features, 4 classes).
  If any id resolves to different shapes, stop and resolve manually — never auto-accept.
- **License note:** all three are redistributed by OpenML as public datasets; the OpenML
  record's license field is copied into the manifest at download time.
- **Split (pinned):** stratified 80/20 train-pool/test with
  `sklearn.model_selection.train_test_split(stratify=y, random_state=0)`, then a stratified
  90/10 train/val split of the train pool (`random_state=0` again). Exact resulting counts
  are recorded in the manifest at gate 3 (the table in §1 shows the arithmetic).

### 2.4 Anchor — CIFAR-100

- **Loader:** `torchvision.datasets.CIFAR100(root="data/raw/", download=True)` (built-in
  md5 check; our sha256 recorded on top). **`VISION_BACKEND = "torchvision"`** (decided
  2026-11-09, 06 §1.2): `torchvision 0.29.2+cu132` installs beside the benchmarked
  `torch 2.15.0+cu132` without moving it, and `CIFAR100` imports. Had it failed, the
  fallback was `urllib` + `tarfile` + `pickle` on the official archive with the sha256
  recorded on first download. Split: published 50k/10k preserved; val = 5,000
  images stratified out of train (`rng(0)`), train = 45,000.
- **Why it exists:** the anchor ties our μ implementation to the theory's validated home
  regime — Drive-vs-Decay ran ViT-S/4 on CIFAR (arXiv:2610.02344). If mediator link L1
  fails *here*, our code is wrong, not the theory. It is outside the 24-cell grid and
  never enters H1–H5 scoring.

---

## 3. Preprocessing and tokenization, per domain

**Why tokenization is specified in the data doc and frozen at gate 1.** The tokenizer and
mask distribution are *inputs to μ*, not downstream conveniences (experiment-design §2).
Everything in this section is part of the gate-1 freeze: code-hashed and timestamped before
the first GPU run. The recipes are deliberately boring — mask-design science is explicitly
another paper's job (gap 6/9), and exotic choices here would just widen the forking-paths
surface review 1 attacked.

A shared convention across domains: **normalization statistics are always computed on the
train split only** and stored in the manifest, then applied identically to val and test.
Computing them on all splits would be a (mild, classic) leak.

### 3.1 Time series

| Step | Pinned choice | Why |
|---|---|---|
| Normalization | Per-series, per-channel z-normalization (mean 0, std 1 over the series' own samples; ε = 1e-8) | The UCR convention; idempotent on the (mostly pre-normalized) UCR 2018 data, and makes the three TS slots commensurable for μ's correlation spectra |
| NaN / length guard | Assert: no NaN/Inf, all series equal-length per dataset | FordA/ElectricDevices/PenDigits are equal-length and complete; the assert catches archive surprises, not expected data |
| FordA tokenization | First 496 samples (31 patches × 16), **the trailing 4 samples are dropped**; non-overlapping patch length 16 → **31 tokens** | 500 is not divisible by 16; the design table says "31 tok", which implies truncation — we pin truncation at the end, where FordA's spectral content is least informative (see Flags) |
| ElectricDevices | Patch length 8 → **12 tokens** | As designed (96/8 = 12, exact) |
| PenDigits | Patch length 1 per channel → 8 tokens/channel × 2 channels = **16 tokens**, each token = one (timestep, channel) sample; a learned channel embedding is added to each token (see `01-model.md`) | The design pins "per-channel patches + channel embedding" but not the patch length. With only 8 timesteps, patch 2 would leave 8 total tokens, which degenerates under span masking (one mean-span-4 mask ≈ half the sequence in one block). 16 tokens keeps the pinned mask distribution meaningful and gives μ a richer correlation spectrum. **Red-team cross-check 2026-11-09: `01-model.md` §2.2 pins the same patch length 1 → 16 tokens, and its §3.2 now carries this doc's time-aligned cross-channel masking — consistent.** |
| Mask distribution | Contiguous-span masking in **time**, ratio 0.5, mean span 4 tokens (geometric span lengths, clipped to the sequence); for PenDigits, masked timesteps are masked **in both channels simultaneously** | Ratio/span as designed. Time-aligned masking across channels prevents the trivial shortcut of copying the co-located visible channel instead of learning temporal structure |

### 3.2 Audio (both AU slots share one pipeline)

**Why 32×32:** the binding question fixes audio at a *pilot-chosen ≤ 32×32-equivalent*
tokenization; review 1 measured that 64×64 spectrograms would cost 17–21 h/cell and kill
the plan. The pilot procedure that fixes (and freezes) the final choice is §6; the
*parametrization* below is gate-1 frozen.

| Step | Pinned choice |
|---|---|
| Resample | 16 kHz mono (SC is natively 16 kHz; AudioMNIST 48 kHz → `torchaudio.transforms.Resample(48000, 16000)`; verified to run on the pinned `torchaudio 2.11.1+cu132`, 06 §1.2) |
| Duration | Exactly 1.0 s = 16,000 samples; shorter clips zero-padded at the right, longer clips center-cropped |
| Spectrogram | `torchaudio.transforms.MelSpectrogram`: n_fft 1024, win_length 1024 (Hann), hop_length 512, center=True → **32 frames**; n_mels **32**, f_min 0 Hz, f_max 8000 Hz, power 2.0 |
| Log + normalize | `log(mel + 1e-6)`; then per-mel-bin standardization using train-split mean/std (stored in manifest) |
| Storage | float16, shape (32, 32), precomputed **once** to `data/processed/` so training epochs are GPU-bound, not IO-bound (experiment-design §1) |
| Tokenization | 4×4 patches → 8×8 = **64 tokens** |
| Mask distribution | Time×frequency block masking, ratio 0.5, 4×4-token blocks: **two non-overlapping 4×4 blocks** per draw (top-left corners uniform on the 5×5 valid grid, rejection-sampled for overlap) → exactly 2 × 16 = 32 of 64 tokens masked, every draw (`01-model.md` §3.2, canonical — an exact masked count removes per-batch loss variance and makes the μ-side Monte Carlo cheaper to converge; an earlier draft here sampled blocks until ≥ 0.5 coverage, superseded) |

Arithmetic check for the frame count: with center=True, `n_frames = 1 + floor(16000/512) = 32`. ✓
Empirical check (2026-11-09, pinned torchaudio): the exact `MelSpectrogram` above applied to
`zeros(16000)` returns shape `(32, 32)`. Why this matters: the spectrogram is the
tokenizer's input, so its shape and semantics are gate-1 frozen; using torchaudio's own
transform (rather than a re-implementation) removes a whole class of "our mel differs
from the reference mel" errors. The WAV decoding that feeds it is the `scipy.io.wavfile`
path from §2.2.

### 3.3 Tabular

| Step | Pinned choice | Why |
|---|---|---|
| Numerical features | z-score with train-split mean/std; missing values → train-split median, imputation count recorded in manifest | Boring and standard; quantile tricks would add an unforced degree of freedom to the μ input |
| Categorical features | Stored as integer codes; the literal value `"?"` (Adult) is **its own category**, not missing. The tokenizer expands each code to a **one-hot raw token** with cardinality capped at 16: the 15 most frequent train-split levels keep their own slots, all rarer levels share the 16th (pooled) slot, and categories unseen in train map to that same pooled slot (`01-model.md` §2.2, canonical — μ's data-side spectrum needs an un-learned vector representation, and a bare integer index would impose a fake ordinal structure) | Adult's "?" is informative non-response; dropping or imputing it discards signal and changes published row counts |
| Tokenization | **One token per feature**, FT-Transformer-style: numerical → learned per-feature affine embedding; categorical → embedding lookup (see `01-model.md`) → Adult 14, Helena 27, Jannis 54 tokens | As designed (T-JEPA semantics, arXiv:2410.05016). Note Jannis' 54 tokens exceeds the design's "TS/tabular cells use ≤ 32 tokens" throughput aside — see Flags |
| Mask distribution | Random feature-subset masking, ratio 0.5 (uniform over features, resampled per step) | T-JEPA semantics (arXiv:2410.05016), as designed |

### 3.4 Anchor (CIFAR-100)

32×32 RGB, per-channel standardization with train-split statistics, patch 4 → 64 tokens,
I-JEPA-style multi-block masking at our scale's defaults (arXiv:2301.08243; exact block
geometry pinned in `01-model.md` alongside the μ transcription it feeds). No augmentation
anywhere in this project beyond the masking itself — augmentation policy would be another
untracked knob inside μ's data-side term.

---

## 4. Split construction, mechanically

Every split is materialized as an **explicit index file** (`.json`, sorted integer indices
into the processed arrays, plus the generation seed and library versions), and the index
files are hashed into the manifest. Loaders consume index files; nothing re-derives a split
at run time. This is what makes "pinned split, seed 0" an artifact instead of a promise.

| Dataset | Train | Val | Test | Rule |
|---|---|---|---|---|
| FordA | 3,241 | 360 | 1,320 | published test kept; val = stratified 10% of published train, `rng(0)` |
| ElectricDevices | 8,033 | 893 | 7,711 | same rule |
| PenDigits | 6,745 | 749 | 3,498 | same rule |
| SpeechCommands v2 | 84,843 | 9,981 | 11,005 | official list files, hashed; 35 classes |
| AudioMNIST | 20,000 (40 spk) | 4,000 (8 spk) | 6,000 (12 spk) | speaker-disjoint, `rng(0)` over speaker ids |
| Adult / Helena / Jannis | 72% | 8% | 20% | stratified 80/20 then 90/10 of the 80, both `random_state=0` |
| CIFAR-100 | 45,000 | 5,000 | 10,000 | published test kept; val stratified from train, `rng(0)` |

Disjointness, class coverage (every class present in every split — for Helena's 100
classes the stratified splitter guarantees it), and exact counts are asserted by the
integrity suite (§8) at every training-run start.

---

## 5. What the μ pipeline (and the H5 controls) consume

This section defines the **data-side interface** of the μ pipeline. The mathematics of
μ = γ/σ itself (arXiv:2610.02344) is specified in `07-mu-estimator.md` (summarized in
`01-model.md` §6.3). It is written from the paper's equations, with the released
Drive-vs-Decay code (`jose-melo/drive-vs-decay`) run as a test oracle rather than
transcribed (Flag 10). Everything here
is gate-1 frozen: part of the code hash, computed at P0 on CPU, before any GPU run.

### 5.1 Inputs per cell (dataset × backbone recipe)

- **Token tensors:** the exact tokenized **train-split** tensors produced by §3's pipeline —
  the same code path training uses, not a re-implementation. Dtype float64 for spectrum
  work (CPU; RAM is ample: the largest token tensor, SC at 84,843 × 64 tokens × 16 dims,
  is ~700 MB in float64).
- **Sample cap:** min(n_train, 20,000) samples, drawn uniformly with `rng(0)` and the index
  list hashed (only SC exceeds the cap). Why a cap: μ needs covariance-level statistics;
  20k samples estimate a ≤ 64-token correlation spectrum to far better precision than any
  downstream quantity we compare μ against.
- **Mask draws:** the pinned per-domain mask distribution (§3), sampled with a dedicated
  generator `rng(12345)`, **M = 1,024 draws** per cell, used to estimate the
  visible↔masked cross-correlation statistics the data-side term needs.
- **Predictor-side inputs:** the pinned predictor parametrization of the cell's backbone
  recipe at init — a seeded ensemble of **64 init draws**, mean-aggregated, per
  `01-model.md` §6.3 — supplied by `01-model.md`'s recipe definitions; no data flows
  into this term.

### 5.2 Outputs per cell (consumed by `04-evaluation.md`)

- Primary aggregation: **unstable-mode count** #{i : μᵢ > 1}.
- Pre-listed secondaries (reported, never promoted): max μᵢ, fraction of modes with μᵢ > 1.
- Side-ablated variants for H5: data-side-only μ and predictor-side-only μ (definitions in
  `01-model.md`; they reuse this section's inputs unchanged).
- The raw data-side eigenspectrum per cell — reused by two H5 controls so that "it's just
  the spectrum" is tested against *literally the same spectrum μ saw*: the spectral-decay
  slope and (indirectly) intrinsic dimension; exact control definitions live in
  `04-evaluation.md` §6.

### 5.3 The medprobe subset (mediator instrumentation)

Each dataset gets a fixed **2,048-sample** subset of its train split (`rng(0)`, indices
hashed), called `medprobe`. Every pretraining run embeds `medprobe` at the pinned snapshot
schedule and SVDs the result (see `04-evaluation.md` §5). Why fixed and shared across all
runs of a cell: rank trajectories are only comparable across arms/seeds if they are
measured on identical samples. 2,048 is large enough for stable spectra of ≤ 256-dim
embeddings and small enough that a snapshot costs seconds (within the budgeted ~3%
mediator overhead, experiment-design §6 row 14). All train splits exceed 2,048 samples
(smallest: FordA at 3,241). ✓

---

## 6. The audio tokenization pilot: procedure and freeze

**The problem.** The binding question says audio runs at a "pilot-fixed ≤ 32×32-equivalent
tokenization." But the μ pipeline — which depends on the tokenizer — freezes at gate 1,
*before* the pilot (gate 2). Naively "let the pilot pick the tokenizer" would reopen
exactly the garden of forking paths the gate-1 freeze exists to close.

**The resolution (pinned).** The pilot never chooses *how* to tokenize — it chooses, by a
**timing-only rule**, among candidates that were fully enumerated, μ-scored, and frozen at
gate 1. Since μ for every candidate is already on file before the pilot runs, and the
selection rule reads only wall-clock measurements (never μ, never any accuracy), the
choice cannot be bent toward a favorable prediction.

**The frozen candidate list** (all satisfy ≤ 32×32-equivalent: ≤ 1,024 time–freq bins,
≤ 64 tokens; all use §3.2's pipeline unchanged):

| Candidate | Definition | Expected SC pretrain cost (planning, replaced by pilot measurement) |
|---|---|---|
| SC-A (default) | Full SC train split (84,843 clips), 32×32, patch 4 | ~3.7 h/run (experiment-design row 8) |
| SC-B | Same tokenization; stratified 50% subsample of the train split, `rng(0)` | ~1.9 h/run |
| SC-C | Same tokenization; stratified 25% subsample, `rng(0)` | ~1.0 h/run |

Subsampling (not re-tokenizing) is the pre-listed degradation path, exactly as the risk
register specifies ("pilot may subsample SC… instead of re-tokenizing"). Why: shrinking
the sample count leaves the tokenizer — and therefore the *meaning* of the μ prediction —
unchanged; only estimation noise grows. AudioMNIST always runs in full (it is 4× cheaper).

**The measurement (P1, gate 2).** One B1 pretrain run on SC-A, ≤ 30 epochs, measuring
steady-state seconds/epoch after warm-up (and VRAM peak). Projected full-run cost =
80-epoch cap × measured s/epoch + probe overhead; subsample candidates scale by their
sample fraction (verified with one short confirmation run of the chosen candidate only if
a subsample is selected).

**The frozen selection rule (gate-1 text, applied verbatim at gate 3):** choose the first
candidate in the order A → B → C whose projected P4 block (9 pretrain runs + 15 scratch
runs) keeps the **re-budgeted whole-grid total ≤ 180 GPU-h** (decision-memo change 1). If
none does, the **pilot-budget trigger** fires and the project switches to the fallback per
decision-memo §5 — that outcome is also pre-registered, not a judgment call.

**The freeze record (gate 3).** The pre-registration appends: chosen candidate, measured
s/epoch, projected block cost, re-budgeted grid total, and the (already-filed) μ values of
the chosen candidate marked as *the* audio predictions. After gate 3, re-tokenization or
re-subsampling is prohibited; any violation is a pre-registration deviation and must be
reported as such in the paper.

---

## 7. Download and caching layout under `data/`

Everything lives under the repo's `data/` directory (git-ignored; `06-engineering.md`
covers backup). Three zones with different mutability rules:

```text
data/
├── raw/                      # IMMUTABLE after first download (chmod a-w)
│   ├── ucr_uea/              #   per-dataset .ts files via aeon
│   ├── SpeechCommands/       #   torchaudio layout (archive + extracted)
│   ├── audiomnist/<commit>/  #   shallow clone at pinned commit
│   ├── openml/               #   sklearn fetch_openml cache (data_home)
│   └── cifar-100-python/     #   torchvision layout
├── processed/                # DETERMINISTIC: delete + regenerate must be byte-identical
│   └── <dataset>/<prep_version>/
│       ├── train.npz  val.npz  test.npz     # tokidx-ready arrays (float16 spectrograms,
│       │                                    #   float32 series/features, int64 labels)
│       ├── splits/{train,val,test}.json     # explicit index files (§4)
│       ├── medprobe.json                    # the 2,048-sample mediator subset (§5.3)
│       ├── mu_subsample.json                # the ≤20k-sample μ subset (§5.1)
│       └── norm_stats.json                  # train-split normalization statistics
└── manifests/
    └── <dataset>.json        # the integrity record (§8) — committed to git
```

Rules: (i) `raw/` is written exactly once, then made read-only; (ii) `processed/` is keyed
by `prep_version` (a short hash of the preprocessing code + config — bump it and old
artifacts are kept, never overwritten, so a mid-project preprocessing fix can't silently
mix generations); (iii) `manifests/` is small JSON, committed to git, so the data
provenance travels with the code history and the gate-1/gate-3 freezes are auditable
diffs. RAM note: everything except the two audio sets loads fully into RAM at run start
(31 GB system RAM; the largest non-audio processed file is < 100 MB); audio trains from
the precomputed float16 spectrogram arrays, which also fit in RAM (~220 MB) — the 20 CPU
cores are for tokenization-time preprocessing only, never a training-time bottleneck.

---

## 8. Integrity checks

**Why hashes and not vigilance.** Runs span weeks on a crash-prone laptop
(`research/constraints.md`); the only way "pinned" survives that is if every artifact can
prove its own identity. The manifest is the contract; the check suite enforces it.

### 8.1 Manifest schema (one JSON per dataset, committed)

```json
{
  "name": "FordA",
  "slot": "TS-1",
  "source_url": "https://timeseriesclassification.com/...",
  "loader": "aeon==<version from uv.lock>",
  "retrieval_date": "2026-11-XX",
  "license_note": "free for research; archive citation recorded",
  "raw_sha256": {"FordA_TRAIN.ts": "…", "FordA_TEST.ts": "…"},
  "published_counts": {"train": 3601, "test": 1320, "length": 500, "channels": 1, "classes": 2},
  "split_counts": {"train": 3241, "val": 360, "test": 1320},
  "split_sha256": {"train": "…", "val": "…", "test": "…", "medprobe": "…", "mu_subsample": "…"},
  "prep_version": "…",
  "processed_sha256": {"train.npz": "…", "val.npz": "…", "test.npz": "…"},
  "norm_stats_sha256": "…",
  "class_histogram": {"train": "…", "val": "…", "test": "…"}
}
```

### 8.2 The check suite (runs at: first download; gate-1 freeze; every training-run start)

1. **Raw hashes match the manifest** (trust-on-first-use at first download; immutable
   after). Any mismatch is a hard abort — a changed upstream file means the pinned version
   no longer exists, which is an alternate-slot event, never a silent re-pin.
2. **Published counts match** the pre-registered table (§1/§2.1) — classes, lengths,
   channels, rows.
3. **Split sanity:** index files hash-match; splits pairwise disjoint; union = full
   dataset; every class present in every split; AudioMNIST speaker sets pairwise disjoint
   (checked from filenames); SC splits exactly reproduce the official list files.
4. **Tensor sanity:** no NaN/Inf; dtypes and shapes as specified; spectrogram arrays within
   plausible log-mel range; label sets dense in [0, C).
5. **Determinism audit (gate 1, once):** delete `processed/`, regenerate, byte-compare
   hashes. This is what certifies that the μ pipeline's inputs are reproducible from
   `raw/` + code alone.
6. **Freeze audit (gate 1):** the sha256 of the full tokenizer + mask + μ-input code path
   and of all manifests is recorded in the pre-registration document with a timestamp —
   this is the code hash the research question's binding wording refers to.

---

## Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions); body text above reflects the rulings (PenDigits: 01-model now
matches this doc's time-aligned rule; FordA: all docs truncate; audio mask: this doc now
matches 01-model's exact-two-blocks rule).**

1. **PenDigits patch length is not pinned in `experiment-design.md`** ("per-channel
   patches + channel embedding", no number). This doc pins patch length 1 → 16 tokens with
   time-aligned cross-channel masking (§3.1, rationale given). Cross-check against
   `01-model.md`'s PenDigits recipe; if it pinned differently, one of us must move before
   gate 1.
2. **FordA 500/16 is not integral.** The design's "31 tok" implies truncation; we pin
   dropping the trailing 4 samples (§3.1). Verify no sibling doc pads instead of truncates.
3. **Jannis has 54 feature tokens**, contradicting the design's throughput aside that
   "TS/tabular cells use ≤ 32 tokens" (experiment-design §6). VRAM is a non-issue, but the
   tabular timing row (#10) may be optimistic for Jannis; the gate-2 pilot measures it
   anyway, and gate 3 may swap Jannis for a cheaper T-JEPA-list classification set under
   the existing rule. No doc change needed — but the red team should confirm the pilot
   covers Jannis explicitly.
4. **"California-Housing-class" in the design's TAB row is read here as a compute-class
   descriptor, not a slot candidate** — California Housing is a regression set and the
   primary endpoint is probe accuracy, so slots are restricted to classification sets
   (§2.3). If the designers meant it as a literal candidate, the endpoint definition in
   `research-question.md` (probe accuracy, balanced sign) contradicts it; we follow the
   endpoint.
5. **Disk total:** the design's "≈ 7 GB" appears to exclude retained raw archives;
   with the immutable-raw policy the realistic footprint is ≈ 8–9 GB (§1). Harmless
   (≪ 30 GB cap) but the pre-registration should quote the larger number.
6. **AudioMNIST licensing is asserted nowhere upstream** (the design pins only SC's
   CC-BY-4.0). We record the repo's license file at download (§2.2) rather than assert it
   from memory. If the license proves research-restrictive, AudioMNIST must be swapped for
   the pre-listed alternate (SpokenArabicDigits is the nearest audio-adjacent UEA option,
   or the SC 12-class view with its same-source caveat) — red team should decide whether
   that swap rule needs to be in the pre-registration text explicitly.
7. **Gate ordering for the audio pilot** (μ frozen at gate 1 vs tokenization pilot-fixed at
   gate 3) is resolved here by pre-listing candidates SC-A/B/C, μ-scoring all of them at
   P0, and a timing-only selection rule (§6). Confirm this matches the decision memo's
   intent for changes 1–2; the pre-registration must contain the candidate table and the
   selection rule verbatim.
8. **Validation splits are this doc's operationalization** — the experiment design mandates
   plateau stopping on "a validation metric" but never constructs val splits. The 90/10
   (TS/anchor) and official/speaker/stratified (audio/tabular) rules in §4 are new pinned
   content; cross-check that `02-training.md`'s plateau rules consume exactly these splits
   and that Arm S's compute cap accounting does not assume the full published train split.
9. **Audio/vision backend decision (Phase 1 Task 1, 2026-11-09).** `AUDIO_BACKEND =
   "torchaudio"` and `VISION_BACKEND = "torchvision"` (06 §1.2), edited into §2.2, §2.4
   and §3.2. The pre-decided rule's pass criteria only checked that
   `SPEECHCOMMANDS` *exists*; `SPEECHCOMMANDS.__getitem__` actually fails without
   TorchCodec, so §2.2 now decodes WAVs with `scipy.io.wavfile`. Red team: confirm that
   this hybrid (torchaudio transforms + download, scipy decode) is acceptable, rather
   than forcing the all-stdlib `AUDIO_BACKEND="stdlib"` branch.
10. **μ mathematics now lives in `07-mu-estimator.md` (Phase 1 Task 2, 2026-11-09).**
    The §5 pointer was updated: oracle, not transcription (07 D14). The data-side inputs
    this section pins are unchanged. Proposed adjudication: `99-redteam-report.md` §6.
