# 06 — Engineering: the Substrate

**Role:** architecture spec (engineering) · **Date:** 2026-11-09
**Binding inputs:** `research/constraints.md` (hardware + tooling boundaries),
`research/question/experiment-design.md` (what must run), `05-experiments.md` (how runs
are named, gated, and recorded — this document builds the machine that executes that
plan). Project conventions: `CLAUDE.md` (uv venv, local-only tracking, checkpoint/resume
mandatory, no Claude on commits).
**Citation discipline:** every arXiv ID below already appears in `research/` files.

---

## 0. Engineering philosophy

The scientific product of this project is a pre-registered measurement, so the code's job
is to be a **trustworthy instrument**: boring, inspectable, deterministic where it matters,
and able to survive three weeks of 24/7 operation on a consumer laptop that will sleep,
crash, throttle, and run out of disk at least once each. Three consequences drive every
choice below:

- **Plain artifacts over frameworks.** Flat YAML, CSV, JSONL, and ~hundred-line modules we
  fully understand beat configurable machinery we half-understand. When a reviewer asks
  "what exactly ran?", the answer must be a file, not a framework's runtime behavior.
- **Resumability is a correctness property, not a convenience.** Any run, killed at any
  moment, must continue to the same result (within the determinism scope of §6). The
  study's compute-matching rules depend on runs finishing; a run that cannot resume is a
  budget leak and a bias source (which runs die is not random — long ones die more).
- **Measurement before trust.** The GPU is benchmarked, the thermals are logged, the
  throughput is watched. Any number used for planning must be measured on this machine
  (constraints.md's central lesson: A100-hours are never 3050-hours).

---

## 1. Environment: uv, pins, and the fingerprint

### 1.1 Current state and the materialize-from-venv procedure (executed 2026-11-09, Phase 1 Task 1)

`.venv/` held **torch 2.15.0+cu132** on CPython 3.12 (uv-managed) before the project had
a `pyproject.toml` or `uv.lock`. That meant the environment that produced the benchmark
numbers in constraints.md was *unreproducible by construction*. The fix was done in this
order, and the order matters:

1. **Snapshot the working env as evidence**: `uv pip freeze --python .venv/bin/python >
   env/freeze-2026-11-09.txt` (committed). The venv was created by uv and has **no pip**,
   so the earlier draft's `python -m pip freeze` cannot run; `uv pip freeze` reads the same
   installed-distribution metadata. This file is the "what did the benchmark actually
   run on" record, independent of whatever the lock later says.
2. **Test the optional libraries in a throwaway venv, never in `.venv`** (§1.2 records
   the outcome). Installing `torchaudio`/`torchvision` can drag `torch` to a different
   build, and the benchmarked build is the one thing we may not move; an experiment that
   can break the canonical env must not run inside it.
3. **Write `pyproject.toml` + `.python-version` (3.12) and lock with `uv lock`**, pinning
   `torch` to exactly what the venv has. The pyproject is written to match the venv, not
   the other way round, so the benchmarked environment stays canonical.
4. From then on, **`uv sync --frozen` is the only sanctioned way to materialize the env**.
   `--frozen` means "install exactly `uv.lock`, never re-resolve"; plain `uv sync`/`uv run`
   may silently re-lock. For the same reason the Makefile's `check` target uses
   `uv run --frozen`.

**What "the same torch" means, verified rather than assumed.** The venv's torch wheel was
installed from PyPI (its wheel metadata says `2.15.0`; its `torch/version.py` says
`2.15.0+cu132`), while the lock takes torch from the `cu132` index, where the wheel is
labelled `2.15.0+cu132`. Those are two *labels*; the question that matters is whether the
bytes differ. A sha256 over every file under `torch/` (excluding `*.pyc`), computed over
the old `.venv` and over a fresh install from the cu132 index, was identical, so
`torch.__version__ == "2.15.0+cu132"` and `torch.version.cuda == "13.2"` hold byte for
byte after the sync. The sync reinstalls the torch *package* (label change) but not
different *contents*.

**Dependency solver outcome that the pin list must record.** `aeon 1.6.0` caps
`numpy<2.5`, `scipy<1.18`, `pandas<3.1` and (through `numba<0.64`) in practice
`numpy<2.4`. The lock therefore resolves **numpy 2.3.5, scipy 1.17.1, pandas 3.0.6**,
below the venv's numpy 2.5.4. We accepted this because it happens *before* gate 1, so
every number the μ pipeline ever commits is produced on the locked stack; the only cost is
that the freeze file's numpy no longer matches the lock, which is exactly what the freeze
file is for (see Flags).

### 1.2 Pin policy

| Layer | Policy | Why |
|---|---|---|
| Python | `==3.12.*` via `.python-version` | interpreter drift changes hash seeds, pickle formats, stdlib behavior |
| torch stack | exact pins: `torch==2.15.0` (+cu132 build), `torchaudio==2.11.1`, `torchvision==0.29.2` from the same CUDA index, declared via `[[tool.uv.index]] … explicit = true` + `[tool.uv.sources]` (explicit means only these three packages may be fetched from that index) | the numerical stack is part of the measurement; identical configs differ by up to 4 probe points across GPU types (arXiv:2609.32481) — we do not add *software*-version variance on top. **Never upgraded during the study window**, including security releases; the window is ~4 weeks |
| NVIDIA driver / CUDA userspace | recorded, not managed: driver version logged in every run's `meta.json`; OS driver upgrades deferred until after the run window (user action) | a driver swap mid-grid would silently fork the env fingerprint |
| Scientific libs | exact pins in `pyproject.toml`, resolved into `uv.lock` (committed) | lockfile is the reproduction contract |
| Dev tools (pytest, ruff) | pinned in a `[dependency-groups] dev` group | test behavior should not drift either |

Dependency set as pinned (each had to pass the "would a 100-line stdlib solution do?"
test before entering `pyproject.toml`; versions are the 2026-11-09 resolution):

| Package | Pin | Why it is here |
|---|---|---|
| `torch` | `2.15.0` (+cu132 from the cu132 index) | models, training |
| `torchaudio` | `2.11.1` (+cu132) | `MelSpectrogram` and `Resample` for the audio tokenizer (03 §3.2) |
| `torchvision` | `0.29.2` (+cu132) | `CIFAR100` download/parse (03 §2.4). *Phase 1 does not use it:* `cifar.py` takes the stdlib path on the same bytes (03 §2.4; Flag 10) |
| `numpy` / `scipy` / `pandas` | `2.3.5` / `1.17.1` / `3.0.6` | μ core is numpy/scipy only (`scipy.linalg.eigh`, 01 §6.6); pandas for results handling. Held below latest by aeon's caps (§1.1) |
| `scikit-learn` | `1.9.1` | `fetch_openml` by dataset ID + stratified splits (03 §2.3) |
| `aeon` | `1.6.0` | UCR/UEA download + published-split loading (`aeon.datasets.load_classification`, 03 §2.1); the earlier hand-rolled `.ts` parser was dropped because aeon returns the archive's default split exactly as published. *Since the Task 7 fix round, aeon parses only.* Its pinned `tsc_zenodo` table supplies the record ids, and the download is `fetch_aeon`'s (§2.1 note (3); Flag 12) |
| `pyyaml`, `threadpoolctl` | `6.0.3`, `3.8.0` | configs (§3); `threadpoolctl` lets the μ entrypoint read back and assert the BLAS thread count |
| dev: `pytest`, `ruff` | `9.2.0`, `0.17.4` | `[dependency-groups] dev` |

`tensorboard` from the earlier plan is **not** pinned yet: nothing imports it, and an
unused dependency is pure liability over a 4-week unattended window; it is added in the
task that first logs scalars. Notably absent by design: Hydra/OmegaConf (§3), any
experiment-tracking service client (constraints.md: local only), `tsai`, and `torchcodec`
(see below).

**Audio/vision backend decision (the "pre-decided rule", applied 2026-11-09).** The data
layer was specced around `torchaudio` and `torchvision` loaders. Rather than assume they
work with the benchmarked torch, they were tested in a throwaway venv with the pass
criteria written down in advance (CPU only, no GPU work). A library that passes is pinned
and its loader used; a library that fails is replaced by a stdlib/scipy implementation.

| Criterion (throwaway venv, `torch 2.15.0+cu132`) | Result |
|---|---|
| `torch.__version__ == "2.15.0+cu132"` after installing both libraries | pass |
| `MelSpectrogram(16000, n_fft=1024, win_length=1024, hop_length=512, n_mels=32, f_min=0, f_max=8000, power=2.0)(zeros(16000)).shape == (32, 32)` | pass |
| `Resample(48000, 16000)` runs | pass |
| `torchaudio.datasets.SPEECHCOMMANDS` exists | pass |
| `torchvision.datasets.CIFAR100` importable | pass |

**`AUDIO_BACKEND = "torchaudio"`, `VISION_BACKEND = "torchvision"`.** One practical
finding is carved out of the audio decision, because the written criteria only tested that
the dataset class *exists*: since torchaudio 2.9, `torchaudio.load` is a thin wrapper over
**TorchCodec**, which is not installed, and `SPEECHCOMMANDS.__getitem__` calls it (checked:
it raises `ImportError: TorchCodec is required`). The constructor and its download path
work; item decoding does not. We do **not** add `torchcodec` (a new dependency that also
needs system FFmpeg libraries, to read 16 kHz mono PCM WAVs that
`scipy.io.wavfile.read` already reads in two lines). So the audio rule is: *transforms and
the SC download come from torchaudio; WAV decoding is `scipy.io.wavfile.read`, scaled by
1/32768 for int16 (identical to `torchaudio.load(normalize=True)`)*, and the dataset's
`__getitem__` is never called. The data task (Task 8) implements it that way.
*As implemented (Task 8 fix round; Flag 10):* the SC archive is not downloaded through
torchaudio either. `speech.py` fetches it with `download.fetch_url` (resumable, checked
against the sha256 in torchaudio's checksum table) and extracts it with `tarfile`
(03 §2.2). torchaudio supplies only the transforms.

### 1.3 The environment fingerprint

`env_fingerprint` (a column of `results.csv`, 05 §6) = sha256-12 over the concatenation
of: `torch.__version__`, `torch.version.cuda`, cuDNN version, GPU name, NVIDIA driver
version, and the hash of `uv.lock`. The runner computes it at launch and writes it to
`runs/{run_id}/meta.json`. **Rule: rows with different fingerprints are never silently
pooled** — if the fingerprint ever changes mid-study (it should not), the analysis must
treat it as a cohort boundary and disclose it. This is the cheap insurance against the
"something was updated in week 3" failure mode.

---

## 2. `src/` layout

### 2.1 Modules and responsibilities

One installable package, `src/jepa_mu/`, imported as `jepa_mu` (added to `pyproject.toml`
as the project package; `uv pip install -e .` via `uv sync`).

```
src/jepa_mu/
  data/        # datasets, tokenizers, masks, manifests
    registry.py        # slug -> loader; download + SHA-256 manifest verification
    ucr.py uea.py speech.py audiomnist.py tabular.py cifar.py
    ts_common.py       # shared UCR/UEA fetch + preprocessing (z-norm, R4a/R4b), in HELPER_MODULES
    tokenizers.py      # per-domain tokenizers (experiment-design §2) — FROZEN at gate 1
    masks.py           # mask distributions per domain — FROZEN at gate 1
    spectro.py         # one-off log-mel precompute to disk (float16 cache)
  mu/          # the μ pipeline — FROZEN at gate 1, together with its computed import closure (05 §4.2 item 1)
    spectrum.py        # token-correlation spectra under tokenizer+mask (CPU, float64)
    predictor_side.py  # predictor-parametrization term at init
    aggregate.py       # unstable-mode count (primary), max μ, fraction μ>1, side ablations
    controls.py        # H5 trivial baselines: size, spectral slope, intrinsic dim (MST, arXiv:2606.03338)
    reader.py          # μ's train-only data reader: manifest + train.npz + index files, sha256-checked (03 §7)
    predict.py         # writes prereg/predictions-v1.csv for the candidate pool
    verify.py          # `python -I -m jepa_mu.mu.verify`: full re-run + bitwise diff vs committed outputs (01 §6.6)
  models/      # three backbone families (experiment-design §3)
    encoders.py        # b1 ViT-Tiny-class / b2 Conv-TCN / b3 Mixer
    predictors.py      # narrow ViT-style predictors per family
    ema.py             # EMA teacher (no grads, no optimizer state)
    param_report.py    # exact per-domain parameter tables, committed at gate 1 (01 §8)
  train/
    jepa.py            # EMA-teacher masked-latent JEPA loop (I-JEPA-class: arXiv:2301.08243, EB-JEPA stack: arXiv:2602.03604)
    supervised.py      # matched scratch loop
    stopping.py        # plateau rule (pinned patience) + epoch cap + compute cap
    checkpoint.py      # atomic save/load incl. all RNG states (§6, §8)
  mediators/
    snapshots.py       # cached-embedding SVDs: RankMe (arXiv:2210.02885) + centred variant (arXiv:2610.09647), realized unstable count
  eval/
    features.py        # frozen-feature cache at the pre-registered layer
    linear_probe.py    # +BN head (arXiv:2304.03456, 2407.12210), 3 probe seeds
    knn.py             # k in {10,20,200}, cosine (arXiv:2407.12210)
    attentive.py       # once-per-domain attentive-probe delta (arXiv:2506.10178)
    retrieval_audit.py # retrieval audit: MRR vs permutation null (arXiv:2608.20516)
  analysis/
    results_io.py      # schema-validated, locked, append-only results.csv writer (05 §6)
    scorecard.py       # H1–H5 + mediator links + variance decomposition; --interim mode
    stats.py           # Spearman, cluster bootstrap, balanced sign accuracy, disattenuation
  runner/
    resolve.py         # YAML merge -> typed RunConfig dataclass (§3)
    run.py             # execute one run_id: preflight, train, eval, append rows
    queue.py           # consume queue.csv; supervision, heartbeats, auto-resume (§8)
    budget.py          # GPU-h ledger; projections for the §5.5 budget gate
  monitor/
    gpu_log.py         # nvidia-smi sidecar (§5)
    disk.py            # disk watchdog + cache GC (§8)
  utils/
    seeding.py hashing.py log.py
```

**Phase-2 code and the frozen set.** All code written after the freeze (training, probes,
evaluation, the runner) must live outside `src/jepa_mu/mu/`, `data/tokenizers.py`,
`data/masks.py` and every other file `jepa_mu.mu.verify.frozen_paths()` lists, and no
frozen file may import it. The closure is computed from `mu/*.py` and its imports, so a new
file in `mu/` or a new import from the frozen set changes the set, and
`jepa_mu.mu.verify --hash-only` then exits 1 (`UNLISTED <path>`, or `MISMATCH` for an edit)
against `prereg/MANIFEST-v1.sha256`. Every Phase-2 run's preflight runs that check.

Phase-2 code never imports `jepa_mu.mu.predict`, because importing it pins the BLAS and
OpenMP thread counts to 1 for the whole process (`predict.py:110–112`, frozen). It uses its
own YAML loader. A test asserts that the runner's import graph excludes it. Future `verify`
runs use `env -i` plus the pinned variables, because `OPENBLAS_CORETYPE` and
`NPY_DISABLE_CPU_FEATURES` are not pinned by the frozen code.

`tools/` keeps thin entrypoints (`gen_configs.py`, `runqueue.py`, `smoke.py`, `gc.py`,
`bench_gpu.py`) that parse argv and call into the package — logic lives in `src/`, where
it is importable and testable.

**Adding a dataset (Phase 1 Task 6).** A dataset is one `register(DatasetEntry(...))` call
in its own module, listed in `ENTRY_MODULES` in `data/registry.py`. Its `prep` writes the
03 §7 files with `data/io.write_npz` (never `np.savez`, whose zip header carries a
timestamp) and `splits.write_index_file`, plus `observed_counts.json` and, optionally,
`manifest_extra.json` (`label_map`, level maps). `prep_version` hashes the prep, its module
and the shared helper modules; a rebuild under an unchanged `prep_version` must reproduce the
committed manifest's hashes. The full contract is the `registry.py` module docstring.

`prep_version` hashes only the prep's own module plus the fixed `HELPER_MODULES` list in
`registry.py`. A prep that calls any other shared module must therefore append that module to
`HELPER_MODULES` (kept sorted), or an edit to it would change the processed bytes without
changing the `prep_version`. The time-series loaders did exactly this: `ucr.py` and `uea.py`
declare the pool rows and `jepa_mu.data.ts_common` does the work, so `ts_common` is on the list.
The audio loaders (`speech.py`, `audiomnist.py`) work the same way: `jepa_mu.data.spectro` (WAV
decode, resample, `fix_length`, log-mel, per-mel z-score, the npz/index writers) is on the list too.
`spectro` imports torch and torchaudio lazily, inside functions, so that listing it does not pull
torch into the mu core or into the time-series loaders when `prep_version` reads its source.
The price is that an edit to a helper re-versions every dataset, and the same goes for a
comment edit in a dataset's own module (it re-versions every dataset that module defines). That
is accepted: a spurious new generation is cheap, a silent one is not.

**Tabular and anchor loaders (Phase 1 Task 9).** The OpenML loaders (`tabular.py`) and the CIFAR-100 anchor (`cifar.py`) add no
helper module: the only shared code they call beyond the lists above is `ts_common.label_map`, which
is already on the list, and CIFAR needs only `io`, `splits`, `hashing` and `numeric`. `cifar100` is
the one anchor dataset; the 17 `cifar100ctx*` / `cifar100pis*` smoke slugs are mu cells over its
arrays and have no registry entry. The tabular manifest contract that the frozen tokenizer (Task 4)
reads is the `manifest["tabular"]` object documented in the `tabular.py` module docstring (column
orders, level strings in code order, train-split level counts, imputation counts). The one-hot slot
rule is derived from those counts by the tokenizer, never stored.

**Raw-tree record and downloads (Phase 1 Task 8 fix round).** Two registry details matter to
every fetcher. (1) A raw tree of 1,000 files or fewer is recorded in the manifest as the per-file
`raw_sha256` map; a larger one (SpeechCommands: ~105,800 clips) is recorded as `raw_tree_sha256`
(sha256 of the sorted `"<relpath>\t<sha256>\n"` lines) plus `raw_file_count`. Check 1 is the
same either way (any changed, missing or extra file changes the digest); only the diagnostic is
coarser, and it keeps the committed manifests small. (2) Big downloads go through
`data/download.fetch_url`: resumable (HTTP `Range`), retried with backoff, sha256-verified, and
cached in `<data_root>/downloads/`, which is outside every raw dir and therefore never hashed.
`download.py` is fetch-only (no `prep` calls it), so it is deliberately not in `HELPER_MODULES`;
a fetcher's own module is a prep module and re-versions its rows when edited.
(3) The UCR/UEA rows use `fetch_url` too, not aeon's downloader: `fetch_aeon` reads the Zenodo
record JSON, downloads every file through `fetch_url` and checks each against the record's own
`size` and md5 (aeon's reader cannot tell a dropped connection from a finished file, and a
truncated `.ts` would otherwise be TOFU-pinned); aeon only parses, and both splits must parse
before the raw tree is hashed.
(4) *The `raw_digest` hook (Phase 1 Task 9 fix round; Flag 11).* A `DatasetEntry` may carry
`raw_digest(raw_dir) -> {name: sha256}`, and check 1 then records and compares that dict in
place of the per-file map. The `RAW_LIST_MAX` rule is unchanged. The OpenML rows use it:
`tabular.raw_digest_tab` returns the sha256 of the decompressed ARFF plus the sha256 of a
canonical projection of the data-defining metadata (03 §8.2 check 1 lists the fields).
Every other entry has no hook, so its manifest is byte-identical to one written before the
hook existed. The hook exists because OpenML's cache holds metadata that the publisher may
edit without changing the data. Hashing it would force an alternate-slot event on a fresh
checkout.
(5) *Arrays and the loader API.* A processed split holds `x` and `y`, plus `cat` for
tabular rows. `registry.load_arrays` returns all of them after re-hashing the file, and
`load_split` returns `(x, y)` (03 §7). That is the path of training and evaluation. μ does
**not** use it: it reads the train split through the frozen `mu/reader.py` (Flag 14).

### 2.2 Mapping to the other architecture docs

Reconciled against the final sibling docs (red-team pass 2026-11-09): the set is
`01-model.md`, `02-training.md`, `03-data.md`, `04-evaluation.md`, and the mapping below
holds as written (the μ pipeline is split between 01 — mathematics, determinism contract
— and 03 — data-side interface; no separate μ doc exists). Ownership:

| Module group | Specced by | This doc owns |
|---|---|---|
| `models/` | 01 (model) | only placement and API shape |
| `train/`, `mediators/` | 02 (training) | checkpoint/resume mechanics, stopping implementation details |
| `data/`, `mu/` | 03 (data) and the μ-pipeline sections of 01–03 | manifest/hash discipline, frozen-dir boundaries |
| `eval/` | 04 (eval) | feature-cache lifecycle, results writing |
| `runner/`, `monitor/`, `analysis/`, `utils/` | **this document** | everything |

The boundary rule: scientific definitions (architectures, losses, probe protocol,
endpoints) belong to 01–04; *lifecycle* (when things run, where artifacts land, how they
survive crashes) belongs here. Where the two could disagree, 01–04 win on science, 06
wins on lifecycle.

---

## 3. Config system: plain YAML + typed dataclasses (not Hydra)

**The choice:** flat YAML files, merged by a ~150-line resolver into frozen Python
dataclasses (`RunConfig`), with the full resolved config written per run. No Hydra, no
OmegaConf, no CLI overrides.

**Why, in order of importance:**

1. **Pre-registration auditability.** The study's integrity rests on "what ran is what
   was registered." Hydra's power features — command-line overrides, interpolation,
   runtime composition — all create config state that exists *outside committed files*.
   Our rule (05 §3) is the opposite: every knob is a committed file or it does not exist.
   A config system whose main feature is ad-hoc override is the wrong tool for a study
   whose main feature is the absence of ad-hoc overrides.
2. **The sweep is pre-enumerated.** Hydra earns its complexity when you explore a config
   space interactively. We have ~208 runs, fully enumerable at gate 3 by
   `tools/gen_configs.py` — a for-loop over (dataset × backbone × arm × seed). The
   generated set is itself a reviewable, hashable pre-registration artifact; a multirun
   launcher would generate it invisibly at runtime instead.
3. **Dependency surface.** The pin policy (§1.2) treats every dependency as a liability
   over a 4-week unattended window. A 150-line resolver with unit tests and a golden file
   cannot drift under us.
4. **Typed access.** The resolver validates against dataclasses (unknown keys are
   errors, missing keys are errors, types are checked) — failures happen at resolve time,
   not at hour 3 of a training run.

**Cost accepted:** we re-implement deep-merge + validation (~150 lines + tests). That is
the entire downside, and it is paid once.

Mechanics: `resolve.py` implements `deep_merge(dicts) -> dict -> RunConfig` with
last-wins semantics, explicit `None`-vs-absent handling, and a `--print` mode that emits
the resolved YAML byte-identically to what `gen_configs.py` wrote (round-trip is a unit
test). The dataclasses are frozen (`frozen=True`): a config cannot be mutated after load,
so "the config" means one thing for the whole process lifetime.

---

## 4. Logging: CSV/JSONL as truth, TensorBoard as a window

All tracking is local (constraints.md; no hosted services). Two principles: **plain-text
sources of truth** (diffable, greppable, pandas-native, survive any tool's version churn)
and **one directory per run** holding everything about it.

```
runs/{run_id}/
  config.yaml        # resolved config, copied at launch (05 §3)
  meta.json          # code_commit, config_hash, env_fingerprint, gpu, driver, start/end UTC
  status.json        # state machine + heartbeat (§8): queued|running|done|failed, last_beat
  train_log.csv      # one row per epoch: loss(es), lr, val metric, img/s, epoch wall-clock
  events.jsonl       # structured events: resume, OOM, nan, throttle alert, checkpoint, stop(reason)
  mediators.jsonl    # one object per SVD snapshot: step, epoch_frac, rankme, rankme_c,
                     #   full singular-value vector (≤ d_fam = 256), realized_unstable_count, probe_set_hash
  gpu_log.csv        # monitor sidecar output for this run's window (§5)
  tb/                # TensorBoard event files
  ckpt/last.pt, prev.pt, best.pt
  features/          # cached frozen features for probes — evictable (§8 GC policy)
```

- **`train_log.csv` / `mediators.jsonl` / `events.jsonl` are the analysis inputs.**
  Written with line-buffered appends and flushed every write, so a crash loses at most
  one line.
- **TensorBoard is strictly a human monitor** — launched read-only over `runs/*/tb`,
  never parsed by analysis code. Why demoted: event files are opaque binaries tied to TB's
  format, terrible for audit; but TB's live curves are the best free way to *watch* a
  week of runs, so it stays as a window.
- **`results/results.csv`** (05 §6) is appended only by `analysis/results_io.py`:
  schema-validate row → acquire `results/.lock` (`fcntl.flock`) → re-check dedupe key →
  append → fsync → release. Single-writer by convention (the runner is one process), but
  the lock makes a manual probe re-run safe too.
- Mediator snapshots store the **full singular-value vector** (d_fam ≤ 256 values,
  ≤ ~2 KB/snapshot; ~hundreds of KB per run), not just summary scalars — red-team
  correction 2026-11-09: `02-training.md` §6.2 requires the full spectrum, and RankMe is
  an entropy of the *whole* normalized spectrum, so a top-64 truncation (the earlier
  draft here) would silently change the logged statistic for d_fam > 64. Costs nothing,
  and lets any future rank statistic be recomputed from logs without re-running
  anything.
- Why singular values and not raw embeddings: the 2,048-sample probe-set embeddings
  themselves (~1.5 MB/snapshot) would be ~0.5 GB per long run — against a 95 GB disk,
  storage discipline beats curiosity; the pre-registered mediators need ranks, not
  vectors.

---

## 5. GPU and thermal monitoring

### 5.1 Why this is a first-class subsystem

constraints.md plans at 8–9 TFLOPS *sustained* against an 11.35 TFLOPS short-bench
measurement precisely because laptop GPUs throttle on multi-hour loads, and
experiment-design applies a further 20–25% planning discount pending the P1 re-bench. If
throttling is worse than discounted, the budget model is wrong and the gates must know
*early*. Throttle data is therefore collected per run and lands in `results.csv`
(`throttle_pct`, `median_sm_clock_mhz`), not just in a sysadmin log.

### 5.2 The sidecar

`monitor/gpu_log.py` runs as a child process of the runner for the duration of each run:

```
nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,power.draw,
  clocks.sm,clocks_throttle_reasons.active,clocks_throttle_reasons.sw_thermal_slowdown,
  clocks_throttle_reasons.hw_thermal_slowdown,memory.used
  --format=csv,noheader -l 10   >> runs/{run_id}/gpu_log.csv
```

10-second cadence ≈ 8,640 rows/day ≈ 1 MB/day — negligible. The sidecar also appends to a
global `results/gpu_log_all.csv` with a `run_id` column so cross-run thermal analysis
needs no stitching.

### 5.3 Derived metrics and alerts

Computed at run end (and every 10 min while running):

- `throttle_pct` = share of samples where `sw_thermal_slowdown` or `hw_thermal_slowdown`
  is active. Written to `results.csv` per 05 §6.
- **Clock derate** = median SM clock during the run ÷ cold-GPU SM clock from the P1
  thermal re-bench baseline (stored in `results/thermal_baseline.json`).
- **Throughput guard:** the trainer reports a rolling img/s; if it falls below 60% of the
  pilot-measured rate for that cell shape for > 30 min, an `events.jsonl` alert fires
  (dust, background process, or runaway thermals — a human should look).
- **Cooldown policy:** if `hw_thermal_slowdown` (the serious one) is active > 10
  consecutive minutes, the queue inserts a 15-minute idle gap **between** runs. Never
  mid-run: pausing mid-run would contaminate the GPU-seconds measurement that
  compute-matching (05 §5.4) depends on. GPU-seconds are the trainer's own accumulated
  CUDA-event time bracketing each step (canonical definition: `02-training.md` §2.2 —
  red-team harmonization 2026-11-09, superseding this doc's earlier
  wall-clock-while-context-held phrasing); inter-run cooldowns are thus invisible to the
  budget by construction.
- No `nvidia-smi -pl` power-capping: on laptops it is frequently locked by the EC, and a
  silently failing cap is worse than none. Scheduling + airflow (stand under the laptop,
  §8) is the honest lever.
- **Weekly thermal summary** (05 §8.3): median/p95 temperature, total throttle minutes,
  derate trend → `results/gate-ledger.md`. A worsening derate trend across weeks is the
  early-warning signal that the reserve (240 h − the all-in projection; ≈ 38 h at the central estimate, an estimate) will be eaten by slowdown, and feeds the
  budget-gate projections.

---

## 6. Determinism and seeds (mechanics)

Policy (which seeds exist, what they mean) is 05 §7; this section is how it is enforced.
The determinism *scope* is: *bitwise-reproducible μ pipeline; same-machine reproducible
training within torch's deterministic-algorithms coverage*. Cross-GPU-type reproducibility
is explicitly out of scope and disclosed (arXiv:2609.32481; research-question scope
limit 7 — all numbers are one-GPU-type numbers).

### 6.1 μ pipeline: bitwise

The pipeline is CPU, float64, and must be **bit-identical across invocations and across
`uv sync --frozen` rebuilds on this machine**: it is the frozen, hashed prediction
generator — if it could drift, the freeze would certify bytes that produce different
numbers. Enforcement: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` hard-set inside `mu/predict.py`
(thread-count changes reorder floating-point reductions); no torch in the pipeline's
numerical path (numpy only, so GPU libraries cannot leak in); a determinism unit test
(§7) runs it twice on a fixture and compares SHA-256 of the output CSVs. Multi-threaded
BLAS would cut the pipeline's ~minutes of CPU time, and is deliberately rejected:
determinism outranks speed in a gate-1 artifact.

### 6.2 Training runs

Per run, every stream comes from the rule of `02-training.md` §7.3 (`utils/seeding.py`):
`np.random.SeedSequence([20261118, cell_id, arm_id, seed_index, stream_id])`, where the ids
are the integer positions in `results/cells.csv` and fixed enums, and the streams are 0
init, 1 data order, 2 masks, 3 probe (with the probe-seed index appended) and 4 library globals. The
global python, numpy and torch seeds, and each dataloader worker's seed, are drawn from a
spawned child of the run's `SeedSequence` (stream 4, via `generate_state`), never from
stream 1's own state; they feed only library-internal draws, because init, masks and
probes have their own streams. A sweep run uses seed 0's streams 0 to 2 (02 §4.2), so it
has no stream of its own. This replaces the old table of offsets
`s … s+6`, which 02 and 06 disagreed about and which P1 runs, which precede G3, could not
use. Settings, applied identically to every run:

- `torch.backends.cudnn.benchmark = False` (benchmark mode picks kernels by timing —
  nondeterministic choice, and timing varies under thermal load of all things);
- `torch.use_deterministic_algorithms(True, warn_only=True)` +
  `CUBLAS_WORKSPACE_CONFIG=:4096:8`. `warn_only` because a handful of ops have no
  deterministic kernel; each warning is captured once into `events.jsonl`, so we have a
  per-run record of exactly which ops were in the nondeterministic residue instead of a
  hard crash at hour 3 — the pragmatic point on the determinism/robustness frontier for
  a 3-week unattended study.

### 6.3 Checkpoint/resume determinism

Checkpoints carry: model, EMA teacher, predictor, optimizer, LR schedule step, epoch
counter, plateau-stopper state, GPU-seconds accumulator, and **all RNG states** (python,
numpy, torch CPU/CUDA, every generator above). Resume restores all of it.

**Epoch-boundary rule.** Checkpoints are written at epoch boundaries only, at the first
boundary ≥ 10 minutes after the previous checkpoint (satisfying the design's
every-10-min requirement). This is a deliberate simplification licensed by arithmetic:
the longest epochs in the whole study are SpeechCommands (~85k clips ÷ ~470 img/s ≈ 3
min) and CIFAR-100 JEPA (~2 min); every other cell is seconds-to-a-minute. Worst case
lost work on a crash ≈ one SC epoch ≈ 3 min — not worth the substantial extra machinery
(dataloader fast-forward, mid-epoch sampler state) that mid-epoch resume requires, and
whose bugs are exactly the silent-nondeterminism kind. The resume-equivalence test (§7)
holds bitwise under this rule because an epoch boundary is a clean RNG cut.

Atomicity: write `ckpt/.tmp.pt` → `fsync` → `rename` to `last.pt` (previous `last.pt`
becomes `prev.pt`). A checkpoint is never truncated by a crash because rename is atomic
on the same filesystem.

---

## 7. Test strategy

Testing effort goes where an undetected bug would invalidate science, not where coverage
metrics look good. Three tiers:

### 7.1 Unit tests (`pytest`, run on every change; seconds)

| Target | Property tested | Method |
|---|---|---|
| μ pipeline | determinism | run twice on fixture data → SHA-256 of outputs identical (§6.1) |
| μ pipeline | correctness anchor | synthetic Gaussian token data with an analytically known correlation spectrum → data-side term matches closed form to 1e-10; unstable-mode count matches hand-computed value for a pinned predictor parametrization |
| μ pipeline | golden file | full pipeline on a frozen 200-sample fixture → byte-identical to committed golden CSV (any intentional change to the golden *before* gate 1 is a reviewed commit; after gate 1 the golden is frozen with the tag) |
| μ side-ablations | consistency | data-only × predictor-only recomposition matches full μ within float tolerance (the factorization is the pipeline's own structure — H3 depends on it being implemented as claimed) |
| Tokenizers | shape/coverage round-trip | every token maps back to its exact input span; token count matches experiment-design §2 (31/12/64…) |
| Mask samplers | distribution + determinism | fixed seed → exact mask sequence (regression); 10k samples → ratio within ±1%, span/block statistics within chi-square tolerance of spec |
| Probe protocol | frozen means frozen | SHA-256 of encoder weights before/after probe fit identical; only head (+BN) parameters receive gradients |
| Probe protocol | known answers | linearly separable synthetic features → ~100%; random labels → chance ± CI (catches label/feature misalignment, the classic silent eval bug) |
| Plateau stopper | rule fidelity | synthetic metric curves (plateau, noisy improvement, late dip) → stops exactly where the pinned patience dictates; compute-cap preempts correctly |
| Checkpoint/resume | equivalence | train tiny model 4 epochs; kill+resume at epoch 2 vs uninterrupted → bitwise-identical weights and `train_log.csv` under §6 settings |
| Config resolver | round-trip + validation | merge goldens; unknown key → error; type mismatch → error; `--print` byte-identical to generator output |
| `results_io` | schema + dedupe | bad enum/type rejected; duplicate dedupe key rejected; concurrent append under lock loses nothing |
| RankMe/centred | reference values | hand-computed rank statistics on small matrices; centred vs uncentred differ in the constructed direction (arXiv:2610.09647's failure mode reproduced in miniature) |

### 7.2 Smoke tests (GPU, ~15 min; before every phase and after any change to `train/`, `eval/`, `models/`)

`tools/smoke.py --phase pX`: for each (backbone × domain) shape appearing in the phase,
run ~50 training steps + 1 mediator snapshot + feature cache + 1 probe fit + a kill/resume
cycle, assert: no NaN, peak VRAM within 10% of the phase's planning number, all expected
artifacts exist and validate against schemas. **A phase may not start until its smoke test
passed on the exact commit that will run it** — recorded in the gate ledger with the
commit hash.

### 7.3 Preflight (automated, runs at every launch; `runner/run.py`)

Refuses to start a run unless: git tree clean (else `code_commit` would lie — 05 §6
col 28); tag `prereg-v1` reachable; the frozen config layer (`configs/runs/*.yaml`, every field except `lr` and
`compute_cap_gpu_s`) matches the G3 manifest, and each derived file
(`configs/derived/{run_id}.json`, written by the runner with those two fields) matches its
ledger record; disk ≥ the
halt threshold (§8); on AC power; the gate-1 hash check (`jepa_mu.mu.verify`) passes; GPU idle (no other process in `nvidia-smi`); env
fingerprint matches the one recorded at gate 3. Each check failure is one clear line and
a nonzero exit — the queue skips nothing silently.

**Phase-2 preflight, check 1: the installed packages match `uv.lock`.** The freeze
manifest certifies the lock file's bytes, not what is installed in `.venv`. The preflight
compares `importlib.metadata.version()` for numpy, scipy, threadpoolctl, pyyaml, torch and
scikit-learn against `uv.lock`, refuses to start on any mismatch, and records the versions
in each run's fingerprint. P0 was safe because it ran under `uv run --frozen`. Every μ or
`verify` invocation goes through `uv run --frozen`.

**Phase-2 preflight, check 2: the manifest matches its tag.** The preflight compares
sha256(`prereg/MANIFEST-v1.sha256`) with the value recorded in the `prereg-v1` tag message
(`git cat-file -p prereg-v1`) and refuses on mismatch. This closes `verify`'s
delete-and-delist blind spot (prereg §19) for automated launches, not only for auditors.
After an amendment it compares against the newest amendment tag's message.

What is deliberately *not* tested: model quality (that is what the experiments measure),
and anything requiring a second GPU or cloud CI (none exists; `make check` = ruff +
pytest locally).

---

## 8. The laptop-reality playbook

A weeks-long study on a personal laptop fails through the chassis, not the math. Each
failure mode gets a concrete mechanism:

### 8.1 Run lifecycle and supervision

```mermaid
stateDiagram-v2
    accTitle: Run lifecycle state machine
    accDescr: A run moves from queued through preflight to running, checkpointing every ten minutes. Crashes and suspends return it to running via resume, up to three automatic attempts. Completion leads to evaluation, results rows, then garbage collection of caches.

    [*] --> queued
    queued --> preflight: queue runner picks next
    preflight --> running: all checks pass
    preflight --> blocked: check fails (disk/power/dirty tree)
    blocked --> preflight: human fixes cause
    running --> running: checkpoint (≥10 min, epoch boundary)
    running --> interrupted: crash / suspend / OOM
    interrupted --> running: auto-resume from last.pt (≤3 attempts)
    interrupted --> failed: 4th failure — human required
    running --> evaluating: stopping rule fired
    evaluating --> done: results.csv rows written
    done --> gc: features/ evicted after rows verified
```

- **Queue runner** (`tools/runqueue.py`): consumes `queue.csv` (frozen order from gate 3)
  strictly in order, one run at a time (one GPU, no sharing — concurrent runs would
  corrupt both the VRAM accounting and the GPU-seconds measurement). It is itself
  crash-tolerant: all state lives in `status.json` files, so restarting the runner after
  a reboot resumes exactly where things stood. Recommended (optional) systemd *user*
  unit with `Restart=on-failure` so a reboot resumes the queue without human memory
  being the mechanism.
- **Heartbeat:** the training process touches `status.json` every 60 s. The queue runner
  treats a heartbeat older than 5 min with a live PID as a hang (kill, count as attempt,
  resume) and a dead PID as a crash (resume). Three automatic resume attempts per run;
  the fourth failure marks `failed` and stops the queue *for that cell only* — the queue
  continues with other cells so one pathological run cannot idle the GPU overnight.

### 8.2 Suspend/resume and power

- While the queue is non-empty, the runner wraps itself in
  `systemd-inhibit --what=sleep:idle --why="jepa-mu grid"` — the laptop will not
  auto-suspend mid-run. Lid-close behavior is left to the user (document, don't
  override: `HandleLidSwitch` is a user policy decision).
- If a suspend happens anyway (manual, battery-critical), the CUDA context is dead on
  wake; the trainer's next CUDA call raises, the process exits nonzero, the heartbeat
  path resumes from `last.pt`. Cost: ≤ one short epoch of work (§6.3). This path is
  exercised deliberately by the smoke test's kill/resume cycle, so wake-up recovery is
  tested machinery, not hope.
- **AC-power preflight** (§7.3): training never starts on battery; the monitor also
  fires an event if AC drops mid-run (the run continues — a checkpoint is near — but the
  event is visible).
- Clock: all timestamps UTC; NTP assumed on (timestamps appear in the prereg trail, so
  the system clock being sane is part of the evidence chain).

### 8.3 Disk watchdog and GC

Budget (constraints.md): datasets ≤ 30 GB, everything ≤ 60 GB, 95 GB free now. Policy:

- `monitor/disk.py` checks free space every 10 min: **< 20 GB → warn** (event + ledger);
  **< 10 GB → stop launching new runs** (current run finishes; checkpoints are small).
- GC rules (`tools/gc.py`, also run by the watchdog in warn state): `features/` caches
  deleted only after their probe rows are verified present in `results.csv` (the state
  machine's `gc` transition); finished runs keep `last.pt` + `best.pt` only (`prev.pt`
  pruned); pilot checkpoints pruned after gate 3; TB event files capped by logging
  scalars only (no images/histograms). Expected steady-state: ~7 GB data + ~2 GB
  spectrogram cache + O(100 MB) per finished run — comfortably inside budget. The
  watchdog exists because "comfortably inside budget" is what everyone says before the
  disk fills at 3 a.m. on day 16.

### 8.4 Run prioritization when behind schedule

The schedule's reserve is 240 h − the all-in projection (≈ 38 h at the central estimate, an estimate), and there is a measured-rate projection at every QC gate
(05 §5.5). When projections slip:

1. **First lever — utilization, not science:** the GPU should never be idle while the
   queue is non-empty (the queue runner guarantees this); verify via
   `results/gpu_log_all.csv` utilization gaps in the weekly review. Most "behind
   schedule" on a single-GPU study is idle hours, not slow hours.
2. **Second lever — the pre-registered degradation ladder** (05 §5.6), in its frozen
   order, each activation filed as a prereg amendment.
3. **Never:** reordering the queue to chase promising-looking cells (that is outcome
   peeking by scheduler), trimming seeds, or relaxing stopping rules.
4. If the ladder is exhausted and the projection still exceeds 240 h (user decision, Q8,
   2026-11-18): the grid **finishes if the projection is ≤ 300 h**, and the breach of the
   240 h working cap is disclosed. Above 300 h the grid stops and the user rules. Every
   fallback switch is the user's ruling, recorded in the ledger (05 §8.2). The budget ledger (`runner/budget.py`, updated per run)
   makes this decision data-driven: planned vs measured vs projected, per phase, in the
   gate ledger every week.

---

## 9. Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions); body text above reflects the rulings (materialize-from-venv
confirmed; module map reconciled against the now-written 01–04; epoch-boundary
checkpointing confirmed with a G3 epoch-length check added in 05; `warn_only=True`
confirmed; GPU-seconds harmonized to 02 §2.2's CUDA-event definition; `openml` replaced
by `scikit-learn`'s `fetch_openml` per 03).**

**Amended 2026-11-09 (Phase 1 Task 1): flag 1 was rewritten after the procedure was
executed, and flag 8 is new; both await adjudication.**

1. **Materialize-from-venv executed (2026-11-09) — three deviations from the original
   §1.1/§1.2 text, all to be adjudicated.** (a) `pip freeze` → `uv pip freeze`: the venv
   has no pip. (b) The lock moved **numpy 2.5.4 → 2.3.5, scipy → 1.17.1, pandas → 3.0.6**
   because `aeon 1.6.0` (pinned by 03 §2.1) caps them; the freeze file therefore records
   a numpy that the lock does not reproduce. Pre-gate-1, so no committed μ output is
   affected, but 01 §6.6's bitwise-determinism claim now applies to the *locked* numpy
   (scipy-openblas bundled with numpy 2.3.5), not the benchmarked one. (c) The torch
   package label changes from `2.15.0` (PyPI wheel in the old venv) to `2.15.0+cu132`
   (cu132 index) on `uv sync`; the contents were verified byte-identical by a sha256 over
   `torch/`. Reviewer question: is (c) acceptable under "never upgraded", or should the
   lock pin torch from PyPI to keep the label too?
2. **Docs 01–04 were not yet written** when this document was authored; §2.2's
   module-ownership mapping assumes the README's model/training/data/eval split. If the
   sibling docs carve differently (e.g., μ pipeline gets its own doc), update the
   mapping table — the `src/` layout itself should survive any reasonable carve.
3. **Epoch-boundary-only checkpointing** (§6.3) relaxes experiment-design §3's
   "checkpoint/resume every 10 min" to "every ≥10 min at an epoch boundary," justified
   by all epochs being ≤ ~3 min. If any gate-3 cell ends up with epochs > ~10 min (e.g.,
   an unexpectedly slow tabular slot), that cell needs mid-epoch checkpointing after
   all — the pilot timing data must check this explicitly at G3. *Superseded 2026-11-18
   (closure A13): G3 records the longest measured epoch, a long epoch only lengthens the
   window a crash can lose, and epoch-boundary-only checkpointing stands.*
4. **`warn_only=True` determinism** (§6.2) means some ops may run nondeterministically
   with only an event-log record. The alternative (hard failure) risks a 3 a.m. crash
   mid-grid on an obscure kernel. Red-team should confirm this trade is acceptable given
   the same-machine determinism claims in the test suite (the resume-equivalence test
   will catch any op that actually breaks bitwise resume for our specific models — if it
   passes, the residue is irrelevant in practice).
5. *Closed (99 §2.3 row 20): the CUDA-event-bracketed GPU-seconds of 02 §2.2 and 05 §5.4
   supersede the wall-clock definition below.* **GPU-seconds definition** (wall-clock while the process holds the CUDA context,
   cooldowns excluded, measured by the trainer's own accumulator across resumes) is my
   operationalization of "total-compute-matched"; 05 §5.4 consumes it. An alternative
   (step counts × measured step time) is more robust to background interference but
   diverges from "compute a practitioner would spend." Worth a deliberate sign-off.
6. **`openml` dependency** for tabular slots adds a network-fetching library to an
   otherwise hand-rolled data layer; it is keyless/free (constraints-compatible) and pins
   by dataset ID, but its cache format is its own. Alternative: one-time manual CSV
   export + manifest hash, dropping the dependency. Either works; decide at
   implementation.
7. **Monitor cadence vs. short runs:** at `-l 10` (10 s sampling), the shortest scratch
   runs (~minutes) yield few thermal samples; `throttle_pct` for them is noisy. Harmless
   for analysis (thermal columns are context, not endpoints), but red-team should confirm
   no analysis leans on per-run thermal stats for short runs; the global log plus long
   runs carry the thermal story.

8. **Audio/vision backends (Phase 1 Task 1).** `AUDIO_BACKEND="torchaudio"`,
   `VISION_BACKEND="torchvision"`, but `SPEECHCOMMANDS.__getitem__` needs `torchcodec`
   (absent), so WAV decoding uses `scipy.io.wavfile` (§1.2). The pre-decided rule's pass
   criteria did not test item decoding; red team should confirm the carve-out is within
   the rule's spirit (no new dependency, same sample values) rather than requiring the
   full `stdlib` backend.

9. **Data-layer contract note (Phase 1 Task 6 fix round).** §2.1 gained an "Adding a
   dataset" paragraph pointing at the `registry.py` docstring. It documents behaviour, not
   a new rule. Awaits adjudication; no `99-redteam-report.md` line was added because that
   file is being edited in a parallel worktree. *Adjudicated in the pre-G1 docs sync:*
   `99-redteam-report.md` §6.5 line 9.

**Added 2026-11-18 (pre-G1 docs sync; adjudication in `99-redteam-report.md` §6.5).**

10. **`VISION_BACKEND = "torchvision"` is pinned, but the Phase-1 CIFAR loader does not
    use it (§1.2).** `cifar.py` downloads with `fetch_url` (resumable, pinned sha256
    `85cd44d0…77a7`), extracts with `tarfile` under a member whitelist, and unpickles only
    after the sha256 check. The file's md5 equals torchvision's `eb9058c3…`, so the bytes
    are the ones torchvision would use. SpeechCommands likewise bypasses the
    `SPEECHCOMMANDS` class for its download (Task 8's resumable-download ruling). This is
    a recorded deviation from the backend decision. The pins stay, because nothing
    downstream depends on whether the class is used (03 Flag 29).
11. **The `raw_digest` hook (§2.1 note (4)).** It is a registry extension for datasets
    whose raw cache mixes data with publisher-editable metadata. Only the OpenML rows
    use it. Controller ruling after the Task 9 review (03 Flag 31).
12. **aeon is parse-only (§1.2, §2.1 note (3)).** The §1.2 row said "UCR/UEA download".
    Since the Task 7 fix round the download is `fetch_aeon`'s Zenodo + `fetch_url` path
    with size and md5 checks, because aeon 1.6.0's downloader truncated files without
    any error. aeon is still pinned, both for parsing and for its `tsc_zenodo` record-id
    table (03 Flag 33).
13. **The `mu/` freeze comment (§2 tree).** It said "the prereg-v1 tag covers this dir", which
    understated the set. The frozen set is the transitive in-repo import closure of `mu/`
    plus the tokenizer and mask files and the `configs/mu/` and `configs/backbones/` files,
    computed by `jepa_mu.mu.verify.frozen_paths()` (Task 13; 05 §4.2 item 1, 01 Flag 24).
    Only the comment changed, and no rule is new here.
14. **μ's data path is `mu/reader.py`, not the registry (§2 tree, §2.1 note (5); pre-G1 docs
    batch 3).** The §2 tree gains `mu/reader.py`, and note (5) no longer implies that
    `registry.load_arrays` feeds μ. The reader is train-only, needs only numpy and the
    standard library, and checks each file's sha256 against the manifest (03 §7, Flag 38).
    Why it is outside the registry: the registry's code and sklearn would otherwise sit in
    the frozen closure (01 Flag 25). `data/registry.py` and `splits.py` are outside the frozen set,
    so a later fix to them does not fail `verify`. `tokenizers.py` and `masks.py` stay in it.

**Added 2026-11-18 (pre-freeze closure; adjudication in `99-redteam-report.md` §6.5
line 32).**

15. **Pre-freeze closure, 2026-11-18 (class A pins A35, A36 and A54, plus one line the
    Task 13 implementer asked for).**
    - *Seeds (§6.2, A35).* The offset table `s … s+6` is replaced by the `SeedSequence`
      rule of 02 §7.3. The register fixes the rule, not what seeds the library-global
      generators and the workers, so I drew those from the data-order stream. It is
      only an executor pin, and no frozen value reads it.
    - *Preflight (§7.3, A36).* The list gains "the gate-1 hash check passes".
    - *Flag 5 (A54).* Marked closed: 02 §2.2's CUDA-event GPU-seconds supersede the
      wall-clock definition (99 §2.3 row 20). The flag's text is left as written.
    - *The freeze boundary (§2).* A new paragraph says Phase-2 code lives outside the
      frozen paths, because a new file or import in the closure fails `verify --hash-only`.
    - *Review r1 fixes (2026-11-18).* The late-trigger item in §8.4 now follows the user's Q8
      decision, the preflight's config check is split into the frozen and derived layers
      (A05), the "63 h reserve" wording is replaced, and the library-globals seed no longer
      comes from stream 1's own state (stream 4 is "library globals"; the sweep stream was
      never needed).
    - *Final whole-branch review (2026-11-18; adjudication in `99-redteam-report.md` §6.5
      line 36).* Two Phase-2 requirements, and no rule changes. (I2) The Phase-2 preflight's
      check 1 compares the installed versions of numpy, scipy, threadpoolctl, pyyaml, torch
      and scikit-learn with `uv.lock`, because the manifest certifies the lock's bytes and
      not `.venv`; μ and `verify` always run under `uv run --frozen`. (M4) Phase-2 code never
      imports `jepa_mu.mu.predict`, which pins BLAS and OpenMP threads for the whole
      process, and a test checks the runner's import graph. Future `verify` runs use
      `env -i` plus the pinned variables.
    - *Manifest against its tag (pre-freeze, 2026-11-18; adjudication in
      `99-redteam-report.md` §6.5 line 37).* A second Phase-2 preflight check compares the
      manifest's sha256 with the one in the `prereg-v1` tag message (the newest amendment
      tag after an amendment). `verify` cannot see a manifest that was edited together with
      the files it lists, or a listed file that was deleted and delisted, so the tag is the
      outside witness. No rule changes.
