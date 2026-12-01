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

`tensorboard` from the earlier plan is **not** pinned: nothing imports it, and an
unused dependency is pure liability over a 4-week unattended window. *Phase 2 (plan ruling R2;
Flag 16):* it will not be added at all. This used to say it "is added in the task that first
logs scalars", but since gate 1 `uv.lock` is one of the files the freeze manifest certifies,
so adding any package fails the launch preflight (PF05) until an amendment. The human window
is `tools/status.py` (§4). Notably absent by design: Hydra/OmegaConf (§3), any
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

*As built in Phase 2 (`runner/env.py`, `tools/env_baseline.py`; plan ruling R19, ledger
rulings from the Task 12 review; Flag 19).*

- **Fields and hash.** The hash covers torch, its CUDA version, cuDNN, the GPU name, the
  driver, sha256(`uv.lock`), the six checked package versions (§7.3), the Python version and
  `cpu_probe_threads` (`None` until G3 fixes it). It is sha256-12 of their canonical JSON
  (sorted keys), because "concatenation" without a separator is ambiguous. The kernel, the
  hostname and the boot id go into `meta.json` but stay **outside** the hash: they change
  without changing any number.
- **cuDNN is read from package metadata** (the locked `nvidia-cudnn-cu13` wheel, 9.26.0.51),
  not from `torch.backends.cudnn.version()`. *Why:* that call runs torch's lazy CUDA
  initialization, which creates a CUDA context (measured 2026-11-19). In the queue process the
  context would hold VRAM and fail the queue's own GPU-idle check (PF10). Private torch APIs
  are out. *Cost if wrong:* one field's format.
- **The baseline is recorded at P1 start, not G3.** Nothing was recorded at G1. So
  `tools/env_baseline.py --record` writes `results/env_baseline.json` once, before the first P1
  GPU run and after the user's decision on package holds (§8.2; R19), and refuses to overwrite
  it without `--replace "<reason>"`. Every launch compares against it (PF11). A mismatch blocks
  the queue until a dated ledger entry records the new cohort and the baseline is re-recorded:
  a fingerprint change is allowed, but never silent. G3 re-confirms the baseline.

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

*Modules added in Phase 2 (the plan's file map; Flag 21).* `train/{optim,data,loop}.py` (the
optimizer and schedule, the data path, the arm-agnostic epoch loop), `eval/protocol.py` (the
frozen evaluation constants in one place), `runner/{plan,p1,env,preflight,smoke}.py` (run
identity and seed cell ids, the P1 run set, the fingerprint, the preflight, the GPU smoke),
`monitor/rebench.py` (the thermal re-bench), `analysis/p1.py` (P1 rates and the G2 verdict),
`utils/store.py` (a locked append-only CSV, for the budget ledger now and `results.csv` later)
and `data/registry.load_index`. `tools/` gains `env_baseline.py`, `thermal_rebench.py`,
`status.py`, `runqueue.py`, `smoke.py` and `eval_timing.py` (the R16 eval-timing pass, a P1
queue row, 05 P1). All of these, with `train/jepa.py`, `train/supervised.py`, `runner/run.py`
and `runner/queue.py`, are merged on `phase2-train` and tested on the CPU only; nothing has
run on the GPU (Task 16c re-read this document against them; Flag 22). `runner/run.py` does
less than the tree's comment says: it locks, preflights, trains and records, and evaluation
(the probe rows) is Phase 3. The analysis modules above (`results_io`, `scorecard`, `stats`),
`eval/knn.py`, `eval/attentive.py` and `eval/retrieval_audit.py` are Phase 3.

*Modules added in Phase 3 (the plan's file map; branch `phase3-grid`; Flag 24).* All of them
are tested on the CPU only. Nothing ran on the GPU.

| Where | Module | What it holds |
|---|---|---|
| `eval/` | `cache.py`, `cache_gc.py` | the sha-checked feature cache and its torch-free GC (04 §3.5) |
| | `knn.py`, `retrieval_audit.py`, `attentive.py` | the pinned kNN, the audit (RD-A2, RD-A4, RD-A9) and the folded attentive probe (RD-A7) |
| | `rows.py` | a checkpoint's `results.csv` rows, with their flags and notes (04 §3.6) |
| | `stage.py` | the GPU and CPU evaluation stages, Arm R's primary and P7's re-evaluation (X1, X2) |
| | `lr_select.py` | the torch-free probe-LR rule |
| `analysis/` | `frozen.py` | the frozen thresholds, the sha-checked predictions and the readings registry `READINGS` |
| | `results_io.py` | the 33-column schema and staged rows (05 §6) |
| | `stats.py` | ranks, bootstraps and the RD-B9 tie helpers |
| | `benefit.py` | the per-cell benefit |
| | `confirm.py` | H1, H2 |
| | `secondary.py` | H3, H4, anchor OK |
| | `robustness.py` | H5, the global gate, `frac_unstable_eq` |
| | `scorecard.py` | the scorecard and `--interim` |
| | `g3_cost.py`, `g3.py` | the G3 cost model and walk (RD-D1–D4) |
| | `gate_blocks.py` | the ledger blocks the tools render |
| | `scoop.py` | the G4 scoop sweep |
| `runner/` | `sweep.py` | `lrsel`, `cap`, the derived layer |
| | `genset.py` | the shared config/queue/manifest writer |
| | `grid.py` | the G3 grid, `cells.csv`, the amendment-1 draft |
| | `throughput.py` | the reference table and the 75% verdict |
| | `sdpa_check.py` | the SDPA bitwise check, added during P4 (Task X100; §7.2, Flag 28) |
| `monitor/` | `weekly.py` | the weekly thermal, budget and disk report |

`tools/` gains thin entrypoints over them:

- `g3.py` (gate 3);
- `gate_block.py` (render a gate's ledger block);
- `weekly.py` (the weekly report);
- `scoop_sweep.py` (G4's arXiv sweep, run by hand, never scheduled);
- `sdpa_bitwise.py` (the SDPA bitwise check by hand, added during P4, Task X100).

`gen_configs.py` gains the phases `grid`, `p1mb` (the micro-batch fallback, X6) and `p1c` (an
alternate's P1 treatment, RD-D7), plus `--micro-batch-override` (RD-C5) and `--ladder-drop-hfix`
(ladder item 3). *Import boundaries, tested:* no Phase-3 module is imported by the frozen set,
and none imports `jepa_mu.mu.predict`. Every `runner` module except `grid` imports only
`analysis.results_io` from `analysis`, so the queue and the run child stay free of the analysis
stack (ruling for Task 22).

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
`bench_gpu.py`, `sdpa_bitwise.py`) that parse argv and call into the package — logic lives in `src/`, where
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

## 4. Logging: CSV/JSONL as truth, a status table as the window

All tracking is local (constraints.md; no hosted services). Two principles: **plain-text
sources of truth** (diffable, greppable, pandas-native, survive any tool's version churn)
and **one directory per run** holding everything about it.

```
runs/{run_id}/
  .run.lock          # flock held by the run's child for its whole life: never two trainers (§8.1)
  config.yaml        # the committed configs/runs/{run_id}.yaml, copied at the first start (05 §3)
  meta.json          # this start: code_commit, config_hash, env_fingerprint (+ fields), gpu, driver
                     #   (CUDA only), tag, manifest + sha256, boot_id, kernel, start_utc, pid,
                     #   attempt, device, fresh, preflight, hostname; starts: one record per
                     #   process start; end_utc at finish; smoke_steps on a phase-smoke run only
  status.json        # lifecycle state + heartbeat (§8.1): the 9 states of the diagram there
  child.log          # the child's stdout and stderr, appended by the queue's launcher
  train_log.csv      # one row per epoch: loss(es), lr, val metric, img/s, epoch wall-clock + parts
  events.jsonl       # structured events: resume, oom, nonfinite, checkpoint, stop, preflight_fail,
                     #   determinism_warning, note, gc, ...
  mediators.jsonl    # one object per SVD snapshot: step, epoch_frac, roles, rankme, rankme_c, n_rows,
                     #   full singular-value vectors sv, sv_c (≤ d_fam = 256), probe_set_hash, encoder;
                     #   the realized unstable count is derived from them (trajectory_summary)
  gpu_log.csv        # monitor sidecar output for this run's window (§5), CUDA only
  step0_mu.json      # Arm P fresh start only: the run's own step-0 |U| (02 §1.8)
  train_summary.json # every RunOutcome field (stopped_by, epochs_trained, steps, best_epoch, gpu_s,
                     #   peak_vram_bytes, primary_path, resumed) + run_id, kind, spe, device,
                     #   end_utc, thermal (CUDA; null on CPU); Arm S adds plateau_epoch, share_of_ceiling
  init.pt, primary.pt  # weights only: step 0, and the primary (best-epoch) weights
  ckpt/last.pt, prev.pt, best.pt
  features/          # cached frozen features for probes — evictable (§8 GC policy), Phase 3
```

*Phase 2 (plan ruling R2; Flag 16).* The tree used to hold `tb/`, TensorBoard's event files.
There is none: TensorBoard is not in the certified `uv.lock` (§1.2). The files added above are
the ones the Phase-2 plan pins (its Task 9 and 14 interfaces), as merged (Flag 22).

*What `train_summary.json` is, and is not (ledger ruling 14b c5; Flag 22).* It holds the run's
raw outcome only, and `runner.run` writes it **before** it moves `status.json` to `evaluating`
and then `done`, so a run whose status says `done` always has its summary. It holds no P1
timing statistic: the steady-state s/epoch, the shape-pass projection and the eval timings are
computed later by `analysis.p1` from `train_log.csv`, `events.jsonl` and `mediators.jsonl`
(05 P1, R13). *Why keep them out:* the summary is written once, by the run, while the
statistics are definitions that a reviewer may want recomputed from the raw logs without
touching any run directory. `primary_path` is relative to the run directory, so the directory
may be moved.

- **`train_log.csv` / `mediators.jsonl` / `events.jsonl` are the analysis inputs.**
  Written with line-buffered appends and flushed every write, so a crash loses at most
  one line. *As built (`utils/log.py`):* each line is one `os.write` on an append-mode file,
  fsync-ed before the call returns; a non-finite float becomes `null` plus a `nonfinite` key,
  because the canonical JSON writer refuses NaN; and an append to a shared file first cuts a
  torn last line (left by a crash mid-write) under a file lock, so the next line can never be
  glued onto a broken one. On resume, `train_log.csv` and `mediators.jsonl`
  are cut back to the checkpoint and then appended, and `events.jsonl` is never cut
  (02 §8.4 invariant 5, a reading that goes to the user). A snapshot's `probe_set_hash` is
  the sha256 of the dataset's `medprobe` index file, the value its manifest pins (ledger
  ruling, Task 9 review).
- **The human window is `tools/status.py`, not TensorBoard (Phase 2, plan ruling R2;
  Flag 16).** It prints one line per queue row: state, attempts, epoch, the age of the last
  heartbeat and img/s, read from `status.json` and the tail of `train_log.csv`. This bullet
  used to say "TensorBoard is strictly a human monitor", launched read-only over `runs/*/tb`
  and never parsed by analysis code. *Why it is dropped:* TensorBoard is not in `uv.lock`,
  and since gate 1 the lock is certified by the freeze manifest, so adding it would fail every
  launch preflight until an amendment. Analysis never read it, so no number depends on it.
  *What is lost:* live loss curves. A curve can still be drawn from the CSV files at any time.
  `constraints.md` line 60 names TensorBoard among the local tracking tools; its rule, "local,
  no hosted services", still holds, and the drop is on the user's review list.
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

*As built in Phase 2 (`monitor/gpu_log.py`; digest 06 D18; Flag 21).* Four details the command
above gets wrong or leaves out, each checked on this laptop:

- The field names are the `clocks_event_reasons.*` forms. The driver accepts both, but its own
  CSV header prints these, and the throttle fields come back as the strings `Active` /
  `Not Active`.
- `--format=csv,noheader,nounits`, so the values parse as numbers.
- The child runs with `TZ=UTC`, because `nvidia-smi` prints local time, and the timestamps are
  rewritten as ISO-8601 with `Z`.
- **Never `-c`.** For `nvidia-smi`, `-c` is `--compute-mode`, a setter, not a sample count;
  `-l 10` loops. The sidecar also logs an `ac_online` column and emits `ac_lost` /
  `ac_restored` events, and it exits when its parent changes or on SIGTERM, so it cannot
  outlive its run.

### 5.3 Derived metrics and alerts

Computed at run end (and every 10 min while running):

- `throttle_pct` = share of samples where `sw_thermal_slowdown` or `hw_thermal_slowdown`
  is active. Written to `results.csv` per 05 §6.
- **Clock derate** = median SM clock during the run ÷ cold-GPU SM clock from the P1
  thermal re-bench baseline (stored in `results/p1/thermal_baseline.json`; this used to say
  `results/thermal_baseline.json`, but `tools/thermal_rebench.py` writes it under `results/p1/`,
  digest D §0 item 10; Flag 24).
- **Throughput guard:** the trainer reports a rolling img/s; if it falls below 60% of the
  pilot-measured rate for that cell shape for > 30 min, an `events.jsonl` alert fires
  (dust, background process, or runaway thermals — a human should look).
  *As built (Phase 3; digest C G-13, rulings X8, R-T19a/b; 02 §8.7; Flag 24).*
  - The **60% alert** is `train.loop.ThroughputGuard`. It is alert-only and never checkpointed.
  - The **75% halt** is the queue's verdict after a grid run exits 0 (05 §5.5 item 5,
    `runner.throughput.throughput_verdict`). It uses the run mean, epochs × spe × 256 ÷ Σ
    `t_train_s`, against the raw pilot rate in `results/throughput_ref.csv`, which G3 writes.
    Below it, the row is blocked with cause `throughput` and the queue halts (§8.1).
  - A broken table is a `ConfigError` (exit 2, a refusal that halts once), not a crash that would
    be retried down the whole grid. A CUDA grid run with no table is refused, never run unguarded.
  - P1 and CPU runs have no guard.
  - If the thermal discount D < 0.85 at G3, `tools/g3.py` prints it for the user and does not
    apply it (X8).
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
  *Where the record actually is (Flag 29; 99 ADJ-5, accepted by the user at the P4 gate,
  gate ledger Entry 17).* For P1–P4 the capture matched only PyTorch's generic wording, so
  the fused attention backward's message, the only warn-only determinism warning that
  occurred, is in each run's `child.log` (one line per attempt) and `events.jsonl` holds no
  `determinism_warning`. From P5 on (after `fix/det-capture`) it is an `events.jsonl` event
  with `warning_kind: attention_kernel` and no longer appears in `child.log`. An audit of
  P1–P4 therefore reads `child.log`.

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
on the same filesystem. *As built in Phase 2 (02 §8.3; Flag 21):* the previous `last.pt`
becomes `prev.pt` only if it passes a zip and CRC check, so a damaged one can never push the
only good copy out; the reader reports which file it loaded; and the order of writes at an
epoch boundary (the log row first, then the checkpoint) is 02 §8.6's.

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

**The test suite never sees the GPU (Phase 2, controller ruling in the ledger; Flag 20).**
`tests/conftest.py` sets `CUDA_VISIBLE_DEVICES=""` before torch is imported, and a
session-end check fails the run if CUDA was initialized anyway; `JEPA_MU_ALLOW_CUDA_TESTS=1`
opts out, only for `-m gpu` runs after the user's checkpoint. *Why it is needed:* on this
machine a plain CPU `torch.optim.AdamW.step()` creates a CUDA context, because torch's
graph-capture health check asks for the current accelerator stream, which lazily initializes
CUDA whenever a GPU is visible. Phase 2 runs nothing on the GPU, and `make check` must not
either. *Why this fix and not a patch:* the alternative was to patch that private torch check
in the probe code, and protocol code must not patch private APIs; the production GPU path
wants the real check. Any CPU run outside pytest (the CPU rehearsal, `--device cpu`) must
likewise set `CUDA_VISIBLE_DEVICES=""` before importing torch.

*The resume-equivalence test runs on every `make check` (ledger ruling, Task 9 review).* The
checkpoint/resume row above is a two-process test: a run is SIGKILLed after its epoch-2
checkpoint, resumed in a fresh `python -I` process, and compared bitwise with an uninterrupted
run. It is slow (≈ 2 min), and it stays in `make check` anyway, because it is the resume
guarantee the project's rules require. *As merged* it is parametrized by device: the `[cpu]`
case runs in `make check`; the `[cuda]` case carries the `gpu` marker, which `make check`
deselects, and only the P1 smoke runs it (§7.2). On CUDA its trainers run one after another, so
only one CUDA context exists at a time on the 4 GB card.

**An open risk: one unreproduced CPU divergence (ledger, 2026-11-19; Flag 23).** Once, during
a `make check` under heavy load, this test failed: two *fresh*, identical CPU training
processes differed in the last bit of their epoch-1 training loss, before any checkpoint, kill
or resume, so the resume logic was not involved. At that moment the RAM-backed `/tmp` (a 16 GB
tmpfs on a 31 GB machine with no swap) was 92 % full, right after a run that had died of
`ENOSPC`. A debugging pass then tried to reproduce it and could not: 96 fresh training
processes gave bit-identical results, 20 of 20 full runs of the test passed under load averages
of 18–45 (which bounds the per-run failure rate below 13.9 % at 95 % confidence; it rules out a
common failure, not a rare one), and op-level probes (load, a deliberately slow thread, operand
alignment, P-cores against E-cores, `MKL_CBWR`) changed no bit.

- *The one mechanism found.* When one of MKL's internal work-buffer allocations fails, MKL's
  SGEMM silently falls back to a path that rounds differently, with no error and no NaN, and
  `MKL_CBWR` (MKL's reproducibility mode) does not prevent it. One injected failure at step 3
  reproduces the failing run's training loss digit for digit. That match is weak evidence,
  because any one-ulp change of a step-1–3 loss gives the same value, and the *trigger* was not
  shown: in the kernel's default overcommit mode `malloc` should not fail at these sizes. A
  transient hardware fault under all-core load is the other open candidate; reading the kernel
  log needs root (`docs/superpowers/phase2-user-review.md` item 9).
- *What was decided.* The bitwise test is kept unchanged: no tolerance, no retry, no masking,
  so a recurrence is caught again rather than hidden. `MKL_CBWR` was not set, because it is a
  fix with no demonstrated cause and does not stop the one mechanism found.
- *What it means for the study.* GPU training runs on cuBLAS, a separate path; the P1 smoke's
  GPU determinism test checks it (§7.2). The CPU side of evaluation (CPU feature work and the
  linear-probe fits, which run on the CPU, 04 §2) uses the same CPU SGEMM path, so it shares
  this exposure: a probe fit run twice might, rarely, differ in its last bits. That matters
  for a "rerun gives identical numbers" check, not for any scientific conclusion. *Mitigation:*
  keep `/tmp` well below full during long CPU work.
- *The full debugging report* (the probes, the injection experiment and the commands):
  `docs/superpowers/ledgers/2026-11-19-phase2-debug-determinism.md`.

### 7.2 Smoke tests (GPU; before every phase and after any change to `train/`, `eval/`, `models/`)

`tools/smoke.py --phase pX`: for each (backbone × domain) shape appearing in the phase,
run ~50 training steps + 1 mediator snapshot + feature cache + 1 probe fit + a kill/resume
cycle, assert: no NaN, peak VRAM within 10% of the phase's planning number, all expected
artifacts exist and validate against schemas. **A phase may not start until its smoke test
passed on the exact commit that will run it** — recorded in the gate ledger with the
commit hash. (This section's heading used to say "~15 min"; that assumed ≤ 12 shapes, and P1
has 50, see the estimate below.)

**As built in Phase 2 (`runner/smoke.py`, `tools/smoke.py`, `runner.run --smoke-steps`; plan
Task 15b and the ledger rulings from its review; Flag 22).** The command, after the user's
review page and the environment baseline:

```text
uv run --frozen --offline --no-sync python -I tools/smoke.py --phase p1 --device cuda --i-confirm-gpu
```

(A dated record: P1's smoke ran this way on 2026-11-19. Since X100, a CUDA smoke of P1 is refused up front (§7.2), because the SDPA bitwise check measures only the grid phases' shapes, and only a measured record clears an attention-kernel message. A grid phase's smoke is the same command with `--phase p2` … `--phase p6`.)

*Why it is built this carefully:* it is the code's **first contact with the GPU**. Every test
so far ran on the CPU with the GPU hidden (§7.1), so the CUDA branches (bf16 autocast, CUDA-event
metering, the sidecar, peak-VRAM measurement, cuBLAS determinism, a killed process releasing
its CUDA context) have never run. The smoke's job is to make each of those fail early, on
every model shape, before days of unattended training could fail at hour 30. Each piece below
exists to close one way the smoke itself could pass while the real runs would fail.

```mermaid
flowchart TD
    accTitle: The phase smoke, one shape at a time
    accDescr: The smoke first runs the real preflight once and stops, creating nothing, if it refuses (exit 3) or crashes or times out (exit 4). For each of the 50 shapes it launches child 1 through the real run entrypoint, kills its process group as soon as the first checkpoint file exists, waits until the group is empty, then launches child 2, which must resume and finish, and checks the result. After all shapes, one short-lived probe child fits one probe per shape, and on CUDA the GPU variant of the bitwise resume test runs, then the SDPA bitwise check of the phase's shapes, which decides whether the attention kernel's determinism warnings fail a shape. The result file is always written.

    pre["runner.run first base run --preflight-only<br/>the real PF01-PF11, writes nothing"]
    refused["exit 3, nothing created<br/>e.g. PF11 before the baseline"]
    crashed["exit 4, nothing created<br/>the preflight child crashed or timed out"]
    c1["child 1: real entrypoint, real preflight,<br/>committed config, --smoke-steps 50"]
    kill["ckpt/last.pt exists: SIGKILL the group,<br/>wait until no member is alive"]
    c2["child 2: same command to the end,<br/>must log resume with loaded_from"]
    chk["checks: exit 0 and done, resumed,<br/>finite losses, its horizon, VRAM within 3.3 GiB,<br/>no determinism warning but the attention kernel's"]
    more{"another shape?"}
    probe["one probe child: pooled features of<br/>medprobe and val, one linear probe per shape"]
    det["CUDA only: pytest -m gpu, the bitwise<br/>resume test on the GPU, one trainer at a time"]
    sdpa["CUDA only: SDPA bitwise check, the phase's<br/>shapes x 10 repeats; judges the attention<br/>kernel's warnings"]
    out["results/smoke/p1.json, pass or fail<br/>budget rows, reserve/phase-smoke"]

    pre -->|refuses| refused
    pre -->|crashes| crashed
    pre -->|passes| c1
    c1 --> kill --> c2 --> chk --> more
    more -->|yes| c1
    more -->|no| probe --> det --> sdpa --> out
```

- **The shapes.** A shape is `(pool_slug, backbone, arm)`: the data's tokenizer and mask spec,
  the model family and the arm fix the code path and the memory footprint, while seeds, LRs
  and horizons do not. The list is the unique shapes of `configs/queues/p1a.csv`'s train rows,
  plus each slot's `(slot, b1, sup)` shape of the p1b plateau pilots if the queue lacks it.
  Today that is **50 shapes** (26 Arm P, 24 Arm S; none had to be added). Each shape's base run
  is its `-shape` run when the queue has one, else its first train row.
- **The preflight first.** Before anything is created, the smoke runs `runner.run <first base
  run> --preflight-only` once, with the children's argv and environment. It writes nothing. A
  refusal (the child's exit 3) prints the `PREFLIGHT-FAIL` lines and the tool exits 3; any
  other nonzero exit or a timeout (`SmokePreflightCrashed`) prints the child's output and the
  tool exits 4, with no baseline advice. *Why:* before
  `results/env_baseline.json` exists, PF11 refuses every child, so "record the baseline, run
  the smoke again" must need no clean-up in between.
- **The real path, not a test path.** Each child is launched the way the queue launches one
  (`runner.queue.child_command` plus `--smoke-steps 50`, `runner.queue.child_env`, its own
  session, output in `child.log`), so it takes the real run lock, runs the real preflight
  PF01–PF11 and RUNCFG on the committed config, and trains. `--smoke-steps` cuts the horizon in
  memory only (§8.1, the run child). *Why:* a smoke that took a shortcut past the preflight or
  past the config check would test the shortcut, not the runs.
- **A deterministic kill and resume.** The smoke polls every 50 ms until `ckpt/last.pt` exists,
  then SIGKILLs child 1's process group, waits (≤ 30 s) until the group has no live member, and
  only then launches child 2, which must log a `resume` event with `loaded_from`. *Why keyed on
  a file and not a timer:* a timer would land at a different point each time. With
  `force_epochs (1,)`, a dataset with fewer than 50 steps per epoch checkpoints mid-run, and a
  larger one has already reached its stopping checkpoint, so child 2 either resumes training
  or replays the stop; both are real resumes. *Why wait for the group:* on CUDA a dying process
  can hold its context for a moment, and child 2's own PF10 would see a busy GPU.
- **The checks.** Child 2 exits 0 with status `done`; it resumed; every `train_loss` and
  `val_metric` is finite; the run stopped at its horizon (`max_steps`, `epoch_cap` or
  `hard_ceiling`); on CUDA, the run-wide `peak_vram_bytes` is ≤ 3.3 GiB. *Why 3.3 GiB for every
  shape:* the ruling was max(planning peak, 3.3 GiB), and every planning peak is below the
  envelope (the largest, B3 Arm P, is 1.82 GiB, 01 §7).
- **No unexamined determinism warning on any shape (ledger ruling from the final whole-branch
  review, I1; refined on 2026-11-22 by Task X100, the user's ruling "Fix during P4, no
  amendment", Flag 28).** With `warn_only=True` (§6.2) an op that has no deterministic CUDA
  kernel runs anyway, and the loop writes each distinct warning, once per process, into the
  run's `events.jsonl` as a `determinism_warning` event with a `warning_kind`: `attention_kernel`
  for the fused attention backward's message ("Flash Attention / Memory Efficient attention /
  cuDNN Attention defaults to a non-deterministic algorithm."), `generic` for PyTorch's usual
  "… does not have a deterministic implementation". The smoke counts those events in each
  shape's log (`runner.smoke.shape_determinism`; children 1 and 2 append to the same file, so
  one op that warns in both children counts 2) and records them per shape as
  `determinism_warnings`, `{count, messages, attention_kernel, other}`, with the distinct
  messages in order of first appearance; `other` is every message that is not the attention
  kernel's. The shape's `SMOKE` log line reads
  `determinism_warnings={count} (attention_kernel {n}, other {m})`. The verdict depends on the
  class:
  - **Any `other` message is a shape error, so it fails the smoke**, whether or not the GPU test
    covers the shape; the shape's probe still runs. *Why so strict:* the GPU bitwise test below
    covers only two Arm P configs on FordA, so for B3, Arm S, the spectrogram tokenizer and the
    tabular tokenizer this count is the only determinism evidence before real runs depend on
    bitwise resume. *What a failure means:* a finding for the user to rule on, not a smoke bug.
    The two answers are to accept the residue with a dated ledger entry (the op stays
    non-deterministic, and resumes of that shape are then not bitwise) or to replace the op.
    *Cost if the rule is too strict:* the user rules once on a benign warning.
  - **An `attention_kernel` message is a shape error unless the phase's SDPA bitwise check (the
    bullet after the GPU determinism test) found that shape reproducible.** *Why this message
    is judged differently:* torch emits it whenever a fused attention backward runs under
    `warn_only` (once per process: it is a `TORCH_WARN_ONCE`), whatever the shape, so it is a
    statement about the kernel, not evidence about this shape. Whether a backward actually
    varies depends on the shape. The fused kernels split
    the keys into blocks and add each block's contribution to the query gradient with atomic adds,
    whose order changes from run to run, and floating-point addition depends on order. The
    longest sequence in the grid has 64 tokens, which fits one key block, so there is no sum
    to reorder. The message cannot tell the two cases apart, so the smoke measures reproducibility
    directly instead. *Why not just count it, as before:* it is emitted at every attention
    shape, so counting it would fail every smoke on a message that is, here, harmless.
    Ignoring it would leave the attention shapes with no determinism evidence beyond the two
    GPU-test configs. A CPU smoke runs no SDPA check (the CPU kernel is a different one), so
    there an attention-kernel message stays an error. A CUDA smoke of P1 is refused up front
    (`SmokeRefused`, exit 2, nothing created), because the check measures the grid phases'
    shapes only (P2–P6): P1 is complete (G3 passed) and its pilot shapes are not in the
    SDPA-measured grid set, so nothing could clear their attention-kernel messages, and
    recording the check as "not applicable" instead would clear them with no measurement, the
    very hole this check closes; the CPU rehearsal of P1 still runs.
  - *History, disclosed (gate ledger Entry 16, open items).* Until Task X100 the capture
    matched the generic wording only, so the attention kernel's message was never recorded:
    every smoke before the fix (P1–P4) reported 0 determinism warnings while being blind at
    every attention shape. The 2026-11-21 CUDA measurement
    (`results/determinism/2026-11-21-sdpa-cuda/`) found all 34 attention shapes of the grid
    bitwise reproducible over 10 repeats. The fix changes what is recorded and judged, not what
    any run computes: `train/loop.py` only routes warnings, and sets no torch flag and picks no
    attention backend. So it is an evidence fix, not a §4.4 amendment, and a CPU before/after
    bitwise check of one real training run shows the model state unchanged (Flag 28).
- **The probes run last, in their own child.** After every shape child, one short-lived child
  (`python -I -m jepa_mu.runner.smoke probe`) loads each dataset once, extracts pooled features
  of the medprobe set and the validation split from each shape's `primary.pt`, and fits one
  linear probe (LR 1e-3, probe seed 0) on the medprobe features, scored on val. Only finiteness
  and seconds are kept, and the test split is never read (R15). *Why a separate child, and why
  the smoke process imports no torch at all:* PF10 refuses a child when any process holds a CUDA
  context, importing torch imports `torch.cuda`, and on this laptop even a CPU optimizer step
  creates a context while a GPU is visible. A probe in the smoke process would make every later
  child refuse.
- **The GPU determinism test.** On CUDA, the smoke then runs the `[cuda]` cases of the bitwise
  resume test (§7.1) through `pytest -m gpu`, with a JUnit report, and records it as
  `determinism_gpu` with the number of `determinism_warning` events its trainers logged and
  their classes (`determinism_warning_kinds: {attention_kernel, other}`; recorded, not judged:
  the test's bitwise result is its verdict). Its
  two cases are the real B1 and B2 recipes of `p1-forda-b1-jepa-s0` and
  `p1-forda-b2-jepa-s0-shape` on a small fake FordA split: an uninterrupted run, and a run
  SIGKILLed after its epoch-2 checkpoint and resumed in a new process, must end bitwise equal,
  one CUDA trainer at a time. It passes only with ≥ 1 test passed and none skipped, failed or
  errored. *Why the JUnit
  report:* a skipped test also exits 0, so exit 0 alone could be a false pass. *What a failure
  means:* `warn_only=True` (§6.2) lets an op without a deterministic CUDA kernel run, so this
  test may legitimately fail; its log and warning count then name the op. As with the
  per-shape warnings above, that is a finding for the user, not a smoke bug. The smoke passes
  only if this test passes.
- **The SDPA bitwise check (CUDA only; Task X100, Flag 28).** After the GPU determinism test, a
  CUDA smoke runs the check once for the phase's shapes, in the children's environment:

  ```text
  uv run --frozen --offline --no-sync python -I -B -m jepa_mu.runner.sdpa_check \
      --device cuda --phase pX --repeats 10 --out runs/smoke/pX-{commit12}/sdpa-bitwise/result.json
  ```

  The shapes are the phase's grid shapes, read from `configs/runs/pX-*.yaml` (the train arms
  `jepa` and `sup`; Arm R trains no model), exactly the shapes the smoke trains. For each shape with attention it
  builds the model with the training's own builders, flags, bf16 autocast and micro-batch, runs
  one forward and backward on fixed inputs 10 times in one process, and hashes the loss, the
  teacher targets (Arm P) and every gradient: one distinct hash is `bitwise_ok`. Each distinct attention
  call shape is also repeated on its own (`isolated_sdpa`), and the record keeps the SDPA ops
  the profiler saw and the warnings raised. A shape without attention (B2 and B3 Arm S) is
  `skipped`. The smoke records `sdpa_bitwise: {passed, shapes, not_ok, wall_s, errors,
  exit_code, result, log, environment, notes}` in `results/smoke/pX.json`, with one compact
  record per shape; the full record stays in `result`, under `runs/`, which is not committed.
  So the record also keeps the measurement's `environment` (torch and CUDA build, GPU, the
  warn-only flag, the enabled SDPA backends, the commit) and the module's `notes` (among them
  why per-shape warnings thin out after the first shape: `TORCH_WARN_ONCE`). It passes only
  with exit 0, a readable result whose shapes are a list of records (a malformed one is an
  error, not a crash), at least one shape, no errored shape, and `not_ok` (the shapes that ran
  and are not reproducible) empty. On CUDA it also needs the conditions the clearance rests on,
  read from what the check recorded rather than trusted from the command: device `cuda`, this
  phase alone, at least 10 repeats, no `--batch` override, and every shape at its config's real
  batch. *Why read them back:* a later edit to the command, or a debugging `--batch`, would
  otherwise let a reduced run clear attention-kernel messages unnoticed.
  The smoke passes only if it passes, and its wall time is one ledger row. `tools/sdpa_bitwise.py`
  runs the same module by hand (`--i-confirm-gpu`, as the smoke tool requires).
  - *Why repeats in one process:* the question is whether the kernel's reduction order varies,
    and that shows within a process. The cross-process path (kill, resume) is the GPU resume
    test's.
  - *Why the isolated test and the profiled ops:* they tie a pass to the attention kernel
    itself. The isolated test repeats the attention call alone, and the record names the
    kernel that ran (on 2026-11-21, `_flash_attention_backward` at every shape, with
    `_scaled_dot_product_flash_attention_backward` and `ScaledDotProductFlashAttentionBackward0`
    in `sdpa_ops_profiled`; the log's table abbreviates it `flash_attn_backward`), for a reader to
    check. The pass rule does not read the op names.
  - *Why `-B`:* the child writes no bytecode into `src/`.
  - *Why CUDA only:* torch's CPU attention is a different kernel
    (`_scaled_dot_product_flash_attention_for_cpu`), so a CPU pass says nothing about the CUDA
    claim. A CPU smoke records `null`. The module's `--device cpu` checks its own plumbing only,
    in the tests.
  - *Cost (measured, not estimated):* the 50-shape measurement of 2026-11-21 took 85 s on the
    RTX 3050 (34 shapes ran) with a peak of 1778 MiB (1.74 GiB, inside the 3.3 GiB envelope). A
    phase's check is a subset of it, so ≤ ~1.5 min ≈ 0.025 GPU-h, charged to
    `reserve/phase-smoke`. The P5 and P6 smokes that follow the fix add ≤ 0.05 GPU-h, ≈ 0.02 %
    of the 300 GPU-h budget.
- **What it writes and charges.** Run directories under `runs/smoke/p1-{commit12}/` (an
  existing one is refused, never reused: a leftover checkpoint would turn child 1 into a
  replay; so are an existing `probe/` and, on CUDA, `determinism-gpu/` and `sdpa-bitwise/`), and
  `results/smoke/p1.json`, written whether or not it passed: `{commit, utc, device, steps,
  runs_root, shapes, determinism_gpu, sdpa_bitwise, aborted, pass}`, one entry per shape with
  its errors and its `determinism_warnings`; a re-run at the same commit overwrites it. Ctrl-C
  kills the running child's whole group and still writes the partial result, `pass` false. On
  CUDA every child attempt, the probe child, the determinism test and the SDPA check are rows
  in `results/budget.csv` (run id `p1-smoke`, category `reserve/phase-smoke`, wall time); the
  CPU charges nothing.
- **Refusals stop it; crashes do not.** A child that refuses (exit 2, 3, 4 or 6) stops the
  smoke, since every later shape would refuse the same way. A crash or a failed check fails only
  its shape, so one result names every broken shape. **Tool exit** (`tools/smoke.py`): 0
  passed; 1 ran and failed (the JSON names every failed shape, a determinism warning the SDPA
  check did not clear included); 2 usage, or a refusal before anything was launched (an
  existing run directory,
  for one); 3 the preflight refused, nothing created; 4 the preflight crashed or timed out,
  nothing created. Only a `--preflight-only` child that exits 3 counts as a refusal; one that
  exits otherwise or times out raises `SmokePreflightCrashed`, its output is printed without
  the "record the baseline" advice, and the tool exits 4 (ledger ruling from the final review,
  M3: an exit 3 there would tell a wrapper the preflight refused when it never decided).
- **The estimate (not a measurement).** **≈ 0.5–2 GPU-h** (estimate, unmeasured: 50 shapes ×
  ~50 steps + a resume replay + per-child start-up, then the probes and the GPU determinism
  test), charged to `reserve/phase-smoke`. P1 itself is ≈ 15.6 GPU-h estimated (5.2 %); P1 +
  smoke ≈ 16–18 GPU-h ≈ 5.4–5.9 % of the 300 GPU-h budget. Peak VRAM ≤ 1.82 GiB planned,
  checked against 3.3 GiB.
- **What the CPU covers.** `tests/runner/test_runner_smoke.py::test_smoke_cpu` drives two shapes
  through real `runner.run` children on the CPU, on fake data, at 4 steps (with the test-only
  preflight skip),
  and the fast tests cover the refusals, the kill/group wait, the probe child, the determinism
  record and its classes, the SDPA check's record and the attention verdicts, and the Ctrl-C
  path with stand-in processes. The real `sdpa_check` child runs on one tiny shape on the CPU,
  as plumbing (`test_sdpa_child_runs_the_real_module_on_the_cpu`).
- **Not enforced by code (Flag 22).** No code reads `results/smoke/p1.json` yet: PF02's "the
  phase's smoke commit" exists only in the preflight's docstring, so "the exact commit that will
  run it" is a procedure. Run the smoke and the P1 queue on the same commit, and commit nothing
  in between or while the queue runs (the queue stops before its next launch once `HEAD`
  moves). `docs/` and `results/` are outside PF01's clean-tree check, so a ledger note can be
  written then and committed after the queue.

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

**As built in Phase 2 (`runner/preflight.py`; plan rulings R17 and R19, ledger rulings from the
Task 1 and Task 12 reviews; Flag 19).** The checks above became PF01–PF11 plus PF04b,
twelve in all, each a `PREFLIGHT-FAIL <PFxx> <detail>` line. All of them run, with no short-circuit, so one launch
shows everything that is wrong; any line means exit 3.

| Check | What it proves |
|---|---|
| PF01 | clean tree over the code, configs, lock and prereg: no modified, untracked or *ignored* file (only `__pycache__/` and `*.pyc` may be ignored), and no index entry hidden by assume-unchanged or skip-worktree |
| PF02 | `HEAD` is the expected commit: the one the queue started on, or the phase's smoke commit |
| PF03 | `prereg-v1` is an annotated tag, an ancestor of `HEAD`, and peels to the freeze commit `8051120` |
| PF04 | the manifest named in the newest `prereg-v1[.n…]` tag merged into `HEAD` hashes to the value in that tag's message (check 2 above) |
| PF04b | `prereg/preregistration.md` hashes to the value in the tag message (it is not in the manifest, so nothing else checks it) |
| PF05 | the gate-1 hash check, `verify --hash-only`, in a clean `env -i` subprocess, exits 0 |
| PF06 | the installed packages equal `uv.lock` (check 1 above), and the interpreter is the repo's `.venv` |
| PF07 | the run's config bytes match their entry in the config manifest, and that manifest is committed. For P1 the manifest is `configs/runs/MANIFEST-p1.sha256` (R19), since the G3 manifest does not exist yet |
| PF07b | *(Phase 3; digest D G-11, plan ruling R20; Flag 24)* the run's **derived layer**. When `runner.resolve.required_derived` of its typed config is non-empty (a P final {lr}, an S sweep point {compute_cap_gpu_s}, an S final {both}), `configs/derived/{id}.json` holds exactly those keys and its sha256 equals its row in `results/derived.csv`. It is vacuous for P1, P sweeps, anchors and Arm R. It is also vacuous for a phase smoke's start (`--smoke-steps`, ruling R-T21b), which reads the frozen layer only, because the derived files of the phase it smokes do not exist yet. *Why:* the derived values are written mid-grid, after PF07's manifest was pinned, so without this check a hand-edited LR or cap would train unnoticed |
| PF08 | the disk watchdog is not at `halt` (§8.3) |
| PF09 | the laptop is on AC: some power supply has `type == Mains` and `online == 1` |
| PF10 | the GPU is idle: `nvidia-smi --query-compute-apps=pid` prints nothing. A plain `nvidia-smi` lists Xorg on this laptop, so it cannot be used |
| PF11 | the environment fingerprint equals `results/env_baseline.json`, recorded at P1 start (§1.3; R19). This replaces "the one recorded at gate 3" above, because nothing was recorded at G1 and P1 runs before G3 |

The run child adds four refusal lines of its own, in the same `PREFLIGHT-FAIL <name> <detail>`
form and with the same exit 3: `RUNLOCK`, `RUNCFG`, `RUNDEV` and `TESTSKIP`. They guard the run
directory rather than the machine, so they are described with the child in §8.1.

Four rules behind the table, and why:

- **A check never changes what it checks.** PF05 runs `uv run --frozen --offline --no-sync`.
  A plain `uv run` first syncs the venv to the lock, so it would quietly repair the drift that
  PF06 exists to catch. For the same reason PF05 is *evaluated* last, after everything that
  reads the venv (PF06, the PF11 fingerprint), and its lines are still reported in table
  order. `--offline` keeps the network out of a queue's preflight. `verify` is only ever a
  subprocess, never imported, because some of its paths import `mu.predict`, which pins BLAS
  threads for the whole process (§2.1).
- **Ignored files count as dirt (PF01).** A file that `.gitignore` hides can still change what
  runs: an ignored `src/` module is importable. So PF01 lists ignored files too, except
  `__pycache__/` and `*.pyc`, and also index entries that `git status` would never show.
  `results/` and `configs/{runs,derived}/` are outside its scope, because runs write there;
  those files are hash-checked instead (PF07).
- **Integrity failures stop the queue; transient ones wait.** PF01–PF07 (PF07b included) and PF11 are facts
  about the code, the data or the environment, and retrying cannot fix them, so the row is
  blocked and the queue stops for a human. PF08 (disk), PF09 (AC power) and PF10 (GPU busy)
  can clear on their own, so the queue re-runs the preflight every 300 s (§8.1).
- **It runs at every launch, in the queue process and again in the child.** The queue
  process never makes a torch call that initializes CUDA (cuDNN's version comes from package
  metadata, §1.3), so it never holds a CUDA context, and its own PF10 cannot see itself.

What is deliberately *not* tested: model quality (that is what the experiments measure),
and anything requiring a second GPU or cloud CI (none exists; `make check` = ruff +
pytest locally).

---

## 8. The laptop-reality playbook

A weeks-long study on a personal laptop fails through the chassis, not the math. Each
failure mode gets a concrete mechanism:

### 8.1 Run lifecycle and supervision

*Updated in Phase 2 (plan rulings R17 and R18, ledger rulings from the Task 14a and 14b
reviews; Flags 18 and 22).* The diagram is the `status.json` lifecycle as the queue
(`runner/queue.py`) and the run child (`runner/run.py`) share it. Both are merged, and this
section was re-read against them in Task 16c; their module docstrings are the authority if the
two ever disagree.

```mermaid
stateDiagram-v2
    accTitle: Run lifecycle in status.json, as supervised by the queue
    accDescr: A queued run is preflighted, then launched. Integrity failures and the refusal exit codes 2, 3, 4 and 6 block the run for a human and stop the queue, while disk, power and GPU-busy failures block it only until a re-check passes. A crash, hang, out-of-memory exit or suspend interrupts the run, which resumes after a backoff; suspends are never counted, and a counted attempt counter that resets on every new checkpoint fails the run once it exceeds max_resumes. A normal finish, divergence included, writes train_summary.json, passes through evaluating (where a Phase-3 grid run does its GPU evaluation stage) and writes done together with its exit record. In Phase 3 the queue then runs the CPU evaluation stage, commits the staged rows and garbage-collects the feature arrays, which writes the gc state; a P1 run has no rows and stays done, and tools/gc.py still prunes prev.pt by hand.

    [*] --> queued
    queued --> preflight: first runnable row in file order, its dependencies done
    preflight --> running: all checks pass, child launched in its own process group
    preflight --> blocked: a check fails
    blocked --> preflight: a human fixes the cause, or disk, AC or GPU clears on the 300 s re-check
    running --> running: checkpoint at an epoch boundary, ckpt_step advances, counter reset
    running --> blocked: exit 2, 3, 4 or 6, a refusal that a retry cannot fix
    running --> interrupted: crash, hang kill, OOM exit 5, or a suspend
    interrupted --> running: backoff min(30 x 2^(k-1), 600) s, resume from last.pt
    interrupted --> failed: counted no-progress attempts exceed max_resumes
    running --> evaluating: the loop returned, diverged included, train_summary.json written
    evaluating --> done: written with exit_code 0 in one write
    done --> gc: Phase 3 GC action after the rows commit, a P1 run stays done
    failed --> [*]: a human decides, and only its dependents wait
```

- **Queue runner** (`tools/runqueue.py --queue PATH --lid {inhibit,allow}`): consumes a
  queue file (`configs/queues/*.csv`; the grid's frozen order comes from gate 3)
  strictly in order, one run at a time (one GPU, no sharing — concurrent runs would
  corrupt both the VRAM accounting and the GPU-seconds measurement). It is itself
  crash-tolerant: all state lives in `status.json` files and the queue's launch record, so
  restarting the runner after a reboot *reconciles* each run (alive, hung, dead, finished)
  and resumes exactly where things stood. *Started by hand (R18):* this used to recommend an
  optional systemd *user* unit with `Restart=on-failure`. This laptop has no systemd: it runs
  runit, which has no per-user service directory, so a service would need root (§8.2). The
  queue is started from a terminal or tmux instead, and a runit service is the user's call
  (user review page, item 7).
- **Heartbeat:** the training process touches `status.json` every 60 s, from the training
  loop's main thread. *Why never from a helper thread:* a thread would keep beating while the
  main thread hangs in a CUDA call, and the hang would never be seen. *Why the age is measured
  on `CLOCK_MONOTONIC` (R18):* that clock stops while the laptop is suspended, so a two-hour
  suspend does not make a heartbeat look two hours old. A heartbeat older than 5 min with a
  live child is a **hang**: SIGTERM to the child's process group, 30 s of grace, then SIGKILL;
  counted as an attempt. A dead child is a crash. *The checkpoint step is beaten at once
  after every checkpoint*, never throttled, so the queue always knows the newest one. *As
  built,* the loop beats (throttled) after every training step **and after every validation
  batch** (the arm's `validate(on_batch)`, 02 §8.6), because a full validation pass on a large
  split can take minutes and must not look like a hang. The two bench rows (the re-bench and
  the eval-timing pass) write no heartbeat; the queue gives them a fixed timeout instead
  (`BENCH_TIMEOUT_S`, 90 min).
- **A suspend is not an attempt (R18).** `CLOCK_BOOTTIME` keeps counting during a suspend
  and `CLOCK_MONOTONIC` does not, so BOOTTIME − MONOTONIC grows by exactly the time spent
  suspended. If it grew by more than 5 s during the child's life, the interruption's cause is
  `suspend`, and it is not counted, even when the wake killed the child or hung its CUDA call.
  *Why:* a suspend says nothing about the run, so it must not use up the run's retries.
- **Attempts (R18).** At most 3 counted auto-resumes (`max_resumes`, per queue row; P1's
  values are in 05 P1). The counter counts consecutive counted failures *without checkpoint
  progress* and resets to 0 whenever `ckpt_step` advances, so the 4th counted failure in a row
  with no new checkpoint marks the run `failed`. *Why reset on progress:* a long run that
  crashes once a day but keeps checkpointing is making progress and should continue; a run
  that dies before every checkpoint is not. Backoff before relaunch k is
  min(30·2^(k−1), 600) s. A `failed` row blocks only the rows that depend on it, and the
  queue continues with the others, so one pathological run cannot idle the GPU overnight.
- **Exit codes (R17).** The child's exit code tells the queue what happened:

  | Code | Meaning | Queue action |
  |---|---|---|
  | 0 | finished, `stopped_by = diverged` included (a divergence is a normal stop, never retried) | `done` |
  | 2 | usage error | `blocked`; the queue exits nonzero |
  | 3 | preflight refused (§7.3, and the child's own RUNLOCK, RUNCFG, RUNDEV, TESTSKIP below), or the processed data failed its integrity check while loading (`exit_cause` `data_integrity: ...`) | `blocked`; the queue exits nonzero |
  | 4 | resume refused: the config or manifest identity changed (02 §8.3) | `blocked`; the queue exits nonzero |
  | 5 | CUDA out of memory | `interrupted`, cause `oom`, counted |
  | 6 | checkpoint corrupt: both `last.pt` and `prev.pt` (02 §8.3) | `blocked`; the queue exits nonzero |
  | other, or a signal | crash | `interrupted`, cause `crash`, counted |

  *Why 2, 3, 4 and 6 stop the queue:* each is a fact about the code, the data or the
  environment, so retrying cannot fix it, and a human must look. *Why a data integrity failure
  is 3 and not a crash (ledger ruling 14b M3):* the data registry treats a corrupt processed
  file as a hard abort, and it fails the same way on every retry, so as a crash it would only
  use up the run's attempts before a human looked. *The child records its own
  exit code* (with the cause) in `status.json` as its last act. A restarted queue that
  adopted a still-running child cannot collect that child's exit status from the operating
  system, so it reads the recorded code; if none is there, the exit counts as a crash. A
  recorded completion wins over a nonzero exit during teardown.
- **One writer per file (R18).** `status.json` has a single writer at a time: the child while
  it is alive, the queue otherwise. The queue writes the launch fields, starts the child, and
  then only reads until the child has exited; every writer merges its own fields into the
  file, which is replaced atomically. *Why:* two processes doing read-modify-write on one file
  lose each other's updates. The child is identified by its PID **and** its process start
  time and the boot id, because Linux reuses PIDs.
- **No second trainer on one run (ledger, Task 14a review and its deviation ruling).** From the
  moment the queue launches a child until it has written its launch record, it **holds**
  SIGINT, SIGTERM and SIGHUP: temporary handlers catch them, and they are replayed once the
  record is on disk (`runner.queue.signals_deferred`). The review reproduced the failure: a
  signal in that window left a child the restarted queue did not know about, and it launched a
  second trainer into the same run directory. *Why handlers and not a blocked signal mask
  (`pthread_sigmask`), which the plan first said:* a blocked mask is inherited by the child
  across fork and exec (verified, `SigBlk 0x4003`), so the trainer would have ignored the
  queue's own hang-kill SIGTERM for its whole life; a caught signal reverts to its default in
  the child at exec. SIGKILL cannot be held, which is what the second guard is for: the child
  takes an exclusive lock on `runs/{run_id}/.run.lock` as its very first act, and the queue
  treats a held lock as a live child. One queue runs at a time (a lock on `runs/.queue.lock`),
  and it stops before its next launch if `HEAD` moved since it started.
- **Two residual races, accepted (ledger rulings for Task 14b; the first corrected by the final
  whole-branch review).** (1) *The trigger:* the queue is SIGKILLed after it launched child A
  but before it wrote its launch record, and a human restarts the queue within A's interpreter
  startup (about 1–2 s), before A holds the run lock. Nothing on disk shows A, the lock is
  free, so the restarted queue launches child B under the same attempt number. If B wins the
  lock, A exits 3 (RUNLOCK) having written nothing, and no harm is done. **If A wins**, B exits
  3 (RUNLOCK), and the queue, reading exit 3 as a refusal, writes `blocked` into `status.json`
  while A is alive and writing it (two writers, against the rule above), then halts; and A's
  whole run is never charged to the budget, because the ledger row for that attempt is B's.
  The lock still guarantees there are never two trainers. *Why accepted:* the window needs a
  SIGKILL plus a hand restart within seconds. *The fix, if it is ever needed:* treat a RUNLOCK
  exit as "adopt the lock's holder", not as a refusal. (2) A run started by hand that
  takes the lock in the sub-millisecond before the queue's launch of the same run: the lock
  still prevents concurrent training, and the worst case is one `status.json` that a human
  must correct. Both were accepted because the run lock already rules out the failure that
  matters, two trainers in one run directory; the second is also a misuse (never start a run
  by hand while a queue is running).
- **Every attempt is charged (D22).** Each attempt, failed and interrupted ones included, is a
  row in `results/budget.csv`: `wall_s` is the attempt's `CLOCK_MONOTONIC` lifetime (suspends
  excluded, lost work included), and `cuda_gpu_s` the child's CUDA-event seconds for the
  caps. An attempt that ended without a new checkpoint lost its work and is charged to
  `reserve/lost`. The thermal re-bench charges itself, under the next free attempt number
  (05 P1), so the queue does not charge it twice. *Why charge failures:* "spent" means GPU time
  that is gone, whether or not the run produced a result. *A CPU queue cannot charge the real
  ledger (ledger ruling from the final review, M2):* `tools/runqueue.py --device cpu` refuses to
  start (exit 2) while `--budget` names the real ledger `results/budget.csv`, the default, by
  any path (`..` and symlinks resolved), and needs an explicit scratch ledger.
  *Why:* on the CPU the loop's meter measures CPU seconds, the ledger has no device column, and
  a forgotten flag in a rehearsal would put CPU seconds into the GPU-hour totals that the
  spend tests read. *Nor the real results (Task 22, R21):* `--root DIR` holds the `configs/`
  and `results/` that every child, CPU row and stage reads and writes (default: the
  repository, and then no `--root` is passed on). `--device cpu` also refuses to start
  (exit 2) without `--root`, or with a `--root` that is the repository by any path, and needs
  a scratch tree. *Why:* a CPU rehearsal's rows would otherwise be appended to the study's
  `results/results.csv`, which is append-only for the life of the study, and its configs
  written into the real `configs/derived/`. *And the other way round (rulings R21, R22, commits
  `b95fcc1`, `495a520`; Flag 24):* `runner.run` and `tools/runqueue.py` both refuse `--root`
  with `--device cuda`. A rehearsal tree can never be a GPU run.

#### Phase 3: evaluation actions, CPU rows and post-run halts (as built; Flag 24)

The source is `runner/queue.py`'s module docstring, which is the authority if the two ever
disagree (plan Task 22; rulings X1, R6, R9, R10, R-T22a, R-T22b, R-T27c).

**Evaluation actions.** A grid run's evaluation is split in two (04 §3.5). The GPU half runs
inside the child before `done`. The CPU half, and everything after it, is the queue's job,
because a CPU-only step must not hold the GPU slot or be charged to it. After a train row's
exit 0, and at startup for every row in queue order, the queue runs that row's actions
synchronously, before the next launch, as `rows_state` reports. `rows_state` returns one of:

| `rows_state` | Meaning | Action |
|---|---|---|
| `none` | nothing expected: a bench row, a P1 run, a grid kind without rows | — |
| `missing` | an expected slot is unfilled (for a sweep point: its point record is absent) | `RE_EVAL` |
| `staged` | `runs/{id}/rows.csv` holds a row that `results.csv` lacks (an unreadable file counts) | `COMMIT_STAGED` |
| `committed` | every expected row is in `results.csv` (a diverged seed 0's 6 empty H_fix rows complete it, RD-C2) | `GC` |

- `RE_EVAL` is the CPU stage: `nice -n 10 PYTHON -I -m jepa_mu.eval.stage cpu RUN_DIR`, where
  `PYTHON` is the queue's own interpreter (`sys.executable`, the repo venv's, which PF06
  checks). It runs with `CUDA_VISIBLE_DEVICES=""` and `OMP`/`MKL`/`OPENBLAS_NUM_THREADS` = 4
  (`CPU_PROBE_THREADS`, a bit-pin), in the queue's own process group.
  - *Why no `uv run` (Flag 26):* `nice` execs the interpreter, so the stage's pid is Python's
    own and the timeout's SIGTERM reaches it directly. Through `uv run` it depended on uv
    forwarding the signal, and uv is not pinned by `uv.lock`.
  - *What a kill does to it:* a signal to the queue's whole group (`killpg`, a hangup of its
    terminal) takes the stage along. A `kill -9` of the queue's pid alone, or the OOM killer,
    leaves it running as an orphan. That is safe: the orphan holds the run lock, so the
    restarted queue defers the row until the stage ends, then commits its staged rows (R-T22a).
- `COMMIT_STAGED` is `results_io.commit_staged`, run under the run lock as one all-or-nothing
  batch.
- `GC` is `eval.cache_gc.gc_run` (torch-free), only for runs that have expected rows (final,
  anchor, rand). It deletes the pooled feature arrays and the training checkpoints
  `ckpt/last.pt`, `best.pt` and `prev.pt` (§8.3's checkpoint rule, user decision 2026-11-20),
  then writes one `gc` event and the `gc` state. A checkpoint the rule refuses, such as a
  symlink, deletes nothing and blocks the row with cause `gc`. Under P7 it is a refusal
  instead (exit 3), and the queue blocks the bench row.
- Each action runs at most once per pass.
- A grid run relaunched with uncommitted rows first has its `rows.csv` set aside (renamed,
  never committed), because those rows came from an attempt that never reached `done`.

**The reconcile table gains four rows.** A restarted queue maps each run's state to an action.
`runner.queue.reconcile`'s docstring has the full table; the Phase-3 rows are:

| state | process / files | action |
|---|---|---|
| `evaluating` | dead, staged `rows.csv` | `RE_EVAL`: re-made, never committed, since it may have staged before its GPU work or sidecars finished |
| `done` | staged rows not all committed | `COMMIT_STAGED` |
| `done` | expected rows missing | `RE_EVAL` |
| `done` | rows committed, or none expected | `GC` (eligible): a final, anchor or rand run only. Its arrays and `ckpt/last.pt`, `best.pt`, `prev.pt` go; `init.pt`, `primary.pt`, `hfix.pt` stay (§8.3's checkpoint rule, Flag 27). A sweep point keeps its feature cache and `ckpt/last.pt` (Flag 26) |

**Uncharged CPU rows** (X1, R10). Three bench patterns (`BENCH_PATTERNS`) run on the CPU,
`charged=False`, with the GPU hidden whatever the queue's `--device`:

- `p[2-5]-lrsel-{ds}-{bb}-{arm}` and `p[2-5]-cap-{ds}-{bb}`
  (`python -I -m jepa_mu.runner.sweep lrsel|cap ROW_ID`);
- `p7-reeval`.

Their attempts never reach `budget.csv`: the wall time goes to `status.json` and a `note` event
(`what=uncharged_row`). The marker category `uncharged` is legal on these rows only, and it is
not a ledger category. Their attempt numbers come from their own history. Each is hung after its
command's timeout: `BENCH_TIMEOUT_S` = 5,400 s, or `P7_REEVAL_TIMEOUT_S` = 37,800 s for
`p7-reeval`, which is 1.5 × the 7 h upper estimate of the CPU stage's total (R-T22b).

**Post-run halts.** A failed action blocks the row and halts the queue, with cause `re_eval`,
`commit_staged` or `gc`. So does the throughput verdict (cause `throughput`, §5.3). A stage still
running after `STAGE_TIMEOUT_S` = 5,400 s gets SIGTERM, then SIGKILL, and counts as such a
failure (R-T22a). A run lock that is still held, an orphan stage of a queue whose pid alone
died, defers the row instead. The queue retries it before every launch, and its dependents wait.
Once nothing else can launch and the deferral is `STAGE_TIMEOUT_S` old, the row is blocked as
`re_eval` with the holder's pid named. *Why bounded:* a hung CPU stage on an unattended queue
would otherwise idle the GPU indefinitely.

5,400 s is a bound, not a measurement. **Re-pin it from P2's measured `re_eval` wall before
P3** (user page §9.5).

A row blocked after its exit 0 is never relaunched, since its training is done. **Any queue
restart, a reboot recovery included, is the human's go-ahead.** The row goes back to `done`
(`note` `what=unblocked`) and its remaining actions are retried, and a throughput verdict is
never asked again. So read the halt's cause before restarting.

#### The run child (`runner.run`, as built; ledger rulings for Task 14b and 15b; Flag 22)

Every training run, from the queue, from the smoke or by hand, goes through one entry point:

```text
python -I -m jepa_mu.runner.run <run_id> [--preflight-only] [--device cuda|cpu]
                                         [--data-root P] [--runs-root P] [--smoke-steps N]
```

The queue starts it as `uv run --frozen --offline --no-sync python -I -m jepa_mu.runner.run
<run_id> --device ...`, in its own session, with a minimal whitelisted environment
(`runner.queue.child_env`: `HOME`, `PATH`, `TZ=UTC`, `CUBLAS_WORKSPACE_CONFIG`,
`JEPA_MU_QUEUE_COMMIT`, and `CUDA_VISIBLE_DEVICES=""` on the CPU; no thread count is set,
which matters only for CPU runs). *Why one entry point:* every check below then holds for
every run, and the smoke exercises exactly the path the real runs take.

```mermaid
flowchart TD
    accTitle: What the run child does, in order
    accDescr: The child takes the run lock first and refuses without writing if another process holds it. It then sets CUBLAS_WORKSPACE_CONFIG and, on the CPU, hides the GPU, before torch is imported. It runs the preflight with the child's own run-directory checks, writes status running, copies the config and writes meta.json, starts the GPU sidecar on CUDA, trains, and finishes by writing train_summary.json, meta.json's end time, status evaluating, and status done with its exit record. A preflight refusal exits 3 after recording the exit code in status.json, except a refused test-only skip, which writes nothing beyond the lock.

    lock["step 1: take runs/id/.run.lock<br/>held: RUNLOCK, exit 3, nothing written"]
    env["step 2: CUBLAS_WORKSPACE_CONFIG, and on cpu<br/>CUDA_VISIBLE_DEVICES empty, before torch"]
    pf["step 3: preflight PF01-PF11<br/>plus RUNCFG and RUNDEV"]
    run["step 4: status running, with the child's identity"]
    files["step 5: config.yaml copy, meta.json with this start"]
    side["step 6: GPU sidecar, CUDA only"]
    train["step 7: train, JepaArm or SupArm"]
    fin["step 8: train_summary.json, end_utc,<br/>evaluating, done plus exit record"]
    ref["exit 3, exit code recorded<br/>a refused test skip writes nothing"]

    lock --> env --> pf
    pf -->|any line fails| ref
    pf -->|passes| run --> files --> side --> train --> fin
```

- **The run lock comes first.** The child takes an exclusive `flock` on
  `runs/{run_id}/.run.lock` before it reads or writes anything else, and holds it until it
  exits. A child that cannot take it prints `PREFLIGHT-FAIL RUNLOCK <detail>` and exits 3
  **without writing `status.json`**, because the holder is that run's writer (one writer per
  file, above).
- **The environment before torch.** `CUBLAS_WORKSPACE_CONFIG=:4096:8` is read by cuBLAS when
  CUDA initializes, so it cannot be set later (§6.2). On the CPU, `CUDA_VISIBLE_DEVICES=""`,
  because on this laptop even a CPU optimizer step creates a CUDA context while a GPU is
  visible, and that context would trip the next run's PF10.
- **The run directory's own preflight lines.** PF01–PF11 check the machine and the repository;
  the child adds checks on the run directory, in the same form and with the same exit 3:
  - `RUNCFG`: an existing `config.yaml` copy is not byte-identical to the committed
    `configs/runs/{run_id}.yaml`. *Why:* PF07 proves the committed file is the pinned one,
    but a restarted run reads its copy. If the committed file was regenerated after the run
    started, PF07 passes and the checkpoint identity (which hashes the copy) matches too, so
    the run would resume under the old bytes while its id names the new ones.
  - `RUNDEV`: the device differs from an earlier start's in `meta.json`'s `starts` (a run
    trains on one device from its first step, since CPU and GPU numerics differ); or this is a
    CUDA start of a run directory whose earlier start skipped its preflight (a test directory
    must never become a GPU run); or `meta.json` cannot be read (torn, hand-edited, missing
    `starts`). *Why a refusal and not a crash for the last case:* a crash is retried, and the
    retry would crash the same way (ledger, Task 14b re-review minor, fixed in Task 15b).
  - `TESTSKIP`: the test-only skip below, used where it is not allowed.
- **The test-only preflight skip.** The real preflight cannot pass in a test (it runs
  `nvidia-smi`, wants AC power, a clean tree and a recorded baseline), so the end-to-end tests
  need a way past it: the environment variable `JEPA_MU_TEST_SKIP_PREFLIGHT=cpu-only-test`.
  Four things keep it out of production. The queue's `child_env` never forwards it. It is
  honoured only with `--device cpu` and a run directory outside `<repo>/runs`; any other use is
  `PREFLIGHT-FAIL TESTSKIP`, exit 3, writing nothing beyond the lock. RUNDEV refuses a later
  CUDA start of a skipped directory. And a skipped run says so: `"preflight":
  "skipped-test-only"` in `meta.json`, a WARNING on stderr and a `note` event. *Why "outside
  `runs/`" (14b I1):* a CPU rehearsal inside `runs/` would feed CPU timings to P1, or be
  resumed later on the GPU.
- **The smoke mode, `--smoke-steps N`** (1 ≤ N ≤ 200; ruling 15b r1). It cuts the horizon in
  memory only: in the config that was read it replaces `horizon.max_steps` with N and
  `checkpoint.force_epochs` with `(1,)`, so a dataset with fewer than N steps per epoch
  checkpoints mid-run, where the smoke's kill lands. The run directory's `config.yaml` stays
  the committed bytes, so PF07 and RUNCFG hold as for any run. *Why not a shrunk config file
  or the test skip:* PF07 and RUNCFG would rightly refuse the file, and the skip is CPU-only
  and skips every check, while the smoke's point is the real preflight on the GPU. The guards:
  it is a usage error (exit 2, before any file is written) unless the run directory, resolved
  with its symlinks, lies under `<repo>/runs/smoke` (or, for tests outside `<repo>/runs`,
  under consecutive `runs/smoke` components), so a real run directory can never be truncated.
  `meta.json` records `"smoke_steps": N` at the first start, and a restart with a different
  or missing value is exit 2, because the checkpoint identity is the same for both horizons.
  The queue's `child_command` cannot produce the flag (a test checks every P1 row), and
  `analysis.p1` refuses a run directory whose meta records it.
- **`--preflight-only`** makes the same decision a start would (the checks, or the test-only
  skip under its conditions, or a TESTSKIP refusal), prints it and exits 0 or 3. It takes no
  lock and writes nothing, not even the run directory, because an empty run directory would
  make the queue halt on an "orphan". The smoke runs it once before it creates anything.
- **Exit codes and the exit record.** Exceptions map to the table above: a returned outcome
  (`diverged` included) 0; a config that cannot be read or an arm with no trainer 2; a data
  `IntegrityError` while loading 3; `IdentityMismatch` 4; CUDA OOM 5; `CheckpointCorrupt` 6;
  anything else propagates as a crash (exit 1). On every exit after the lock, except a refused
  test skip, the child's last act is to record `exit_code`, `exit_cause` and its final
  `cuda_gpu_s` in `status.json`. On an exit 4, 5 or 6 the status's `cuda_gpu_s` may lag the
  true value by about one epoch's metered seconds plus the heartbeat throttle (ledger 14b c2,
  M2): accepted, because the cap clock lives in the checkpoint and the budget charges wall
  time, so no decision reads the lagging value.

### 8.2 Suspend/resume and power

*Rewritten for this machine in Phase 2 (digest 06 §0, measured 2026-11-18, and D08/D14; plan
ruling R18; Flag 17).* The original bullets assumed systemd. This laptop runs **Void Linux with
runit as init and elogind** for logins and power keys: there is no `systemd-inhibit`, no
systemd user unit and no NTP daemon. What that changes:

- **The inhibitor is `elogind-inhibit`.** While the queue runs, `tools/runqueue.py` re-executes
  itself under `elogind-inhibit --what=sleep:idle[:handle-lid-switch] --who=jepa-mu
  --why="jepa-mu grid" --mode=block` (`systemd-inhibit` with the same flags if it exists;
  neither → it refuses to start). The inhibitor lives exactly as long as the queue process, so
  the laptop will not auto-suspend mid-run.
- **A `sleep` inhibitor does not stop a lid-close suspend here.** elogind's config is at its
  defaults: `HandleLidSwitch=suspend`, `HandleLidSwitchExternalPower=suspend` and
  `LidSwitchIgnoreInhibited=yes`. The last one means the lid switch ignores `sleep`
  inhibitors, and only a `handle-lid-switch` inhibitor blocks it. So the lid policy is a
  choice, and it stays the user's (this bullet used to say "document, don't override"):
  `runqueue.py` **refuses to start without an explicit `--lid inhibit` or `--lid allow`**.
  `inhibit` takes the `handle-lid-switch` lock, so closing the lid does nothing while the
  queue runs; `allow` leaves it out, so a lid close suspends and the run resumes after wake
  (next bullet). *Why make it a launch flag:* the decision is made consciously, every time,
  and nothing in `/etc` is edited. *Not yet verified:* whether polkit lets an unprivileged
  session take `handle-lid-switch`. It was not tried, because trying takes the lock. The first
  P1 action is to run the re-exec once and check `elogind-inhibit --list` (user review page,
  item 4).
- **Two suspend paths cannot be inhibited at all:** Void's `zzz` / `ZZZ` write
  `/sys/power/state` directly, past every inhibitor, so they must not be used during the run
  window. The sleep mode is `s2idle`.
- If a suspend happens anyway (manual, battery-critical), the CUDA context is dead on
  wake; the trainer's next CUDA call raises, the process exits nonzero, the heartbeat
  path resumes from `last.pt`. Cost: ≤ one short epoch of work (§6.3). This path is
  exercised deliberately by the smoke test's kill/resume cycle, so wake-up recovery is
  tested machinery, not hope. *Phase 2:* a wake may also hang a CUDA call instead of raising;
  the 300 s hang path covers that (§8.1), and the suspend is detected and not counted as an
  attempt. A resume after a suspend is still a cold restart of the process, so `--lid allow`
  costs up to one checkpoint interval of work per lid close.
- **AC-power preflight** (§7.3): training never starts on battery; the monitor also
  fires an event if AC drops mid-run (the run continues — a checkpoint is near — but the
  event is visible).
- Clock: all timestamps UTC; NTP assumed on (timestamps appear in the prereg trail, so
  the system clock being sane is part of the evidence chain). *Phase 2 correction (digest 06
  K2; Flag 17):* the assumption is false on this laptop. No NTP daemon is installed or running,
  and at the G1 freeze the clock was measured about 328 s behind GitHub's (gate-ledger
  Entry 6). Supervision does not care: heartbeats, hang tests and suspend detection all use
  `CLOCK_MONOTONIC` and `CLOCK_BOOTTIME`, which a clock step cannot move. The UTC timestamps in
  the logs and the ledger do care, so the user chooses between enabling `chronyd` (a runit
  service, root) and recording the measured offset at each gate (user review page, item 6).
- **Package holds (digest 06 D14).** Void is a rolling-release distribution: an
  `xbps-install -Su` can change the NVIDIA driver or the kernel in the middle of the grid. Both
  already changed once, on 2026-11-12, after the 2026-11-08 bench, and no hold is set. The
  recommended hold for the window is `xbps-pkgdb -m hold nvidia linux6.18 linux` (root), set
  before the P1 baseline is recorded (§1.3). A driver change is then a deliberate act. If one
  happens anyway, PF11 sees the new fingerprint and blocks the queue until a ledger entry
  records the new cohort (user review page, item 5).

### 8.3 Disk watchdog and GC

Budget (constraints.md): datasets ≤ 30 GB, everything ≤ 60 GB, 95 GB free now. Policy:

- `monitor/disk.py` checks free space every 10 min: **< 20 GB → warn** (event + ledger);
  **< 10 GB → stop launching new runs** (current run finishes; checkpoints are small).
- GC rules (`tools/gc.py`, also run by the watchdog in warn state):
  - `features/` caches are deleted only after their probe rows are verified present in
    `results.csv` (the state machine's `gc` transition).
  - **A collected grid run keeps no training checkpoints.** When it reaches `gc`, its
    `ckpt/last.pt`, `ckpt/best.pt` and `ckpt/prev.pt` are deleted with its arrays. It keeps
    `init.pt`, `primary.pt` and `hfix.pt`. This is the user's decision of 2026-11-20 (gate
    ledger Entry 9; the checkpoint rule below, Flag 27). It replaces the original rule,
    "finished runs keep `last.pt` + `best.pt` only (`prev.pt` pruned)".
  - A finished run that is never collected (a sweep point, a P1 run) has its `prev.pt` pruned.
  - Pilot checkpoints are pruned after gate 3.

  Expected steady-state, as measured: `data/` ≈ 11.4 GB, and **0.11–0.32 GB per finished b1
  training run, not O(100 MB)**, before the checkpoint rule. Over the grid that was **≈ 62 GB,
  above the 58 GB halt, not "comfortably inside budget"** (Flag 25; the figures are below). The
  checkpoint rule is what brings the estimate back under the halt. The watchdog exists because
  "comfortably inside budget" is what everyone says before the disk fills at 3 a.m. on day 16,
  and here the measured sizes said it would. *(Phase 2: the clause on TensorBoard event files is
  removed, since there are none, §4.)*
- *The checkpoint rule (user decision 2026-11-20, gate ledger Entry 9; user page §9.6;
  Flag 27).* A grid run that reaches `gc` (a final, anchor or rand run whose rows are
  committed) loses `ckpt/last.pt`, `ckpt/best.pt` and `ckpt/prev.pt`, each one that exists.
  - *Why it is safe: nothing reads `ckpt/` after `gc`.* `last.pt` and `prev.pt` are resume
    state, and a collected run never resumes: `gc` is a done state, and the queue looks at
    `ckpt/` only for a dead running or evaluating run. `best.pt` duplicates `primary.pt`, which
    holds the same best weights, and no code reads it. Re-evaluation (the CPU stage, P7) reads
    the feature cache. Only the GPU stage extracts features, and it reads `primary.pt` /
    `hfix.pt`, never `ckpt/` (G-A14).
  - *The price:* a collected run's training cannot be continued past its stop. No planned step
    needs that. Its weights, rows, logs and records stay.
  - *How it is built.* There is one place: `eval.cache_gc.gc_run`, which serves both the
    queue's `GC` and P7. The rule is `monitor.disk.collected_plan`, next to the other plans.
    Every checkpoint rule in `monitor.disk` deletes through one validated deleter
    (`monitor.disk.delete_plan`). The feature arrays are not among them: they go through
    `eval.cache_gc.gc_cache`. The deleter checks the whole plan before deleting anything. Each
    path must be a regular file, never a symlink. It must resolve to a path inside the run, so a
    symlinked `ckpt/` directory is caught, and it must be outside any `.failed.` directory. It
    is never `init.pt`, `primary.pt` or `hfix.pt`. `ckpt/best.pt` can be deleted only by this
    rule: the other rules still refuse every weights file. The order is arrays, checkpoints,
    one `gc` event (every deleted path, and the checkpoints' bytes), then state `gc`. A crash
    before the state write repeats the collection harmlessly. A refused checkpoint deletes
    nothing. The queue then blocks the row with cause `gc` and halts. P7 exits 3 (a refusal),
    so the queue blocks its bench row and halts.
  - *Not covered:* sweep points (never collected; they keep `ckpt/last.pt`), P1's
    `ckpt/best.pt`, and bench and smoke runs. The user did not approve extending the rule to
    them.
- *The measured sizes (Phase 3's final fix round; Flag 25).* Task 26's CPU rehearsal ran forda
  b1 to the end and listed its finished runs' checkpoint files:
  - a P final keeps `ckpt/last.pt` 140.2 MB and `ckpt/best.pt` 45.7 MB; an S final 85.8 MB and
    21.4 MB;
  - a P sweep point keeps `ckpt/last.pt` 94.4 MB, an S sweep point 64.4 MB.

  `init.pt`, `primary.pt` and `hfix.pt` were not listed, but they have one writer with
  `best.pt` (`train.checkpoint.write_weights`, of the same modules), so each is `best.pt`'s
  size. A b1 P final therefore keeps ≈ 0.28 GB (≈ 0.32 GB with seed 0's `hfix.pt`), an S final
  ≈ 0.15 GB, a sweep point ≈ 0.11–0.19 GB plus its feature cache. b2 is ≈ 0.69 of b1 by
  parameter count, b3 ≈ 0.99–1.00 (`prereg/recipes-v1.csv`). Over the 24 grid cells and 2
  anchors that is ≈ 31 GB of `ckpt/` and ≈ 20 GB of weights files (final whole-branch review,
  I2; the gate's estimator gives 31.5 + 19.3 GB on the pre-G3 cell list with 2 sweep points):
  with `data/`, ≈ 62 GB. These are estimates; the direction is robust, the exact figure is not.
  All of this is before the checkpoint rule. Under it, a collected b1 P final keeps ≈ 0.09 GB
  (≈ 0.14 GB with `hfix.pt`), and an S final ≈ 0.04 GB.
  - *What follows.* Every phase gate prints a disk projection: the usage now plus each run still
    to finish at the median size of its class's finished runs, or at T26's sizes scaled by
    parameter count, labelled "estimated", while its class has none
    (`analysis.gate_blocks.disk_projection`). It prices what a run keeps **after collection**.
    A final or anchor keeps `init.pt` and `primary.pt`, plus `hfix.pt` while it continues. A
    sweep point keeps `ckpt/last.pt`, `init.pt` and `primary.pt`. Arm R keeps `primary.pt`. A
    class is measured only on runs in their kept state: collected finals, anchors and rand
    runs, and done sweep points. A done final not yet collected is never measured, so its
    checkpoints never enter a median.
  - *The checkpoint rule's effect* (above). On the committed L0-A queues, from an empty
    `runs/`, the estimator prices the grid's 366 runs at 50.8 GB before the rule and 26.1 GB
    after it (50,762,838,637 B → 26,123,989,202 B; Task X96). These figures leave out `data/`,
    logs, eval records and the sweep caches.
- *As built in Phase 2 (`monitor/disk.py`, `tools/gc.py`; digest 06 D12; Flag 21).* Two
  limits, because the "95 GB free" above is stale. About 450 GB are free on this disk (digest
  06 §0, measured 2026-11-18), so the free-space rule cannot fire before the project's own
  60 GB cap does, and `data/` alone is already about 11.4 GB. The watchdog therefore also sums
  `data/`, `runs/` and `results/` the way `du` does: **above 50 GB → warn, above 58 GB →
  halt**, which leaves 2 GB of headroom under the cap. It reports the worse of the two
  verdicts, and PF08 refuses a launch on halt. ("GB" is 10⁹ bytes.) In Phase 2 the GC
  collects one thing only: `ckpt/prev.pt` of a run whose status is `done`. It never collects
  weights files (`best.pt`, `primary.pt`, `init.pt`) or anything in a `runs/{run_id}.failed.{n}`
  directory, which is kept as evidence. `tools/gc.py` is a dry run unless given `--apply`.
  The `features/` and pilot-checkpoint rules wait for Phase 3, because they depend on verified
  `results.csv` rows.
- *As built in Phase 3 (the queue's `GC`; `tools/gc.py`; Flags 25, 27).* The queue collects a
  grid run once its rows are committed (`eval.cache_gc.gc_run`, state `gc`). It deletes the
  run's pooled feature arrays and, under the checkpoint rule above, its `ckpt/last.pt`,
  `best.pt` and `prev.pt`.
  - `tools/gc.py` prunes the pilot checkpoints after gate 3. Once `results/g3/g3.json` exists,
    `ckpt/last.pt` of every done P1 run goes. That is resume state, and a done run never
    resumes.
  - The tool's rules keep every weights file, `ckpt/best.pt` included. Only collection deletes
    a `best.pt`, and P1 runs are never collected.
  - The tool lists every file and its bytes, and deletes only with `--apply`. Its behaviour is
    unchanged by the checkpoint rule.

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

**Added 2026-11-19 (Phase 2, Task 16a: the substrate as built; adjudication in
`99-redteam-report.md` §7 "Phase-2 implementation findings").** Sources: the plan's rulings
R1–R20 (`docs/superpowers/plans/2026-11-19-phase2-train-stack.md`), the Phase-2 ledger's
`Ruling:` lines (`.superpowers/sdd/2026-11-19-phase2-train-stack/progress.md`, a local working
file) and the machine facts in digest 06 §0. The queue, `runner.run`'s `main`, the epoch loop
and the smoke tool were then still being written or reviewed, so these flags stated their
contract from the rulings; Task 16c re-read those sections against the merged code (Flags 22
and 23). No binding research file is edited.

16. **TensorBoard is dropped (§1.2, §4, §8.3; R2).** The `tb/` directory, the "TensorBoard as a
    window" bullet and the "added in the task that first logs scalars" sentence are gone; the
    human window is `tools/status.py`. *Why:* `uv.lock` is certified by the freeze manifest, so
    any new package fails PF05 until an amendment, and analysis never read TensorBoard.
    *Binding-file check:* `constraints.md` line 60 says tracking "stays local (CSV/JSON logs +
    TensorBoard); no hosted tracking services". This reads the TensorBoard mention as a
    permitted local tool, not a requirement, so nothing binding is contradicted; that reading
    is the user's to confirm (`docs/superpowers/phase2-user-review.md` item 8). 02 §1.7 and
    `docs/00-PROJECT.md` §5 follow.
17. **The machine is runit + elogind, with no NTP (§8.1, §8.2; R18, digest 06 §0, D08, D14,
    K2, K3).** `systemd-inhibit` and the systemd user unit do not exist here. The queue
    re-executes under `elogind-inhibit` and refuses to start without `--lid {inhibit,allow}`,
    because `LidSwitchIgnoreInhibited=yes` makes a lid close suspend through a `sleep`
    inhibitor. Whether polkit grants `handle-lid-switch` to the user's session is untested.
    "NTP assumed on" was false (≈ 328 s skew at G1), and the driver and kernel changed after
    the bench with no hold set. Three user items follow: the lid policy, the package holds and
    NTP (review page items 4–6), plus the queue's start method (item 7).
18. **The supervision contract (§4, §8.1; R17, R18, ledger rulings from the Task 14a review).**
    The 9-state `status.json` lifecycle; heartbeats on `CLOCK_MONOTONIC` from the loop's main
    thread; a suspend (BOOTTIME − MONOTONIC growth > 5 s) is never an attempt; counted attempts
    reset when `ckpt_step` advances, with `max_resumes` per queue row; backoff
    min(30·2^(k−1), 600) s; the exit-code table; one writer at a time for `status.json`; a
    blocked signal window from launch to the launch record, plus a per-run lock, so one run
    directory never gets two trainers; the child records its exit code for an adopted child;
    every attempt charged, the re-bench under its own next attempt number. *Superseded:* the
    "systemd user unit" recommendation (manual start, §8.1).
19. **Preflight and fingerprint (§1.3, §7.3; R17, R19, ledger rulings from the Task 1 and
    Task 12 reviews).** Twelve checks (PF01–PF11 plus PF04b), all run, one line each, exit 3. PF05 uses
    `--frozen --offline --no-sync` and is evaluated last, because a preflight must never repair
    what it checks. PF01 counts ignored files (except `__pycache__/` and `*.pyc`) and hidden
    index entries. PF07 reads `configs/runs/MANIFEST-p1.sha256` for P1. PF11's baseline is
    recorded at P1 start, after the package-hold decision, which replaces "recorded at gate 3".
    cuDNN's version comes from package metadata, because asking torch creates a CUDA context.
    Integrity failures stop the queue; disk, AC and GPU-busy failures are re-checked every
    300 s.
20. **The test suite hides the GPU; the smoke tool needs a flag (§7.1, §7.2; ledger).** A CPU
    `AdamW.step()` creates a CUDA context whenever a GPU is visible, so `tests/conftest.py`
    sets `CUDA_VISIBLE_DEVICES=""` before torch loads and fails the session if CUDA was
    initialized; the private-API patch that was the alternative is not used. The slow
    two-process resume-equivalence test stays in `make check` (≈ 2 min). `tools/smoke.py`
    with `--device cuda` needs `--i-confirm-gpu`.
21. **Smaller as-built facts (§2.1, §4, §5.2, §6.3, §8.3).** The Phase-2 modules listed under
    the §2 tree; the log-line mechanics and `probe_set_hash` = the sha256 of the `medprobe`
    index file (§4); the sidecar's `clocks_event_reasons.*` names, `nounits`, `TZ=UTC` and "never
    `-c`" (D18); the checkpoint rotation that never pushes out the only good copy (02 §8.3);
    the disk watchdog's second limit on the project's own footprint (warn 50 GB, halt 58 GB),
    because the free-space rule cannot fire on a disk with ≈ 450 GB free; and Phase 2's GC of
    `prev.pt` only.

**Added 2026-11-19 (Phase 2, Task 16c: the docs re-read against the merged stack;
adjudication in `99-redteam-report.md` §7, items 13 onward).** Sources: the module docstrings
of `runner/run.py`, `runner/queue.py`, `runner/smoke.py`, `runner/p1.py`, `tools/smoke.py`,
`tools/eval_timing.py` and `train/loop.py` on `phase2-train`, the ledger rulings made after
Task 16a (including those on the final whole-branch review, whose code fixes are `ece8fcc`),
and the determinism debugging report. No binding research file, prereg file, config or code is
edited.

22. **The supervision stack as merged (§2.1, §4, §7.1, §7.2, §8.1).**
    - *§2.1:* the "still being written" sentence is gone; `runner/run.py` locks, preflights,
      trains and records, and evaluation is Phase 3.
    - *§4:* the run-directory tree gains `.run.lock`, `child.log` and the `meta.json` fields;
      `train_summary.json` holds every `RunOutcome` field plus `run_id`, `kind`, `spe`,
      `device`, `end_utc`, `thermal`, and Arm S's `plateau_epoch` and `share_of_ceiling`, and is
      written before status `evaluating`. It holds no P1 timing statistic: `analysis.p1`
      computes those from the logs (14b c5).
    - *§8.1:* the status diagram's finish order (summary, `evaluating`, `done` with the exit
      record in one write); the `gc` edge is not taken in Phase 2; heartbeats per validation
      batch; exit 3 includes `data_integrity` (14b M3); the run child's subsection (RUNLOCK
      first, RUNCFG, RUNDEV including an unreadable `meta.json`, TESTSKIP and the test-only skip
      outside `<repo>/runs` (14b I1), `--smoke-steps` (15b r1), `--preflight-only`).
      *Superseded from Flag 18:* "a blocked signal window" is a held one (caught and replayed
      by temporary handlers), because a blocked mask is inherited across exec (14a deviation).
      The two residual races are stated, the first with the consequence the final whole-branch
      review corrected (a halted queue, two writers of one `status.json`, one run uncharged;
      never two trainers). A CPU queue refuses the real budget ledger (final review M2).
    - *§7.2, from the final whole-branch review:* any `determinism_warning` event on any shape
      fails the smoke (I1), a finding for the user to rule on; a crashed `--preflight-only`
      child is a crash, not a refusal, and the tool exits 4 (M3); the tool's exits are now
      0/1/2/3/4.
    - *§7.1, §7.2:* the resume test has `[cpu]` and `[cuda]` variants; the smoke is described as
      built, with the why of each piece, and its estimate is ≈ 0.5–2 GPU-h for 50 shapes
      (estimate, unmeasured; the old "~15 min" assumed ≤ 12 shapes). `results/smoke/p1.json` is not yet read
      by any code, so "the smoke passed on this commit" is a procedure, not a check.
23. **An open risk: one unreproduced CPU training divergence (§7.1; ledger determinism
    ruling).** Two identical CPU processes once differed in the last bit under load, with the
    RAM-backed `/tmp` 92 % full; 96 fresh processes and 20 of 20 test runs were clean
    afterwards. One mechanism was found (a failed MKL work-buffer allocation silently changes
    SGEMM bits, and `MKL_CBWR` does not prevent it), but its trigger was not shown. The bitwise
    test is kept unchanged. GPU training runs on cuBLAS, which the smoke checks; the CPU
    evaluation work shares the CPU SGEMM path. Mitigation: keep `/tmp` well below full. The
    user can read the kernel log for the window (review page item 9).

**Added 2026-11-19 (Phase 3, Task 25: the docs re-read against the merged grid stack;
adjudication in `99-redteam-report.md` §10).** Sources: the merged docstrings of
`runner/queue.py`, `runner/preflight.py`, `runner/run.py`, `runner/throughput.py` and
`train/loop.py`, digests C and D, rulings X1, X7, X8, R20–R22, and the Phase-3 ledger rulings.
Nothing has run on the GPU.

24. **The grid supervision stack as merged (§2.1, §5.3, §7.3, §8.1).**
    - *§2.1:* the Phase-3 modules and tools are listed. The run path imports only
      `analysis.results_io` from the analysis package, and a test enforces it
      (`tests/test_phase3_guards.py::test_runner_imports_only_results_io_from_analysis`).
    - *§5.3:* the throughput guard is two mechanisms.
      - The 60% alert is in-run and alert-only.
      - The 75% halt is the queue's, after exit 0, on the run mean against
        `results/throughput_ref.csv`.

      A restart overrides the halt, so the human reads the cause first. The stale path to the
      thermal baseline is corrected to `results/p1/thermal_baseline.json`.
    - *§7.3:* PF07b checks the derived layer, which is vacuous for a smoke start (R-T21b).
    - *§8.1:*
      - the CPU evaluation stage, the commit and the GC run as queue actions driven by
        `rows_state`;
      - the reconcile table gains four rows;
      - three uncharged CPU bench patterns;
      - post-run halts bounded by `STAGE_TIMEOUT_S`;
      - `--root` is CPU-only in both directions.

      The lifecycle diagram's `gc` edge is now taken (Phase 2 never took it).
    - *Red-team:*
      - `STAGE_TIMEOUT_S` = 5,400 s and `P7_REEVAL_TIMEOUT_S` = 10.5 h are bounds, not
        measurements. The first is re-pinned from P2's measured `re_eval` wall before P3.
      - The actions run synchronously, before the next launch, so the GPU is idle while a CPU
        stage runs. That idle time is uncharged, but it is wall-clock time the schedule pays.
      - The CPU stage's SGEMM is the path that the open risk in flag 23 concerns. The same
        mitigation applies: keep `/tmp` well below full.

**Added 2026-11-20 (Phase 3, the final whole-branch review's fix round; adjudication in
`99-redteam-report.md` §10.4).** Nothing has run on the GPU.

25. **The grid's disk footprint at the measured sizes (§8.3; review I2).** §8.3's "O(100 MB) per
    finished run, comfortably inside budget" was wrong. Task 26 measured a finished b1 training
    run at 0.11–0.32 GB, and over the grid that is ≈ 62 GB with `data/`, above the 58 GB halt.
    The halt is a safe failure, since PF08 refuses launches, but it would stop an unattended
    grid mid-phase, around P5–P6, with its remedy improvised under time pressure.
    - *What changed:* every phase gate prints a disk projection from the measured sizes,
      labelled "estimated" while a class has no finished run
      (`analysis.gate_blocks.disk_projection`). It prints "not available", with the reason,
      when it has neither a finished run nor a recipe size to scale by. `tools/gc.py` now
      prunes the pilot checkpoints after gate 3, as §8.3 specified (P1's `ckpt/last.pt`, once
      `results/g3/g3.json` exists).
    - *Red-team:* deleting a finished grid run's `ckpt/last.pt` and `best.pt` at `gc` would free
      ≈ 30 GB. Nothing downstream reads `ckpt/` after `gc`, but it contradicts §8.3's "keep
      `last.pt` + `best.pt`", so it is put to the user (user page §9.6) and not implemented.
      *Since decided:* approved by the user on 2026-11-20, and implemented (Flag 27).
26. **The CPU stage's launch, and what the queue's `GC` leaves (§8.1; review M1, M4, M8).**
    - *The stage runs the queue's own interpreter.* `RE_EVAL` was
      `nice -n 10 uv run --frozen --offline --no-sync python -I -m jepa_mu.eval.stage …`. It is
      now `nice -n 10 PYTHON -I -m jepa_mu.eval.stage …`, with `PYTHON` the queue's
      `sys.executable`. *Why:* the queue already runs in the repo venv (PF06 checks its prefix),
      so `uv run --no-sync` only passed through to the same interpreter. But the stage timeout's
      SIGTERM went to uv's pid, and reached Python only if uv forwarded it. uv is not pinned by
      `uv.lock`, so that held for the version checked (0.10.2) and no other. `nice` execs the
      interpreter, so the stage's pid is now Python's own. The env, the thread pins and the
      nice level are unchanged; the env fingerprint never read uv.
      (`test_stop_stage_sigterm_reaches_the_python_stage`.)
    - *What a kill does to the stage.* The stage shares the queue's process group, so a signal
      to the whole group (`killpg`, a hangup of the queue's terminal) takes it along. A `kill -9`
      of the queue's pid alone, or the OOM killer, leaves it running as an orphan. The earlier
      wording ("a SIGKILLed queue takes it along") said otherwise. The orphan is safe: it holds
      the run lock, so the restarted queue defers the row until it ends (R-T22a).
    - *Sweep points keep their feature cache.* `GC` runs only on the kinds with expected rows
      (final, anchor, rand). A P sweep point keeps `features/primary/{train,val}`, 1.9–97.9 MB
      a point (forda b2 to sc35 b3), ≤ 1.56 GB over the grid at 2 points a cell and full SC.
      *Ruling: document, no behaviour change.* The amount is small next to Flag 25's, and a
      point's cache is what a re-run of its record would need. Flag 25's disk projection
      counts it once a class of sweep points has finished, and leaves it out of the T26
      estimate before that.

**Added 2026-11-20 (after G3, before P2; Task X96; adjudication in `99-redteam-report.md`
§10.5).** Nothing has run on the GPU for the grid.

27. **§8.3's keep rule is replaced by the user's decision (§8.1, §8.3; user page §9.6, gate
    ledger Entry 9).** The rule "finished runs keep `last.pt` + `best.pt`" is gone. A collected
    grid run (a final, anchor or rand run in state `gc`) now loses `ckpt/last.pt`,
    `ckpt/best.pt` and `ckpt/prev.pt`, and keeps `init.pt`, `primary.pt` and `hfix.pt`.
    - *Why the old rule went.* It was written when a finished run was thought to keep
      O(100 MB). Flag 25 measured 0.11–0.32 GB per b1 run, and ≈ 62 GB over the grid with
      `data/`, above the 58 GB halt. Without a change, the queue would likely have stopped on
      PF08 around P5–P6.
    - *Why the new rule is safe.* Nothing reads `ckpt/` after `gc`. `last.pt` and `prev.pt` are
      resume state, and a collected run never resumes. `best.pt` duplicates `primary.pt`, and
      no code reads it. Re-evaluation reads the feature cache, or extracts from `primary.pt` /
      `hfix.pt` (G-A14).
    - *The price.* A collected run's training cannot be continued past its stop. No planned step
      needs that.
    - *Who decided.* The user, on 2026-11-20 (gate ledger Entry 9). It is not a delegated
      reading. The approval covers collected grid runs only. Sweep points keep `ckpt/last.pt`,
      and P1's `ckpt/best.pt` stays. `tools/gc.py`'s behaviour is unchanged. Its docstring now
      says never to run `--apply` beside a live queue: the tool takes no run lock, and both now
      prune a done final's `prev.pt`.
    - *Effect.* On the committed L0-A queues, the gate's estimator prices the grid's finished
      runs at 26.1 GB instead of 50.8 GB (§8.3).
    - *Red-team:* the deletion is irreversible, so the validation comes first.
      - One deleter checks the whole plan before deleting anything (`monitor.disk.delete_plan`).
      - A symlink is refused, and so is a path whose resolved form is outside the run. The
        dangerous case is a symlinked `ckpt/` directory, where unlinking `ckpt/last.pt` would
        delete the link target's file (`test_gc_run_refuses_a_symlinked_ckpt_directory`, shown
        to fail with the resolve dropped).
      - A `.failed.` directory, by its own name or its resolved one, is refused, and so is a
        kept weights file.
      - The queue then blocks the row with cause `gc` and halts
        (`test_gc_run_refuses_a_symlinked_checkpoint`, `test_gc_refusal_blocks_and_halts`,
        `test_collected_plan_and_its_rule`).
      - P7 exits 3, a refusal, so the queue blocks its bench row instead of retrying a crash
        (`test_reeval_gc_refusal_is_a_refusal`; X96 review I1).
      - The feature arrays are deleted by `gc_cache`, not through this deleter. That predates
        X96.

**Added 2026-11-22 (during P4, Task X100; adjudication in `99-redteam-report.md` §10.6).** P4
holds the GPU. This was built and tested on the CPU beside it, to be merged after P4 and before
the P5 smoke.

28. **The attention kernel's determinism warning is judged by a measurement, not a count (§6.2,
    §7.2; gate ledger Entry 16; the user's ruling "Fix during P4, no amendment").**
    - *What was wrong.* `train/loop.py` turned a warn-only warning into a `determinism_warning`
      event only when it matched PyTorch's generic wording, "does not have a deterministic
      implementation". The fused attention backward says it differently: "Flash Attention
      defaults to a non-deterministic algorithm.", and in this build also Memory Efficient and
      cuDNN Attention variants. So that message was never recorded. Every smoke before the fix
      (P1–P4) reported 0 determinism warnings while being blind at every attention shape,
      against §7.2's own rule. The message is in the `child.log` of 43 of 61 P1 runs, 66 of 162
      P2 runs and every P3 run with attention (Entry 16).
    - *What changed.*
      - **The capture.** The loop recognises all three attention messages, as `warning_kind:
        attention_kernel`, and the generic one, as `generic`. The patterns are named
        module-level constants (`train.loop.DETERMINISM_WARNING_KINDS`). Each distinct
        message is still one event per process. From the fix on, the message is in the run's
        `events.jsonl` (`warning_kind: attention_kernel`), not in its `child.log`: the loop
        records it and does not pass it on. So a `child.log` grep like Entry 16's finds it in
        no run after the fix. The kernel did not change; where the message goes did.
      - **The verdict.** The smoke records each shape's messages by class (§7.2). An `other`
        message fails the shape, as before. An attention-kernel message fails it unless the
        phase's SDPA bitwise check passed for that shape.
      - **The check.** Once per CUDA smoke, `runner.sdpa_check` runs on the phase's shapes and is
        recorded as `sdpa_bitwise`. A shape that is not bitwise reproducible fails the smoke.
        The module is the committed measurement script
        (`results/determinism/2026-11-21-sdpa-cuda/sdpa_bitwise.py`), promoted with its logic and
        evidence fields unchanged and a phase filter added. `tools/sdpa_bitwise.py` is its thin
        entrypoint. On CUDA its pass also needs the conditions it recorded (device `cuda`, this
        phase alone, at least 10 repeats, no batch override, every shape at its real batch),
        and the smoke's record keeps the measurement's environment and notes (§7.2).
      - **The P1 refusal.** A CUDA smoke of P1 is refused up front (`SmokeRefused`, exit 2,
        nothing created). The check measures the grid phases' shapes only. P1 is complete (G3
        passed), and its pilot shapes are not in the SDPA-measured grid set, so nothing could
        clear their attention-kernel messages. Recording the check as "not applicable" would
        clear them with no measurement, the very hole this check closes. The CPU rehearsal of
        P1 still runs.
    - *Why the warning is not simply counted.* torch emits it whenever a fused attention backward
      runs under `warn_only` (once per process), so it describes the kernel, not the shape. The backward is
      non-deterministic only when it accumulates the query gradient over several key blocks with
      atomic adds. The longest sequence in the grid has 64 tokens, one key block. So the smoke
      measures instead: 10 repeats of each shape's forward and backward, every output and
      gradient hashed. The 2026-11-21 CUDA run found all 34 attention shapes bitwise identical,
      and the negative control (injected noise) was detected.
    - *Why it is not an amendment.* No run's computation changes. The loop only routes warnings;
      it sets no torch flag, picks no attention backend and reads no new config field. A CPU
      before/after check shows it for one real run: `p1-forda-b1-jepa-s0`, `--smoke-steps 20`, on
      fake FordA data, at `fa5182f` (before) and at `a3bb7fb`, the commit that adds this flag
      (after: the fix's training-path code; the review round after it changes only the smoke,
      the check, their tests and docs, which no training run imports, and one docstring line of
      `runner/queue.py`). Every tensor and array of `init.pt`, `primary.pt`, `ckpt/best.pt`,
      `ckpt/last.pt` and `ckpt/prev.pt` is bitwise identical. That is 1445 in `last.pt`: the
      weights and the best weights (378 each), the optimizer state (687) and the RNG states.
      Its other leaves (counters, stopper, the Python RNG's state) are equal too, except two:
      `gpu_s`, a timer, and `identity/code_commit`. `train_log.csv` is identical apart from its
      timing columns. As a control, `init.pt` and `primary.pt` of the same run differ in
      all 378 tensors, so the comparison does see a change. This measures the CPU path. That
      the CUDA path is unchanged follows from the diff, which touches no computation, not from a
      CUDA run: the live P4 queue rules that out.
    - *Cost (measured).* The 50-shape CUDA run took 85 s, with a peak of 1778 MiB (1.74 GiB,
      inside the 3.3 GiB envelope). A phase's check is a subset of it: ≤ ~1.5 min ≈ 0.025 GPU-h
      per CUDA smoke, charged to `reserve/phase-smoke`. The P5 and P6 smokes add ≤ 0.05 GPU-h,
      ≈ 0.02 % of the 300 GPU-h budget.
    - *Red-team.*
      - *Could the check pass vacuously?* No: the negative control, noise injected into the
        loss and then into the attention output, is caught at the model level and in the
        isolated attention test (`test_the_negative_control_is_detected`). A check that ran no
        shape, errored on one, or could not start fails the smoke
        (`test_sdpa_bitwise_record_and_charge`).
      - *Could it check the wrong shapes?* The phase filter reads `configs/runs/{phase}-*.yaml`.
        It is tested to equal the smoke's own shape list for every grid phase, P2-P6
        (`test_the_phase_filter_selects_the_phase_shapes`). P1 and P7 have no grid shape: the
        module refuses them, and the smoke refuses a CUDA smoke of P1 before anything starts
        (`test_a_p1_attention_kernel_message_is_never_cleared_without_a_measured_record`).
      - *Could a real non-deterministic op hide in the attention class?* Only a message that
        contains one of the three attention sentences is classed `attention_kernel`. Any other
        determinism message is `other` and fails the shape, as before. And an attention shape
        passes only on a measured bitwise pass for that same shape. A shape the check skipped,
        errored on or has no record of fails, and so does one cut short by an abort
        (`test_each_determinism_message_becomes_one_event`,
        `test_attention_kernel_warnings_need_the_phase_sdpa_check`).
      - *What it does not cover.* The repeats run in one process; the cross-process path (kill,
        resume) stays with the GPU resume test. The check runs at the smoke's commit, so a later
        change to the models or the attention call is covered only by the next smoke. §7.2
        already requires a smoke after any change to `train/`, `eval/` or `models/`. Two limits
        the smoke cannot see (task review M5 and M6, kept as documented choices):
        - *The clearance is not tied to the kernel that warned.* The pass rule does not read
          the profiled op names, so a record clears a "Flash Attention …" message whatever
          backward its `sdpa_ops_profiled` shows. Today the check and the trainer build the
          same modules under the same flags and take the same kernel (flash at every shape on
          2026-11-21). A divergence on one side only would go unseen, for example an
          `sdpa_kernel(...)` context, or a dtype or profiler change that sends the check to
          the math backend.
        - *The check's copy of the train step is not guarded against drift.*
          `sdpa_check.run_shape` re-implements `JepaArm.train_step` and `SupArm.train_step` up
          to `backward` (autocast scope, micro-batch split, loss scaling), and nothing tests the
          copy against them. It was exact when written. If `train_step` changes, the check
          keeps measuring the old step and still passes, and the smoke after that `train/`
          change does not notice. So a change to `train_step` must change `run_shape` with it.
    - *Disclosure.* The paper must state that the P1–P4 smokes' determinism counts were blind
      to the attention message, and cite the 2026-11-21 measurement and this check (not yet
      written: the paper's disclosure is the controller's). The gate-ledger entry for the fix
      belongs to the controller too: this task writes nothing under `results/`.
29. **Where the record of warn-only determinism warnings is, before and after the capture fix
    (§6.2; 99 ADJ-5, accepted by the user at the P4 gate, gate ledger Entry 17).** §6.2 said
    each warn-only warning "is captured once into `events.jsonl`, so we have a per-run record".
    For P1–P4 that held for no warning that actually occurred.
    - *The facts* (read-only grep of every `runs/*/child.log` and `events.jsonl`, 2026-11-30;
      99 ADJ-5).
      - The fused attention backward's message is in the `child.log` of every Arm P run and
        every B1 Arm S run: P1 43 of 61, P2 66 of 162, P3 22 of 54, and every P4 run with
        attention. A resumed run has one line per attempt.
      - No `child.log` holds any other determinism message, and no `events.jsonl` holds a
        determinism event.
    - *The edit.* §6.2 now states where the record is for each period: `child.log` for P1–P4,
      `events.jsonl` (`warning_kind: attention_kernel`) from P5 on.
    - *No computation changed* (Flag 28's CPU before/after check). The kernel itself was
      measured bitwise reproducible at all 34 grid attention shapes (gate ledger Entry 16).
