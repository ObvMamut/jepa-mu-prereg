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

### 1.1 Current state (verified 2026-11-09) and first task

`.venv/` exists with **torch 2.15.0+cu132** on CPython 3.12 (uv-managed), but the project
root has **no `pyproject.toml` and no `uv.lock`**. That means the environment that
produced the benchmark numbers in constraints.md is currently *unreproducible by
construction*. First engineering task, before any other code:

1. Snapshot the working env as evidence:
   `.venv/bin/python -m pip freeze > env/freeze-2026-11-09.txt` (committed).
2. Create `pyproject.toml` + `.python-version` (3.12) and lock with `uv lock`, pinning to
   **exactly what the venv already has** — the pyproject is written to match the venv, not
   the other way round, so the benchmarked environment is the canonical one.
3. From then on, `uv sync --frozen` is the only sanctioned way to materialize the env.

### 1.2 Pin policy

| Layer | Policy | Why |
|---|---|---|
| Python | `==3.12.*` via `.python-version` | interpreter drift changes hash seeds, pickle formats, stdlib behavior |
| torch stack | exact pins: `torch==2.15.0` (+cu132 build), matching-build `torchvision`/`torchaudio` from the same CUDA index, declared via `[tool.uv.sources]`/index config | the numerical stack is part of the measurement; identical configs differ by up to 4 probe points across GPU types (arXiv:2609.32481) — we do not add *software*-version variance on top. **Never upgraded during the study window**, including security releases; the window is ~4 weeks |
| NVIDIA driver / CUDA userspace | recorded, not managed: driver version logged in every run's `meta.json`; OS driver upgrades deferred until after the run window (user action) | a driver swap mid-grid would silently fork the env fingerprint |
| Scientific libs | exact pins in `pyproject.toml`, resolved into `uv.lock` (committed) | lockfile is the reproduction contract |
| Dev tools (pytest, ruff) | pinned in a `[dependency-groups] dev` group | test behavior should not drift either |

Planned dependency set (each must pass the "would a 100-line stdlib solution do?" test
before entering `pyproject.toml`): `torch`, `torchvision` (CIFAR-100), `torchaudio`
(SpeechCommands download/decode), `numpy`, `scipy` (μ pipeline eigensolvers —
`01-model.md` §6.6 mandates `scipy.linalg.eigh`), `pandas` (results handling),
`aeon` (UCR/UEA download + published-split loading — `03-data.md` §2.1 pins
`aeon.datasets.load_classification`; red-team harmonization 2026-11-09: an earlier draft
here hand-rolled the `.ts` parser and excluded aeon, but 03's pinned loader returns the
archive's default split exactly as published, which is the fragility channel that
matters — the dependency is pinned in `uv.lock` like everything else), `scikit-learn`
(`fetch_openml` by dataset ID + stratified splits, per `03-data.md` §2.3 — replacing the
earlier `openml`-package plan so the data layer has one source of split logic),
`pyyaml`, `tensorboard`, `pytest`. Notably absent by design: Hydra/OmegaConf (§3), any
experiment-tracking service client (constraints.md: local only), `tsai`.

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
    tokenizers.py      # per-domain tokenizers (experiment-design §2) — FROZEN at gate 1
    masks.py           # mask distributions per domain — FROZEN at gate 1
    spectro.py         # one-off log-mel precompute to disk (float16 cache)
  mu/          # the μ pipeline — FROZEN at gate 1 (prereg-v1 tag covers this dir)
    spectrum.py        # token-correlation spectra under tokenizer+mask (CPU, float64)
    predictor_side.py  # predictor-parametrization term at init
    aggregate.py       # unstable-mode count (primary), max μ, fraction μ>1, side ablations
    controls.py        # H5 trivial baselines: size, spectral slope, intrinsic dim (MST, arXiv:2606.03338)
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
    retrieval_audit.py # bits-vs-chance audit (arXiv:2608.20516)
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

`tools/` keeps thin entrypoints (`gen_configs.py`, `runqueue.py`, `smoke.py`, `gc.py`,
`bench_gpu.py`) that parse argv and call into the package — logic lives in `src/`, where
it is importable and testable.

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
  early-warning signal that the 63 h reserve will be eaten by slowdown, and feeds the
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

Per run, derived from the base seed `s` with fixed offsets (`utils/seeding.py`):
`python random (s)`, `numpy (s+1)`, `torch CPU (s+2)`, `torch CUDA (s+3)`, model-init
generator (`s+4`), mask generator (`s+5`), dataloader generator (`s+6`, plus
`worker_init_fn` seeding each worker as `s+6+worker_id`), probe generator
(`1000·probe_seed + s`). Settings, applied identically to every run:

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
col 28); tag `prereg-v1` reachable; config hash matches the gate-3 manifest; disk ≥ the
halt threshold (§8); on AC power; GPU idle (no other process in `nvidia-smi`); env
fingerprint matches the one recorded at gate 3. Each check failure is one clear line and
a nonzero exit — the queue skips nothing silently.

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

The schedule has 63 h of reserve and a measured-rate projection at every QC gate
(05 §5.5). When projections slip:

1. **First lever — utilization, not science:** the GPU should never be idle while the
   queue is non-empty (the queue runner guarantees this); verify via
   `results/gpu_log_all.csv` utilization gaps in the weekly review. Most "behind
   schedule" on a single-GPU study is idle hours, not slow hours.
2. **Second lever — the pre-registered degradation ladder** (05 §5.6), in its frozen
   order, each activation filed as a prereg amendment.
3. **Never:** reordering the queue to chase promising-looking cells (that is outcome
   peeking by scheduler), trimming seeds, or relaxing stopping rules.
4. If the ladder is exhausted and projection still exceeds 240 h → pilot-budget trigger →
   fallback switch (05 §8.2). The budget ledger (`runner/budget.py`, updated per run)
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

1. **No `pyproject.toml`/`uv.lock` exists today** despite the working `.venv` (torch
   2.15.0+cu132 verified importable 2026-11-09). §1.1's materialize-from-venv procedure
   is my design; risk: a lock resolved today may not reproduce the venv bit-for-bit
   (wheels for +cu132 builds must come from the correct index). The `pip freeze`
   snapshot is the safety net. Confirm the procedure before gate 1, since the env
   fingerprint enters the prereg trail.
2. **Docs 01–04 were not yet written** when this document was authored; §2.2's
   module-ownership mapping assumes the README's model/training/data/eval split. If the
   sibling docs carve differently (e.g., μ pipeline gets its own doc), update the
   mapping table — the `src/` layout itself should survive any reasonable carve.
3. **Epoch-boundary-only checkpointing** (§6.3) relaxes experiment-design §3's
   "checkpoint/resume every 10 min" to "every ≥10 min at an epoch boundary," justified
   by all epochs being ≤ ~3 min. If any gate-3 cell ends up with epochs > ~10 min (e.g.,
   an unexpectedly slow tabular slot), that cell needs mid-epoch checkpointing after
   all — the pilot timing data must check this explicitly at G3.
4. **`warn_only=True` determinism** (§6.2) means some ops may run nondeterministically
   with only an event-log record. The alternative (hard failure) risks a 3 a.m. crash
   mid-grid on an obscure kernel. Red-team should confirm this trade is acceptable given
   the same-machine determinism claims in the test suite (the resume-equivalence test
   will catch any op that actually breaks bitwise resume for our specific models — if it
   passes, the residue is irrelevant in practice).
5. **GPU-seconds definition** (wall-clock while the process holds the CUDA context,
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
