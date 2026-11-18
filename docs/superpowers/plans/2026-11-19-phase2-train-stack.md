# Phase 2 — Training and Evaluation Stack to G2-Ready: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build everything the P1 pilot and gate G2 need: seeds, configs, the Arm P and Arm S training loops with crash-safe checkpoint/resume, mediator snapshots, feature extraction and the linear probe, the runner (preflight, queue, supervision), GPU/disk monitors, the budget ledger, the thermal re-bench, the P1 config set and the GPU smoke tool. Everything is CPU-verified. **No CUDA work runs in this phase.** The first GPU run waits for the user checkpoint in Task 16.

**Architecture:** New code lives in new packages under `src/jepa_mu/` (`train/`, `mediators/`, `eval/`, `runner/`, `monitor/`, `analysis/`) and new files in `utils/`, `models/` and `tools/`. It imports the gate-1-frozen modules (tokenizers, masks, recipes, hashing, numeric, `mu.predictor_side`, `mu.aggregate`) but never edits them, and never imports `jepa_mu.mu.predict`. One arm-agnostic epoch loop (`train/loop.py`) owns checkpointing, resume, stopping, logging and timing. The arms (`train/jepa.py`, `train/supervised.py`) plug in a step and a validation function. The runner launches one run per `uv run --frozen python -I -m jepa_mu.runner.run <run_id>` child under a supervising queue.

**Tech stack:** Python 3.12 (uv `.venv`), torch 2.15.0+cu132, numpy 2.3.5, scipy, pyyaml, threadpoolctl, pytest, ruff. **Only packages already in `uv.lock`**: the lock is certified by `prereg/MANIFEST-v1.sha256`.

**Spec:** `docs/architecture/02-training.md` (arms, schedule, EMA, stopping, seeds, AMP, checkpoint/resume), `04-evaluation.md` §1–§2 and §5 (layer, probe, mediators), `05-experiments.md` §2–§3, P1/G2 and §7 (naming, configs, the pilot, seeds), `06-engineering.md` (layout, logging, monitors, preflight, queue, tests). Above them:
- `prereg/preregistration.md` §10 (the frozen measurement protocol; where the prereg and a 0x doc differ, **the code follows the prereg**);
- `research/constraints.md`;
- `research/question/*`.

**Source digests** (spec values with `file:line` refs, written 2026-11-18/19 against HEAD `9d034d0`): `docs/superpowers/phase2-prep/digests/{02-training,04-evaluation,05-experiments,06-engineering}.md`. Each task names its digest section. Read the section; it quotes the spec.

---

## Context

Phase 1 ended at gate 1. The μ pipeline, its 77 P0 predictions and the pre-registration are frozen as commit `8051120`, tag `prereg-v1`, pushed to the private remote. 0 GPU-h have been spent. The next gate, G2, is the P1 pilot:
- 8 per-slot timing runs;
- the smoke pair (`-mulo` = `cifar100pis0020` at gain 10, `-muhi` = `cifar100pis0010` at gain 5);
- the 40-run shape pass;
- 8 Arm S plateau pilots;
- a 1 h thermal re-bench.

None of the training code exists. Four digest agents read the specs, the Phase-2 audits and the closure register. Their findings shape this plan:
1. **`uv.lock` is certified.** Any new dependency, TensorBoard included, breaks every preflight until an amendment. Phase 2 uses the stdlib and locked packages only, and drops TensorBoard.
2. **Frozen and hashed files Phase 2 must not edit:**
   - every `frozen_paths()` file;
   - `utils/__init__.py`, `models/__init__.py`, `data/__init__.py`;
   - every registry `HELPER_MODULES` entry: `data/io.py`, `data/spectro.py`, `data/splits.py`, `data/ts_common.py`, `utils/hashing.py`, `utils/numeric.py`;
   - every dataset prep module: `data/{ucr,uea,speech,audiomnist,tabular,cifar}.py`. Editing one re-versions `prep_version`, so the committed `data/manifests/*.json`, which are in the manifest, stop matching.

   `data/registry.py`, `models/encoders.py` and `models/predictors.py` are not frozen and may gain functions.
3. **This machine is Void Linux with runit and elogind.**
   - There is no systemd and no NTP; the clock was measured about 328 s behind GitHub.
   - A lid close suspends even while a `sleep` inhibitor is held.
   - The driver (595.112.07) and kernel changed on 2026-11-12, after the bench, with no package hold.
4. **The P1 run list collides.** The shape pass's (b1, sup) runs and the S pilots both resolve to `p1-{slot}-b1-sup-s0`, so the shape pass gets a `-shape` suffix.

## Rulings (controller, 2026-11-19; the user stepped away and asked for full autonomy)

Each ruling is `what — why — cost if wrong`. Rulings that read **frozen prereg text** are marked **[R→user]** and go to the user's review list in Task 16. A rejection there becomes an amendment-0 entry before any GPU run.

- **R1 Scope.** Phase 2 = everything P1 and G2 need, CPU-verified. Out of scope, deferred to Phase 3: the grid stack (sweep mode, seed-0 continuation, Arm R, kNN, retrieval audit, attentive probe, `results.csv` endpoint rows, benefit/analysis, the G3 walk). — Why: G2 needs only this slice (digest 04 §6), and no GPU can run yet. — Cost if wrong: one more plan later.
- **R2 No new dependencies; no TensorBoard.** The human window is a `tools/status.py` table. — Why: `uv.lock` is certified. — Cost if wrong: none, since analysis never reads TB (06:368).
- **R3 Seeds.**
  - `Arm`: jepa = 0, sup = 1, rand = 2.
  - P1 cell integer = `1000 + 0-based data-row index in prereg/predictions-v1.csv` of the run's training cell `{dataset}__{backbone}`.
  - The smoke pair trains on `cifar100__b1` data and keys on that row (= 1009). The two smoke runs therefore share init, data order and mask streams, and **differ only in gain**.
  - Grid cells use the pre-G3 26-row byte-order positions (0–25).

  — Why: 02:563 says P1 uses "their own cell ids"; 1000+ is disjoint from 0–25; a paired smoke design attributes every difference to the gain. — Cost if wrong: regenerate the P1 configs.
- **R4 `-shape` suffix** added to 05 §2.3's closed suffix list. — Why: digest 05 G-1. — Cost if wrong: a rename.
- **R5 [R→user] `W_ep = ceil(W / spe)`.** The plateau floor uses the first epoch boundary at or after warmup ends. — Why: the prereg §10.7 warmup clause is undefined when W is not a whole number of epochs (digest 02 G3); prereg §16.4 item 13 already asks the user about it. — Cost if wrong: tabular stop epochs shift by at most 1.
- **R6 [R→user] 4 persistent DataLoader workers** that only gather pre-tokenized fp32 rows by index. Permutation and masks are drawn in the main process. — Why: the frozen prereg says "4 workers" (pr:1971), and values are worker-count-invariant (a test proves it). — Cost if wrong: speed only.
- **R7 Data order = one stateful stream-1 generator per run, checkpointed.** — Why: A35's pin (02:557, pr:2066); 02 §8.4 inv. 2's "f(run_seed, epoch)" is stale wording, flagged. — Cost if wrong: none for values.
- **R8 Best weights.** A CPU copy is kept in RAM and saved inside every `last.pt`. `ckpt/best.pt` (weights only) is written at every checkpoint and at stop. Fallback is `last → prev` only; `.tmp.pt` is never loaded. — Why: digest 02 D09; one atomic file cannot disagree with itself. — Cost if wrong: none.
- **R9 [R→user] Truncate-then-append on resume** for `train_log.csv` and `mediators.jsonl`; `events.jsonl` is never rewound. The prereg's "appended … never recomputed" is read as "never recomputed post hoc". — Cost if wrong: a log-format amendment.
- **R10 Divergence** also fires on a non-finite global grad norm, before `opt.step()`. — Why: digest 02 G13.
- **R11 `stopped_by` enum** = `plateau | epoch_cap | compute_cap | hard_ceiling | diverged | max_steps | manual`. For Arm S the priority at one boundary is plateau > compute_cap > hard_ceiling. — Why: digest 02 G5/G14; `max_steps` is the shape pass and timing runs.
- **R12 P1 horizons.**
  - Timing runs: schedule length = their own 30 epochs; 2 forced checkpoints, at epochs 10 and 20.
  - Shape runs: `max_steps = min(200, spe)`, schedule length 1 epoch, then 1 validation + 1 snapshot (jepa only) + 1 checkpoint write.
  - Smoke: 75 epochs, fixed horizon.
  - S pilots: Arm S plateau rule, ceiling = cosine length = the slot's planned P cap (TS 300, AU 100, SC 80; tabular = the time-cap computed mid-P1, so the tabular S-pilot configs are generated after it).

  — Why: digest 05 G-3/G-21; per-step cost does not depend on the schedule. — Cost if wrong: the timing runs repeat.
- **R13 Steady-state s/epoch** = median full-protocol epoch wall time over epochs 6..N. Full-protocol time includes validation, snapshots and checkpoint I/O. The full-run mean and the epochs-1–5 mean are also recorded. — Why: digest 05 G-8; epochs 1–5 carry 4 snapshots each.
- **R14 Thermal re-bench** = a 3600 s loop of `bench_gpu.py`'s TinyViT training step (copied, since the original is kept verbatim and is not importable), batch 256, bf16. It logs img/s per 10 s window. D = min(1, median img/s over minutes 40–60 ÷ median over minutes 0–5). — Why: "a re-run of `tools/bench_gpu.py`" (ED row 3); the result is comparable with the 2026-11-08 bench under the new driver.
- **R15 P1 never reads a test split.** The S-pilot head's raw test accuracy is skipped in P1. — Why: P1 produces no endpoints, and the test split is "touched once" (03 §0).
- **R16 [→user, measurement-only] Two P1 additions**, removable by deleting their queue rows:
  - `p1-cifar100-b3-jepa-s0-shape` (anchor b3 is otherwise never timed);
  - an eval-timing pass on both smoke runs' final checkpoints: extraction of train+val, plus the 9 linear CPU fits on train scored on val.
- **R17 Run exit codes** (`runner.run` → queue): 0 finished (includes `diverged`); 2 usage; 3 preflight refused; 4 resume-identity refusal; 5 CUDA OOM; 6 checkpoint corrupt (both `last` and `prev`); anything else = crash.
- **R18 Supervision.**
  - Heartbeat age is measured on `CLOCK_MONOTONIC`.
  - A suspend is detected as `BOOTTIME − MONOTONIC` growth > 5 s during the child's life, and it is not an attempt.
  - At most 3 counted auto-resumes. The counter resets whenever `ckpt_step` advances; the 4th counted no-progress failure means `failed`.
  - Backoff: `min(30·2^(k−1), 600)` s.
  - `status.json` has a single writer: the child while it is alive, the queue otherwise.
  - The queue is started by hand. `tools/runqueue.py` re-execs under `elogind-inhibit --what=sleep:idle[:handle-lid-switch] --mode=block` and refuses to start without an explicit `--lid {inhibit,allow}`, which is the user's D08 choice made at launch.
- **R19 Preflight baseline.** `results/env_baseline.json` is recorded by `tools/env_baseline.py` at P1 start, after the user's D14 decision. P1 configs are checked against `configs/runs/MANIFEST-p1.sha256`. — Why: digest 06 D16; nothing was recorded at G1.
- **R20 Parallel waves.** Tasks with disjoint file sets run in parallel git worktrees and are merged in task order. — Why: the user asked for maximum agent use, and disjoint files cannot conflict. — Cost if wrong: one merge fix-up.

## Global Constraints

- **No CUDA execution** (no `.cuda()`, no CUDA tensors, no CUDA events) in any test or step of this phase. `torch.cuda.is_available()` may be read. GPU code paths exist and are guarded by `device.type == "cuda"`. They are tested only through the CPU twin of each path; the GPU smoke (`tools/smoke.py`) runs after Task 16's user checkpoint.
- **Never edit:** any path `jepa_mu.mu.verify.frozen_paths()` lists, `uv.lock`, the three package `__init__.py` files, any `HELPER_MODULES` entry, any dataset prep module, `tools/bench_gpu.py`, `data/manifests/*`, `prereg/**`. The guard test in Task 1 enforces the first two groups plus `prep_version`.
- **Never import `jepa_mu.mu.predict`** from Phase-2 code; it pins BLAS threads process-wide (06:216). `jepa_mu.mu.verify` is called only as a subprocess.
- **Only locked packages.** No edit to `[project.dependencies]` or `[dependency-groups]`. `pyproject.toml` may gain pytest markers.
- `uv run --frozen` for every command. Python `==3.12.*`, never the system Python. `make check` = ruff check + ruff format --check + pytest, all CPU, offline.
- **Test file basenames are unique across `tests/`** (there are no `__init__.py` files under `tests/`; pytest's default import mode needs unique names). Prefix them by package, e.g. `tests/train/test_train_checkpoint.py`.
- Pinned protocol values are quoted from the prereg or spec and never re-derived. Where the spec is silent, the value comes from this plan's Rulings or the task text.
- Every timestamp is UTC ISO-8601 with `Z`. Heartbeats and timeouts use `time.monotonic()`.
- Logs: `train_log.csv` one row per epoch; `events.jsonl` and `mediators.jsonl` one `canonical_json` object per line; each line one `os.write`, flushed. Non-finite floats become `None` plus a `nonfinite` key, because `canonical_json` raises on NaN.
- **Docs:** any spec change goes in the body text plus a `## Flags for red-team` entry, plus a line in `99-redteam-report.md` §7 "Phase-2 implementation findings" (created in Task 16). Docs are markdown + mermaid and explain the why.
- **Git:** commits under the user's identity, with no Claude trailer (the hook enforces it). One commit per task step that says so; no pushes except the explicit one in Task 16.
- **Compute claim:** this phase is **0 GPU-h**; CPU only, with tests under ~3 min total. The P1 it prepares is ≈ 15.6 GPU-h estimated (05:407; 5.2% of 300). Peak VRAM projected ≤ 1.82 GiB against 3.3 GiB usable.

## Review Focus

1. **Resume equivalence across processes.** A run SIGKILLed after its epoch-2 checkpoint and resumed in a fresh `python -I` process (new str-hash seed) ends bitwise-identical to an uninterrupted run, in weights, the non-timing `train_log.csv` columns and the `mediators.jsonl` numerics. Test: Task 9 `test_resume_equivalence_two_processes`.
2. **The mask stream is consumed exactly once per optimizer step, before the micro-batch split.** A micro-batch of 128 or 64 changes neither the masks nor the gradients beyond fp32 tolerance. Test: Task 9 `test_microbatch_same_masks_and_grads`.
3. **Snapshot steps when spe is small, or does not divide by 4.** Duplicates collapse; spe 3 gives distinct points only; k = 1 for spe 175 is step 44. Test: Task 8 `test_snapshot_steps_table`.
4. **A suspend is not a hang and not an attempt.** A child whose wall clock jumps 2 h during a suspend is resumed without counting an attempt. Test: Task 14 `test_suspend_not_counted`.
5. **`uv.lock`/frozen-file drift caught at launch.** A changed frozen file, a changed manifest or a package version mismatch each produce one `PREFLIGHT-FAIL` line and exit 3, and the queue stops. Test: Task 12 `test_preflight_reports_every_failure`.

---

## File map

```
configs/base.yaml  configs/datasets/<slug>.yaml (20)  configs/arms/{jepa,sup}.yaml
configs/runs/p1-*.yaml (generated, 59)  configs/runs/MANIFEST-p1.sha256
configs/queues/p1a.csv  (p1b.csv generated after the tabular caps)
src/jepa_mu/utils/{seeding,log,store}.py
src/jepa_mu/models/ema.py
src/jepa_mu/train/{__init__,optim,stopping,checkpoint,data,loop,jepa,supervised}.py
src/jepa_mu/mediators/{__init__,snapshots}.py
src/jepa_mu/eval/{__init__,protocol,features,linear_probe}.py
src/jepa_mu/runner/{__init__,plan,resolve,p1,env,preflight,run,queue,budget,smoke}.py
src/jepa_mu/monitor/{__init__,gpu_log,disk,rebench}.py
src/jepa_mu/analysis/{__init__,p1}.py
src/jepa_mu/data/registry.py            (+ load_index)
tools/{gen_configs,runqueue,smoke,thermal_rebench,env_baseline,status,gc}.py
tests/{utils,runner,train,mediators,eval,monitor,analysis}/test_<pkg>_*.py  tests/test_phase2_guards.py
```

**Waves (R20):** W0 = Task 0 (controller). W1 = {1, 3, 4, 5, 8} in parallel. W2 = {2, 6, 7, 11, 12, 13} in parallel. W3 = 9. W4 = 10. W5 = 14. W6 = 15. W7 = 16.

---

### Task 0: Scaffold (controller, inline)

**Files:**
- Create: the `__init__.py` files (docstring only) of `train`, `mediators`, `eval`, `runner`, `monitor`, `analysis`.
- Create: the test dirs `tests/{utils,runner,train,mediators,eval,monitor,analysis}/`.
- Modify: `pyproject.toml`.
- Already copied: the digests.

- [ ] **Step 1:** Add the pytest markers `gpu` ("needs CUDA; run only by tools/smoke.py after the user checkpoint") and `slow` ("> 10 s; still in make check"). Set `addopts = "-m 'not network and not gpu'"`.
- [ ] **Step 2:** Run `make check`. Expected: PASS (744 tests).
- [ ] **Step 3:** Commit `docs: phase-2 plan, spec digests; scaffold phase-2 packages`.

### Task 1: Seeds, run identity, frozen-set guards

**Digest:** 02 §1.1, 05 §1.1–§1.2, 06 §1.0.

**Files:**
- Create: `src/jepa_mu/utils/seeding.py`, `src/jepa_mu/runner/plan.py`.
- Test: `tests/utils/test_utils_seeding.py`, `tests/runner/test_runner_plan.py`, `tests/test_phase2_guards.py`.

**Interfaces — Produces:**
```python
# utils/seeding.py
ROOT: int = 20261118
class Arm(IntEnum): JEPA = 0; SUP = 1; RAND = 2
class Stream(IntEnum): INIT = 0; DATA = 1; MASK = 2; PROBE = 3; LIBRARY = 4
ARM_BY_NAME: Mapping[str, Arm]               # {"jepa": JEPA, "sup": SUP, "rand": RAND}
def seed_sequence(cell: int, arm: Arm, seed: int, stream: Stream, *extra: int) -> np.random.SeedSequence
    # SeedSequence([ROOT, cell, int(arm), seed, int(stream), *extra])
def generator(cell: int, arm: Arm, seed: int, stream: Stream, *extra: int) -> np.random.Generator  # PCG64
def to_torch_seed(ss: np.random.SeedSequence) -> int        # int(ss.generate_state(1, np.uint64)[0] >> 1)
def init_seed(cell: int, arm: Arm, seed: int) -> int        # stream INIT; Arm.RAND uses Arm.JEPA's key (02:562)
def seed_library_globals(cell: int, arm: Arm, seed: int) -> int
    # spawn 4 children of stream LIBRARY: python random.seed, np.random.seed (legacy, uint32),
    # torch.manual_seed (seeds CPU + all CUDA lazily); returns the worker base seed (child 3)
def worker_init_fn(base: int) -> Callable[[int], None]   # seeds random/np/torch with base + worker_id
def apply_process_flags() -> None
    # cudnn.benchmark=False; torch.use_deterministic_algorithms(True, warn_only=True);
    # torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False;
    # raises RuntimeError unless os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
def capture_rng(**gens: np.random.Generator) -> dict
    # {"torch_cpu": ByteTensor, "torch_cuda": list|None (only if torch.cuda.is_initialized()),
    #  "numpy_legacy": tuple, "python": tuple, "gens": {name: g.bit_generator.state}}
def restore_rng(state: dict, **gens: np.random.Generator) -> None
# runner/plan.py
PHASES = ("p0","p1","p2","p3","p4","p5","p6","p7"); ARMS = ("jepa","sup","rand"); BACKBONES = ("b1","b2","b3")
SUFFIXES = ("lrA","lrB","lrC","mulo","muhi","shape")
RUN_ID_RE: re.Pattern   # ^(p[0-7])-([a-z0-9]+)-(b[123])-(jepa|sup|rand)-s([0-4])(?:-(lrA|lrB|lrC|mulo|muhi|shape))?$
@dataclass(frozen=True)
class RunId:
    phase: str; dataset: str; backbone: str; arm: str; seed: int; suffix: str | None = None
    @property
    def cell_id(self) -> str            # f"{dataset}__{backbone}"
    def __str__(self) -> str            # the run_id
def parse_run_id(s: str) -> RunId       # raises ValueError on grammar mismatch
def prediction_rows(path: Path = Path("prereg/predictions-v1.csv")) -> list[str]   # cell_id column, file order
def p1_cell_int(cell_id: str, rows: Sequence[str]) -> int    # 1000 + rows.index(cell_id); KeyError-like ValueError if absent
GRID_CELLS_PRE_G3: tuple[str, ...]   # 24 primary cells + "cifar100__b1", "cifar100__b3", byte-sorted
def grid_cell_positions(cells: Iterable[str]) -> dict[str, int]   # sorted(cells) (byte order) -> index
def seed_cell_int(run: RunId, rows: Sequence[str]) -> int
    # phase p1: smoke (suffix mulo/muhi) -> p1_cell_int("cifar100__b1"), else p1_cell_int(run.cell_id);
    # phases p2-p7: grid_cell_positions(GRID_CELLS_PRE_G3)[run.cell_id]
```

- [ ] **Step 1: Write the failing tests.**
  - `test_seed_sequence_key`: `seed_sequence(7, Arm.SUP, 3, Stream.MASK).entropy == [20261118, 7, 1, 3, 2]`, and `generate_state` equals a hand-built `SeedSequence([20261118, 7, 1, 3, 2])`.
  - `test_streams_distinct`: over all (arm, seed ∈ 0..4, stream), the first `generate_state(4)` values are pairwise distinct.
  - `test_rand_uses_jepa_init`: `init_seed(c, Arm.RAND, k) == init_seed(c, Arm.JEPA, k)`, and `!= init_seed(c, Arm.SUP, k)`.
  - `test_library_globals_reproducible`: two calls produce identical `random.random()`, `np.random.rand()` and `torch.rand(1)` draws afterwards.
  - `test_capture_restore_roundtrip`: draw, capture, draw 5, restore, draw 5 again; identical (torch CPU, numpy legacy, python, and one named PCG64 `Generator`).
  - `test_process_flags`: after `apply_process_flags()` with the env var set: `torch.backends.cudnn.benchmark is False`, `torch.are_deterministic_algorithms_enabled()`, `torch.is_deterministic_algorithms_warn_only_enabled()`, both `allow_tf32 is False`. Without the env var it raises (use `monkeypatch.delenv`).
  - `test_run_id_grammar`: accepts `p1-forda-b1-jepa-s0`, `p1-cifar100-b1-jepa-s0-mulo`, `p2-elecdev-b3-sup-s4`, `p2-elecdev-b3-jepa-s0-lrA`, `p1-sc35-b2-sup-s0-shape`; rejects `p1-ForDA-b1-jepa-s0`, `-lrD`, `-foo`, `s5`, `b4`, `p8`.
  - `test_p1_cell_ints`: `p1_cell_int("cifar100__b1", rows) == 1009`; every int is ≥ 1000; both smoke runs give 1009.
  - `test_grid_positions`: `adult__b1` → 0, `cifar100__b1` → 6, `cifar100__b3` → 7, `sc35__b3` → 25. The list without the jannis rows keeps `pendigits__b1` → 20 only when positions come from the full list (assert the function is applied to `GRID_CELLS_PRE_G3`, never to a filtered list).
  - `tests/test_phase2_guards.py::test_prep_versions_unchanged`: for every `data/manifests/*.json`, importing the registry entry modules and computing `registry.prep_version(get_entry(slug))` equals `manifest["prep_version"]`.
  - `test_hash_only_passes`: subprocess `env -i HOME PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -I -m jepa_mu.mu.verify --hash-only` → rc 0.
  - `test_no_phase2_imports_predict`: AST-scan `src/jepa_mu/**/*.py` outside `mu/` for `jepa_mu.mu.predict` / `from jepa_mu.mu import predict` → none. Then a subprocess `python -I` imports every module under `train, mediators, eval, runner, monitor, analysis` plus `utils.seeding`, `utils.log` and `utils.store` (skip missing ones), and asserts `'jepa_mu.mu.predict' not in sys.modules` and `'OMP_NUM_THREADS' not in os.environ`.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/utils tests/runner tests/test_phase2_guards.py -q`. Expected: FAIL (modules missing).
- [ ] **Step 3:** Implement both modules. Derive `GRID_CELLS_PRE_G3` from `prediction_rows` (role `primary`, plus the two `cifar100__b1/b3` anchor rows), asserting 26.
- [ ] **Step 4:** Run the same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(seeds): seed streams, run-id grammar, P1/grid cell ints, frozen-set guards`.

### Task 2: Config layers, resolver, P1 run set, generated configs

**Digest:** 05 §1.4–§1.6, 06 §3. **Consumes:** Task 1 `RunId`, `parse_run_id`, `seed_cell_int`, `prediction_rows`; `models.recipes.strict_yaml_load`, `load_recipe`; `prereg/mu-v1/smoke_pair.json`.

**Files:**
- Create: `configs/base.yaml`, `configs/datasets/<slug>.yaml` (one per `data/manifests/*.json`, 20 files), `configs/arms/{jepa,sup}.yaml`, `src/jepa_mu/runner/resolve.py`, `src/jepa_mu/runner/p1.py`, `tools/gen_configs.py`.
- Generated and committed: `configs/runs/p1-*.yaml`, `configs/runs/MANIFEST-p1.sha256`, `configs/queues/p1a.csv`.
- Test: `tests/runner/test_runner_resolve.py`, `tests/runner/test_runner_p1.py`.

**Interfaces — Produces:**
```python
class ConfigError(ValueError)
@dataclass(frozen=True) class RunMeta:
    run_id: str; phase: str; kind: Literal["timing","smoke","shape","s_pilot","sweep","final","anchor"]
    dataset: str          # data slug (files)        e.g. "cifar100"
    pool_slug: str        # tokenizer + MASK_SPECS key; smoke runs use "cifar100"
    mu_cell: str          # predictions row step0_mu compares to; smoke: "cifar100pis0020__b1"
    backbone: str; arm: str; seed: int; suffix: str | None; cell_int: int; pred_init_gain: float = 1.0
@dataclass(frozen=True) class TrainerCfg: batch: int; micro_batch: int; betas: tuple[float, float]; eps: float
    weight_decay: float; grad_clip: float; eta_min_ratio: float; warmup_min_epochs: int; warmup_frac: float
@dataclass(frozen=True) class PrecisionCfg: autocast_dtype: Literal["bfloat16"]; tf32: bool
@dataclass(frozen=True) class ValidationCfg: n_draws: int; seed_base: int; batch: int
@dataclass(frozen=True) class CheckpointCfg: min_interval_s: float; force_epochs: tuple[int, ...]
@dataclass(frozen=True) class DataCfg: num_workers: int; persistent_workers: bool; pin_memory: bool
@dataclass(frozen=True) class DatasetCfg: slug: str; domain: Literal["ts","audio","tab","anchor"]; epoch_cap: int | None; n_classes: int
@dataclass(frozen=True) class ArmCfg: name: Literal["jepa","sup","rand"]; mediators: bool
@dataclass(frozen=True) class HorizonCfg: schedule_epochs: int; max_epochs: int | None; max_steps: int | None
    plateau_stop: bool; hfix: bool
@dataclass(frozen=True) class RunConfig:
    run: RunMeta; trainer: TrainerCfg; precision: PrecisionCfg; validation: ValidationCfg
    checkpoint: CheckpointCfg; data: DataCfg; dataset: DatasetCfg; arm: ArmCfg; horizon: HorizonCfg
    backbone: Mapping[str, Any]      # == strict_yaml_load(configs/backbones/<bb>.yaml)["backbone"], read-only
    lr: float; compute_cap_gpu_s: float | None; heartbeat_s: float
def deep_merge(*layers: Mapping[str, Any]) -> dict       # dict∘dict recurses; scalars/lists replace; explicit None overrides; dict↔scalar → ConfigError
def load_layers(dataset: str, backbone: str, arm: str, root: Path = Path("configs")) -> list[dict]
def resolve_dict(run_fields: Mapping[str, Any], root: Path = Path("configs")) -> dict   # base ← datasets/X ← backbones/Y ← arms/Z ← run_fields
def from_dict(d: Mapping[str, Any]) -> RunConfig          # unknown / missing key / wrong type → ConfigError (str for float is wrong)
def to_dict(cfg: RunConfig) -> dict
def dump_yaml(d: Mapping[str, Any]) -> str                # the ONE emitter: yaml.safe_dump(d, sort_keys=True, default_flow_style=False, allow_unicode=False)
def read_run_config(path: Path) -> RunConfig              # strict_yaml_load + from_dict; asserts backbone layer untouched
def config_hash(path: Path) -> str                        # sha256_file(path)[:12]
# runner/p1.py
P1_SLOTS = ("forda","elecdev","pendigits","sc35","audiomnist","adult","helena","jannis")
SHAPE_COMBOS = (("b1","sup"),("b2","jepa"),("b2","sup"),("b3","jepa"),("b3","sup"))
P_CAPS = {"ts": 300, "audiomnist": 100, "sc35": 80, "anchor": 200}   # tabular: None (time-cap)
@dataclass(frozen=True) class P1Run: run_id: RunId; kind: str; horizon: Mapping[str, Any]; pred_init_gain: float
    pool_slug: str; mu_cell: str; force_epochs: tuple[int, ...]; budget_category: str; max_resumes: int
def p1a_runs(smoke_pair: Mapping, spe: Mapping[str, int]) -> list[P1Run]
    # order (R12/R16): smoke mulo, smoke muhi, 8 timing (slot order), 40 shape (slot × SHAPE_COMBOS), cifar100 b3 shape
def p1b_runs(tab_caps: Mapping[str, int], spe: Mapping[str, int]) -> list[P1Run]   # 8 S pilots, slot order
def run_fields(r: P1Run, rows: Sequence[str]) -> dict     # per-run layer: run, lr (1e-3), horizon, checkpoint.force_epochs
def steps_per_epoch(slug: str, data_root_manifests: Path = Path("data/manifests"), batch: int = 256) -> int  # split_counts.train // 256
# tools/gen_configs.py --phase p1a | --phase p1b --tab-caps PATH   (refuses to overwrite an existing different file; rewrites MANIFEST-p1)
```
Pinned values:
- **`base.yaml`:**
  - `trainer: {batch: 256, micro_batch: 256, betas: [0.9, 0.999], eps: 1.0e-08, weight_decay: 0.05, grad_clip: 1.0, eta_min_ratio: 0.01, warmup_min_epochs: 3, warmup_frac: 0.05}`;
  - `precision: {autocast_dtype: bfloat16, tf32: false}`;
  - `validation: {n_draws: 8, seed_base: 2000, batch: 256}`;
  - `checkpoint: {min_interval_s: 600, force_epochs: []}`;
  - `data: {num_workers: 4, persistent_workers: true, pin_memory: true}`;
  - `heartbeat_s: 60`;
  - `compute_cap_gpu_s: null`.
- **Datasets:** `n_classes` comes from the manifest's `label_map` (or `y` classes recorded there), and a test checks it against the manifest. `domain` comes from the registry entry, with cifar100 → `anchor`. `epoch_cap` is `P_CAPS`, tabular `null`.
- **Arms:** `jepa: {name: jepa, mediators: true}`, `sup: {name: sup, mediators: false}`.
- **P1 horizons (R12):**
  - timing: `{schedule_epochs: 30, max_epochs: 30, max_steps: null, plateau_stop: false, hfix: false}`, `force_epochs [10, 20]`, category `row1/timing`;
  - smoke: `{75, 75, null, false, false}`, category `row2/smoke-pair`;
  - shape: `{schedule_epochs: 1, max_epochs: 1, max_steps: min(200, spe), plateau_stop: false, hfix: false}`, category `row1/shape`, `max_resumes 1`;
  - S pilot: `{cap, cap, null, true, false}` with cap = `P_CAPS` or the tabular time-cap, category `row1/s-pilot`;
  - the R16 b3 shape run: category `row1/shape`.
- **Queue:** `configs/queues/p1a.csv` columns `order,run_id,kind,depends_on,max_resumes,budget_category`. Row 0 is `bench` with `run_id` `p1-rebench`, category `row3/rebench`. Then the `p1a_runs` order.
- **spe (b256):** forda 12, elecdev 31, pendigits 26, sc35 331, audiomnist 78, adult 137, helena 183, jannis 235, cifar100 175.

- [ ] **Step 1: Write the failing tests.**
  - `test_deep_merge_semantics`: `deep_merge({"a":{"x":1,"y":2}},{"a":{"y":3}}) == {"a":{"x":1,"y":3}}`; lists replace; explicit `None` overrides; absent keeps; dict→scalar raises `ConfigError`.
  - `test_from_dict_rejects`: unknown key, missing key, and `lr: "3e-4"` (str) each raise `ConfigError`; `True` for an int field raises.
  - `test_runconfig_frozen`: attribute assignment raises `dataclasses.FrozenInstanceError`; `backbone` mapping is read-only.
  - `test_backbone_layer_untouched`: the resolved `backbone` equals `strict_yaml_load("configs/backbones/b2.yaml")["backbone"]`; a run layer with a `backbone:` key raises.
  - `test_print_roundtrip`: for every committed `configs/runs/p1-*.yaml`, `dump_yaml(to_dict(read_run_config(p)))` equals the file bytes, and `python -m jepa_mu.runner.resolve --print p` stdout equals the file bytes.
  - `test_committed_configs_current`: regenerating p1a into `tmp_path` gives byte-identical files and `MANIFEST-p1.sha256`.
  - `test_p1a_run_list`: 51 ids (2 smoke + 8 timing + 40 shape + 1 b3 shape), all unique, all matching `RUN_ID_RE`, none `-shape` for (b1, jepa).
  - `test_smoke_gains_from_file`: `-mulo` → `pred_init_gain 10`, `mu_cell "cifar100pis0020__b1"`; `-muhi` → 5 and `"cifar100pis0010__b1"`. Both have `pool_slug "cifar100"`, `dataset "cifar100"`, `cell_int 1009`. Every other config resolves gain 1.0.
  - `test_p1_lr`: every P1 config has `lr == 1e-3`.
  - `test_shape_horizon`: sc35 and jannis get `max_steps 200`; forda gets 12.
  - `test_p1b_requires_tab_caps`: a missing tabular cap raises; with `{"adult": 57, "helena": 60, "jannis": 52}` the adult pilot gets `schedule_epochs = max_epochs = 57`.
  - `test_dataset_yaml_n_classes`: matches each manifest.
  - `test_gen_refuses_overwrite`: a different existing file raises; an identical one is a no-op.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/runner -q`. Expected: FAIL.
- [ ] **Step 3:** Implement, then run `uv run --frozen python -I tools/gen_configs.py --phase p1a` to generate the configs, the manifest and the queue.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(config): YAML layers, typed resolver, P1 run set and generated p1a configs`.

### Task 3: Optimizer, schedule, EMA teacher

**Digest:** 02 §1.0, §1.2–§1.3.

**Files:**
- Create: `src/jepa_mu/train/optim.py`, `src/jepa_mu/models/ema.py`.
- Test: `tests/train/test_train_optim.py`.

**Interfaces — Produces:**
```python
# train/optim.py
def total_steps(spe: int, schedule_epochs: int) -> int                 # spe * schedule_epochs
def warmup_steps(spe: int, schedule_epochs: int, min_epochs: int = 3, frac: float = 0.05) -> int
    # max(min_epochs*spe, round_half_up(Fraction(spe*schedule_epochs) * Fraction(frac).limit_denominator()))
def warmup_epochs(spe: int, schedule_epochs: int) -> int               # ceil(W / spe)  (R5)
def lr_at(k: int, base: float, spe: int, schedule_epochs: int, eta_min_ratio: float = 0.01) -> float
    # k < W: base*(k+1)/W;  W <= k < S: eta_min + (base-eta_min)*0.5*(1+cos(pi*(k-W)/(S-W)));  k >= S: eta_min
def param_groups(*modules: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]   # (decay, no_decay)
    # decay iff the owning module is nn.Linear / nn.Conv1d / nn.Conv2d and the param name is "weight";
    # every other param (biases, norms, nn.Embedding, TokenwiseLinear weight+bias, pos/channel/mask tables,
    # predictor mask_query/pos) is no_decay; asserts each param in exactly one group, no duplicates
def build_adamw(modules: Sequence[nn.Module], base_lr: float, cfg: TrainerCfg) -> torch.optim.AdamW
def set_lr(opt: torch.optim.Optimizer, lr: float) -> None
# models/ema.py
def ema_momentum(k: int, total: int, m0: float, m_end: float) -> float  # m0 + (m_end - m0) * k / total
class EMATeacher(nn.Module):
    def __init__(self, online: nn.Module) -> None      # deepcopy, float32, requires_grad_(False), eval()
    @torch.no_grad()
    def update(self, online: nn.Module, m: float) -> None   # θ̄ ← m·θ̄ + (1−m)·θ over parameters; buffers copied
    @torch.no_grad()
    def forward(self, values: Tensor) -> Tensor        # self.encoder(values, visible_idx=None)
```
`TrainerCfg` comes from Task 2. If Task 2 is not merged yet, use a local `Protocol` with the same attribute names.

- [ ] **Step 1: Write the failing tests.**
  - `test_warmup_steps`: (spe, epochs) → W: (12, 300) → 180; (331, 80) → 1324; (175, 200) → 1750; (175, 75) → 656; (137, 57) → 411.
  - `test_warmup_epochs`: (12, 300) → 15; (175, 75) → 4 (656/175 = 3.75 → 4); (137, 70) → 4 (W = 480).
  - `test_lr_at`: base 1e-3, (12, 300): `lr_at(0) == 1e-3/180`; `lr_at(179) == 1e-3`; `lr_at(180) == 1e-3`; `lr_at(3599)` is in (1e-5, 1e-5 + 1e-9); `lr_at(3600) == lr_at(3700) == 1e-5`; monotone non-increasing for k ≥ W.
  - `test_param_groups_by_type`: for `build_encoder` + `build_predictor` of b1/b2/b3 on the forda, cifar100 and adult specs, every parameter is in exactly one group. Every `TokenwiseLinear` weight and bias, LayerNorm/GroupNorm param, bias, `pos`, `channel`, `mask_vector`, `mask_query` → no_decay. `embed.proj.weight`, `in_proj.weight`, `out_proj.weight`, every conv weight → decay. Both lists are non-empty.
  - `test_adamw_hparams`: betas (0.9, 0.999), eps 1e-8, group wds (0.05, 0.0).
  - `test_ema_momentum`: `ema_momentum(0, 1000, 0.996, 1.0) == 0.996`; `(500, …) == 0.998`; `(999, …) < 1.0`.
  - `test_ema_init_exact`: teacher params equal online bitwise, fp32, `requires_grad False`, and absent from the optimizer.
  - `test_ema_update_formula`: after one update with m = 0.9, every teacher param == `0.9*old + 0.1*online` within fp32 ulp.
  - `test_ema_no_grad_reaches_teacher`: a loss through teacher outputs gives no `.grad` on teacher params.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/train/test_train_optim.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Use `torch._foreach_lerp_` (or an explicit loop) in fp32.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(train): AdamW groups by module type, warmup-cosine schedule, EMA teacher`.

### Task 4: Stopping rules

**Digest:** 02 §1.7.

**Files:**
- Create: `src/jepa_mu/train/stopping.py`.
- Test: `tests/train/test_train_stopping.py`.

**Interfaces — Produces:**
```python
StopReason = Literal["plateau","epoch_cap","compute_cap","hard_ceiling","diverged","max_steps","manual"]
REL = 1e-3
def patience_for(cap_epochs: int) -> int                 # max(8, math.ceil(cap_epochs / 10)) (integer arithmetic)
@dataclass
class PlateauStopper:
    mode: Literal["min","max"]; patience: int; warmup_epochs: int; rel: float = REL
    best: float | None = None; best_epoch: int | None = None
    def update(self, epoch: int, value: float) -> bool   # returns improved; ValueError on non-finite
        # min: improved iff best is None or value < best*(1-rel); max: iff value > best*(1+rel); strict
    def should_stop(self, epoch: int) -> bool            # epoch - best_epoch >= patience and epoch >= warmup_epochs + patience
    def state_dict(self) -> dict; def load_state_dict(self, d: dict) -> None
def hard_ceiling_epochs(p_cap_epochs: int) -> int        # 3 * p_cap_epochs
def compute_cap_stop(cum_gpu_s: float, epochs_done: int, cap_gpu_s: float) -> bool
    # stop at this boundary iff cum + (cum/epochs_done)/2 >= cap  (the boundary nearest cap_S, 02:347)
def s_stop_reason(*, plateau: bool, compute_cap: bool, at_ceiling: bool) -> StopReason | None   # priority R11
```

- [ ] **Step 1: Write the failing tests.**
  - `test_patience_for`: 300 → 30, 100 → 10, 80 → 8, 200 → 20, 50 → 8, 81 → 9.
  - `test_plateau_strict`: best 1.0 → `update(2, 0.999)` is not an improvement (exactly `best*(1-1e-3)`); `0.99899` is.
  - `test_subthreshold_does_not_reset`: a sequence of sub-threshold gains leaves `best_epoch` unchanged; the stop fires at `best_epoch + patience`.
  - `test_warmup_floor`: patience 30, `warmup_epochs` 15, best at epoch 1, flat afterwards → `should_stop` is first True at epoch 45 (not 31).
  - `test_max_mode`: an improvement iff `a > best*(1+1e-3)`.
  - `test_nonfinite_raises`: NaN and inf raise `ValueError`.
  - `test_state_roundtrip`: `load_state_dict(state_dict())` reproduces the decisions.
  - `test_compute_cap_nearest`: 10 s epochs, cap 95 s → stop after epoch 9 (90 + 5 ≥ 95); cap 94 → after epoch 9; cap 96 → after epoch 10.
  - `test_s_stop_priority`: all three true → `"plateau"`; compute + ceiling → `"compute_cap"`; ceiling only → `"hard_ceiling"`; none → None.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/train/test_train_stopping.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(train): plateau, compute-cap and ceiling stopping rules`.

### Task 5: Log and store primitives

**Digest:** 06 §1.1; 02 §5 D21; 06 D06.

**Files:**
- Create: `src/jepa_mu/utils/log.py`, `src/jepa_mu/utils/store.py`.
- Test: `tests/utils/test_utils_log.py`, `tests/utils/test_utils_store.py`.

**Interfaces — Produces:**
```python
# utils/log.py
def utc_now() -> str                                      # "2026-11-19T01:02:03.456Z"
def atomic_write_bytes(path: Path, data: bytes) -> None   # tmp in same dir → fsync file → os.replace → fsync dir
def atomic_write_json(path: Path, obj: Mapping) -> None   # canonical_json(jsonable(obj))
def jsonable(obj: Any) -> Any                             # non-finite floats → None, adds "nonfinite": [keys]; numpy scalars → py
def repair_tail(path: Path) -> int                        # truncate bytes after the last b"\n"; returns bytes cut
class CsvLog:
    def __init__(self, path: Path, columns: Sequence[str]) -> None   # repair_tail; header written once; mismatch → ValueError
    def append(self, row: Mapping[str, object]) -> None   # keys == columns exactly; floats repr(); None/NaN → ""; one os.write; fsync
    def rows(self) -> list[dict[str, str]]
    def rewind(self, keep: Callable[[dict[str, str]], bool]) -> int   # atomic rewrite keeping rows; returns rows dropped
class JsonlLog:
    def __init__(self, path: Path) -> None
    def append(self, obj: Mapping) -> None                # canonical_json(jsonable(obj)) one line, O_APPEND, fsync
    def rows(self) -> list[dict]
    def rewind(self, keep: Callable[[dict], bool]) -> int
EVENT_KINDS: frozenset[str]   # attempt_start, attempt_end, resume, checkpoint, oom, nonfinite, stop, determinism_warning,
                              # throttle_alert, throughput_alert, cooldown_requested, cooldown, ac_lost, ac_restored,
                              # disk_warn, disk_halt, hang_kill, suspend_detected, preflight_fail, gc, heartbeat_gap, note
def event(run_dir: Path, kind: str, source: str, **fields: Any) -> None   # appends to run_dir/"events.jsonl"; unknown kind → ValueError
# utils/store.py — locked, append-only CSV (budget ledger now; results.csv in Phase 3)
class DuplicateKeyError(RuntimeError)
class LockedCsv:
    def __init__(self, path: Path, columns: Sequence[str], key: Sequence[str], lock: Path | None = None) -> None
    def append(self, rows: Sequence[Mapping[str, object]]) -> int
        # fcntl.flock(lock, LOCK_EX) → repair_tail → read keys → for each row: same key & same bytes except
        # columns in `volatile` → skip; same key, different bytes → DuplicateKeyError; else append → fsync → unlock; returns appended
    volatile: tuple[str, ...] = ("timestamp_utc",)
    def read(self) -> list[dict[str, str]]
```

- [ ] **Step 1: Write the failing tests.**
  - `test_csvlog_header_and_flush`: append → bytes on disk before close; reopening with other columns raises.
  - `test_repair_tail`: `b"a,b\n1,2\n3,"` → `b"a,b\n1,2\n"`, returns 2.
  - `test_rewind`: rows epoch 1..5, `rewind(lambda r: int(r["epoch"]) <= 3)` → 3 rows remain, returns 2, no temp file left.
  - `test_jsonable_nonfinite`: `{"a": float("nan"), "b": 1.0}` → `{"a": None, "b": 1.0, "nonfinite": ["a"]}`; `canonical_json` does not raise.
  - `test_atomic_write_json`: content == `canonical_json`; no `.tmp` siblings; `os.replace` used (monkeypatch spy); the directory fd is fsynced (spy on `os.fsync` call count ≥ 2).
  - `test_event_unknown_kind`: raises.
  - `test_lockedcsv_dedupe`: an identical row except `timestamp_utc` → skipped (0 appended); a different value → `DuplicateKeyError`.
  - `test_lockedcsv_concurrent`: 2 subprocesses × 50 distinct rows → 100 rows, header once, every line parses.
  - `test_lockedcsv_torn_tail`: a pre-existing torn tail is cut before the append.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/utils/test_utils_log.py tests/utils/test_utils_store.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement with `os.open(O_WRONLY|O_APPEND|O_CREAT)` and a single `os.write` per line.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(utils): crash-safe CSV/JSONL logs, atomic writes, locked append-only store`.

### Task 6: Checkpoint and GPU-seconds meter

**Digest:** 02 §1.8, D09, D25 (K-items). **Consumes:** Task 5 `atomic_write_bytes`; Task 1 `capture_rng`/`restore_rng`.

**Files:**
- Create: `src/jepa_mu/train/checkpoint.py`.
- Test: `tests/train/test_train_checkpoint.py`.

**Interfaces — Produces:**
```python
SCHEMA_VERSION = 1
class CheckpointCorrupt(RuntimeError)
class IdentityMismatch(RuntimeError)
@dataclass(frozen=True) class Identity:
    config_hash: str; manifest_sha256: str; seed_key: tuple[int, int, int, int]   # (20261118, cell_int, arm, seed)
    micro_batch: int; val_masks_sha256: str | None; schema_version: int = SCHEMA_VERSION; code_commit: str = ""
def atomic_torch_save(obj: Mapping, path: Path) -> None       # torch.save to tmp in same dir → fsync → os.replace → fsync dir
def save_checkpoint(run_dir: Path, payload: Mapping) -> None   # ckpt/.tmp.pt written; then os.replace(last, prev) if last exists; os.replace(tmp, last); fsync dir
def load_checkpoint(run_dir: Path, identity: Identity) -> dict | None
    # None if no ckpt/last.pt and no ckpt/prev.pt; try last then prev (torch.load(weights_only=False) + schema check);
    # identity fields other than code_commit must match → IdentityMismatch; both unreadable → CheckpointCorrupt; never deletes
def write_weights(path: Path, weights: Mapping[str, Mapping[str, Tensor]]) -> str   # atomic; returns sha256 of the file
def state_to_cpu(sd: Mapping[str, Tensor]) -> dict[str, Tensor]    # detached CPU clones (the in-RAM best copy, R8)
class GpuSecondsMeter:
    def __init__(self, device: torch.device) -> None
    def start(self) -> None; def stop(self) -> None              # cuda: Event(enable_timing) pairs; cpu: time.perf_counter
    def epoch_total(self) -> float                                # synchronizes once; sums pairs since last call; seconds
```
Payload keys (02 §8.2 + K-items):
- `identity` (`asdict(Identity)`);
- `weights` `{name: state_dict}` for online encoder, predictor or head, and the EMA teacher;
- `best_weights` (same structure or None);
- `optimizer`;
- `counters {step, epoch}`;
- `lr_at_step`;
- `rng` (`capture_rng` incl. the stream-1 data generator and the stream-2 mask generator);
- `stopper` (`PlateauStopper.state_dict()`);
- `gpu_s`;
- `snapshot_cursor`;
- `flags {pred_init_gain_applied: bool, step0_mu_sha256: str|None}`;
- `sv_c0` (step-0 centred singular values, list or None);
- `primary {best_epoch, plateau_fired: bool, stop_epoch}`.

There is no scaler key; the loader raises if one is present (K14).

- [ ] **Step 1: Write the failing tests.**
  - `test_save_load_roundtrip`: tensors and RNG state equal after the roundtrip.
  - `test_rotation`: save A then B → `last` = B and `prev` = A.
  - `test_crash_between_rotation_steps`: with `os.replace` monkeypatched to raise on the second call, `load_checkpoint` returns `prev` (= the previous `last`).
  - `test_corrupt_last_falls_back`: truncated `last.pt` → `prev` is loaded.
  - `test_both_corrupt`: raises `CheckpointCorrupt`.
  - `test_tmp_never_loaded`: only a `.tmp.pt` present → returns None, and the tmp file still exists.
  - `test_identity_refusal`: a changed `config_hash` or `manifest_sha256` raises `IdentityMismatch`; a changed `code_commit` does not.
  - `test_scaler_key_rejected`.
  - `test_write_weights_sha`: the returned sha256 == `sha256_file`.
  - `test_meter_cpu`: two start/stop pairs around `time.sleep(0.01)` → `epoch_total()` ≥ 0.02 and resets afterwards.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/train/test_train_checkpoint.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(train): atomic rotating checkpoints with identity checks; GPU-seconds meter`.

### Task 7: Training data — split tensors, medprobe, validation masks, loader, mask indices

**Digest:** 02 §1.4 (masks, val), D01, G16, G20; 04 G22, G23. **Consumes:** Task 1 generators; frozen `tokenizers.spec_for/tokenize`, `masks.sample/simulate_multiblock_batch/MASK_SPECS`; `registry.load_arrays/read_manifest/processed_dir`.

**Files:**
- Modify: `src/jepa_mu/data/registry.py` (add `load_index`).
- Create: `src/jepa_mu/train/data.py`.
- Test: `tests/train/test_train_data.py`, using a fake processed dataset built in `tmp_path`. Build it with the `tests/data/fake_dataset.py` helpers where they fit; otherwise write the manifest and npz with `data.io.write_npz` and `splits.write_index_file`, as the registry docstring specifies.

**Interfaces — Produces:**
```python
# data/registry.py (addition; registry.py is not frozen and not a HELPER_MODULE)
def load_index(slug: str, name: Literal["medprobe","mu_subsample"], data_root: Path) -> np.ndarray   # sha256-checked vs manifest["split_sha256"][name]
# train/data.py
@dataclass(frozen=True) class SplitTensors: values: torch.Tensor; y: torch.Tensor   # (n,T,D_max) float32 CPU, (n,) int64
@dataclass(frozen=True) class TrainData:
    pool_slug: str; data_slug: str; spec: TokenizerSpec; mask_spec: MaskSpec
    train: SplitTensors; val: SplitTensors; medprobe_idx: np.ndarray; n_classes: int
    @property
    def spe(self) -> int                  # len(train) // 256
def load_train_data(pool_slug: str, data_slug: str, data_root: Path) -> TrainData   # never loads the test split (R15)
@dataclass(frozen=True) class MaskIdx:
    ctx: torch.Tensor                     # (B, T_ctx) int64, ascending per row
    tgt: tuple[torch.Tensor, ...]         # per-sample kinds: 1 block (B, T_tgt); multiblock: n_pred blocks (B, h*w), sampling order
def mask_indices(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskIdx
    # exactly ONE masks call: multiblock → simulate_multiblock_batch(spec, rng, n); else sample(spec, rng, n); asserts rectangular
@dataclass(frozen=True) class ValMasks: draws: tuple[tuple[MaskIdx, ...], ...]   # [d][batch]
def build_val_masks(spec: MaskSpec, n_val: int, n_draws: int = 8, seed_base: int = 2000, batch: int = 256) -> ValMasks
    # draw d uses np.random.default_rng(seed_base + d); val split in index order; batches of 256;
    # a short last batch: multiblock simulates 256 and keeps the first n rows; per-sample kinds sample n
def val_masks_digest(vm: ValMasks) -> str     # sha256 over the canonical byte layout of every index tensor
class EpochBatches(torch.utils.data.Sampler[list[int]]):
    def __init__(self, n: int, batch: int, rng: np.random.Generator) -> None   # rng = stream-1 generator (checkpointed)
    def __iter__(self)                     # perm = rng.permutation(n) ONCE per epoch; drop_last; yields index lists
def make_loader(split: SplitTensors, sampler: EpochBatches, cfg: DataCfg, worker_base_seed: int) -> torch.utils.data.DataLoader
    # dataset returns (values[i], y[i]); batch_sampler=sampler; num_workers=cfg.num_workers; persistent_workers when >0
```

- [ ] **Step 1: Write the failing tests.**
  - `test_load_index_checked`: a flipped byte in `medprobe.json` → `IntegrityError`.
  - `test_never_loads_test`: `test.npz` replaced with garbage → `load_train_data` still succeeds.
  - `test_tokens_fp32`: values dtype float32; float16 spec inputs are cast exactly.
  - `test_mask_one_call`: `mask_indices` consumes the generator exactly like one `masks.sample(spec, copy_of_rng, 256)` call (compare the following draws), for the ts_span (forda), spec_block (audiomnist), tab_subset (adult) and multiblock (cifar100) specs.
  - `test_mask_rectangular`: forda ctx 15 / tgt 16; audiomnist ctx 32 / tgt 32; adult tgt 7; cifar100: 4 target blocks, each `h*w` wide.
  - `test_val_masks_deterministic`: two builds → equal digests; a different `seed_base` → a different digest; draw d equals the `default_rng(2000+d)` sequence.
  - `test_epoch_batches_one_permutation`: one epoch consumes exactly one `permutation(n)`; `drop_last` (n = 1000, batch 256 → 3 batches).
  - `test_loader_worker_invariance`: batches with `num_workers` 0 and 2 are identical (CPU, small fixture).
- [ ] **Step 2:** Run `uv run --frozen pytest tests/train/test_train_data.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS. Also confirm `tests/test_phase2_guards.py::test_prep_versions_unchanged` still passes.
- [ ] **Step 5:** Commit `feat(train): split tensors, medprobe index, validation masks, epoch sampler and loader`.

### Task 8: Mediator snapshots and pooled features

**Digest:** 02 §1.9; 04 §1.1, §1.6, G7.

**Files:**
- Create: `src/jepa_mu/mediators/snapshots.py`, `src/jepa_mu/eval/protocol.py`, `src/jepa_mu/eval/features.py`.
- Test: `tests/mediators/test_mediators_snapshots.py`, `tests/eval/test_eval_features.py`.

**Interfaces — Produces:**
```python
# eval/protocol.py — frozen constants in one place (prereg §10.2/§10.6)
LAYER = "enc_final_meanpool"; PROBE_LRS = (3e-4, 1e-3, 3e-3); PROBE_EPOCHS = 100; PROBE_BATCH = 1024
PROBE_SEEDS = (0, 1, 2); BN_MOMENTUM = 0.1; KAPPA = 1.0; T_EPOCH = 5; KAPPA_SEC = 2.0; T_EPOCH_SEC = 2
# eval/features.py
@torch.no_grad()
def encode_pooled(encoder: nn.Module, values: torch.Tensor, *, device: torch.device, batch_size: int = 512,
                  visible_idx: torch.Tensor | None = None) -> np.ndarray
    # encoder.eval(); torch.autocast(device.type, enabled=False); fp32; z = encoder(v, idx).float().mean(dim=1); (n, d_fam) float32
def encoder_sha256(encoder: nn.Module) -> str    # sha256 over sorted state_dict keys + fp32 bytes
# mediators/snapshots.py
def snapshot_steps(spe: int, last_step: int) -> list[int]
    # sorted distinct: 0; round_half_up(Fraction(k*spe, 4)) for k = 1..20; 5*j*spe for j >= 2; all <= last_step
def singular_values(z: np.ndarray, centred: bool) -> np.ndarray   # float64, descending, np.linalg.svd(compute_uv=False)
def rankme(s: np.ndarray) -> float               # exp(-Σ p log p), p = s/Σs, 0·log0 = 0, no ε; Σs == 0 → nan (G7)
def realized_unstable_count(s_t: np.ndarray, s_0: np.ndarray, kappa: float = 1.0) -> int   # #{i: s_t[i] > kappa*s_0[i]}, strict
def ols_slope(x: Sequence[float], y: Sequence[float]) -> float     # closed form, float64, math.fsum; < 2 finite points → nan
@dataclass(frozen=True) class Snapshot: step: int; epoch_frac: float; roles: tuple[str, ...]
    sv: tuple[float, ...]; sv_c: tuple[float, ...]; rankme: float; rankme_c: float; n_rows: int; probe_set_hash: str
def take_snapshot(encoder: nn.Module, probe_values: torch.Tensor, *, step: int, spe: int, roles: tuple[str, ...],
                  probe_set_hash: str, device: torch.device) -> Snapshot      # fp32, no autocast, TF32 off (asserted)
def trajectory_summary(snaps: Sequence[Snapshot], spe: int) -> dict
    # early_rank_slope (centred rankme vs epoch_frac, distinct steps with 0 <= step/spe <= 5) + n_points,
    # one_epoch_slope (0..1) + n_points; realized counts at (κ1,t5) primary, (κ2,t5), (κ1,t2), (κ2,t2);
    # a missing t snapshot → None for that count
```
The `mediators.jsonl` row = `asdict(Snapshot)` + `{"encoder": "online"}`. Logging it is done by the loop (Task 9).

- [ ] **Step 1: Write the failing tests.**
  - `test_snapshot_steps_table`:
    - spe 12 → the first 21 values are `[0,3,6,…,60]`, then 120, 180;
    - spe 31 → it starts `[0,8,16,23,31,39,47,54,62]`;
    - spe 175 → k = 1 is 44 and k = 20 is 875;
    - spe 3 → the distinct values in (0, 15] are `[1,2,3,4,5,…]` with duplicates collapsed, and the [0, 1] window has 4 points;
    - `last_step` truncates.
  - `test_rankme_reference`: `[1,1,1,1]` → 4.0; `[1,0,0]` → 1.0; `[0,0]` → nan.
  - `test_centred_differs`: an offset matrix → centred ≠ uncentred.
  - `test_realized_count`: s0 `[3,2,1]`, st `[3.1,2,0.5]` → κ1: 1; κ2: 0; equal spectra → 0.
  - `test_ols_slope`: a known line → exact slope; 1 point → nan.
  - `test_trajectory_summary_points`: spe 175 synthetic snapshots → `n_points` 21 for the 0–5 window and 5 for 0–1. A primary snapshot at a quarter step does not add a point.
  - `test_encode_pooled_mean`: equals `encoder(values).mean(1)` for b1/b2/b3 on the forda spec; output float32.
  - `test_encode_pooled_ignores_outer_autocast`: inside `torch.autocast("cpu", dtype=torch.bfloat16)` the output is bit-identical to outside.
  - `test_encoder_sha256_stable`.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/mediators tests/eval/test_eval_features.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(mediators): snapshot cadence, RankMe, realized count, trajectory slopes; pooled features`.

### Task 9: The epoch loop and Arm P (JEPA)

**Digest:** 02 §1.4, §1.8–§1.10, §4 tests, D07, D13, D21, D25; 06 §1.1, §1.6 (beats). **Consumes:** Tasks 1–8. `build_encoder`, `build_predictor`, `apply_pred_init_gain`, `predictor_linear_path` (models); `mu.predictor_side.pred_side_from_matrices`, `mu.aggregate.unstable_count`.

**Files:**
- Create: `src/jepa_mu/train/loop.py`, `src/jepa_mu/train/jepa.py`.
- Test: `tests/train/test_train_jepa.py`, `tests/train/test_train_resume.py` (marker `slow`).

**Interfaces — Produces:**
```python
# train/loop.py
TRAIN_LOG_COLUMNS = ("epoch","step","lr","train_loss","val_metric","improved","best_epoch",
                     "gpu_s_epoch","gpu_s_cum","epoch_wall_s","img_per_s","t_train_s","t_val_s",
                     "t_snap_s","t_ckpt_s","t_other_s","ts_utc")
TIMING_COLUMNS = ("gpu_s_epoch","gpu_s_cum","epoch_wall_s","img_per_s","t_train_s","t_val_s","t_snap_s",
                  "t_ckpt_s","t_other_s","ts_utc")
@dataclass(frozen=True) class StepOut: loss: float; grad_norm: float; n_samples: int
class ArmSpec(Protocol):
    name: str                                    # "jepa" | "sup"
    metric_mode: Literal["min", "max"]           # P: val loss (min); S: val top-1 (max)
    def modules(self) -> dict[str, nn.Module]    # trainable + EMA, saved under these names
    def online_encoder(self) -> nn.Module
    def train_step(self, values: Tensor, y: Tensor, k: int) -> StepOut   # draws masks, fwd/bwd (micro-batches), clip, step, EMA
    def validate(self) -> float
    def extra_state(self) -> dict; def load_extra_state(self, d: dict) -> None     # e.g. mask generator state
@dataclass(frozen=True) class RunOutcome:
    stopped_by: StopReason; epochs_trained: int; steps: int; best_epoch: int | None; gpu_s: float
    peak_vram_bytes: int | None; primary_path: Path | None; resumed: bool
def run_training(cfg: RunConfig, run_dir: Path, arm: ArmSpec, data: TrainData, *, device: torch.device,
                 identity: Identity, beat: Callable[[dict], None]) -> RunOutcome
# train/jepa.py
def teacher_targets(teacher: EMATeacher, values: Tensor) -> Tensor   # F.layer_norm(z.float(), (d,), eps=1e-5), no affine, no_grad
def jepa_per_sample_loss(encoder, predictor, targets: Tensor, values: Tensor, idx: MaskIdx, *, fill: bool) -> Tensor
    # (B,) fp32: per sample (1/|M_i|) Σ_{t∈M_i} (1/d) ‖ĝ_t − tgt_t‖²; multiblock: mean over the n_pred block losses
    # (predictor once per block, context reused, union never formed); B2/B3 (fill=True): encoder sees mask-filled
    # sequence and the caller gathers visible positions before the predictor
class JepaArm:   # implements ArmSpec
    def __init__(self, cfg: RunConfig, data: TrainData, *, device: torch.device, fresh: bool) -> None
        # CPU build under torch.manual_seed(init_seed(...)): encoder, then predictor; gain applied iff fresh and
        # cfg.run.pred_init_gain != 1.0; then .to(device); then seed_library_globals; EMATeacher(encoder)
def write_step0_mu(arm: JepaArm, cfg: RunConfig, run_dir: Path, mu_root: Path = Path("prereg/mu-v1")) -> str
    # fields: run_id, cell_id, pred_init_gain, unstable_count, frac_unstable, mu_max, n_excluded_pred,
    # filed_unstable_count_min, filed_unstable_count_max, setting_class (zero|positive|None), class_agrees (bool|None);
    # canonical_json via atomic_write_json; returns sha256; fresh start only
```
Loop contract (the only algorithm this plan fixes; 02 §1.4 pseudo-code, digest 02 §1.4):
1. **Start.**
   - `apply_process_flags()` happens before any model is built.
   - `ckpt = load_checkpoint(run_dir, identity)`.
   - Fresh start: write `init.pt` (`write_weights`, all modules) and `step0_mu.json` (Arm P only), and take the step-0 snapshot.
   - Resume: restore everything from the payload, then `CsvLog.rewind(epoch <= ckpt epoch)` and `JsonlLog.rewind(step <= snapshot_cursor)`, and log a `resume` event listing the dropped steps.
2. **Each epoch e (1-based)**, sampler permutation from the stream-1 generator. For each step k:
   - `set_lr(lr_at(k, …))`;
   - `meter.start()`;
   - `arm.train_step`, which draws the masks for all 256 rows from the stream-2 generator before the micro-batch split, scales each micro-loss by its share, clips at global norm 1.0 and steps; on a non-finite loss or grad norm it raises `Diverged`;
   - `meter.stop()`;
   - `beat({...})` at most once per `heartbeat_s`;
   - when `k+1` is a cadence step: a snapshot, outside the meter.

   Then:
   - `gpu_s += meter.epoch_total()`;
   - validate if `max_steps` is not reached or the run ends now;
   - `stopper.update`, keeping the best-weights CPU copy (R8);
   - append the `train_log.csv` row;
   - checkpoint when `epoch ∈ force_epochs`, or ≥ `min_interval_s` since the last checkpoint, or stopping. Join pending snapshot writes first, write `best.pt` then the rotating checkpoint, and log a `checkpoint` event.
3. **Stop** at the first of:
   - plateau (when `plateau_stop`) → `plateau`;
   - `max_epochs` reached → `epoch_cap`;
   - `max_steps` reached (mid-epoch allowed: validate + snapshot + checkpoint, then stop) → `max_steps`;
   - `Diverged` → `diverged`, primary = best finite-val weights or `init.pt`.

   At stop: a `final` snapshot, then `primary.pt` = weights at `best_epoch` (or the final weights when no validation improved, `epoch_cap` runs) and a `stop` event. Return `RunOutcome`.
4. **Checkpoint/resume is at epoch boundaries only.** A `max_steps` shape run that dies before its end is restarted from step 0 (no mid-epoch checkpoint).
5. **Peak VRAM:** `torch.cuda.max_memory_allocated()` on cuda, None on CPU. Determinism warnings are captured once each into `events.jsonl` (`warnings.catch_warnings` + dedupe).
6. **Arm P validation:** `eval()`, the current EMA teacher once per val batch reused for all 8 draws, the training bf16 autocast, mean over the 8 draws of the mean per-sample loss over the full val split.

- [ ] **Step 1: Write the failing tests.** All CPU, on tiny fixtures (n_train 1,024 → spe 4; forda and cifar100 specs; `num_workers` 0 unless stated).
  - `test_jepa_loss_reduction`: equals a hand loop of (1/B)Σ(1/|M|)Σ(1/d)‖·‖²; the target LN has no affine and eps 1e-5.
  - `test_targets_no_grad`.
  - `test_b2b3_ctx_discards_fill`: the predictor input is built only from encoder outputs at visible positions (spy).
  - `test_multiblock_four_passes`: the predictor is called 4 times per step; the loss equals the mean of the 4 per-block losses.
  - `test_microbatch_same_masks_and_grads`: micro 256 vs 128 vs 64 on b1/b2/b3 → identical mask indices, grads within 1e-6 relative (fp32, autocast off for this test).
  - `test_divergence`: an injected NaN loss at step 3 → `stopped_by == "diverged"`, primary = `init.pt` weights, a `stop` event.
  - `test_grad_nan_diverges`: a NaN gradient with a finite loss → diverged, `opt.step` never called.
  - `test_gain_fresh_only`: gain 10 multiplies `in_proj`/`out_proj` weights at a fresh start; on resume the checkpoint flag `pred_init_gain_applied` is asserted and the gain is not reapplied; `step0_mu.json` is not rewritten.
  - `test_step0_mu_fields`: the `-mulo` config on CPU writes every listed field; `setting_class` comes from `smoke_pair.json`'s `grid[].class`; `filed_unstable_count_min/max` come from `prereg/mu-v1/cells/cifar100pis0020__b1.json`.
  - `test_snapshots_logged`: `mediators.jsonl` steps == `snapshot_steps(spe, last)` ∪ {primary, final} roles, each with full `sv` and `sv_c` vectors.
  - `test_val_teacher_once_per_batch`: a spy counts teacher forwards == number of val batches.
  - `test_fixed_horizon_no_plateau`: a flat val loss with `plateau_stop False` runs to `max_epochs` → `epoch_cap`.
  - `test_shape_max_steps`: `max_steps` 3 with spe 4 → stops mid-epoch, one validation, one snapshot, one checkpoint, `stopped_by "max_steps"`.
  - `test_force_epochs_checkpoint`: `force_epochs (2,)` → a checkpoint event at epoch 2 even with `min_interval_s` 1e9.
  - `test_log_rewind_on_resume`: a crash after epoch 3 with the checkpoint at epoch 2 → after resume, `train_log.csv` has epochs 1..N, each once.
  - `test_resume_equivalence_two_processes` (slow): a subprocess `python -I` run of 4 epochs (forda, b1 and b2, `force_epochs (2,)`) SIGKILLed when the epoch-2 checkpoint event appears, then resumed in a new subprocess. Compare to an uninterrupted run: every weight tensor bitwise equal; `train_log.csv` equal in the non-`TIMING_COLUMNS`; `mediators.jsonl` equal on `step, sv, sv_c, rankme, rankme_c`; the GPU-s counter never decreases.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/train/test_train_jepa.py tests/train/test_train_resume.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement `loop.py` and `jepa.py`. The test-only subprocess entry is `python -I -m jepa_mu.train.jepa --config PATH --run-dir DIR --data-root DIR --device cpu`. It is a debugging CLI; the runner (Task 14) is the production entry.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS. Record the wall time of the slow test in the report.
- [ ] **Step 5:** Commit `feat(train): arm-agnostic epoch loop with crash-safe resume; Arm P JEPA with step-0 μ`.

### Task 10: Arm S (matched supervised)

**Digest:** 02 §1.5, §1.7 compute cap, G10. **Consumes:** Task 9 `ArmSpec`, `run_training`; Task 4.

**Files:**
- Create: `src/jepa_mu/train/supervised.py`.
- Test: `tests/train/test_train_supervised.py`.

**Interfaces — Produces:**
```python
class SupervisedNet(nn.Module):
    def __init__(self, encoder: nn.Module, d_fam: int, n_classes: int) -> None   # head = nn.Linear(d_fam, n_classes), torch default init
    def forward(self, values: Tensor) -> Tensor          # head(encoder(values).mean(1)) logits
class SupArm:   # implements ArmSpec; metric_mode "max"
    def __init__(self, cfg: RunConfig, data: TrainData, *, device: torch.device, fresh: bool) -> None
        # CPU build under torch.manual_seed(init_seed(cell, Arm.SUP, seed)): encoder then head; no predictor, no EMA, no masks
def val_top1(net: SupervisedNet, val: SplitTensors, *, device, batch: int = 256) -> float   # training bf16 autocast (G10)
```
Arm S specifics:
- plain cross-entropy (`F.cross_entropy(logits.float(), y)`), no label smoothing, no augmentation;
- the same optimizer, wd, clip, batch and warmup-cosine, with `schedule_epochs` = the slot's P cap; past it the LR holds at η_min;
- plateau mode `max` on val top-1;
- compute cap: when `cfg.compute_cap_gpu_s` is set, `compute_cap_stop` is checked at each boundary, and the ceiling is `hard_ceiling_epochs(P cap)`, with priority per R11. No P1 run sets a cap; the code path is tested.
- the S-pilot run records `plateau_epoch` and `share_of_ceiling = stop_epoch / max_epochs` in `train_summary.json`.

- [ ] **Step 1: Write the failing tests.**
  - `test_sup_forward_shape`: b1/b2/b3 logits have shape (B, C).
  - `test_sup_init_independent_of_p`: encoder weights ≠ Arm P's for the same (cell, seed).
  - `test_sup_plateau_max`: a synthetic val sequence → stops per the max-mode rule.
  - `test_sup_compute_cap`: an injected `GpuSecondsMeter` with 10 s/epoch and cap 95 → `stopped_by "compute_cap"` after epoch 9.
  - `test_sup_hard_ceiling`: with no plateau and no cap → stops at `3 × P cap` → `"hard_ceiling"`.
  - `test_sup_no_mediators`: no `mediators.jsonl`, no `step0_mu.json`.
  - `test_sup_resume_equivalence` (slow): as Task 9's, on b1 forda.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/train/test_train_supervised.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(train): Arm S matched supervised loop with plateau, compute cap and ceiling`.

### Task 11: Linear probe protocol

**Digest:** 04 §1.2, G10–G12. **Consumes:** Task 8 `eval/protocol.py`; Task 1 seeds.

**Files:**
- Create: `src/jepa_mu/eval/linear_probe.py`.
- Test: `tests/eval/test_eval_linear_probe.py`.

**Interfaces — Produces:**
```python
class LinearProbe(nn.Module):        # BatchNorm1d(d, affine=False, momentum=0.1) -> Linear(d, C)
def probe_rngs(cell: int, arm: Arm, seed: int, probe_seed: int) -> tuple[torch.Generator, np.random.Generator]
    # ss = seed_sequence(cell, arm, seed, Stream.PROBE, probe_seed); c0, c1 = ss.spawn(2);
    # torch.Generator().manual_seed(to_torch_seed(c0)) for head init; np.random.default_rng(c1) for order
def fit(z_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, lr: float, rngs, *, epochs: int = 100, batch: int = 1024) -> LinearProbe
    # AdamW(lr, betas (0.9,0.999), eps 1e-8, weight_decay=0.0 explicit); K = epochs*ceil(n/batch) steps;
    # lr_k = lr*0.5*(1+cos(pi*k/K)) per step, no warmup; drop_last=False; perm = rng.permutation(n) each epoch;
    # BN train mode while fitting; CPU float32
def correct(head: LinearProbe, z: np.ndarray, y: np.ndarray) -> int    # BN eval mode
@dataclass(frozen=True) class ProbeResult: chosen_lr: float; val_correct: Mapping[float, tuple[int, int, int]]; n_val: int
    test_correct: tuple[int, int, int] | None; n_test: int | None
def select_lr(val_correct: Mapping[float, Sequence[int]]) -> float     # max Σ over seeds (int compare); ties → smaller lr
def run_protocol(z: Mapping[str, np.ndarray], y: Mapping[str, np.ndarray], n_classes: int, key: tuple[int, Arm, int],
                 *, use_test: bool, threads: int | None = None) -> ProbeResult
    # 3 probe seeds × PROBE_LRS; for one probe seed all 3 LRs share init and order; test read only for the 3 chosen heads
```

- [ ] **Step 1: Write the failing tests.**
  - `test_probe_head_shape`: the BN has 0 params, momentum 0.1, eps 1e-5; head params = d·C + C.
  - `test_known_answers`: separable synthetic features → val top-1 ≥ 0.99; random labels → |acc − 1/C| inside a binomial 3σ band.
  - `test_step_count`: n = 900 → 100 optimizer steps; n = 3,241 → 400.
  - `test_cosine_to_zero`: lr at step 0 == base; strictly decreasing; the last step's lr is > 0 and `lr_at(K) == 0`.
  - `test_wd_zero_explicit`: every param group has `weight_decay == 0.0`.
  - `test_lr_tie_smaller`.
  - `test_lrs_share_init_and_order`.
  - `test_test_read_once`: a spy shows `correct` called on test exactly 3 times; with `use_test=False` it is never called and `test_correct is None`.
  - `test_cpu_deterministic`: two runs with `threads=1` → identical counts.
  - `test_grid_constant`: `PROBE_LRS == (3e-4, 1e-3, 3e-3)`.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/eval/test_eval_linear_probe.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(eval): +BN linear-probe protocol (3 LRs × 3 seeds, CPU)`.

### Task 12: Environment fingerprint, preflight, disk watchdog

**Digest:** 06 §0 (machine facts), §1.2, §1.4, §1.5 (PF01–PF11), D12, D15, D16, D23. **Consumes:** Task 5 (`event`); `mu.verify` CLI (subprocess only).

**Files:**
- Create: `src/jepa_mu/runner/env.py`, `src/jepa_mu/runner/preflight.py`, `src/jepa_mu/monitor/disk.py`, `tools/env_baseline.py`, `tools/gc.py`.
- Test: `tests/runner/test_runner_preflight.py`, `tests/monitor/test_monitor_disk.py`.

**Interfaces — Produces:**
```python
# runner/env.py
LOCK_CHECKED = ("numpy","scipy","threadpoolctl","pyyaml","torch","scikit-learn")
def lock_versions(lock: Path) -> dict[str, str]
def check_installed(lock: Path, names: Sequence[str] = LOCK_CHECKED) -> list[str]   # "PKG-MISMATCH <n> installed=<a> lock=<b>"
def nvidia_query(fields: Sequence[str], *, runner=subprocess.run) -> dict[str, str]   # env TZ=UTC; NVML only
def fingerprint_fields(repo_root: Path, *, nvidia=nvidia_query) -> dict   # torch, cuda, cudnn, gpu_name, driver, uv_lock_sha256, packages, python, cpu_probe_threads(None)
def env_fingerprint(fields: Mapping) -> str            # sha256(canonical_json(fields)).hexdigest()[:12]
# runner/preflight.py
@dataclass(frozen=True) class PreflightContext:
    repo_root: Path; run_id: str | None; expected_commit: str | None; config_manifest: Path
    sysfs_power: Path = Path("/sys/class/power_supply"); nvidia_smi: Callable = ...; verify_runner: Callable = subprocess.run
CLEAN_SCOPE = ("src","tools","tests","configs/base.yaml","configs/datasets","configs/backbones","configs/arms",
               "configs/mu","configs/queues","pyproject.toml","uv.lock",".python-version","Makefile","prereg")
TAG = "prereg-v1"; TAG_COMMIT = "8051120b2a9126be18909a6e428120b18c9b2bf3"
def verify_argv(home: str, path: str, manifest: str | None = None) -> list[str]
    # ["env","-i",f"HOME={home}",f"PATH={path}","OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1","MKL_NUM_THREADS=1",
    #  "uv","run","--frozen","python","-I","-m","jepa_mu.mu.verify","--hash-only", *(["--manifest", manifest] if manifest else [])]
def newest_prereg_tag(repo_root: Path) -> str          # newest of prereg-v1 / prereg-v1.* merged into HEAD (version sort)
def preflight(ctx: PreflightContext) -> list[str]      # ALL checks, no short-circuit; returns "PREFLIGHT-FAIL <PFxx> <detail>" lines
    # PF01 clean tree over CLEAN_SCOPE (porcelain, untracked included); PF02 HEAD == expected_commit (when set);
    # PF03 tag is annotated, ancestor of HEAD, peels to TAG_COMMIT; PF04 sha256(manifest named in newest tag msg) == msg value;
    # PF04b sha256(prereg/preregistration.md) == msg value; PF05 verify subprocess rc 0 (rc 1 → forward each line, other rc → stderr tail);
    # PF06 check_installed == [] and sys.prefix == repo_root/.venv; PF07 run config sha256 == config_manifest entry;
    # PF08 disk.check(...).level != "halt"; PF09 AC (a Mains supply online == "1"); PF10 compute apps empty;
    # PF11 env_fingerprint == results/env_baseline.json["fingerprint"] (missing file → fail "no baseline: run tools/env_baseline.py")
# monitor/disk.py
FREE_WARN_B = 20 * 10**9; FREE_HALT_B = 10 * 10**9; USAGE_WARN_B = 50 * 10**9; USAGE_HALT_B = 58 * 10**9
USAGE_DIRS = ("data", "runs", "results")
@dataclass(frozen=True) class DiskState: level: Literal["ok","warn","halt"]; free_b: int; usage_b: int; detail: str
def free_bytes(path: Path) -> int; def usage_bytes(repo_root: Path, dirs: Sequence[str] = USAGE_DIRS) -> int
def check(repo_root: Path, *, free=free_bytes, usage=usage_bytes) -> DiskState
def gc_plan(run_dir: Path) -> list[Path]   # Phase 2: a finished run's ckpt/prev.pt (status done); never *.failed.* logs, never weights files
```

- [ ] **Step 1: Write the failing tests.**
  - `test_lock_versions_real`: numpy `2.3.5`, torch `2.15.0+cu132`; `check_installed` is `[]` here; a fake lock with numpy `2.5.4` → one `PKG-MISMATCH numpy installed=2.3.5 lock=2.5.4`.
  - `test_fingerprint_stable_and_sensitive` (with an injected nvidia query): key order is irrelevant; driver `595.112.07` → `595.112.08` changes the hash.
  - `test_verify_argv`: the exact list above.
  - `test_pf05_forwarding`: rc 1 with stdout `MISMATCH uv.lock` → that line forwarded; rc 2 → the stderr tail.
  - `test_manifest_vs_tag_tmp_repo`: a temp git repo with annotated tags `prereg-v1` and `prereg-v1.0.1` → `prereg-v1.0.1` chosen; editing the manifest → PF04 fails; a tag not merged into HEAD is not chosen.
  - `test_manifest_vs_tag_real`: the real repo passes PF03, PF04 and PF04b.
  - `test_clean_scope`: in a temp repo, a dirty `results/x.csv` passes and an untracked `src/x.py` → a PF01 line.
  - `test_ac_power`: a fake sysfs with Mains online 1 → pass; 0 → fail; no Mains → fail.
  - `test_gpu_idle`: injected stdout `""` → pass; `"1234\n"` → fail; rc ≠ 0 → fail.
  - `test_preflight_reports_every_failure`: 3 injected failures → exactly 3 lines.
  - `test_disk_levels`: free 9e9 → halt; 15e9 → warn; usage 58.1e9 → halt; else ok.
  - `test_gc_plan`: a done run → `[ckpt/prev.pt]`; a running run → `[]`.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/runner/test_runner_preflight.py tests/monitor/test_monitor_disk.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. `tools/env_baseline.py --record` writes `results/env_baseline.json` `{fields, fingerprint, recorded_utc}` and refuses to overwrite without `--replace "<reason>"`. Do **not** run `--record` in this phase (R19). `tools/gc.py` is `--dry-run` by default, `--apply` to delete.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): env fingerprint, full preflight (PF01–PF11), disk watchdog and GC plan`.

### Task 13: GPU sidecar, budget ledger, thermal re-bench

**Digest:** 06 §1.3, §1.8, D18, D22; 05 §1.6 (re-bench), §1.9. **Consumes:** Task 5 `CsvLog`, `LockedCsv`, `event`.

**Files:**
- Create: `src/jepa_mu/monitor/gpu_log.py`, `src/jepa_mu/runner/budget.py`, `src/jepa_mu/monitor/rebench.py`, `tools/thermal_rebench.py`.
- Test: `tests/monitor/test_monitor_gpu_log.py`, `tests/runner/test_runner_budget.py`, `tests/monitor/test_monitor_rebench.py`.

**Interfaces — Produces:**
```python
# monitor/gpu_log.py
GPU_FIELDS = ("timestamp","temperature.gpu","utilization.gpu","power.draw","clocks.sm",
              "clocks_event_reasons.active","clocks_event_reasons.sw_thermal_slowdown",
              "clocks_event_reasons.hw_thermal_slowdown","memory.used")
GPU_COLUMNS = ("timestamp_utc","temperature_gpu","utilization_gpu","power_draw_w","clocks_sm_mhz",
               "event_reasons_active","sw_thermal_slowdown","hw_thermal_slowdown","memory_used_mib","ac_online")
def sidecar_cmd(interval_s: int = 10) -> list[str]   # ["nvidia-smi", "--query-gpu=...", "--format=csv,noheader,nounits", "-l", "10"]; never "-c"
def parse_sample(line: str, ac_online: int | None) -> dict   # "2026/11/18 22:45:52.325" → "2026-11-18T22:45:52.325Z"; Active→1, Not Active→0; [N/A]→""
def run_sidecar(run_dir: Path, run_id: str, all_log: Path, *, popen=subprocess.Popen, read_ac=...) -> int
    # env TZ=UTC; appends run_dir/gpu_log.csv and all_log (run_id first column); AC 1→0 / 0→1 → events ac_lost/ac_restored;
    # exits when the parent PID changes or on SIGTERM
def summarize(rows: Sequence[Mapping[str, str]]) -> dict
    # over samples with utilization_gpu >= 50: throttle_pct (sw or hw active, 0-100), median_sm_clock_mhz (int);
    # hw_thermal_max_span_s; cooldown_requested = a hw-active run spanning >= 600 s; empty → None values
# runner/budget.py
BUDGET_COLUMNS = ("run_id","attempt","category","wall_s","cuda_gpu_s","start_utc","end_utc","outcome","code_commit","note")
CATEGORIES: frozenset[str]   # row1/timing, row1/shape, row1/s-pilot, row1/alt-timing, row1/eval, row2/smoke-pair,
                             # row2/g2-debug, row3/rebench, reserve/phase-smoke, reserve/lost, reserve/reexec
G2_ESCALATION_GPU_H = 10.0
def charge(path: Path, *, run_id: str, attempt: int, category: str, wall_s: float, cuda_gpu_s: float,
           start_utc: str, end_utc: str, outcome: Literal["done","failed","interrupted","lost"], code_commit: str, note: str = "") -> None
def spent_h(path: Path, prefix: str = "") -> float      # Σ wall_s / 3600 over categories starting with prefix
def g2_escalation_due(path: Path) -> bool              # spent_h("row2/g2-debug") >= 10.0
def thermal_discount(t_s: Sequence[float], img_s: Sequence[float]) -> float
    # min(1, median(img_s where 2400 <= t < 3600) / median(img_s where 0 <= t < 300))
def tabular_time_cap(epoch_s_by_family: Mapping[str, float], d: float) -> int | None
    # floor(1.6*3600 / mean(e/d for e in values)); None if < 50 (infeasible)
# monitor/rebench.py
def tiny_vit() -> nn.Module          # verbatim copy of tools/bench_gpu.py TinyViT (dim 192, depth 12, heads 3, n_cls 10)
def rebench(out_dir: Path, *, duration_s: float = 3600, window_s: float = 10, device: torch.device) -> dict
    # batch 256, bf16 autocast, AdamW lr 1e-3, synthetic fixed-seed inputs; per window: t_s, img_s;
    # writes results/p1/thermal_rebench.csv and thermal_baseline.json {cold_img_s, late_img_s, D, cold_sm_clock_mhz,
    # driver, start_utc, end_utc}; cold_sm_clock from the sidecar rows over minutes 0-5
```

- [ ] **Step 1: Write the failing tests.**
  - `test_parse_sample`: `"2026/11/18 22:45:52.325, 49, 0, 3.33, 210, 0x0000000000000001, Not Active, Not Active, 14"` → ts `2026-11-18T22:45:52.325Z`, sw 0, hw 0, clock 210, util 0.
  - `test_sidecar_cmd_no_c`: `"-c"` not in the command; `"-l", "10"` present.
  - `test_summarize`: 10 busy samples, 3 throttled → 30.0; idle samples excluded; a hw run spanning 590 s → no cooldown, 600 s → cooldown.
  - `test_sidecar_fake_process`: a fake popen streaming 3 lines → 3 rows in both logs, AC flip → one `ac_lost` event.
  - `test_charge_and_spent`: 2 rows of 1800 s → `spent_h("row1") == 1.0`; an unknown category raises.
  - `test_g2_escalation`: 9.99 h → False; 10.0 h → True.
  - `test_thermal_discount`: flat → 1.0; 1000 early / 800 late → 0.8; late > early → 1.0.
  - `test_tabular_time_cap`: {60, 90, 120} s at D 0.9 → mean projected 100 s → 57; mean 120 s at D 1 → 48 → None.
  - `test_rebench_cpu_short`: `duration_s 0.5`, `window_s 0.1`, CPU → the CSV has ≥ 3 windows and the JSON has D.
  - `test_tiny_vit_matches_bench`: the parameter count equals the `tools/bench_gpu.py` TinyViT count, parsed from source with `ast`, since the module can't be imported.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/monitor tests/runner/test_runner_budget.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. `tools/thermal_rebench.py` is a thin wrapper and refuses to run unless `--i-confirm-gpu` is passed (it is a GPU run, R1).
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(monitor): nvidia-smi sidecar, budget ledger, thermal re-bench`.

### Task 14: `runner.run` and the supervising queue

**Digest:** 06 §1.5–§1.7, D07, D08, D10, D20; 05 §1.6–§1.7. **Consumes:** Tasks 2, 9, 10, 12, 13.

**Files:**
- Create: `src/jepa_mu/runner/run.py`, `src/jepa_mu/runner/queue.py`, `tools/runqueue.py`, `tools/status.py`.
- Test: `tests/runner/test_runner_run.py`, `tests/runner/test_runner_queue.py`.

**Interfaces — Produces:**
```python
# runner/run.py   —   python -I -m jepa_mu.runner.run <run_id> [--preflight-only] [--device cuda|cpu] [--data-root P] [--runs-root P]
EXIT_OK, EXIT_USAGE, EXIT_PREFLIGHT, EXIT_IDENTITY, EXIT_OOM, EXIT_CKPT = 0, 2, 3, 4, 5, 6
def main(argv: Sequence[str] | None = None) -> int
    # 1 set CUBLAS_WORKSPACE_CONFIG before importing torch; 2 preflight (exit 3 on any line, each printed);
    # 3 runs/<id>/config.yaml (copy) + meta.json (code_commit, config_hash, env_fingerprint + fields, gpu, driver, tag,
    #   manifest sha, boot_id, kernel, start_utc); 4 status.json state running + pid/pid_starttime/boot_id/susp_offset_start;
    # 5 start the sidecar (cuda only); 6 dispatch by cfg.arm.name (JepaArm / SupArm) → run_training;
    # 7 write train_summary.json (RunOutcome + P1 timings) and status evaluating→done; exit code per R17
def beat_writer(run_dir: Path, every_s: float) -> Callable[[dict], None]    # atomic status.json update, CLOCK_MONOTONIC + UTC
# runner/queue.py
STATES = ("queued","preflight","blocked","running","interrupted","evaluating","done","gc","failed")
@dataclass(frozen=True) class QueueRow: order: int; run_id: str; kind: Literal["train","bench"]; depends_on: tuple[str, ...]
    max_resumes: int; budget_category: str
def read_queue(path: Path) -> list[QueueRow]
def next_runnable(rows: Sequence[QueueRow], states: Mapping[str, str]) -> QueueRow | None   # first in order, deps done
def classify_exit(rc: int | None, *, susp_delta_s: float, boot_changed: bool) -> tuple[str, bool]   # (cause, counted)
def backoff_s(k: int) -> float                                   # min(30 * 2**(k-1), 600)
def reconcile(run_dir: Path, *, pid_alive: Callable[[int, int], bool], now_mono: float) -> str     # D10 action per state
def run_queue(queue_csv: Path, *, launch: Callable[[QueueRow], subprocess.Popen], repo_root: Path,
              hang_s: float = 300, poll_s: float = 10, budget_path: Path = Path("results/budget.csv")) -> int
    # single instance (flock runs/.queue.lock); strict order; hang → killpg TERM, 30 s, KILL (counted);
    # suspend (BOOTTIME−MONOTONIC grew > 5 s) not counted; counted attempts reset when ckpt_step advances;
    # attempts > max_resumes → failed; rc 3/4/6 → blocked and the queue exits nonzero; rc 5 → interrupted cause=oom;
    # disk halt / AC off / GPU busy → blocked, re-preflight every 300 s; cooldown_requested → 900 s idle between runs;
    # every attempt charged to the budget ledger; HEAD must equal the commit recorded at queue start
# tools/runqueue.py --queue PATH --lid {inhibit,allow}
#   re-exec under elogind-inhibit --what=sleep:idle[:handle-lid-switch] --who=jepa-mu --why="jepa-mu grid" --mode=block
#   (systemd-inhibit if present; neither → refuse); JEPA_MU_INHIBITED=1 marks the re-exec
```

- [ ] **Step 1: Write the failing tests.** All with fake children: small python scripts that exit with chosen codes, stop beating, or sleep.
  - `test_run_preflight_only`: in the real repo `--preflight-only` exits 3 with a PF11 line (no baseline yet) and no PF01–PF08 line for a clean tree. PF09/PF10 depend on AC power and GPU use at test time and are not asserted. If the tree is dirty during development, assert the PF01 line instead.
  - `test_run_cpu_end_to_end` (slow): on a fake data_root, a `p1`-style timing config shrunk to 2 epochs, `--device cpu`, with the preflight injected to pass → exit 0; `config.yaml`, `meta.json`, `train_summary.json`, `train_log.csv` and `ckpt/best.pt` all exist.
  - `test_queue_strict_order_and_deps`.
  - `test_exit_codes_map`: 0 → done; 3 → blocked and the queue returns nonzero; 5 → interrupted cause `oom`; 6 → blocked `ckpt_corrupt`.
  - `test_hang_kill_group`: a child that stops beating (`hang_s` 2) → process group killed, cause `hang`, counted.
  - `test_suspend_not_counted`: `classify_exit` with `susp_delta_s` 7200 → `("suspend", False)`.
  - `test_attempts_reset_on_progress`: 3 crashes each with an advancing `ckpt_step` → never failed; 2 crashes with no progress and `max_resumes` 1 → failed.
  - `test_backoff`: 30, 60, 120, 240, 480, 600, 600.
  - `test_reconcile_table`: each D10 row → its action.
  - `test_single_instance`: a second `run_queue` on the same lock returns nonzero immediately.
  - `test_budget_charged_per_attempt`.
  - `test_runqueue_requires_lid_flag`: no `--lid` → exit 2.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/runner/test_runner_run.py tests/runner/test_runner_queue.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. `tools/status.py` prints one line per queue row (state, attempts, epoch, last beat age, img/s) from `status.json` and the `train_log.csv` tails.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): run entrypoint with preflight and exit-code contract; supervising crash-tolerant queue`.

### Task 15: P1 analysis, G2 verdict, smoke tool, full CPU rehearsal

**Digest:** 05 §1.6–§1.8; 06 §2.2. **Consumes:** everything above.

**Files:**
- Create: `src/jepa_mu/analysis/p1.py`, `src/jepa_mu/runner/smoke.py`, `tools/smoke.py`.
- Test: `tests/analysis/test_analysis_p1.py`, `tests/runner/test_runner_smoke.py`.

**Interfaces — Produces:**
```python
# analysis/p1.py
def steady_state_epoch_s(train_log: Sequence[Mapping[str, str]]) -> dict   # R13: median epochs 6..N, full mean, mean 1-5 (full-protocol wall)
def shape_rate(run_dir: Path) -> dict          # per-step time, val time, snapshot time, ckpt time, peak VRAM → projected full-protocol epoch s
def p1_rates(runs_root: Path, out: Path = Path("results/p1/p1_rates.csv")) -> Path   # keyed (dataset, backbone, arm, micro_batch)
def choose_micro_batch(peak_vram_bytes_by_mb: Mapping[int, int], limit_gib: float = 3.3) -> int | None   # largest of 256/128/64 fitting
def tabular_caps(rates: Path, d: float) -> dict[str, int | None]            # per tabular slot via budget.tabular_time_cap
@dataclass(frozen=True) class G2Verdict: passed: bool; finished: dict[str, bool]; slopes: dict[str, float]
    counts: dict[str, int | None]; class_agrees: dict[str, bool | None]; reasons: tuple[str, ...]
def g2_verdict(mulo_dir: Path, muhi_dir: Path) -> G2Verdict
    # finished = 75 epochs, stopped_by == "epoch_cap", every train/val loss finite; slope_ok = muhi > mulo (strict);
    # count_ok = muhi > mulo at (κ1, t5) (strict); class_agrees recorded, never gates
def eval_timing(run_dir: Path, data: TrainData, *, device) -> dict   # R16: extraction train+val, 9 CPU fits (train→val); seconds only
# runner/smoke.py + tools/smoke.py --phase p1 [--device cuda|cpu]
def smoke_shapes(phase: str) -> list[tuple[str, str, str]]     # (pool_slug, backbone, arm) appearing in the phase's queue
def run_smoke(phase: str, *, device: torch.device, steps: int = 50) -> dict
    # per shape: ~50 steps + 1 snapshot + pooled features of medprobe + 1 probe fit (1 LR, 1 seed, train→val) + kill/resume
    # through runner.run; asserts finite, peak VRAM ≤ max(planning, 3.3 GiB envelope); writes results/smoke/<phase>.json
    # {commit, utc, device, shapes, pass}; device cuda requires --i-confirm-gpu (R1)
```

- [ ] **Step 1: Write the failing tests.**
  - `test_steady_state`: epochs 1–5 at 12 s and 6–30 at 10 s → median 10, mean-of-1–5 12.
  - `test_choose_micro_batch`: peaks {256: 3.5 GiB, 128: 1.9 GiB} → 128; none fit → None.
  - `test_g2_verdict`:
    - synthetic run dirs, muhi slope 0.5 > mulo 0.1 and counts 12 > 3 → pass;
    - equal slopes → fail with the reason `slope_not_greater`;
    - 74 epochs → fail;
    - a NaN val loss → fail;
    - `class_agrees False` is recorded and the verdict is unchanged.
  - `test_tabular_caps_from_rates`.
  - `test_smoke_cpu` (slow): `run_smoke("p1", device=cpu, steps=4)` on fake data roots for 2 shapes (forda b1 jepa, adult b3 sup). It passes, writes the JSON, and includes one kill/resume cycle.
- [ ] **Step 2:** Run `uv run --frozen pytest tests/analysis tests/runner/test_runner_smoke.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, then `make check`. Expected: PASS.
- [ ] **Step 5: Full CPU rehearsal on real data, reduced horizon, no GPU.**
  - In a scratch copy of 3 P1 configs (`p1-forda-b1-jepa-s0`, `p1-forda-b2-sup-s0-shape`, `p1-cifar100-b1-jepa-s0-mulo`), with horizons cut to 2 epochs / 5 steps and written under the scratchpad (never committed), run the queue against a scratch queue file with `--device cpu`.
  - Kill the queue process once mid-run and restart it.
  - Expected: all 3 rows `done`; `mediators.jsonl` for mulo has steps `[0, 44, 88, …]` up to the cut; `g2_verdict` runs on the mulo/muhi pair (the verdict value is meaningless at this horizon and is not reported as G2).
  - Record the commands and outputs in the task report.
- [ ] **Step 6:** Commit `feat(p1): pilot rates, tabular caps, G2 verdict, phase smoke tool`.

### Task 16: Docs, ledger, review, user checkpoint

**Files:**
- Modify: `docs/architecture/{02,05,06}-*.md` (body text + flags for R2, R4, R7, R11, R12, R17–R19, the TensorBoard drop, the elogind/runit facts, the `-shape` suffix), `docs/architecture/99-redteam-report.md` (new §7), `docs/00-PROJECT.md` §3.
- Create: `docs/superpowers/phase2-user-review.md`.
- Modify: `results/gate-ledger.md`. Append no gate entry; there is no gate event. Add a dated pre-G2 note only if the ledger's format allows notes; otherwise put it in 00-PROJECT.

- [ ] **Step 1:** Write the doc changes. Explain the why for each, in the learner-facing style of the existing docs.
- [ ] **Step 2: Write `docs/superpowers/phase2-user-review.md`**, the one page the user reads before P1. It covers:
  1. prereg §16.4 items 1–18, unchanged and still pending;
  2. the [R→user] readings R5, R6, R9;
  3. the R16 P1 additions;
  4. D08 lid-close policy (inhibit `handle-lid-switch` vs allow suspends);
  5. D14 hold `nvidia`, `linux6.18` and `linux` during P1–P6 (`xbps-pkgdb -m hold …`, root);
  6. NTP (enable chronyd, or record the offset at each gate);
  7. queue start by hand vs a runit service;
  8. the TensorBoard drop;
  9. P2 items to pre-declare later: the retrieval-audit exact-collapse comparator (digest 04 G1), the diverged-before-epoch-5 rule (04 G6), the missing-run rule (04 G15).

  Each item gets: the question, the recommended answer, and what it costs.
- [ ] **Step 3:** Run `make check` (expected PASS) and `env -i … verify --hash-only` (expected rc 0). Run `git diff --stat main..HEAD -- $(cut -c67- prereg/MANIFEST-v1.sha256)` and expect empty output: no certified file changed.
- [ ] **Step 4:** Commit `docs: phase-2 findings, flags, user review page; project state`.
- [ ] **Step 5:** Run the final whole-branch review (most capable model) and the SDD final-fix loop.
- [ ] **Step 6:** Fast-forward `phase2-train` into `main` and push both branches to the private remote. Do not record `env_baseline` and do not run any GPU tool.

---

## Verification (end-to-end)

1. `make check`: ruff and pytest pass, all CPU and offline (network and gpu deselected).
2. `env -i HOME=$HOME PATH=$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen python -I -m jepa_mu.mu.verify --hash-only` exits 0. No certified file changed since `prereg-v1`.
3. `uv run --frozen python -I -m jepa_mu.runner.run p1-forda-b1-jepa-s0 --preflight-only` on a clean tree exits 3 with PF11 (no baseline) and no PF01–PF08 line (PF09/PF10 appear only if on battery or the GPU is busy).
4. Task 15 Step 5's CPU rehearsal: kill-and-restart of the queue completes all rows.
5. `configs/runs/MANIFEST-p1.sha256` matches the committed configs; `tests/runner` regenerates them byte-identically.
6. Not validated in this phase (by design): any CUDA path, bitwise determinism on GPU, VRAM numbers, the elogind inhibitor (polkit for `handle-lid-switch` is untested), the sidecar against a live `nvidia-smi -l`.

## Out of scope (Phase 3 plan, before P2)

Sweep mode and LR selection, seed-0 continuation (`hfix`), Arm R, kNN, the retrieval audit, the attentive probe, `results.csv` schema and endpoint rows, `expected_rows`, benefit/Δ/d/hybrid intervals, the G3 budget walk and grid config generation, the throughput guard and the 75% stop, the weekly thermal summary.
