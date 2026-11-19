# Phase 3 — Grid Stack to G3/G4-Ready: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and CPU-verify everything grid phases P2–P7 and gates G3/G4 need: the eval endpoints (kNN, retrieval audit, attentive probe, Arm R, feature cache, the GPU/CPU eval split); `results.csv` rows and `expected_rows`; the analysis (benefit, H1–H5, scorecard); sweep mode, the seed-0 continuation (`hfix`), LR selection and cap_S; the derived config layer; the G3 projection, walk and TAB ID; the grid generator and the queue's evaluation actions; budget categories, the phase-gate projection, the throughput guard; the ledger renderers, the weekly report and the scoop tool. Each frozen reading (27 when this plan was written; later rulings filed more, so the count is always `len(analysis.frozen.READINGS)`, never a constant (99 §10)) is implemented as one path, under its ID. **This phase costs 0 GPU-h.**

**Architecture:** New modules go in the existing packages: `eval/{knn,retrieval_audit,attentive,cache,rows,stage}`, `analysis/{frozen,results_io,stats,benefit,confirm,secondary,robustness,scorecard,g3_cost,g3,gate_blocks,scoop}`, `runner/{sweep,genset,grid,throughput}`, `monitor/weekly`, plus thin `tools/` CLIs. One operational `--root DIR` (R21) points every child and CPU row at a scratch `configs/` + `results/` tree. Evaluation is split in two: a **GPU stage** inside the run child before `done`, and a **CPU stage** as a queue action (`RE_EVAL` → `COMMIT_STAGED` → `GC`) in a GPU-hidden subprocess before the next launch. Mid-grid values (the finals' LR, cap_S) live in a **derived layer**, `configs/derived/{run_id}.json`, recorded in `results/derived.csv` and checked by PF07b. Everything P1 has stays byte-identical.

**Tech stack:** as in Phase 2. Python 3.12 (uv `.venv`), torch 2.15.0, numpy 2.3.5, scipy 1.17.1, pyyaml, threadpoolctl, pytest, ruff. **Only packages already in `uv.lock`.**

**Spec:** digests A–D (`docs/superpowers/phase3-prep/digests/{A-eval-endpoints,B-analysis,C-grid-training,D-gates-and-queues}.md`) plus the controller rulings (`docs/superpowers/phase3-prep/rulings.md`), which **override the digests**. Above them sit the binding sources the digests quote: `prereg/preregistration.md` §5, §6, §10, §12, §16.4; `docs/architecture/{02,04,05,06}-*.md`; `research/constraints.md`. Each task names its digest gaps; read those sections, which quote the spec with `file:line` refs.

---

## Context

Phase 2 is merged (G2-ready). P1 has **not** run: 0 GPU-h spent. The user's review (prereg §16.4, `docs/superpowers/phase2-user-review.md`) gates every GPU run, so Phase 3 is CPU-only by construction (X0.1). The digests (code at `79adaa8`) found, worst first:
1. **The two-layer config freeze does not exist in code:** `RunConfig.lr` is a required float (resolve.py:203), `_build` requires every key even defaulted ones (:303–345), and `read_queue` refuses every grid row (no grid categories; `:` tokens refused).
2. **`plan.seed_cell_int` raises outside the pre-G3 list** (plan.py:174–176), including every `sc35b`/`sc35c` run on the central path.
3. **CPU probes inside the child would be charged as GPU time** (A §0.1: 1.6–7 h); X1 fixes it.
4. **Budget headroom is thin** (D §0 items 2–4): the user must see it before G2 (Task 25).
5. **Readings of frozen text shape verdicts:** RD-B1–B4 can flip H1/H2 at the knife edge, RD-D1–D4 decide G3's choice, RD-D5 decides seed identity. All are filed before any grid data exists (X0.3).

## Rulings

**R0.** `rulings.md` binds in full (X0.1–X0.5, X1–X9, §2–§4) and is not repeated. Below are this plan's own decisions, each `what — why — cost if wrong`. **[code]** = a digest was wrong about the merged code and the code won; **[conflict]** = a digest-vs-digest conflict `rulings.md` left open.

- **R1 [code] `run.amendment` absent when None.** D G-21 wants `run.amendment: 1` on grid configs, but `_build` refuses a missing key even when defaulted. So `RunMeta.amendment: int | None = None`, `_build` accepts absence for exactly `_ABSENT_OK = {"run.amendment"}`, `to_dict` omits it when None. — Why: every committed P1 config round-trips byte-identically (X0.4). — Cost if wrong: none; a test pins the round-trip.
- **R2 [code] Arm R is a `kind: rand` config (X2 over C G-12's "no config").** `RunMeta.kind` gains `"rand"`; new `configs/arms/rand.yaml` `{name: rand, mediators: false}`; the config has `lr: null`, `compute_cap_gpu_s: null`, horizon `{schedule_epochs: cap, max_epochs: 0, max_steps: null, plateau_stop: false, hfix: false}`; queue category `row13/eval`, `max_resumes` 3; rows carry `stopped_by=""`, `epochs_trained=0`, `train_gpu_h=0` (valid for arm rand only). — Why: X2 wants a run dir and one set of expected rows, and `runner.run` reads a config for every child. — Cost if wrong: one config per R run.
- **R3 [conflict] S-sweep derived value: C G-8 over D G-11.** An S sweep point's derived file holds `compute_cap_gpu_s = cap_S` (the finals' number), and the loop truncates at the first boundary with `cum ≥ cap/4` (`s_sweep_truncated`). — Why: C owns the loop's sweep semantics; "first boundary at or past 25%" mirrors P's `ceil(cap/4)`; D's `0.25·cap_S` through `compute_cap_stop`'s nearest-boundary rule stops one epoch early (8 vs 9 in C §6 item 9: 30 GPU-s/epoch, cap 1000). — Cost if wrong: ≤ 1 epoch per S sweep point; RD-D1's projection (`0.25·cap_S_proj_wall`) unchanged at planning precision.
- **R4 [conflict] No per-phase `p{n}-audit` row (D G-12, superseded by X1).** The audit runs in each P run's two stages; P7's queue is one uncharged bench row `p7-reeval` (CPU stage for every done run with missing rows). D T-14's counts already exclude it. — Cost if wrong: none.
- **R5 The GPU stage is paid for by its attempt's `wall_s`, and nothing is added to `cuda_gpu_s`.** The stage runs inside the run child, so the attempt's suspend-excluded `wall_s`, the budget clock `spent_h` sums (budget.py:8–14), already covers it in the run's own category. `cuda_gpu_s` stays the trainer's cap clock: pr:2027–2029 puts extraction outside its bracket. `eval/gpu_stage.json` records the stage's own `wall_s` so `phase_projection`, `gate_blocks` and the G3 reports move it to row 13 for reporting. — Why: D22 charges whatever holds the GPU slot, exactly once. — Cost if wrong: a reporting line.
- **R6 CPU stage entry = `python -I -m jepa_mu.eval.stage cpu RUN_DIR`**, not A's `runner.run --eval-cpu`. — Why: Task 22 (queue) stays independent of Task 21 (run.py), and run.py's CUDA/preflight setup stays out of a GPU-hidden process. — Cost if wrong: none.
- **R7 No new event kinds; `utils/log.py` untouched.** Phase 3 emits `note` with a `what=` field plus the existing `throughput_alert`, `stop`, `checkpoint`, `gc` (log.py:35–58). — Cost if wrong: a less specific grep.
- **R8 [code] One meaning of `plateau_epoch`.** `sup_summary_fields` already emits it (supervised.py:305–322) and is merged *after* `asdict(outcome)` (run.py:1143); the new `RunOutcome.plateau_epoch` means the same (the epoch at whose end the plateau rule fired), pinned equal for S. C T5's `jepa_summary_fields` is not built: the 4 new `RunOutcome` fields reach the summary through `asdict`. — Cost if wrong: none.
- **R9 [conflict] `expected_rows(run_id, *, kind, hfix, hfix_diverged=False)`, not B's `stage`.** Under X1 attentive rows come from the P seed-0 grid run's own CPU stage, so B's `"gate"` stage has no consumer; B T15's 4,596 survives as the non-attentive count. A test row's `probe_lr` (the chosen LR) is unknown in advance, so expected test keys carry `ANY_LR = "*"`, matching exactly one row. The reconcile seam keeps Phase 2's `Callable[[Path], str]`: Task 22's `rows_state(run_dir, row, *, root)` is bound to it by `make_rows_state`, and reads `hfix_diverged` from the run's summary. — Cost if wrong: one signature.
- **R10 Uncharged rows.** `budget.UNCHARGED = "uncharged"` is accepted by `read_queue` only on a bench row whose `BenchCommand.charged` is False; `budget.charge` still refuses it; wall time goes to `status.json`, history and a `note`. — Why: X1's extension without loosening the ledger's category check. — Cost if wrong: none.
- **R11 [code] Dependencies are bench rows, not C's `lr:{cell}:{arm}`/`cap:{cell}` tokens.** `read_queue` refuses `:` (queue.py:287–288); D G-12's `p{n}-lrsel-{ds}-{bb}-{arm}` and `p{n}-cap-{ds}-{bb}` rows (both match `_BENCH_ID_RE`) carry the dependency. — Cost if wrong: none.
- **R12 Names.** C's `select_lr` → `runner.sweep.select_sweep_lr` (no shadowing of `eval.linear_probe.select_lr`). The throughput reference is `results/throughput_ref.csv` (C G-13), written by `analysis.g3.write_g3`, read by `runner.throughput`. `CPU_PROBE_THREADS = 4` lives in `eval/protocol.py`; `runner/env.py` reads it (G-A17).
- **R13 The thread pin changes `env_fingerprint`.** Merge Phase 3 into `main` only while no P1 run is in flight; before P2 the user re-records with `tools/env_baseline.py --record --replace "G3 thread pin"`. — Cost if wrong: a PF11 refusal, nothing silent.
- **R14 Module splits.** B's `scorecard.py` becomes `confirm.py` (H1, leverage, H2; Task 13), `secondary.py` (H3, H4, anchor OK; Task 14), `robustness.py` (H5, global gate, `frac_eq`; Task 29) and `scorecard.py` (inputs, tree, render, CLI, exports; Task 20); `CellInput` lives in `benefit.py`. D's `analysis/g3.py` becomes `g3_cost.py` (rates and projections, RD-D1–D4; Task 18) and `g3.py` (walk, TAB ID, `g3.json`; Task 28). Split-off tasks take numbers 27–29 at the end, never "17a" (tools match headings by integer); each sits right after the task it split from. — Why: reviewable units, no shared file within a wave. — Cost if wrong: none.
- **R15 RD-C2's rows.** A seed-0 run that diverges with no `hfix.pt` stages exactly 6 `hfix` rows: linear test rows for probe seeds 0–2 with `probe_lr=""`, plus knn10/20/200, each `value=""`, `stopped_by=diverged`, `note=hfix_diverged`; no val rows. `validate_row` allows `probe_lr=""` on a linear row only with that note.
- **R16 The amendment-1 draft goes to `results/g3/amendment-1-draft/`, never `prereg/`,** with every confirmed reading verbatim from `analysis.frozen.READINGS` (X0.3; 27 when this plan was written, more since). The tool drafts, the user approves, the controller tags `prereg-v1.1` (D G-14).
- **R17 RD-C1 keeps its ID with no implementation** (superseded by RD-D5, X3): `superseded_by="RD-D5"`; the user page lists both under one question.
- **R18 [code] RD-D6's "one attempt".** `train_log.csv` has no attempt column (loop.py:155–159), so attempts are delimited by `attempt_start` events: a log row belongs to the latest attempt started at or before its `ts_utc`. — Cost if wrong: the window is computed per attempt rather than on the whole log.
- **R19 [conflict] `cells.csv` always has 26 rows (X3 over D G-20's "L1 drops absent").** X3's position is the row index over the post-swap, *pre-drop* 26-row list, so an absent row would shift every later index. An L1-dropped cell stays with `in_grid=false` (the drop is named in `g3.json` `dropped`; anchors are the rows with `domain == "anchor"`), and `read_cell_positions` requires exactly 26 rows. — Cost if wrong: none; the positions are X3's either way.
- **R20 Which kinds take a derived file.** `resolve.required_derived(cfg)`: P final {lr}; S sweep {compute_cap_gpu_s}; S final {lr, compute_cap_gpu_s}; P sweep, anchor, rand and every P1 kind ∅ (D G-11). PF07b, `run.config()` and `merge_derived` all use it, never "a field is null": a P final's `compute_cap_gpu_s` is null by design. — Cost if wrong: none.
- **R21 One operational `--root DIR`** (default `REPO_ROOT`; it holds `configs/` and `results/`). `runner.run`, `runner.sweep`, `eval.stage` and `tools/runqueue.py` take it, and `run_queue(results_root=…)` uses it for COMMIT_STAGED and `rows_state`. `child_command` forwards it, with `--runs-root`, to train rows and every `charged=False` bench pattern, and only when it is set, so P1 argv is unchanged. `tools/runqueue.py` refuses `--device cpu` with the default root, as it already refuses it with the default ledger. Uncharged rows run under `child_env(device="cpu")`. — Why: a CPU rehearsal must never append to the real `results/results.csv` or write the write-once `configs/derived/`. — Cost if wrong: none.
- **R22 The mini-grid rehearsal uses real forda data** (controller ruling; supersedes rulings §4's "synthetic data" for the mini-grid only; the full-grid scorecard check stays synthetic), through a scratch datasets layer with forda `epoch_cap: 16`. So `_check`'s horizon rules are stated relative to `dataset.epoch_cap` (Task 2). — Cost if wrong: none.

## Global Constraints

Verbatim in substance from `rulings.md` §0:
- **X0.1 CPU only.** No step of Phase 3 runs anything on the GPU. Every test hides the GPU (`tests/conftest.py`: `CUDA_VISIBLE_DEVICES=""`, session guard, `tf32_off`). The CPU rehearsals use the test-only skip (`JEPA_MU_TEST_SKIP_PREFLIGHT=cpu-only-test`, honoured only on cpu outside `<repo>/runs`), exactly as Phase 2 did. GPU paths exist behind `device.type == "cuda"` and are exercised only through their CPU twin. This cannot be overridden.
- **X0.2 One implementation per frozen reading, no switches.** Each `[frozen-reading → user]` gap is implemented with its recommended reading only: no flag, no config key, no alternative path. Each carries its ID (`RD-A2` … `RD-D8`) in `analysis/frozen.READINGS` and in a comment at the implementing code, with a `test_rd_*` pinning it. A rejected reading becomes a code change plus its test before any grid data exists, recorded in amendment 1.
- **X0.3** The readings (27 when this plan was written; later rulings filed more, so the count is always `len(analysis.frozen.READINGS)`, never a constant (99 §10)) go on `docs/superpowers/phase3-user-review.md` (Task 25); the G3 amendment-1 draft carries the confirmed set verbatim (Task 23).
- **X0.4 P1 bytes are untouchable.** `sha256sum -c configs/runs/MANIFEST-p1.sha256` keeps passing; no P1 config, queue or run id changes meaning. Every change is additive: optional regex groups, widened types, new files, code gated on the new kinds.
- **X0.5 The frozen set is untouchable.** `jepa_mu.mu.verify --hash-only` stays rc 0; the frozen set imports no Phase-3 module; no Phase-3 module imports `jepa_mu.mu.predict` (or `mu.verify` in-process).
- **Never edit:** `utils/{log,store,seeding}.py`, `uv.lock`, `prereg/**`, `data/manifests/*`, any `frozen_paths()` file, `HELPER_MODULES` entry or dataset prep module.
- **Commands:** tests `uv run --frozen --offline --no-sync pytest <files> -q`; `make check` = ruff check + ruff format --check + pytest (CPU, offline, `network`/`gpu` deselected); any other Python `CUDA_VISIBLE_DEVICES= uv run --frozen --offline --no-sync python -I …`.
- **Tests:** unique basenames, prefixed by package (`tests/eval/test_eval_knn.py`); > 10 s ⇒ marker `slow`. Pinned values are quoted from the digests' §6 or the prereg, never re-derived; tests recompute them through the code and state any tolerance. Floats go to files via `repr`, parsed with `float()`.
- **Outputs:** UTC ISO-8601 `Z` timestamps; atomic writes (`atomic_write_bytes`, `canonical_json`); derived exports regenerated each run, never read back.
- **Git:** the user's identity, no Claude trailer (hook-enforced), one commit per task, no push.
- **Long commands:** `run_in_background` + completion notification, or `; echo "exit $?"` into the log and a bounded wait on that marker. Never `pgrep -f` wait loops (they match themselves and hang).
- **Scheduling:** the waves below are a guide. The controller dispatches a task once its dependencies are merged and its files are disjoint from every running task.
- **Compute claim:** the build is **0 GPU-h**, CPU only; ≲ 4 min added to `make check`; Task 26's rehearsal targets ≲ 2 h CPU at 4 threads, which needs forda b1 at ≈ 3.1–4.2 s/step; at the scaled ≈ 5 s/step it is ≈ 2.3–2.9 h, and it stops past 3 h projected (arithmetic in Task 26).

**GPU cost each feature implies later** (each digest's §7; budget 300 GPU-h):

| Feature built here | Implied GPU cost (P2–P7) | VRAM | Source |
|---|---|---|---|
| GPU eval stage: pooled extraction, 296 checkpoints × 3 splits | ≈ 1 h | below training peak (no grad, batch 512) | A §7 |
| Audit views, 78 P runs × 2 × n_med | ≈ 0.05 h | small | A §7 |
| Attentive probe, folded fp32, 216 fits | ≈ 0.2–0.5 h (full form would be 2.5–5 h) | < 0.5 GiB | A §7 |
| Arm R eval-only children, 72 | ≈ 0.3–1.2 h launch overhead (unmeasured) | as extraction | A §7 |
| **Row 13 total** | ≈ 1.6–2.8 h folded (prereg 2.6–4.6 h; D plans 3.6 h, 05:884) | ≤ 3.3 GiB | A, D §7 |
| Sweep train+val extraction | ≈ 0.3 h, in `reserve/tuning` | as extraction | A §7 |
| CPU eval stage (`RE_EVAL`) | **0 GPU-h**; 1.6–7 h GPU-idle wall, uncharged (X1) | — | A §7 |
| Analysis, scorecard | 0 GPU-h; < 5 min CPU | — | B §7 |
| Grid training, L0-B, scenario H | matrix 175.1 h + sweeps 26.7 h (2-point) + continuations 0 h = **all-in ≈ 201.8 h ≈ 67% of 300**, plus pre-G3 reserve and P2–P6 smokes ≈ 1–5 h | ≤ 1.82 GiB of 3.3 | C, D §7 |
| Per phase (D, scenario H) | P2 16.2, P3 19.8, P4 26.2 (29.7 under G-2), P5 54.4, P6 36.3; row 13 3.6; row 14 3.0 (0 under G-4). C's own: P2 ≈ 14, P3 ≈ 15.5, P4 ≈ 22.5 (SC-B), P5 ≈ 54, P6 ≈ 30, P7 ≈ 3.6–5 | | C, D §7 |
| Sensitivities | high validation +28 h (P), +1.3 h (S); worst G-5 OOM re-run ≤ ~4 h; an alternate's P1 treatment (RD-D7) ≈ 1.5 h each | | C, D |
| Headroom | ≈ 38 h to 240, ≈ 98 h to 300; P1 + smoke ≈ 15.6–18 h; grid wall ≈ 8.4 days | | C, D §7 |

## Review Focus

Five failure modes no task's ordinary tests would catch; each test lives in the owning task.
1. **A crash inside the GPU stage.** The resume replays the stop, rewrites the same `primary.pt`, rebuilds any partial cache (arrays without `meta.json`), and re-extracted tokens reproduce the recorded pooled sha256. Test: Task 21 `test_gpu_stage_crash_resume_bitwise`.
2. **The hfix decision across processes.** A kill between the `train_log` row at e_p and its forced `"plateau"` checkpoint re-decides at the same e_p, freezes the stopper, and gives bitwise-equal `primary.pt` (e\*) and `hfix.pt` (cap). Test: Task 12 `test_hfix_resume_equivalence_two_processes`.
3. **Charging is exactly right.** One ledger row per train attempt, whose `wall_s` covers the GPU stage's recorded `wall_s` with nothing added, and whose `cuda_gpu_s` equals the trainer's `gpu_s` (R5). `lrsel`, `cap`, `p7-reeval` and every `RE_EVAL`/`COMMIT_STAGED`/`GC` never reach `budget.csv`, even across a queue crash mid-action. Test: Task 22 `test_cpu_rows_never_charged_gpu_stage_in_wall`.
4. **P1 bytes survive both generator refactors and the widened schema.** Tests: Task 16 `test_write_p1a_byte_identical_after_genset`, Task 23 `test_grid_generation_leaves_p1_bytes`, Task 1's `sha256sum -c` guard.
5. **A re-evaluation cannot add a second answer.** Identical rows re-committed (new timestamp) append 0; a re-evaluation with a different chosen LR raises `DuplicateKeyError` on the LR-independent `val_top1_acc` keys, leaving `results.csv` byte-unchanged. Test: Task 5 `test_reeval_idempotent_and_lr_collision`.

---

## File map

```
src/jepa_mu/eval/{protocol,linear_probe,features}.py           (modified)
src/jepa_mu/eval/{knn,retrieval_audit,attentive,cache,rows,stage}.py   (new)
src/jepa_mu/analysis/{frozen,results_io,stats,benefit,confirm,secondary,robustness,scorecard,g3_cost,g3,gate_blocks,scoop}.py (new)
src/jepa_mu/analysis/p1.py                                     (modified: S-pilot and A14 readers)
src/jepa_mu/runner/{plan,resolve,budget,preflight,p1,run,queue,smoke,env}.py   (modified)
src/jepa_mu/runner/{sweep,genset,grid,throughput}.py           (new)
src/jepa_mu/train/{stopping,loop,jepa,supervised,data}.py      (modified)
src/jepa_mu/mediators/snapshots.py                             (modified: role hfix)
src/jepa_mu/monitor/weekly.py                                  (new)
tools/{gen_configs,runqueue}.py (modified)   tools/{g3,gate_block,weekly,scoop_sweep}.py (new)
configs/arms/rand.yaml (new)        configs/derived/ (written mid-grid; empty in this phase)
tests/test_phase3_guards.py  tests/test_phase3_readings.py  tests/fixtures/scoop/*.xml
tests/fixtures/{p1_runs,synthetic_grid,g3_scenario_h}.py  tests/fixtures/p1b_golden/ (pre-refactor p1b output)
tests/{analysis,eval,runner,train,mediators,monitor}/test_<pkg>_*.py
docs/architecture/{02,04,05,06,99}-*.md  docs/00-PROJECT.md  docs/superpowers/phase3-user-review.md
```

## Dependency graph, waves and hot spots

Every edge is a real code dependency (a data contract read from fixtures is not an edge; such contracts are named in the consumer's Consumes line).

```mermaid
flowchart LR
  subgraph W1
    T1[1 constants, readings, guards]; T2[2 run identity, schema, horizons]; T3[3 probe protocol]
    T5[5 results_io]; T7[7 P1 readers]; T9[9 budget]
  end
  subgraph W2
    T4[4 extraction, cache]; T6[6 stats]; T10[10 attentive]; T12[12 loop: sweep, hfix]
    T15[15 sweep select, derived, PF07b]; T16[16 P1 tooling, genset]; T17[17 endpoint rows]; T18[18 G3 projection]
  end
  subgraph W3
    T8[8 kNN, audit]; T11[11 benefit]; T19[19 throughput]; T28[28 G3 walk, TAB ID, tool]
  end
  subgraph W4
    T13[13 H1, H2]; T14[14 H3, H4, anchor]; T29[29 H5, global gate, frac_eq]
    T27[27 eval stages]; T23[23 grid generator]; T24[24 ledger, weekly, scoop]
  end
  subgraph W5
    T20[20 scorecard]; T21[21 runner integration]; T22[22 queue actions]
  end
  T1 --> T4 & T6 & T8 & T10 & T11 & T13 & T14 & T29 & T23 & T27
  T2 --> T12 & T15 & T16 & T17 & T21 & T23
  T3 --> T10 & T15 & T17 & T27
  T4 --> T27 & T22
  T5 --> T11 & T17 & T22 & T27
  T6 --> T8 & T11 & T13 & T14 & T29
  T7 --> T18 & T28
  T9 --> T18 & T20 & T22 & T23 & T24 & T28
  T8 & T10 & T15 & T17 --> T27
  T11 --> T13 & T14 & T29 & T20
  T12 --> T19 & T21
  T15 --> T21 & T22
  T16 --> T23
  T18 --> T19 & T28
  T28 --> T23 & T24
  T13 & T14 & T29 --> T20
  T19 & T23 & T27 --> T21 & T22
  T20 & T21 & T22 & T24 --> T25[25 docs, user page] --> T26[26 E2E CPU rehearsal]
```

| Wave | Eval lane | Analysis lane | Train lane | Runner lane | Gates lane | Width |
|---|---|---|---|---|---|---|
| W1 | 3 | 1, 5 | 2 | 9 | 7 | 6 |
| W2 | 4, 10, 17 | 6 | 12 | 15, 16 | 18 | **8** |
| W3 | 8 | 11 | 19 | — | 28 | 4 |
| W4 | 27 | 13, 14, 29 | — | 23 | 24 | 6 |
| W5 | — | 20 | — | 21, 22 | — | 3 |
| W6 | docs: 25 | | | | | 1 |
| W7 | rehearsal: 26 | | | | | 1 |

**Hot spots.** Each one is owned by one task, or serialized across waves. Tasks in the same wave touch disjoint files, test files included.

| File | Owner(s), in order |
|---|---|
| `runner/plan.py`, `runner/resolve.py` | Task 2 only (it also carries `required_derived`, R20, and the `cells_csv` threading) |
| `eval/linear_probe.py` | Task 3 only |
| `train/loop.py` | Task 12 (W2), then Task 19 (W3) |
| `runner/run.py`, `runner/smoke.py` | Task 21 only |
| `runner/queue.py`, `tools/runqueue.py` | Task 22 only |
| `tools/gen_configs.py` | Task 16 (W2), then Task 23 (W4) |
| `runner/budget.py` | Task 9 only |
| `runner/preflight.py` | Task 15 only |
| `eval/stage.py` / `eval/rows.py` | Task 27 only / Task 17 only |
| `analysis/g3_cost.py` / `analysis/g3.py` | Task 18 only / Task 28 only |
| `utils/store.py`, `utils/log.py` | none (reused as-is) |

---

### Task 1: Constants, frozen thresholds, readings registry, Phase-3 guards

**Digest:** A §5 A1, G-A17; B R2, G16, §2 "Change"; rulings X0.2–X0.5.

**Files:**
- Modify: `src/jepa_mu/eval/protocol.py` (append after the existing constants).
- Create: `src/jepa_mu/analysis/frozen.py`, `tests/analysis/test_analysis_frozen.py`, `tests/test_phase3_guards.py`.

**Interfaces — Consumes:** `prereg/predictions-v1.csv`; `prereg/MANIFEST-v1.sha256`, line 105, which holds the predictions sha256 `527a2e59…99337`.

**Interfaces — Produces:**
```python
# eval/protocol.py
KNN_KS = (10, 20, 200); KNN_TAU = 0.07; KNN_CHUNK = 1024
AUDIT_MASK_SEEDS = (1001, 1002); AUDIT_N_PERM = 1000; AUDIT_PCTL = 99.9; AUDIT_BATCH = 256
ATT_QUERIES = 4; ATT_HEADS = 4; ATT_QUERY_STD = 0.02; ATT_LN_EPS = 1e-5
EXTRACT_BATCH = 512
CPU_PROBE_THREADS = 4          # G-A17: a bit-pin (result bits depend on it), not a tuning knob
ANALYSIS_NS = 900              # analysis keys = SeedSequence([20261118, 900, analysis_id, *extra])
# analysis/frozen.py
H1_RHO_DOM = 0.5; H2_BA = 0.75; H2_FALSIFY_LB = 0.5; H2_MIN_RESOLVABLE = 12; H2_MIN_SCORED = 6
H3_SHARE = 0.60; H4_HOLD = 0.7; H4_FAIL = 0.4; H4_MED_MARGIN = 0.1; H5_MARGIN = 0.10; GLOBAL_RHO = 0.7
B_MAIN = 10_000; B_H3 = 2_000
AID = {"cell": 1, "h1": 2, "h2": 3, "h3": 4, "h4": 5, "h5": 6, "frac_eq": 7, "audit": 8, "anchor": 9}
THETA_STAR = {"ts": 0.984649658203, "audio": 0.999226768812, "tab": 0.874209933811}
T_B = {"b1": 8.87983741426, "b2": 27.0868267037, "b3": 13.416195077}
DOMAIN_ORDER = ("ts", "audio", "tab"); DOMAIN_WEIGHTS = {"ts": 9, "audio": 6, "tab": 9}
@dataclass(frozen=True)
class Reading:
    rid: str; gap: str; owners: tuple[str, ...]; question: str; reading: str
    stakes: Literal["verdict", "seed", "g3", "secondary", "values", "bookkeeping", "interpretation"]
    superseded_by: str | None = None
READINGS: Mapping[str, Reading]   # the 27 rows of the table below, plus those filed later (99 §10)
PREDICTIONS = REPO_ROOT / "prereg/predictions-v1.csv"
def load_predictions(path: Path = PREDICTIONS) -> list[dict[str, str]]   # sha256 vs MANIFEST-v1 line, else raise
```
`READINGS` is written complete here, row for row from this table (owners under `src/jepa_mu/`, braces expanded; the `reading` texts are `rulings.md` §2's and the digests' recommended rulings). Each owner module carries its IDs in a comment at the implementing code; Task 25 guards that.

| rid | owners | stakes | rid | owners | stakes |
|---|---|---|---|---|---|
| RD-A2 | eval/retrieval_audit.py | interpretation | RD-C1 | none (superseded by RD-D5) | seed |
| RD-A3 | eval/rows.py, analysis/benefit.py | interpretation | RD-C2 | train/loop.py, analysis/results_io.py, eval/rows.py, analysis/benefit.py | bookkeeping |
| RD-A4 | eval/retrieval_audit.py | interpretation | RD-C3 | runner/sweep.py | bookkeeping |
| RD-A7 | eval/attentive.py | interpretation | RD-C4 | runner/sweep.py, runner/grid.py | bookkeeping |
| RD-A8 | eval/stage.py, eval/rows.py | values | RD-C5 | runner/grid.py | bookkeeping |
| RD-A9 | eval/retrieval_audit.py | interpretation | RD-D1 | analysis/g3_cost.py | g3 |
| RD-B1 | analysis/stats.py, analysis/confirm.py | verdict | RD-D2 | analysis/g3_cost.py | g3 |
| RD-B2 | analysis/{stats,confirm,secondary,robustness}.py | verdict | RD-D3 | analysis/g3_cost.py | g3 |
| RD-B3 | analysis/stats.py | verdict | RD-D4 | analysis/g3_cost.py | g3 |
| RD-B4 | analysis/{benefit,confirm,secondary,robustness}.py | verdict | RD-D5 | runner/plan.py, runner/grid.py | seed |
| RD-B5 | analysis/benefit.py, analysis/secondary.py | secondary | RD-D6 | analysis/p1.py | g3 |
| RD-B6 | analysis/secondary.py | secondary | RD-D7 | runner/p1.py | g3 |
| RD-B7 | analysis/secondary.py, analysis/scorecard.py | secondary | RD-D8 | runner/budget.py | g3 |
| RD-B8 | analysis/robustness.py | secondary | | | |

- [ ] **Step 1: Write the failing tests.**
  - `test_thresholds_parse_from_prereg` (B T16): each constant is parsed from its prereg section and compared, in the style of `tests/test_prereg.py:174`: the H1–H5 and global thresholds from §5, θ\* from §6.1, `B_MAIN`, `B_H3` and `DOMAIN_WEIGHTS` from §10.6, `T_B` from §7 (`predictions-v1.csv`).
  - `test_load_predictions_sha_checked`: the real file gives 77 rows (24 primary, 33 alternate, 3 anchor, 17 smoke). A one-byte-changed temporary copy raises.
  - `test_theta_star_reproduces_filed` (B T11):
    - the per-domain median of the primaries' `frac_unstable` equals ts and tab exactly;
    - for audio, the median is 0.9992267688115 against 0.999226768812 filed, and the classes are the same;
    - 0 of 77 rows mismatch `h2_predicted_positive`;
    - the anchor rows are empty;
    - the positives are TS 5/9, audio 3/6, tab 5/9.
  - `test_readings_registry_complete`: exactly the IDs of the table above plus those filed later (99 §10), with owners and stakes equal to their filing; `RD-C1.superseded_by == "RD-D5"`.
  - `tests/test_phase3_guards.py`:
    - `test_p1_manifest_checks`: `sha256sum -c configs/runs/MANIFEST-p1.sha256` from the repo root returns rc 0.
    - `test_frozen_set_imports_no_phase3_module`: an AST pass over every `frozen_paths()` `.py`. Every `jepa_mu.*` import target is a frozen path, a `HELPER_MODULES` entry or a package `__init__`.
    - `test_analysis_imports_nothing_from_mu`: no `jepa_mu.mu.*` import anywhere under `analysis/`.
    - `test_phase3_tools_never_import_predict`: an AST pass over `sorted(glob("tools/*.py"))`, so tools added by later tasks are covered when they land.
  - Note: the existing `test_no_phase2_imports_predict` and `test_hash_only_passes` already walk the packages, so every new module is covered automatically. Do not duplicate them.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_frozen.py tests/test_phase3_guards.py -q`. Expected: FAIL (`ModuleNotFoundError: jepa_mu.analysis.frozen`). The guard tests may already pass, which is fine: they are regression guards.
- [ ] **Step 3:** Implement to the interfaces above.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): frozen thresholds, readings registry, sha-checked predictions; phase-3 guards`.

### Task 2: Run identity, grid config schema, horizon helpers

**Digest:** C G-8, G-9, G-11, G-14 (the id group), §6 items 1–5, 13, 15; D G-5, G-11 (loading), G-20, G-21, T-3, T-12; rulings X2, X3, X6; plan R1, R2, R19, R20, R22.

**Files:**
- Modify: `src/jepa_mu/runner/plan.py` (`RUN_ID_RE` :56–58, `RunId` :61–87, `seed_cell_int` :158–177, new `read_cell_positions` after :155); `src/jepa_mu/runner/resolve.py` (`RunMeta` :79–95, `RunConfig.lr` :203, `_build` :310–345, `_check` :371–415, `from_dict` :418, `to_dict`, `read_run_config` :445, `config_hash` :459); `src/jepa_mu/train/stopping.py` (append).
- Create: `configs/arms/rand.yaml`. Test: `tests/runner/test_runner_{plan,resolve}.py`, `tests/train/test_train_stopping.py`.

**Interfaces — Consumes:** `runner.plan.GRID_CELLS_PRE_G3`, `grid_cell_positions` (unchanged); `train.stopping.compute_cap_stop`, `patience_for`.

**Interfaces — Produces:**
```python
# plan.py
RUN_ID_RE      # + optional final group (?:-mb(128|64))? after the suffix group; legal only for phase p1
RunId.micro_batch: int | None = None             # __str__ appends -mb{N}; __post_init__ checks 7 groups
CELLS_CSV = REPO_ROOT / "results/cells.csv"
def read_cell_positions(cells_csv: Path) -> dict[str, int]
    # RD-D5: exactly 26 rows (R19); `position` == 0-based row index after a byte-order sort by cell_id; else raise
def seed_cell_int(run: RunId, rows=None, *, cells_csv: Path = CELLS_CSV) -> int
    # p1: unchanged (1000 + row); p2–p7: read_cell_positions(cells_csv)[run.cell_id] if the file exists,
    # else the GRID_CELLS_PRE_G3 position (raises for cells outside it, as today; C §6 item 4)
# resolve.py
RunMeta.kind: Literal["timing","smoke","shape","s_pilot","sweep","final","anchor","rand"]
RunMeta.amendment: int | None = None             # R1; _ABSENT_OK = frozenset({"run.amendment"})
RunConfig.lr: float | None
DERIVED_KEYS = ("lr", "compute_cap_gpu_s")
SWEEP_LRS = {"lrA": 3e-4, "lrB": 1e-3, "lrC": 3e-3}                    # C G-9, ascending
def required_derived(cfg: RunConfig) -> frozenset[str]
    # R20: P final {lr}; S sweep {compute_cap_gpu_s}; S final {lr, compute_cap_gpu_s}; P sweep, anchor, rand, P1 -> {}
def derived_path(run_id: str, root: Path = REPO_ROOT) -> Path          # root/configs/derived/{run_id}.json
def merge_derived(cfg: dict, derived: Mapping[str, float], *, required: frozenset[str]) -> dict
    # set(derived) must equal `required`, every target frozen-null; anything else -> ConfigError
def from_dict(d: Mapping, *, cells_csv: Path = CELLS_CSV) -> RunConfig     # C3: cells_csv reaches _check
def read_run_config(path: Path, *, root: Path = CONFIGS, derived: Path | None = None,
                    cells_csv: Path = CELLS_CSV) -> RunConfig
    # type the frozen file; required_derived(cfg) non-empty and `derived` given -> merge_derived, type again
def identity_hash(config_path: Path, derived: Path | None = None) -> str
    # None -> config_hash(config_path) (P1 identity unchanged); else sha256-12(frozen + b"\0" + derived)
# stopping.py
def p_sweep_epochs(cap: int) -> int                                    # ceil(cap / 4), integer arithmetic
def s_sweep_truncated(cum_gpu_s: float, cap_gpu_s: float) -> bool      # cum >= cap / 4 (R3)
def plateau_decision_epoch(best_epoch: int, w_ep: int, p: int) -> int  # max(best + p, w_ep + p)
def cap_s(xs: Sequence[float]) -> float                                # statistics.fmean of exactly 3 finite values
```
`_check(cfg, *, cells_csv)` passes `cells_csv` to `seed_cell_int` (today it calls `seed_cell_int(rid, _rows())`, resolve.py:391).

**`_check` rules,** gated on kind (C G-11), stated relative to E = `dataset.epoch_cap` (R22). Tabular has E null (resolve.py:148–151), so its rules are the checkable predicates in brackets; 50 is the time-cap floor (`tabular_time_cap` never returns less). P1 kinds are unchanged, except that `hfix` must be false.
- **Every grid kind** (sweep, final, anchor, rand): `run.amendment` ≥ 1 (D G-21; R-T2b). `sweep` and `final` only in p2–p5.
- **P final:** schedule = max = E [schedule = max ≥ 50]; plateau on; hfix ⇒ seed 0, and seed 0 ∧ ¬hfix ⇒ amendment ≥ 2 (ladder item 3, R-T2a); `lr` null.
- **S final:** schedule = E [≥ 50]; max = 3·schedule; plateau on; hfix off; `lr` and `compute_cap_gpu_s` null.
- **P sweep:** schedule = E [≥ 50]; max = `p_sweep_epochs(schedule)`; plateau off; hfix off; seed 0; `lr == SWEEP_LRS[suffix]`.
- **S sweep:** schedule = E [≥ 50]; max = 3·schedule; plateau off; hfix off; seed 0; `lr == SWEEP_LRS[suffix]`; `compute_cap_gpu_s` null.
- **Anchor:** phase p6; arm jepa; schedule = max = E (cifar100's 200); hfix ⇒ seed 0, and seed 0 ∧ ¬hfix ⇒ amendment ≥ 2 (R-T2a); `lr == 1e-3`.
- **Rand:** arm rand; `lr` and `compute_cap_gpu_s` null; schedule = E [≥ 50]; `max_epochs == 0`; plateau off; hfix off; a grid phase p2–p5.
- **An mb id:** `trainer.micro_batch` equals the id's value. An unsuffixed p1 id has 256.

- [ ] **Step 1: Write the failing tests.**
  - `test_run_id_mb_group` (C §6 item 13): `p1-forda-b1-jepa-s0-mb128` → mb 128, suffix None, `str` round-trips; `p1-forda-b2-sup-s0-shape-mb64` → suffix `shape`, mb 64; rejected: `p2-forda-b1-jepa-s0-mb128`, `…-mb256`, `p1-…-s0-mb128-shape`.
  - `test_p1_ids_unchanged`: all 51 committed ids round-trip with `micro_batch` None.
  - `test_positions_base` (C §6 item 3): adult__b1 0, audiomnist__b1 3, cifar100__b1 6, cifar100__b3 7, elecdev__b1 8, forda__b1 11, helena__b1 14, jannis__b3 19, pendigits__b2 21, sc35__b3 25; `p2-forda-b1-jepa-s0-lrB` has `seed_cell_int` 11, as `p2-forda-b1-jepa-s0`.
  - `test_rd_d5_positions_after_swap` (D T-12, temporary cells.csv files): sc35→sc35b → sc35b__b1..b3 = 23–25; adult→higgs → higgs__b1 14, helena__b1 11, audiomnist__b1 0; `seed_cell_int(p4-sc35b-b1-jepa-s0)` = 23, and raises with no cells.csv (C §6 item 4); `inspect.signature(seed_cell_int)` has no slot-map parameter.
  - `test_cells_csv_position_must_match_sort`: a permuted `position` column raises; so do 25 or 27 rows (R19).
  - `test_cells_csv_reaches_check` (C3): a `p4-sc35b-b1-jepa-s0` final validates through `from_dict(d, cells_csv=tmp)` with a swapped 26-row file (`cell_int` 23), and raises `ConfigError` naming `run.cell_int` with the default path absent.
  - `test_required_derived_per_kind` (R20): one config per kind and arm gives exactly the sets above, and the P final's null `compute_cap_gpu_s` is not in its set.
  - `test_amendment_absent_and_p1_round_trip`: for every committed p1 config, `dump_yaml(to_dict(from_dict(yaml)))` equals the file bytes, with no `amendment` key.
  - `test_grid_check_rules`: per rule above, one passing and one failing config whose error names the rule, including C §6 item 15's refusals (grid P final `hfix: true` at seed 1; S config with a cap and `max_epochs ≠ 3·schedule`; sweep at seed 2; `lrB` with `lr: 3e-4`). A scratch TS layer with E = 16 passes (P sweep max 4, S max 48; R22); a tabular P final at 163 passes and at 49 fails.
  - `test_merge_derived`: lr null without derived → `RunConfig.lr is None`; `{"lr": 1e-3}` fills a P final; a key outside `required`, a missing required key, or a non-null target → `ConfigError`.
  - `test_identity_hash_p1_unchanged`: `identity_hash(p) == config_hash(p)` for every p1 config; with a derived file it differs and is stable. `test_rand_config_validates`.
  - Stopping: `test_p_sweep_epochs` 300→75, 100→25, 80→20, 163→41 (D T-3), 53→14, 50→13; `test_s_sweep_truncated` (250.0, 1000.0) True, (249.99, 1000.0) False; `test_plateau_decision_epoch` (3,15,30)=45, (50,15,30)=80, (271,15,30)=301, (2,4,8)=12, (40,10,20)=60; `test_cap_s` [1200.0, 1100.0, 1300.0] → 1200.0, [1200.5, 1100.25, 1300.125] → 1200.2916666666667, two values or a NaN → ValueError; `test_compute_cap_stop_pins` (900.0, 9, 950.0) True, (899.0, 9, 950.0) False.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_plan.py tests/runner/test_runner_resolve.py tests/train/test_train_stopping.py -q`. Expected: FAIL on the new tests only.
- [ ] **Step 3:** Implement. The new regex group is optional and last, so every existing id parses unchanged; every new `_check` rule is gated on the new kinds; `rand.yaml` = `arm: {name: rand, mediators: false}` with a header comment like `jepa.yaml`'s.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS, including Task 1's manifest guard.
- [ ] **Step 5:** Commit `feat(runner): mb ids, cells.csv positions (RD-D5), two-layer config schema, required_derived, grid horizon helpers`.

### Task 3: Probe protocol generalization

**Digest:** A G-A6 (lockstep), G-A13, G-A14, T11, T13, T14.

**Files:** Modify `src/jepa_mu/eval/linear_probe.py` (`_as_tensors` :~108, `fit` :115–152, `ProbeResult` :167, `run_protocol` :205–238). Test: `tests/eval/test_eval_linear_probe.py`.

**Interfaces — Consumes:** `probe_rngs`, `_init_linear`, `correct`, `select_lr`, `_threads` (unchanged); `eval.protocol` constants.

**Interfaces — Produces:**
```python
HeadFactory = Callable[[int, int, torch.Generator], nn.Module]      # (in_dim, n_classes, init_gen) -> head
def linear_head(d: int, n_classes: int, gen: torch.Generator) -> LinearProbe   # today's construction + _init_linear
def fit_heads(make_head: HeadFactory, x: np.ndarray, y: np.ndarray, n_classes: int,
              lrs: Sequence[float], rngs: Callable[[], Rngs], *, device: torch.device = CPU,
              epochs: int = PROBE_EPOCHS, batch: int = PROBE_BATCH) -> dict[float, nn.Module]
    # one head per LR, each from a fresh rngs() (identical init, identical order: G10), stepped in
    # lockstep on shared batches in LR order; x is (n,d) or (n,T,d) float32; batches move to device
def fit(z_tr, y_tr, n_classes, lr, rngs, *, epochs=PROBE_EPOCHS, batch=PROBE_BATCH) -> LinearProbe  # unchanged
ProbeResult.val_correct: Mapping[float, tuple[int, ...]]; test_correct: tuple[int, ...] | None
def run_protocol(z, y, n_classes, key, *, use_test, probe_seeds=PROBE_SEEDS,
                 make_head: HeadFactory = linear_head, device=CPU, threads=None) -> ProbeResult
    # use_test=False never touches z["test"] (the key may be absent)
```
- [ ] **Step 1: Write the failing tests.**
  - `test_fit_golden_bitwise` (A T13):
    - Use fixed synthetic data: n = 3241, d = 192, C = 2, `default_rng(0)` float32, lr 1e-3, `probe_rngs(0, Arm.JEPA, 0, 0)`.
    - The sha256 of `canonical`-ordered `state_dict` tensor bytes must equal a hex that is **computed on the current code before Step 3** and pasted into the test.
    - Record the command used in the test docstring.
  - `test_total_steps` (A T11): `total_steps(n, 100, 1024)` gives 3241→400, 84843→8300, 900→100, 1075→200, 45000→4400.
  - `test_lockstep_equals_sequential`: `fit_heads` over the 3 LRs equals 3 separate `fit` calls bitwise on the CPU.
  - `test_sweep_probe_seeds` (A T14): `probe_seeds=(0,)` returns 1-tuples, with `test_correct` None. A `z` without a `"test"` key works.
  - `test_run_protocol_default_unchanged`: the 9-fit result on a small fixture equals the pre-refactor values. Pin them like the golden.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/eval/test_eval_linear_probe.py -q`. Expected: FAIL. The golden passes before the refactor; the new tests fail.
- [ ] **Step 3:** Implement. `fit` becomes `fit_heads(linear_head, …, [lr], lambda: rngs)[lr]`, with the same draw order: init first, then one permutation per epoch. Generalize `_as_tensors` to `ndim ∈ {2, 3}`.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS; the golden is unchanged.
- [ ] **Step 5:** Commit `refactor(eval): head-generic lockstep probe fits, probe_seeds and device in run_protocol`.

### Task 4: Extraction, eval split loader, feature cache

**Digest:** A G-A5, G-A9, G-A14, T15, T16.

**Files:**
- Modify: `src/jepa_mu/eval/features.py` (after `encode_pooled` :44–79); `src/jepa_mu/train/data.py` (after `load_train_data` :157).
- Create: `src/jepa_mu/eval/cache.py`.
- Test: `tests/eval/test_eval_features.py`, `tests/train/test_train_data.py`, `tests/eval/test_eval_cache.py`.

**Interfaces — Consumes:** Task 1 `EXTRACT_BATCH`; `eval.features.encode_pooled`, `encoder_sha256`; `train.data._split_tensors`, `load_train_data`; `utils.log.atomic_write_bytes`, `canonical_json`.

**Interfaces — Produces:**
```python
# features.py
def encode_tokens(encoder, values: torch.Tensor, *, device, batch_size: int = EXTRACT_BATCH
                  ) -> tuple[np.ndarray, np.ndarray]   # (pooled (n,d), tokens (n,T,d)) float32 from ONE forward
# data.py
@dataclass(frozen=True)
class EvalSplits:
    train: SplitTensors; val: SplitTensors; test: SplitTensors
    medprobe_idx: np.ndarray; n_classes: int; split_sha256: str
def load_eval_split(cfg: RunConfig, data_root: Path) -> EvalSplits    # train/val = the training loader's bytes
# cache.py
class StaleCache(RuntimeError): ...
def cache_dir(run_dir: Path, checkpoint: Literal["primary", "hfix"]) -> Path   # runs/{id}/features/{checkpoint}/
def write_cache(run_dir, checkpoint, arrays: Mapping[str, np.ndarray], meta: Mapping) -> Path
    # {train,val,test}.npy float32 C-order, *_y.npy int64 (np.save, no pickle); meta.json LAST
    # (canonical_json: run_id, checkpoint, weights file + sha256, encoder_sha256, layer, split sizes,
    #  split_sha256, per-array sha256, batch 512, device, eval commit, nonfinite counts, complete: true)
def cache_complete(run_dir, checkpoint, *, weights_sha256: str) -> bool
def load_cache(run_dir, checkpoint, *, weights_sha256: str, verify: bool = True) -> dict[str, np.ndarray]
def nonfinite_counts(arrays: Mapping[str, np.ndarray]) -> dict[str, int]
def gc_cache(run_dir: Path) -> list[Path]   # deletes features/*/*.npy only; keeps meta.json, audit.npz, audit.json
```
Tokens are never written to disk (G-A5).

- [ ] **Step 1: Write the failing tests.**
  - `test_encode_tokens_pooled_bitwise` (A T15): for tiny B1, B2 and B3 on the CPU, the pooled output equals `encode_pooled` bitwise, and the token shape is `(n, T, d)`.
  - `test_load_eval_split_same_bytes`: train and val equal `load_train_data`'s tensors bitwise on the fake-dataset fixture; test is disjoint from train and val.
  - `test_cache_incomplete_without_meta` (A T16).
  - `test_cache_stale_weights_refused` (A T16): a changed weights sha raises `StaleCache`.
  - `test_nonfinite_counts` (A T16, counting part).
  - `test_gc_keeps_meta_and_audit`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/eval/test_eval_features.py tests/train/test_train_data.py tests/eval/test_eval_cache.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. `encode_pooled` is untouched. `encode_tokens` shares its forward and pooling code, so the two cannot drift.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(eval): token extraction, eval split loader, sha-checked feature cache`.

### Task 5: `results.csv` I/O and expected rows

**Digest:** B G11–G15, C1, C2, R27; A §5 rows table, T12; C G-2, G-7; rulings X4, X5; plan R9, R15.

**Files:** Create `src/jepa_mu/analysis/results_io.py`. Test: `tests/analysis/test_analysis_results_io.py`.

**Interfaces — Consumes:** `utils.store.LockedCsv(path, columns, key, lock=None)` with `volatile=("timestamp_utc",)` and `DuplicateKeyError`; `runner.plan.parse_run_id`; `eval.linear_probe.select_lr`, imported inside `read_results` only, so the long-lived queue process (which calls `commit_staged`) never imports torch.

**Interfaces — Produces:**
```python
COLUMNS: tuple[str, ...]   # 05 §6.2's 32 in order (13b `checkpoint` after `layer`), then "probe_lr" (33rd)
DEDUPE_KEY = ("run_id", "endpoint", "probe_seed", "layer", "checkpoint", "metric", "probe_lr")
ENDPOINTS = ("linear", "knn10", "knn20", "knn200", "attentive", "retrieval")
METRICS = ("top1_acc", "val_top1_acc", "mrr")          # balanced_acc dropped (X5)
STATUSES = ("ok", "flagged_degenerate", "excluded_prereg")
STOPPED_BY = ("plateau","epoch_cap","compute_cap","hard_ceiling","diverged","max_steps","manual","")  # X4; "" = rand
NOTES = ("", "nonfinite_features", "hfix_diverged", "retrieval_flag")
ANY_LR = "*"
RESULTS_CSV = REPO_ROOT / "results/results.csv"; STAGED = "rows.csv"
def row_id(row: Mapping[str, str]) -> str                    # sha1-12 of "\x1f".join(row[k] for k in DEDUPE_KEY)
def validate_row(row: Mapping[str, str]) -> None
def stage_rows(run_dir: Path, rows: Sequence[Mapping[str, str]]) -> Path   # validated, atomic, one batch
def commit_staged(run_dir: Path, results_csv: Path = RESULTS_CSV) -> int   # ONE LockedCsv.append batch
def read_results(results_csv: Path = RESULTS_CSV) -> list[dict[str, str]]  # every status; read-time checks
def expected_rows(run_id: str, *, kind: str, hfix: bool, hfix_diverged: bool = False) -> frozenset[tuple[str, ...]]
def missing_rows(results: Sequence[Mapping[str, str]], expected: frozenset) -> frozenset
def hfix_diverged(cfg: RunConfig, summary: Mapping) -> bool
    # I2, RD-C2: cfg.horizon.hfix and summary["hfix_path"] is None (seed 0 diverged before OR after e_p)
```
**Pinned slots per probed checkpoint:** linear = 9 `val_top1_acc` (3 LRs × probe seeds 0–2; `n_test` holds n_val) + 3 `top1_acc` at `ANY_LR`; kNN = knn10/20/200, probe seed −1, `probe_lr=""`; retrieval = `mrr` + `top1_acc` for every P primary (final and anchor); attentive = 9 val + 3 test for the P seed-0 *grid* primary only. **Checkpoints:** hfix (P seed 0, final and anchor) = linear + kNN, or exactly R15's 6 slots when `hfix_diverged`; rand = primary only, linear + kNN; sweep, P1 and smoke runs = none.

**`validate_row`:** enums; `parse_run_id` and `cell_id == run.cell_id`; probe seed −1 ⇔ knn/retrieval; `probe_lr == ""` ⇔ knn, retrieval or `note=hfix_diverged`; `value == ""` only with `note ∈ {nonfinite_features (retrieval), hfix_diverged}`; `stopped_by == ""` ⇔ arm rand. **Read-time:** a test row's `probe_lr` equals `select_lr` of its val rows (rows noted `hfix_diverged` are exempt: they have no val rows and `probe_lr=""`); among `top1_acc` rows the key minus `probe_lr` is unique.

- [ ] **Step 1: Write the failing tests.**
  - `test_columns_and_key`: 33 columns, in 05's order, with `probe_lr` last.
  - `test_expected_rows_totals` (B T15), full grid run list: **4,884** in all; 198 per grid cell; 66 per anchor cell; 2,004 test-only; 4,290 after dropping jannis; 4,596 non-attentive (R9); by endpoint linear 3,552, knn10/knn20/knn200 296 each, retrieval 156, attentive 288; 296 checkpoints; all keys unique.
  - `test_rd_c2_hfix_diverged_slots`: exactly 6 slots, all with `probe_lr=""`.
  - `test_mrr_and_top1_both_append` (A T12): with `metric` in the key, both rows append. Under 05's 5-tuple key, the second raises `DuplicateKeyError`; this shows why the key changed.
  - **Review Focus 5** `test_reeval_idempotent_and_lr_collision`: re-committing the same staged rows with a new timestamp appends 0. A re-evaluation with a different chosen LR raises `DuplicateKeyError`, and the bytes of `results.csv` are unchanged.
  - `test_validate_row_rejects`: `balanced_acc`; a cell mismatch; a rand row with a non-empty `stopped_by`; `probe_lr=""` on a linear row without the note. `hard_ceiling` is accepted verbatim (X4).
  - `test_read_results_keeps_every_status`.
  - `test_missing_rows_any_lr`: `*` matches exactly one test row; two such rows raise.
  - `test_value_repr_round_trip`, and `test_read_results_hfix_diverged_exempt`.
  - `test_hfix_diverged_predicate`: an hfix config with `hfix_path` None → True; `"hfix.pt"` → False; a non-hfix config → False.
  - `test_commit_keeps_torch_out`: a `python -I` subprocess imports `results_io` and runs `commit_staged` on a fixture; `"torch" not in sys.modules`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_results_io.py -q`. Expected: FAIL (`ModuleNotFoundError`).
- [ ] **Step 3:** Implement. `results_io` is the only writer, and it wraps `LockedCsv`, adding no second lock path.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): results.csv schema (33 cols, 7-key), staged rows, expected_rows`.

### Task 6: Statistics primitives

**Digest:** B R10–R12, G1 (RD-B1), G2 (RD-B2), G3 (RD-B3), G10, G17; T1, T2, T4 (draws), T5, T8, T9, T13, T14.

**Files:** Create `src/jepa_mu/analysis/stats.py`. Test: `tests/analysis/test_analysis_stats.py`.

**Interfaces — Consumes:** Task 1 `analysis.frozen.B_MAIN` and `eval.protocol.ANALYSIS_NS` (where Task 1 defines it); scipy `stats.norm`, `stats.rankdata`.

**Interfaces — Produces:**
```python
def rank_avg(x: ArrayLike) -> np.ndarray
def spearman(x, y) -> float                # Pearson of average ranks; NaN, no warning, if either is constant
def pooled(rhos: Mapping[str, float], weights: Mapping[str, int]) -> float   # defined domains, renormalized
def pctl(x, q: float) -> float             # np.percentile(method="linear"); raises on NaN
def analysis_rng(aid: int, *extra: int) -> np.random.Generator   # default_rng(SeedSequence([20261118, 900, aid, *extra]))
@dataclass(frozen=True)
class CellRuns:
    acc_p: np.ndarray   # (n_P <= 3, 3): Arm P train seeds × probe seeds, test top-1 in points
    acc_s: np.ndarray   # (n_S <= 5, 3)
    @property
    def complete(self) -> bool             # shapes exactly (3, 3) and (5, 3)
def resample_cell(rng, cell: CellRuns) -> CellRuns
    # RD-B2/RD-B3: ip = integers(0,3,3); jp = integers(0,3,(3,3)); iS = integers(0,5,5); jS = integers(0,3,(5,3))
    # RD-B4: an incomplete cell raises BEFORE drawing, so it draws nothing in any replicate of any analysis (I14)
def hedges_j(df: int) -> float             # exp(lgamma(df/2) - lgamma((df-1)/2)) / sqrt(df/2)
def welch_df(var_p: float, n_p: int, var_s: float, n_s: int) -> float
def balanced_accuracy(pred, truth) -> float
def stratified_ba(rng, pred, truth, b: int) -> np.ndarray   # RD-B1: strata = TRUE classes; positives, then negatives
def ems_decomposition(d: np.ndarray, v_bar: float) -> dict  # d (n_B, n_D): MS_B, MS_D, MS_BC; components < 0 -> 0, reported
def spearman_brown(r_bar: float) -> float  # 2r/(1+r)
SPLITS: tuple[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]], ...]  # the 30 pinned 1P+3S | 2P+2S
def half_d(acc_p: np.ndarray, acc_s: np.ndarray) -> float   # s_pooled from sums of squares (1P half: sqrt(SS_S/2)), G10
def order_band(b: int, q: float) -> tuple[int, int]
    # floor(bq − z√(bq(1−q))), ceil(bq + z√(bq(1−q))), z = norm.ppf(0.975)  (RD-B2 report-only band)
```
- [ ] **Step 1: Write the failing tests.**
  - `test_spearman_ties` (B T1): μ = [1,2,2,3,4,4,4,5,6] and d = [0.1,0.5,0.3,0.2,0.9,0.4,0.8,0.7,0.6] give ρ = 0.681005224607 (within 1e-12), which is ≠ 0.6875.
  - `test_spearman_dataset_level` (B T2): c = [3.5]\*3 + [4.2]\*3 + [2.9]\*3 and d = [0.2,0.6,0.4,1.1,0.9,1.3,−0.1,0.3,0.0] give 0.895978670381. A constant input gives NaN with no warning (`pytest.warns(None)`-free check).
  - `test_rd_b2_resample_cell_order` (B T4), replicate 0 of `analysis_rng(1, 9)`:
    - ip [0,0,0];
    - jp [[2,2,1],[1,2,2],[0,0,0]];
    - iS [2,1,4,1,4];
    - jS [[2,1,0],[2,1,0],[1,2,2],[1,0,2],[0,2,1]];
    - also: `choice(n,n)` equals `integers(0,n,n)`, and a (3,3) draw equals three size-3 draws.
  - `test_rd_b3_two_stage`: `resample_cell` changes probe columns within resampled rows (nested), and never holds run means fixed.
  - `test_hedges_welch` (B T5): `hedges_j(6) == 0.8686266878274125` exactly (the approximation 0.8695652173913043 is not used). s_P 1.5 and s_S 1.0 give df 3.098712 and t₀.₉₇₅ 3.125855 (within 1e-6).
  - `test_rd_b1_true_class_strata` (B T8): predictions [0,0,1,1,0,0] with truths [1,0,1,1,0,1] give a 2.5% bound of 0.5 under every stream (P = 0.0625). The T9 rows give BA 0.8333 / 0.75 / 0.833 with true-class bound 0.5.
  - `test_float_thresholds_exact` (B T14):
    - for n = 9, all 2,878 permutations with Σd² = 60 give `spearman == 0.5` exactly;
    - all 6,688 permutations with Σd² = 120 (ρ = 0) give 0.0 (B checked a 3,000-permutation sample; enumerate all);
    - no case with n ≤ 9 whose exact BA is 3/4 computes below 0.75.
  - `test_disattenuation` (B T13):
    - `len(SPLITS) == 30`, and `SPLITS[0]` = A (P0; S0,S1,S2) | B (P1,P2; S3,S4);
    - `half_d([72.0], [69.0,70.4,68.2])` = 2.514474;
    - `spearman_brown(0.55)` = 0.709677;
    - 0.5/√0.709677 = 0.593526.
  - `test_order_band`: (10000, 0.025) → (219, 281); (10000, 0.10) → (941, 1059).
  - `test_degenerate_denominators` (B G10): s\* = 0 gives d\* = copysign(inf, Δ\*), or 0.0 when Δ\* = 0. `pctl` raises on NaN.
  - `test_incomplete_cell_draws_nothing` (I14): `resample_cell` on a (2, 3) P table raises, and `rng.bit_generator.state` is unchanged.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_stats.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Ties average; there is no 1 − 6Σd² shortcut anywhere. The `RD-B1`, `RD-B2` and `RD-B3` IDs go in comments at their functions.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): rank, bootstrap and variance primitives with pinned draw orders`.

### Task 7: P1 readers for G3

**Digest:** D G-6 (RD-D6), G-19, T-19; D §5 T1; plan R18.

**Files:**
- Modify: `src/jepa_mu/analysis/p1.py` (after `steady_state_epoch_s` :345, and fix the docstring note at :87–89).
- Create: `tests/fixtures/p1_runs.py`, by moving the run-dir builders out of `tests/analysis/test_analysis_p1.py:49–130`.
- Test: `tests/analysis/test_analysis_p1.py`.

**Interfaces — Consumes:** `analysis.p1` private readers (`_read_csv` :221); `events.jsonl` `attempt_start` records; `train.loop.TRAIN_LOG_COLUMNS`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class SPilot:
    slot: str; stopped_by: str; epochs_trained: int; best_epoch: int | None; censored: bool
    epoch_wall_s: tuple[float, ...]; gpu_s_epoch: tuple[float, ...]; wall_per_cuda: float  # Σepoch_wall_s / Σgpu_s_epoch
def s_pilot_summary(run_dir: Path) -> SPilot
    # censored iff stopped_by in {"epoch_cap", "hard_ceiling", "compute_cap", "diverged"} (G-19)
def late_window_epoch_s(run_dir: Path, lo: float = 2400.0, hi: float = 3600.0) -> float | None
    # RD-D6: per attempt (R18), qualifies iff that attempt's Σepoch_wall_s >= lo; the value = median epoch_wall_s of
    # its epochs wholly inside [lo, hi) of the attempt's own cumulative time; no further ÷D; None -> caller uses ÷D
def p1_complete(runs_root: Path, queues: Sequence[Path]) -> list[str]   # ids not done/gc; [] lets G3 run
```
- [ ] **Step 1: Write the failing tests.**
  - `test_rd_d6_late_window` (D T-19): epochs 1–20 at 120 s and 21–30 at 130 s (3,700 s in all) give a window of epochs 21–29 and a value of 130.0. The ÷D path for comparison gives 120/0.85 = 141.18.
  - `test_rd_d6_empty_window_none`: a 2,400 s run with no epoch wholly inside the window gives None.
  - `test_rd_d6_per_attempt`: two attempts of 1,500 s each give None (neither qualifies).
  - `test_s_pilot_censoring` (G-19): a diverged pilot is censored; a plateau pilot is not.
  - `test_p1_complete`: one running row → `[its id]`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_p1.py -q`. Expected: FAIL on the new tests.
- [ ] **Step 3:** Implement. Existing readers and the G2 verdict are unchanged; private readers raise on a missing column.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): S-pilot reader, A14 late window (RD-D6), P1 completeness`.

### Task 8: kNN and retrieval audit

**Digest:** A G-A2 (RD-A2), G-A4 (RD-A4), G-A9 (RD-A9), G-A10, G-A11, T1–T8; B R10 (analysis id 8).

**Files:** Create `src/jepa_mu/eval/knn.py`, `src/jepa_mu/eval/retrieval_audit.py`. Test: `tests/eval/test_eval_knn.py`, `tests/eval/test_eval_retrieval_audit.py`.

**Interfaces — Consumes:** Task 1 constants; Task 6 `analysis_rng`; `train.data.build_val_masks(spec, n, n_draws, seed_base, batch)`, `val_masks_digest`; `eval.features.encode_pooled`.

**Interfaces — Produces:**
```python
# knn.py
def knn_correct(z_tr, y_tr, z_te, y_te, n_classes: int, ks: Sequence[int] = KNN_KS) -> dict[int, int]
    # L2-normalize float32; cosine via float32 SGEMM in query chunks of KNN_CHUNK; neighbour order
    # np.lexsort((gallery_idx, -s)); weights np.exp(s/KNN_TAU) float32 summed in neighbour order;
    # argmax = first maximum (ties -> smallest class); one top-max(ks) pass serves every k
# retrieval_audit.py
@dataclass(frozen=True)
class AuditResult: mrr: float; top1: float; null_p999: float; flagged: bool; null_degenerate: bool; n: int
def audit_views(encoder, values: torch.Tensor, medprobe_idx: np.ndarray, mask_spec, *, device
                ) -> tuple[np.ndarray, np.ndarray]
    # RD-A4: n = len(medprobe_idx); build_val_masks(spec, n, n_draws=2, seed_base=1001): draws[0] -> view 1,
    # draws[1] -> view 2; batch j = encode_pooled(enc, values[idx[256j:256j+m]], batch_size=256,
    # visible_idx=draws[v][j].ctx) (RD-A9: mean over every returned position); L2-normalized float32
def audit_stats(v1: np.ndarray, v2: np.ndarray, cell_int: int, seed: int) -> AuditResult
    # RD-A2: 1-based ranks from lexsort((j, -s)) per row of the float32 cosine matrix; every MRR =
    # math.fsum(1.0/ranks)/n; null: rng = analysis_rng(8, cell_int, seed), 1,000 × rng.permutation(n);
    # flagged = mrr < np.percentile(null, 99.9, method="linear"); null_degenerate = null.max() == null.min()
```
- [ ] **Step 1: Write the failing tests.**
  - `test_knn_by_hand` (A T1): gallery unit vectors at 0°, 10°, 20°, 90°, 180°, classes [0,1,1,2,0]; query (1,0): similarities [1.0, 0.984808, 0.939693, 0.0, −1.0], k=1 → 0, k=2 → 0, k=3 → 1, k=5 → 1; query (0,1) → 2 at every k.
  - `test_knn_vote_tie` (A T2): gallery (1,1) and (1,−1), classes [1,0]; query (1,0) at k=2 → 0.
  - `test_knn_kth_tie` (A T3): gallery (1,0), (0,1) and (0,−1), classes [0,1,2]; query (1,0) at k=2 takes neighbours [0,1] and gives 0.
  - `test_audit_identity` (A T4): X = `default_rng(7).standard_normal((2048, 64))` and V1 = V2 = X, at `(cell_int, seed) = (0, 0)`. Expect MRR 1.0, top-1 1.0, p99.9 0.0064414, not flagged.
  - `test_rd_a2_exact_collapse` (A T5): V1 = V2 = ones((2048, 64)) → MRR 0.00400492127530162 (= H₂₀₄₈/2048), top-1 0.00048828125; p99.9 equals the MRR, so not flagged, for all 78 keys (cell 0–25 × seed 0–2); `null_degenerate` True (`fsum` gives 1 distinct null value; assert an `np.mean` null would give 3).
  - `test_audit_noise` (A T6): V2 = the next `standard_normal((2048,64))` from the same generator. Expect MRR 0.0033421, p99.9 0.0062092, **flagged**.
  - `test_audit_weak_signal` (A T7): V2 = X + 6·(the **third** `standard_normal((2048,64))` of `default_rng(7)`; X is the first, T6's noise the second). Expect MRR 0.0514480, top-1 0.0190430, p99.9 0.0062382, not flagged (the second draw would give MRR 0.0427907). These values were re-checked at float32 in planning.
  - `test_rd_a9_pooled_over_all_positions` (I11): a stub B2/B3-style encoder returns a known (n, T, d) tensor for every position whatever `visible_idx` says; each `audit_views` view equals that tensor's `mean(dim=1)` (then L2-normalized), not the mean over the visible positions.
  - `test_rd_a4_rd_a9_audit_masks` (A T8): one `n_draws=2` call equals two single calls (seed_base 1001, 1002) by `val_masks_digest`; per slug (n, batches, ctx, digest prefix): forda (2048, 8, 256×15, `b775172b1ac63b4e`); sc35 (2048, 8, 256×32, `806cf89bdc5cf081`); adult (2048, 8, 256×7, `e148c68fd9b8d78b`); cifar100 (2048, 8, 256×6–8, `d6f43ec58d209e45`); wafer (900, 4, last 132×9, `c31b5ce558599578`).
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/eval/test_eval_knn.py tests/eval/test_eval_retrieval_audit.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement, with the reading IDs in comments.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(eval): pinned kNN and the retrieval audit (RD-A2, RD-A4, RD-A9)`.

### Task 9: Budget categories, phase projection, ladder

**Digest:** D G-8 (RD-D8), G-13, T-17; C G-16; rulings X1, X7; plan R5, R10.

**Files:** Modify `src/jepa_mu/runner/budget.py` (`CATEGORIES` :47–61, `charge` :84). Test: `tests/runner/test_runner_budget.py`.

**Interfaces — Consumes:** `budget.spent_h(path, prefix)`, `thermal_discount`, `tabular_time_cap` (unchanged). Data contracts read from fixtures, no code dependency: the `eval/gpu_stage.json` key `wall_s` (R5; written by Task 27) and the `cells.csv` columns `planned_gpu_h_P/S` (D G-20; written by Task 23).

**Interfaces — Produces:**
```python
CATEGORIES = CATEGORIES | frozenset({"row4/ts-p", "row5/ts-s", "row6/au-p", "row7/au-s", "row8/sc-p", "row9/sc-s",
    "row10/tab-p", "row11/tab-s", "row12/anchor", "row13/eval", "reserve/tuning"})   # a frozenset (budget.py:47); 05:1086–1087
UNCHARGED = "uncharged"                       # a queue marker; charge() refuses it
def category_for(kind: str, arm: str, domain: str, dataset: str) -> str
    # sweep -> reserve/tuning; final jepa/sup -> row4..row11 (audio: audiomnist row6/7, sc35* row8/9);
    # anchor -> row12/anchor; rand -> row13/eval
@dataclass(frozen=True)
class Projection:
    spent: float; remaining: Mapping[str, float]; total: float
    ratios: Mapping[str, float]                 # keys "P", "S", "eval", "P_s0", "P_s12"
def project(spent: float, remaining: Mapping[str, float], ratios: Mapping[str, float]) -> float
def phase_projection(budget_csv: Path, cells_csv: Path, queues: Sequence[Path], runs_root: Path, *,
                     smoke_h: float) -> Projection
    # RD-D8 (D G-8): one ratio per arm = Σ measured wall_s ÷ Σ planned over COMPLETED grid finals only; sweeps are
    # projected with their arm's ratio; eval (rand rows + every gpu_stage.json wall_s, moved to row 13, R5) has its own;
    # planned = cells.csv planned_gpu_h_P/S per remaining final + the remaining sweeps + the remaining phase smokes
    # (`smoke_h`, G-18). "P_s0" / "P_s12" are the P ratio over seed-0 / seeds-1–2 finals
def ladder_savings(proj: Projection, remaining_planned: Mapping[int, float], remaining_s0_p: float) -> tuple[float, ...]
    # item 3 = remaining_s0_p × (ratios["P_s0"] − ratios["P_s12"]) (D G-8); every other item = the remaining planned
    # GPU-h of the runs it removes × that arm's ratio
@dataclass(frozen=True)
class LadderPlan: items: tuple[int, ...]; after: float; action: Literal["none","propose","finish_disclose","stop_user_rules"]
def ladder_plan(total: float, savings: Sequence[float]) -> LadderPlan
    # RD-D8: <= 240 -> none; else the shortest prefix reaching <= 240 -> propose; full ladder still
    # > 240: <= 300 -> finish_disclose, > 300 -> stop_user_rules
```
`phase_projection` sources (controller ruling): completed iff budget.csv has an `outcome == done` row; measured = Σ `wall_s` over all that run's charged rows / 3600; remaining = queue rows without a done row; `read_queue` is imported lazily (queue.py imports budget).
Per rulings R-T9a–e (superseding the signatures above): `Projection` gains `remaining_s0_p: float` and `ladder_basis: Mapping[int, float]` (computed inside `phase_projection`); `ladder_savings(proj)` takes only `proj`; and `phase_projection` reads cells.csv's `planned_sweep_point_h_P`, `planned_sweep_point_h_S`, `planned_eval_ckpt_h` and `planned_att_h` (05:1151–1153: G3's own (ii) figures).
- [ ] **Step 1: Write the failing tests.**
  - `test_categories_extended_p1_unchanged`: the P1 categories are unchanged, and every new one is present.
  - `test_charge_refuses_uncharged`.
  - `test_category_for_table`: one case per kind and domain, including sc35b → row8/9.
  - `test_rd_d8_ladder` (D T-17): remaining P 60 h at ratio 0.9 and S 40 h at 1.2, with savings [13.5, 2.5, 4.0, 0].
    - spent 100 → 202.0, none;
    - spent 143 → 245.0, then propose (1,) → 231.5;
    - spent 173 → 275.0, and after the ladder 255.0 → finish_disclose;
    - spent 230 → 332.0, and 312.0 → stop_user_rules.
  - `test_gpu_stage_seconds_move_to_row13`: synthetic run dirs with `eval/gpu_stage.json`.
  - `test_rd_d8_ratios_completed_finals_only`: done P finals measured 12.0 h against 10.0 h planned give ratio_P 1.2; a running final and a done sweep do not enter the ratio; a remaining 2.0 h sweep projects at 2.4 h; `smoke_h` 1.5 is added unscaled; rand rows plus stage seconds form the eval ratio.
  - `test_rd_d8_item3_saving`: remaining seed-0 P planned 12.0 h, P_s0 1.3, P_s12 1.0 → 3.6 h.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_budget.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. `thermal_discount` and `tabular_time_cap` are untouched.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): grid budget categories, phase-gate projection and ladder (RD-D8)`.

### Task 10: Attentive probe

**Digest:** A G-A6, G-A7 (RD-A7), T9, T10; A §1 item 6.

**Files:** Create `src/jepa_mu/eval/attentive.py`. Test: `tests/eval/test_eval_attentive.py`.

**Interfaces — Consumes:** Task 3's `HeadFactory`, `fit_heads`, `run_protocol(make_head=…)`, and `_init_linear`.

**Interfaces — Produces:**
```python
class AttentiveProbe(nn.Module):           # RD-A7
    # ln = LayerNorm(d, eps=1e-5, affine) on tokens (keys AND values); queries = Parameter(4, d), not normalized;
    # mha = nn.MultiheadAttention(d, 4, bias=True, batch_first=True) used for its PARAMETERS only;
    # bn = BatchNorm1d(4d, affine=False, momentum=BN_MOMENTUM); head = Linear(4d, C); no MLP, no residual
    def forward(self, tokens: torch.Tensor) -> torch.Tensor
        # folded (G-A6): u_{q,h} = W_{k,h}ᵀ(W_{q,h} q + b_{q,h})/√d_h; a = softmax_t(LN(x)_t · u);
        # out = (Σ_t a LN(x)_t) W_{v,h}ᵀ + b_{v,h}; out_proj; flatten (B, 4d); bn; head. fp32, no fused SDPA
    @property
    def n_params(self) -> int              # 4d + 2d + (4d² + 4d) + (4dC + C), b_k included
def attentive_head(d: int, n_classes: int, gen: torch.Generator) -> AttentiveProbe
    # init in THIS order from gen on the CPU: queries normal_(0, 0.02); mha.in_proj_weight xavier_uniform_;
    # mha.out_proj.weight kaiming_uniform_(a=√5); head via _init_linear; biases 0; LN weight 1, bias 0
```
- [ ] **Step 1: Write the failing tests.**
  - `test_attentive_param_counts` (A T9), as (d, C) → attentive / linear: (192,2) 150,914 / 386; (128,35) 84,771 / 4,515; (256,35) 300,579 / 8,995; (256,100) 367,204 / 25,700; (192,10) 157,066 / 1,930.
  - `test_folded_matches_reference` (A T10): a reference `nn.MultiheadAttention` forward lives in the test file. With float32 on the CPU, d=64, H=4, Q=4, T=31, B=5 and random biases, the forward and every gradient agree within 1e-5. The b_k gradient is ≤ 1e-6.
  - `test_rd_a7_init_order`: re-drawing in the pinned order from a fresh generator reproduces every parameter bitwise. Swapping two draws changes them.
  - `test_attentive_through_run_protocol`: tiny tokens on the CPU; the default `probe_seeds` gives 9 fits (3 LRs × 3 seeds), and `probe_seeds=(0,)` gives 3 fits and 1-tuples.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/eval/test_eval_attentive.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(eval): folded attentive probe with pinned internals (RD-A7)`.

### Task 11: Per-cell benefit

**Digest:** B R4–R8, R29, G4 (RD-B4 label), G5 (RD-B5), G9 (kNN d and ρ, the attentive delta), G10, T4, T6; C G-2 (RD-C2 Δ_fix); A §1 item 6, G-A3 (RD-A3, analysis side).

**Files:** Create `src/jepa_mu/analysis/benefit.py`. Test: `tests/analysis/test_analysis_benefit.py`.

**Interfaces — Consumes:** Task 5 `read_results`; Task 6 `CellRuns`, `resample_cell`, `cohen_d` (G10's degenerate-d rule: never re-implement it), `hedges_j`, `welch_df`, `pctl`, `analysis_rng`; Task 1 `load_predictions`, `B_MAIN`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class CellBenefit:
    cell_id: str; complete: bool; label: Literal["ok", "incomplete", "unresolvable"]
    delta: float; s_p: float; s_s: float; s_pooled: float; d: float; jd: float
    delta_ci: tuple[float, float]; d_ci: tuple[float, float]
    delta_se: float; delta_df: float; delta_hybrid: tuple[float, float]; resolvable: bool
    var_d_boot: float; var_delta_boot: float; v_bar: float      # RD-B5: v_bar = var_delta_boot / s_pooled²
    flagged_k: int                                               # RD-A3: P runs flagged, 0..3
    delta_fix: float | None                                      # RD-C2
    knn_d: Mapping[int, float]                                   # G9: point estimates only
@dataclass(frozen=True)
class CellInput:
    cell_id: str; domain: str; dataset: str; backbone: str; position: int
    mu: float; runs: CellRuns | None; benefit: CellBenefit; row: Mapping[str, str]   # predictions row
def cell_runs(results, cell_id: str, *, endpoint: str = "linear", checkpoint: str = "primary") -> CellRuns | None
def cell_benefit(runs: CellRuns, cell_position: int, *, b: int = B_MAIN) -> CellBenefit   # analysis_rng(1, position)
    # RD-B4: an incomplete cell gets its partial Δ and d, CIs and variances NaN, and draws nothing (I14)
@dataclass(frozen=True)
class AttentiveDelta: domain: str; delta: float; n_cells: int; n_params: Mapping[str, int]
def attentive_delta(results, sidecars: Mapping[str, Mapping]) -> dict[str, AttentiveDelta]
    # B G9, pr:1755–1761: per domain, the mean over its grid cells of (attentive − linear) test top-1 at the P seed-0
    # primary, each the mean over probe seeds 0–2; n_params from the eval sidecars; a point estimate, no draws
def knn_rho(inputs: Sequence["CellInput"]) -> dict[tuple[str, int], float]
    # B G9: per domain and k in (10, 20, 200), the Spearman of knn d_k against linear d; point estimates, no draws
def delta_fix(results, cell_id: str) -> float | None   # P seed-0 hfix acc − mean of the 5 S primaries; None if hfix_diverged
def cell_inputs(results, cells_csv_rows, predictions) -> list[CellInput]
def benefit_table(inputs) -> list[dict]; def grid_table(results) -> list[dict]   # derived exports (C9)
```
- [ ] **Step 1: Write the failing tests.**
  - `test_cell_benefit_t4` (B T4): at position 9 with key `[20261118,900,1,9]`, accP = [[71.20,71.45,71.05],[72.80,72.60,72.95],[70.10,70.35,70.00]] and accS = [[69.00,69.30,68.90],[70.40,70.10,70.55],[68.20,68.45,68.05],[69.90,70.05,69.70],[67.60,67.80,67.55]] give:
    - Δ 2.352222, s_P 1.323540, s_S 1.119238, s_pooled 1.191239, d 1.974602, J·d 1.715192;
    - Δ CI [0.887750, 3.850083] and d CI [1.038254, 5.114234];
    - Var\*(mean_P) 0.396869, Var\*(mean_S) 0.198635 (both **ddof=1**; ddof=0 would give SE 0.918429 and miss the tolerance), SE 0.918475, df 3.740172, t 2.854192;
    - hybrid [−0.269282, 4.973726], so **not resolvable**. All within 1e-6.
  - `test_rd_b5_both_variances` (B T4, G5): `var_d_boot` 1.396607 and `var_delta_boot / s²` 0.416505.
  - `test_hybrid_edges` (B T6): a bound exactly at 0 is not resolvable; SE = 0 gives label `unresolvable`.
  - `test_rd_b4_incomplete_label`: `CellRuns` with a (2, 3) P table gives a partial Δ and d, labelled `incomplete`, `complete` False, NaN CIs, and `analysis_rng` is never called.
  - `test_attentive_delta`: two TS cells, attentive [80, 81, 79] vs linear [78, 78, 78] and attentive [70, 70, 70] vs linear [71, 71, 71], give a TS delta of (2.0 − 1.0)/2 = 0.5 with `n_cells` 2 and the sidecars' `n_params`.
  - `test_knn_rho_no_draws`: d_k equal to linear d gives ρ = 1.0 per domain and k; `analysis_rng` is not called.
  - `test_rd_c2_delta_fix_missing`: rows noted `hfix_diverged` give None.
  - `test_rd_a3_cell_flag_k_of_3`: one flagged P run gives `flagged_k == 1`, and the cell stays in every statistic (04:972).
  - `test_knn_d_draws_nothing` (G9): `analysis_rng` is not called (monkeypatched counter).
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_benefit.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Δ is in points (×100 of the stored fraction). No seed is ever dropped.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): per-cell benefit, hybrid interval, Δ_fix, attentive and kNN context (RD-B4, RD-B5)`.

### Task 12: Grid horizons in the loop: sweep, hfix, outcome fields

**Digest:** C G-2 (RD-C2), G-3, G-6, G-7, G-8, G-11 (lr None), §6 items 2, 6–9; A G-A14; plan R3, R8.

**Files:**
- Modify: `src/jepa_mu/train/loop.py` (`RunOutcome` :241–260, the `NotImplementedError` :397–398, stopper :416–420, `_epoch` :617–697, `_stop_reason` :699–714, `_stop` :808–864); `train/jepa.py` (:199–202, `JepaArm` lr check); `train/supervised.py` (lr check; `sup_summary_fields` :305 gains `cap_residual_s`); `mediators/snapshots.py` (`ROLES` :52).
- Test: `tests/train/test_train_{resume,jepa,supervised}.py`, `tests/mediators/test_mediators_snapshots.py`.

**Interfaces — Consumes:** Task 2 `p_sweep_epochs`, `s_sweep_truncated`, `plateau_decision_epoch`, `SWEEP_LRS`; `train.optim.lr_at`, `warmup_epochs`; `train.checkpoint.write_weights` :386.

**Interfaces — Produces:**
```python
RunOutcome += (plateau_epoch: int | None = None, primary_stopped_by: StopReason | None = None,
               primary_gpu_s: float | None = None, hfix_path: Path | None = None)   # defaulted: no caller breaks
ROLES = ("init", "quarter", "every5", "primary", "final", "hfix")
HFIX_FILE = "hfix.pt"                       # same format as primary.pt
sup_summary_fields(...)["cap_residual_s"]   # gpu_s − compute_cap_gpu_s when a cap is set, else None
```
**Pinned behaviour.**
- **Sweep (`kind == "sweep"`):**
  - The stop reason is computed *before* validation, and the run validates only when the reason is not None. Every other epoch logs `val_metric` as empty, and an empty value is never treated as divergence.
  - `stopper.update` is never called, so `primary.pt` holds the truncation weights.
  - P stops as `epoch_cap` at `max_epochs = p_sweep_epochs(cap)`, on the full-cap schedule.
  - S stops as `compute_cap` at `s_sweep_truncated(gpu_s, cfg.compute_cap_gpu_s)` (R3); the ceiling `3·cap_P` still applies.
- **hfix (`horizon.hfix`):**
  - When the plateau fires at e_p = `plateau_decision_epoch(best_epoch, W_ep, p)`: a forced checkpoint `["plateau"]` (state `plateau_fired=True`, `stop_epoch=None` = "continuing"), role `final` at step e_p·spe (a copy if a cadence record exists there), and the stopper is frozen. The run continues to the cap, validating every epoch.
  - At the cap: `hfix.pt` = cap weights (role `hfix` at cap·spe); `primary.pt` = e\* weights (role `primary` at e\*·spe); `stopped_by=epoch_cap`, `primary_stopped_by=plateau`, `plateau_epoch=e_p`, `primary_gpu_s` = `gpu_s_cum` of log row e_p.
  - RD-C2: a divergence after e_p, or before it (the run never continues), leaves no `hfix.pt` (`hfix_path` None, `stopped_by=diverged`), primary unaffected. Plateau never fires → `primary_stopped_by=epoch_cap`; e_p = cap → both set at that epoch. `hfix_path` is the absolute path here; Task 21 writes it relative (`"hfix.pt"`, C G-7).
- **Non-hfix runs:** `primary_stopped_by = stopped_by`, `primary_gpu_s = gpu_s`, `plateau_epoch = epochs_trained` iff `stopped_by == "plateau"` (else None), `hfix_path = None`.
- `JepaArm` and `SupArm` raise `ConfigError("lr is null: the derived layer was not merged")` when `cfg.lr is None`.

- [ ] **Step 1: Write the failing tests.**
  - `test_sweep_full_cap_schedule` (C §6 item 2): `lr_at(899, 1e-3, 12, 300) == 0.0008959036724044783`, and `lr_at(3600, b, 12, 300) == b/100` for b in the grid.
  - `test_p_sweep_validates_once` (C §6 item 8): cap 50 gives `max_epochs` 13 and `schedule_epochs` 50, a single `validate` call (epoch 13), `stopped_by` `epoch_cap`, `best_epoch` None, `primary.pt` = the epoch-13 weights, and `val_metric` empty in rows 1–12.
  - `test_s_sweep_truncation` (C §6 item 9; meter faked in-process at 30.0 GPU-s/epoch): cap_S 1000 → the sweep stops at epoch 9 (270) as `compute_cap`, validating once; cap_S 960 → epoch 8 (240); the final at cap 1000 → epoch 33 (990), `cap_residual_s` −10.0.
  - `test_s_stopper_strictness` (C §6 item 6): with mode max, p 8 and W_ep 3, the values 0.5, 0.5005, 0.5006 give improved, not, improved; `best_epoch` is 3.
  - `test_hfix_roles_and_files` (C §6 item 7; fake arm, spe 4, cap 50, val 1 − 0.1e for e ≤ 5 then 0.5): forced checkpoint `["plateau"]` at 13 with `plateau_fired` True, `stop_epoch` None; 50 log rows, `best_epoch` 5 in every row ≥ 5, `improved` False after 13 even when the scripted value improves to 0.1 at epoch 20; `stopped_by` epoch_cap, `primary_stopped_by` plateau, `plateau_epoch` 13, `primary_gpu_s` = row 13's `gpu_s_cum`; `primary.pt` = epoch-5 weights, `hfix.pt` = epoch-50 weights; roles `final`@52, `primary`@20, `hfix`@200.
  - `test_rd_c2_hfix_divergence` (C §6 item 7): divergence at 20 (after e_p 13) gives `stopped_by` diverged, `primary.pt` = the epoch-5 weights, no `hfix.pt`, and `hfix_path` None; divergence at 10 (before e_p) gives the same three, with `plateau_epoch` None and no `["plateau"]` checkpoint.
  - **Review Focus 2** `test_hfix_resume_equivalence_two_processes` (slow; `python -I` children, fresh hash seeds): kill A between row 13 and its checkpoint (a kill hook on the checkpoint write), kill B at epoch 30. After each, `primary.pt`, `hfix.pt`, the non-timing `train_log.csv` columns, the `mediators.jsonl` numerics and the summary (repr) equal an uninterrupted run's bitwise.
  - `test_outcome_fields_non_hfix`, and `test_sup_plateau_epoch_matches_outcome` (R8).
  - `test_lr_none_refused`, for both arms.
  - `test_role_hfix_snapshot`: `trajectory_summary` accepts the `hfix` role.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/train tests/mediators/test_mediators_snapshots.py -q`. Expected: FAIL on the new tests; every existing test passes.
- [ ] **Step 3:** Implement. There is no checkpoint schema change: the `_SUBKEYS` sets stay exact (C G-6). P1 kinds take the existing paths unchanged.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(train): sweep mode, seed-0 continuation to H_fix, primary/hfix outcome fields`.

### Task 13: Confirmatory H1 and H2

**Digest:** B R13–R20, G1–G4 (call sites of RD-B1–B4), G17, T3, T7, T10, T17; B §1 R15.

**Files:** Create `src/jepa_mu/analysis/confirm.py`. Test: `tests/analysis/test_analysis_confirm.py`.

**Interfaces — Consumes:** Task 11 `CellInput`, `CellBenefit`; Task 6 `spearman`, `pooled`, `resample_cell`, `stratified_ba`, `order_band`, `analysis_rng`; Task 1 thresholds.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class H1Result:
    rho_dom: Mapping[str, float]; rho_pooled: float; ci: tuple[float, float]
    verdict: Literal["pass", "falsified", "not_supported"]
    undefined: tuple[str, ...]; dropped_replicates: int; incomplete: tuple[str, ...]
    band: tuple[int, int]; mc_fragile: bool                  # RD-B2 order_band at 2.5%, report only
def h1(cells: Sequence[CellInput], *, b: int = B_MAIN) -> H1Result
    # analysis_rng(2); replicates outermost; per replicate, domains in DOMAIN_ORDER: pick = integers(0,n_ds,n_ds)
    # over datasets in byte order; per copy in pick order, resample_cell on its cells b1,b2,b3 (RD-B2, RD-B3);
    # incomplete cells dropped and never resampled, so they consume no draws; weights count the cells used (RD-B4);
    # undefined domain: dropped + renormalized
def h1_leverage(cells) -> Mapping[str, tuple[float, float]]    # leave-one-dataset-out min/max; draws nothing
@dataclass(frozen=True)
class H2Result:
    ba: Mapping[str, float]; ci: Mapping[str, tuple[float, float]]; scored: tuple[str, ...]
    excluded: Mapping[str, str]; n_resolvable: int
    verdict: Literal["underpowered", "falsified", "pass", "not_supported"]
def h2(cells, *, b: int = B_MAIN) -> H2Result
    # predictions from row["h2_predicted_positive"] as filed; analysis_rng(3); every domain whose BA is defined
    # draws (scored or not): positives integers(0,n,n) then negatives, each in cell_id order (RD-B1 strata, RD-B2)
```
**H1 verdict:** pass iff ρ_dom ≥ 0.5 in ≥ 2 of 3 domains AND the pooled lower bound > 0; falsified iff the lower bound ≤ 0 OR ρ_dom ≤ 0 in ≥ 2 domains; else not supported. **H2 verdict, in order:** underpowered (< 12 resolvable cells, or < 2 domains scored) → falsified (CI lower bound ≤ 0.5 in ≥ 2 scored domains) → pass (every scored domain BA ≥ 0.75) → not supported. Edge rule: a domain whose resolvable cells are all one true sign is excluded; the one-sided exclusion and "one predicted class → 0.5, CI {0.5}" follow pr:972–985; an excluded domain's resolvable cells still count toward the 12.

- [ ] **Step 1: Write the failing tests.**
  - `test_rd_b4_h1_incomplete_dropped` (B T10): μ ranks 1–9 and d ranks [1,3,7,5,6,2,8,4,9]. With the 9th cell incomplete, ρ_TS = 0.380952; a hand check shows that keeping it would give 0.566667. The cell is reported as incomplete.
  - `test_h1_leverage_audio` (B T7): every value is in {−1, −0.5, 0.5, 1}.
  - `test_h1_verdicts`: synthetic grids give pass, falsified and not supported. An undefined domain is renormalized (G17), and with no defined domain the verdict is not supported.
  - `test_rd_b2_h1_draw_order`: replicate 0's index arrays on a 3-domain synthetic grid equal a hand-sequenced consumption of `analysis_rng(2)`; adding an incomplete cell leaves every other cell's draws unchanged (I14).
  - `test_h2_t3` (B T3), on a **TS-only input** (other domains interleave per replicate and change TS's stream): TS, with `elecdev__b3` unresolvable at (−0.5, 2.2). TP = 3, TN = 3, so BA = 0.75; the exact P\*(BA\* ≤ 0.5) = 0.11382. The CI at `analysis_rng(3)` is [0.375, 1.0]. The domain counts toward falsification AND meets BA ≥ 0.75.
  - `test_rd_b2_h2_unscored_domain_draws` (I11, id 3): a domain with BA defined but unscored still consumes its draws, so removing it from scoring leaves the next domain's replicate-0 indices unchanged, while removing it from the input changes them.
  - `test_h2_one_sided_exclusion_never_fires` (B T17): dropping adult leaves [F,F,F,F,T,T]; helena, [T,T,T,F,T,T]; jannis, [T,T,T,F,F,F]. None is excluded.
  - `test_h2_verdict_order`: one synthetic case per rung.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_confirm.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Use one `pooled()` for both the point estimate and the replicates.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): H1 and H2 with pinned nesting, strata and incomplete-cell rule (RD-B1–B4)`.

### Task 14: Secondary hypotheses H3 and H4, anchor OK

**Digest:** B R21, R22, G4 (H3 side), G5–G7 (RD-B5–B7), G10, T12, T18; pr §8.

**Files:** Create `src/jepa_mu/analysis/secondary.py`. Test: `tests/analysis/test_analysis_secondary.py`.

**Interfaces — Consumes:** Task 11 `CellInput`; Task 6 `ems_decomposition`, `h3_components` (Task 6 owns it; Task 14 consumes, never re-implements), `resample_cell`, `resample_cell_draw`/`CellDraw` (the shared `ip` for H4's slope and d, RD-B2), `spearman`, `pooled`, `pctl`, `analysis_rng`; Task 1 `T_B`, thresholds.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class H3Result:
    components: Mapping[str, float]; zeroed: tuple[str, ...]; share: float; share_ci: tuple[float, float]
    order_match: Mapping[str, bool]; incomplete: tuple[str, ...]
    verdict: Literal["pass", "falsified", "not_estimable", "not_supported"]
@dataclass(frozen=True)
class H4Result:
    l1: Mapping[str, Literal["holds", "fails", "indeterminate"]]; l1_rho: Mapping[str, float]
    l1_ci: Mapping[str, tuple[float, float]]; mediation: Mapping[str, Literal["holds", "fails", "uninformative"]]
    undefined_replicates: int; verdict: Literal["pass", "scoping_null", "mechanism_null", "not_supported"]
@dataclass(frozen=True)
class AnchorResult: ci: Mapping[str, tuple[float, float]]; ok: bool
# h3_components is provided by Task 6 (analysis/stats.py); Task 14 builds the unbalanced-grid mean squares (RD-B4) and calls it.
# Replicates with ±inf d* or a constant split-half vector raise in Task 6's primitives: Task 14/29 count and discard them.
def h3_components(ms_b: float, ms_d: float, ms_bc: float, v_bar: float, coef_b: float, coef_d: float) -> dict  # Task 6; widened by R-T14b (Henderson III coefficients; ems_decomposition passes n_D, n_B)
def h3(cells, *, h1_pass: bool, b: int = B_H3) -> H3Result
    # analysis_rng(4); no dataset draw; resample_cell on every complete grid cell, domain then cell_id order (RD-B2);
    # RD-B4: MS values computed without incomplete cells, which are listed in `incomplete` and disclosed;
    # v̄ held at its full-data value (RD-B5); (b): descending T_B vs α̂_b per domain, a float tie = mismatch;
    # RD-B6: pass iff (a) passes AND (b) matches in >= 2 of 3; falsified iff σ²_BC > σ²_B + σ²_D OR
    # (>= 2 mismatch AND h1_pass); not estimable iff all components <= 0 and (b) does not falsify; else not supported
def h4(cells, slopes: Mapping[str, Sequence[float]], *, b: int = B_MAIN) -> H4Result
    # analysis_rng(5); slope and d share ip; L1 fails iff ρ < 0.4 or lower bound <= 0 (checked first), holds iff
    # ρ >= 0.7; mediation |ρ(traj,d)| >= |ρ(μ,d)| − 0.1, uninformative iff |ρ(μ,d)| < 0.1 (counts as holding);
    # RD-B7: pass iff L1 holds in all 3 AND mediation holds/uninformative in every domain; L1 fails -> scoping null;
    # L1 holds & L2 fails -> mechanism null; undefined replicates excluded and counted
def anchor_ok(slopes_by_cell: Mapping[str, Sequence[float]], positions: Mapping[str, int]) -> AnchorResult
    # analysis_rng(9, position); integers(0,3,3); OK iff both anchor cells' CI > 0
```
- [ ] **Step 1: Write the failing tests.**
  - `test_rd_b5_b6_h3_t18` (B T18), at MS_B 0.447819, MS_D 1.106164, MS_BC 1.490517, n_b 3, n_d 8: v̄ 3.089428 gives every component ≤ 0, so **not estimable**; v̄ 0.359567 gives σ²_BC 1.13095, so **falsified**. The full-pipeline grid is in `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/phase3-prep/B/s5_h3.py` (session tmpfs); port it into the test if present, otherwise pin the components only.
  - `test_rd_b6_verdict_table`: one case per clause, including a (b) mismatch in 2 domains that falsifies only when `h1_pass`.
  - `test_rd_b4_h3_without_incomplete`: one incomplete cell is excluded from the MS values and listed in `incomplete`; it draws nothing.
  - `test_anchor_ok_t12` (B T12): slopes [0.8, 1.3, 2.1] at `analysis_rng(9, 6)` give a CI of [0.8000000000000002, 2.1] within 1e-12 (lower bound = the minimum slope).
  - `test_rd_b7_h4_outcomes`: synthetic domains for a scoping null, a mechanism null, pass, and an uninformative domain counted as holding.
  - `test_rd_b2_h4_shared_ip` (I11, id 5): in replicate 0 the slope and d of each cell are recomputed from the same `ip` draw, equal to a hand-sequenced consumption of `analysis_rng(5)`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_secondary.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement, with the reading IDs in comments.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): H3, H4 and anchor OK (RD-B5–B7)`.

### Task 29: H5, the global gate, `frac_unstable_eq`

Split from Task 14 (R14); placed here for reading order.

**Digest:** B R23–R25, G4 (H5 side), G8 (RD-B8), T13; pr §8 (H5 paired drop, C4/C5 order).

**Files:** Create `src/jepa_mu/analysis/robustness.py`. Test: `tests/analysis/test_analysis_robustness.py`.

**Interfaces — Consumes:** Task 11 `CellInput`; Task 6 `resample_cell`, `resample_cell_draw`/`CellDraw` (the shared `ip` for H5's slope, C6 and d, RD-B2), `spearman`, `pooled`, `spearman_brown`, `SPLITS`, `half_d`, `pctl`, `analysis_rng`; Task 1 thresholds; the predictions control columns.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class H5Result:
    delta_rho: Mapping[str, float]; bound: Mapping[str, float]; dropped: Mapping[str, tuple[str, ...]]
    discarded_replicates: int; verdict: Literal["pass", "falsified", "not_supported"]   # B R23
@dataclass(frozen=True)
class GlobalGate: rho_global: float; passed: bool; r_hat: float | None; rho_dis: float | None; flagged: bool
    # r_hat None = not estimable (R̂ <= 0); flagged = |ρ_dis| > 1, reported as is
@dataclass(frozen=True)
class FracEq: rho: Mapping[str, float]; pooled: float; ci: Mapping[str, tuple[float, float]]   # no verdict field
def h5(cells, controls: Mapping[str, Mapping[str, float]], c6: Mapping[str, Sequence[float]], *, b=B_MAIN) -> H5Result
    # analysis_rng(6); paired bootstrap on the same datasets and seeds; Δρ_c = ρ(μ) − |ρ(c)|; one-sided bound =
    # 10th percentile; falsified iff any bound <= 0; pass iff every Δρ̂ >= 0.10 and bound > 0; undefined domain
    # dropped for both μ and c (paired), weights renormalized; a replicate with no defined domain is discarded and
    # counted; C3 via c3_mst_slope; C6 recomputed per replicate from the same ip; incomplete cells draw nothing (RD-B4)
def global_gate(cells) -> GlobalGate   # ρ_global >= 0.7; ρ/√R̂ over SPLITS
def frac_eq(cells, *, b: int = B_MAIN) -> FracEq   # RD-B8: per-domain + pooled 9/6/9 Spearman, CI from analysis_rng(7), no threshold
```
- [ ] **Step 1: Write the failing tests.**
  - `test_h5_paired_drop_c4_audio`: with C4 constant in audio, the pooled value is (9ρ_TS + 9ρ_TAB)/18, and μ's comparisons with the other controls keep audio.
  - `test_h5_discarded_replicates_counted`: audio's C1–C3 take 2 distinct values, so a replicate that draws one dataset twice drops audio.
  - `test_h5_verdicts`: one synthetic case each for pass, falsified and not supported.
  - `test_rd_b2_h5_shared_ip` (I11, id 6): C6 and d in replicate 0 come from the same `ip`, equal to a hand-sequenced consumption of `analysis_rng(6)`; an incomplete cell leaves the other cells' draws unchanged.
  - `test_global_gate_disattenuation` (B T13): r̄ 0.55 → R̂ 0.709677 → ρ_dis 0.593526 at ρ_obs 0.5. R̂ ≤ 0 gives `r_hat` None.
  - `test_rd_b8_frac_eq_no_threshold`: the result has no verdict field; `test_rd_b2_frac_eq_order` (id 7): replicate 0 follows G2's order on `analysis_rng(7)`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_robustness.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement, with the reading IDs in comments.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): H5, global gate, frac_unstable_eq (RD-B8)`.

### Task 15: Sweep selection, cap_S, derived records, PF07b

**Digest:** C G-3 (RD-C3), G-4 (RD-C4), G-9, G-10, §6 items 10–11; D G-11, G-12; rulings X9; plan R3, R11, R12, R20, R21.

**Files:**
- Create: `src/jepa_mu/runner/sweep.py`.
- Modify: `src/jepa_mu/runner/preflight.py` (beside `_pf07_run_config` :382; `CHECKS` :495).
- Test: `tests/runner/test_runner_sweep.py`, `tests/runner/test_runner_preflight.py`.

**Interfaces — Consumes:** Task 2 `required_derived`, `derived_path`, `SWEEP_LRS`, `cap_s`, `read_run_config`; Task 3 `ProbeResult`; `utils.store.LockedCsv`; the `train_summary.json` key `primary_gpu_s` as a data contract only (named in Task 12's interface; tests use fixture summaries, so there is no code dependency on the same-wave Task 12).

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class SweepPoint:
    run_id: str; lr: float; stopped_by: str; finite: bool; n_val: int
    val_correct: Mapping[float, int] | None   # P: per probe LR at probe seed 0; S: None
    count: int     # P: max over probe LRs; S: round(val_metric · n_val) from train_log.csv's repr value, k/n_val bitwise
@dataclass(frozen=True)
class SweepDecision:
    cell_id: str; arm: str; grid: tuple[float, ...]; points: tuple[SweepPoint, ...]
    winner: float; rule: Literal["max_count", "all_diverged"]
POINT_FILE = "eval/sweep_point.json"
def write_point_record(run_dir: Path, point: SweepPoint) -> Path
def read_point_record(run_dir: Path) -> SweepPoint
def select_sweep_lr(points: Sequence[SweepPoint], grid: Sequence[float]) -> SweepDecision
    # eligible iff stopped_by != "diverged" and finite; integer counts; ties -> lower LR; none -> grid[0], all_diverged
DERIVED_CSV = REPO_ROOT / "results/derived.csv"
DERIVED_COLUMNS = ("run_id", "sha256", "fields", "written_by", "written_utc", "inputs_sha256")   # key run_id
def write_derived(run_id: str, fields: Mapping[str, float], *, written_by: str, inputs_sha256: str,
                  root: Path = REPO_ROOT) -> str        # written once; refuses a frozen-non-null field (RD-C4)
def sweep_grid(cell_id: str, arm: str, phase: str, *, root: Path = REPO_ROOT) -> tuple[float, ...]
    # I16: the grid is the frozen p{n}-{ds}-{bb}-{arm}-s0-lr*.yaml set under root/configs/runs, ascending
def lrsel(row_id: str, *, root: Path = REPO_ROOT, runs_root: Path | None = None) -> int
    # p{n}-lrsel-{ds}-{bb}-{arm}: every point of sweep_grid needs its POINT_FILE, else exit 3 (never a silent
    # 2-point decision); writes results/sweeps/{cell}__{arm}.json; P -> P finals {lr};
    # S -> S finals {lr, compute_cap_gpu_s: cap_S from results/cell_budgets.csv}; all_diverged -> a note event
    # what=sweep_all_diverged plus a "LEDGER:" line on stdout for the user to paste (rendered, never appended; C G-10)
def cap(row_id: str, *, root: Path = REPO_ROOT, runs_root: Path | None = None) -> int
    # p{n}-cap-{ds}-{bb}: RD-C3 cap_S = cap_s([primary_gpu_s of P finals s0..s2]); appends results/cell_budgets.csv;
    # S sweep points' derived {compute_cap_gpu_s: cap_S} (R3); a note event comparing the winning P sweep's first
    # ceil(cap/4) train_loss rows with seed 0's final (audit only, never gates)
def main(argv: Sequence[str] | None = None) -> int
    # python -I -m jepa_mu.runner.sweep {lrsel,cap} ROW_ID [--root DIR] [--runs-root DIR]   (R21)
# preflight.py
def pf07b(run_id: str, *, root: Path = REPO_ROOT) -> list[str]   # standalone, so the rehearsal driver can call it (I17)
```
PF07b: a train row with `required_derived(cfg)` non-empty (R20) needs `root/configs/derived/{id}.json` holding exactly those keys, and the file's sha256 must equal its `root/results/derived.csv` row. Otherwise the check emits one `PREFLIGHT-FAIL PF07b …` line. It is vacuous for P1, P sweeps, anchors and rand runs. PF07b reads the config typed, with `read_run_config(root/"configs/runs/{id}.yaml", root=root/"configs", cells_csv=root/"results/cells.csv")`, so a swapped cell under a scratch `--root` passes `_check`; PF07 hashes bytes only (preflight.py:382–417) and stays unchanged, and any typed read added to it passes the same `cells_csv`.

- [ ] **Step 1: Write the failing tests.**
  - `test_select_sweep_lr` (C §6 item 11), on the grid (3e-4, 1e-3, 3e-3): {812, 845, 845} → 1e-3; {812, 845, diverged 900} → 1e-3; all diverged → 3e-4 with `all_diverged`; the 2-point grid {850, 845} → 3e-4; a P count of `max([800, 812, 790]) = 812`.
  - `test_rd_c3_cap_from_primary_gpu_s`: the cap_s values from C §6 item 10; a seed with `primary_stopped_by=epoch_cap` contributes its cap-epoch GPU-s, and a diverged seed its divergence-epoch GPU-s; for seeds 1–2, the value equals `gpu_s`.
  - `test_s_sweep_derived_is_cap_s` (R3): the S sweep points' derived value equals cap_S, not 0.25·cap_S.
  - `test_derived_written_once_and_recorded`: a second write is refused; the `derived.csv` sha matches; the LockedCsv key is run_id.
  - `test_rd_c4_known_lrs_not_derived`: `write_derived` refuses a sweep point's `lr` and the anchor's `lr`.
  - `test_pf07b_per_kind` (C1): P1, P sweep, anchor and rand configs give no line with no derived file; a P final, an S sweep and an S final each give one line when the file is missing, one when its sha mismatches, one when it holds a key outside `required_derived`, and none when correct.
  - `test_pf07b_swapped_cell_scratch_root`: under a scratch root whose 26-row `cells.csv` has sc35→sc35b, a `p4-sc35b-b1-jepa-s0` P final with a correct derived file gives no line (it would raise on `run.cell_int` with the repo's default path).
  - `test_lrsel_grid_from_frozen_configs` (I16): a 3-point frozen set with one point record missing exits 3 and writes nothing; a 2-point set decides over 2.
  - `test_all_diverged_event_and_ledger_line` (C G-10).
  - `test_sweep_cli_root` (R21): with `--root` and `--runs-root` set to scratch, every write lands under scratch and `REPO_ROOT/configs/derived/` and `REPO_ROOT/results/` are byte-unchanged.
  - `test_sweep_final_prefix_note`: equal prefixes give the note `what=sweep_final_prefix` with `equal: true`, and the row still exits 0 when they differ.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_sweep.py tests/runner/test_runner_preflight.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Both CLIs write their records atomically and exit 2 on a usage error.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): sweep LR selection, cap_S (RD-C3), derived layer records, PF07b`.

### Task 16: P1 tooling: genset core, micro-batch retry, alternates

**Digest:** C G-14; D G-7 (RD-D7), G-7b, G-9, T-22; rulings X6.

**Files:**
- Create: `src/jepa_mu/runner/genset.py`, from `p1._write_set` :368.
- Modify: `src/jepa_mu/runner/p1.py` (`_write_set` :368, `write_p1a` :436, `write_p1b` :442, new writers); `tools/gen_configs.py` (`--phase {p1a,p1b,p1mb,p1c}`, `--retry RUN_ID:N`, `--alternate SLUG`).
- Create: `tests/fixtures/p1b_tab_caps.json` and `tests/fixtures/p1b_golden/` (configs, queue and manifest lines written by the **pre-refactor** `write_p1b` from that tab-caps file, recorded before Step 3; no p1b is committed, I9).
- Test: `tests/runner/test_runner_p1.py`, `tests/runner/test_runner_genset.py`.

**Interfaces — Consumes:** Task 2 `RUN_ID_RE` mb group and the resolver's mb check; `runner.p1` `run_fields` :279, `queue_csv` :304, `_horizon` :149.

**Interfaces — Produces:**
```python
# genset.py
def write_set(phase: str, configs: Mapping[str, dict], queue_rows: Sequence[Mapping[str, str]], *,
              out_root: Path, manifest: str, append: bool = False) -> list[Path]
    # refuse-and-manifest core: refuses to change any existing byte; refuses an id present in ANY other phase's
    # queue (C G-14: "all other phases"); writes configs, queue CSV, manifest lines (sorted, sha256sum format)
# p1.py
def write_p1mb(retries: Mapping[str, int], *, out_root: Path) -> list[Path]
    # configs/p1-mb-retries.json + -mb{N} configs (kind, seed key and horizon of the base id; trainer.micro_batch N)
    # + configs/queues/p1mb.csv + APPENDED MANIFEST-p1 lines; existing lines untouched
def write_p1c(alternates: Sequence[str], *, out_root: Path, tab_caps: Mapping[str, int] | None = None) -> list[Path]
    # RD-D7: the full P1 treatment per alternate, in two steps like p1a/p1b: timing + 5 shape combos, then
    # (with tab_caps) an S pilot at its time cap; category row1/alt-timing; ≈ 1.5 GPU-h each. D G-7b: ids
    # p1-{slug}-b1-jepa-s0 …, cell int 1000 + its predictions row; queue configs/queues/p1c.csv; manifest lines
    # APPENDED to configs/runs/MANIFEST-p1.sha256 (existing lines untouched). Task 21's smoke_targets("p1") reads p1c
```
- [ ] **Step 1: Write the failing tests.**
  - **Review Focus 4** `test_write_p1a_byte_identical_after_genset` (D T-22): regenerate p1a into `tmp_path`: every config, queue and `MANIFEST-p1.sha256` byte equals the committed file. Regenerate p1b from `tests/fixtures/p1b_tab_caps.json`: every byte equals `tests/fixtures/p1b_golden/`.
  - `test_p1mb_retry` (C G-14): `--retry p1-forda-b1-jepa-s0:128` writes `p1-forda-b1-jepa-s0-mb128.yaml` with `trainer.micro_batch` 128, the same `cell_int`, seed and horizon, a 1-row `p1mb.csv` and appended manifest lines. The pre-existing lines are byte-equal.
  - `test_p1mb_refusals`: a p2 id, N = 256, an unknown id, and a repeated retry each give exit 2.
  - `test_rd_d7_alternate_treatment`: `higgs` gives 1 timing row and 5 shape rows (step 1), then 1 S pilot (step 2), all in category `row1/alt-timing`; `p1c.csv` is written and the appended manifest lines leave the pre-existing ones byte-equal.
- [ ] **Step 2:** First record the golden: run the pre-refactor `tools/gen_configs.py --phase p1b --tab-caps tests/fixtures/p1b_tab_caps.json --out <tmp>` and copy its output into `tests/fixtures/p1b_golden/`. Then run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_p1.py tests/runner/test_runner_genset.py -q`. Expected: FAIL on the new tests; both byte-identity tests pass.
- [ ] **Step 3:** Implement. Move the core; do not rewrite it. `p1._write_set` becomes a call to `genset.write_set`.
- [ ] **Step 4:** The same command, then `make check` and `sha256sum -c configs/runs/MANIFEST-p1.sha256`. Expected: PASS and OK.
- [ ] **Step 5:** Commit `refactor(runner): genset core; feat: p1 micro-batch retry tool and alternate treatment (RD-D7)`.

### Task 17: Endpoint rows

**Digest:** A G-A3 (RD-A3), G-A8 (RD-A8, row side), G-A16, T12; B G11–G13; C G-2 (RD-C2), G-7; rulings X4, X5; plan R15.

**Files:** Create `src/jepa_mu/eval/rows.py`. Test: `tests/eval/test_eval_rows.py`.

**Interfaces — Consumes:** Task 2 `RunConfig`, `from_dict` (the tests build grid and rand configs); Task 5 `COLUMNS`, `validate_row`, `expected_rows`, `missing_rows`, `ANY_LR`, `hfix_diverged`; Task 3 `ProbeResult`, `select_lr`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class EndpointInputs:     # plain values only: rows.py imports nothing from the stages, kNN or the audit
    checkpoint: Literal["primary", "hfix"]; n_val: int; n_test: int
    linear: ProbeResult | None; knn: Mapping[int, int] | None; attentive: ProbeResult | None
    audit: Mapping[str, float | bool] | None      # mrr, top1, null_p999, flagged, null_degenerate
    nonfinite: bool; majority_shares: Mapping[str, float] | None   # RD-A8 values, computed by Task 27
def endpoint_rows(cfg: RunConfig, summary: Mapping, inputs: EndpointInputs,
                  mediators: Mapping[str, str]) -> list[dict[str, str]]
    # B's 33 columns. stopped_by: P primary <- primary_stopped_by, hfix <- stopped_by, S verbatim, rand "".
    # train_gpu_h = summary gpu_s / 3600 (training only). Mediator cols 23–26 per G-A16 (empty for sup/rand).
def hfix_diverged_rows(cfg: RunConfig, summary: Mapping) -> list[dict[str, str]]   # RD-C2: exactly R15's 6 rows
```
**Pinned.**
- **RD-A3:** a flagged audit sets `status=flagged_degenerate`, `note=retrieval_flag` on EVERY primary row of the run; hfix rows stay `ok`.
- **RD-A8 (rows):** with `nonfinite`, the linear, kNN and attentive values are the majority-class shares (the test share on test rows, the val share on every val LR, so `select_lr` ties to `PROBE_LRS[0]`, the test rows' `probe_lr`); retrieval gets `value=""` and `flagged_degenerate`; every row gets `note=nonfinite_features`.
- **One note per row, by precedence:** `hfix_diverged` > `nonfinite_features` > `retrieval_flag` > `""`. `status=flagged_degenerate` when RD-A3 or RD-A8 applies.

- [ ] **Step 1: Write the failing tests.**
  - `test_rows_equal_expected_rows`: synthetic `EndpointInputs` for a P seed-0 final (primary and hfix), a P seed-1 final, an S final, a rand run and an anchor seed 0; the row keys satisfy `missing_rows(rows, expected_rows(...)) == ∅` with no extras. The P seed-0 final primary has 29 rows and its hfix 15.
  - `test_rd_a8_rows`: the majority shares, `note=nonfinite_features`, and test rows with `probe_lr` = 0.0003.
  - `test_rd_a3_flag_primary_rows_only`, and `test_note_precedence`: non-finite AND flagged gives `note=nonfinite_features`, `status=flagged_degenerate`.
  - `test_rd_c2_rows`: `hfix_diverged_rows` gives exactly 6 rows, which `validate_row` accepts.
  - `test_stopped_by_mapping` and `test_train_gpu_h_training_only`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/eval/test_eval_rows.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement, with the reading IDs in comments.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(eval): endpoint rows with flag and note precedence (RD-A3, RD-A8, RD-C2)`.

### Task 27: Eval stages: GPU stage, CPU stage, Arm R primary, P7 re-eval

Split from Task 17 (R14); placed here for reading order.

**Digest:** A G-A1, G-A5, G-A8 (RD-A8, computation), G-A12, G-A14, G-A15, G-A17, T16, T17; C G-12 (the bitwise check); rulings X1, X2, X9; plan R5, R6, R21.

**Files:**
- Create: `src/jepa_mu/eval/stage.py`.
- Modify: `src/jepa_mu/runner/env.py` (:169 `cpu_probe_threads`; docstring :25).
- Test: `tests/eval/test_eval_stage.py`, `tests/runner/test_runner_env.py`.

**Interfaces — Consumes:** Task 3 `run_protocol`; Task 4 `encode_tokens`, `load_eval_split`, the cache API; Task 8 `knn_correct`, `audit_views`, `audit_stats`; Task 10 `attentive_head`; Task 15 `SweepPoint`, `write_point_record`; Task 17 `EndpointInputs`, `endpoint_rows`, `hfix_diverged_rows`; Task 5 `stage_rows`, `hfix_diverged`; Task 1 `EXTRACT_BATCH`, `CPU_PROBE_THREADS`; `utils.seeding.init_seed`, `Arm`; `models.recipes.load_recipe`, `build_encoder`.

**Interfaces — Produces:**
```python
GPU_STAGE_FILE = "eval/gpu_stage.json"   # {wall_s, checkpoints, attentive: {n_params, val/test counts}}; reporting (R5)
def sidecar_path(run_dir: Path, checkpoint: str) -> Path   # runs/{id}/eval/{checkpoint}.json (G-A15)
def plan_checkpoints(cfg: RunConfig, summary: Mapping) -> tuple[str, ...]
    # final/anchor: ("primary",) + ("hfix",) iff cfg.horizon.hfix; when hfix_diverged(cfg, summary) the "hfix" entry has
    # no cache and the CPU stage stages hfix_diverged_rows (I2); rand: ("primary",); P sweep: ("primary",) train+val
    # only; S sweep, P1 kinds, smoke runs: ()
def load_encoder(run_dir: Path, cfg: RunConfig, checkpoint: str, *, device) -> tuple[nn.Module, str]
    # online encoder from primary.pt / hfix.pt ["encoder"]; returns (encoder, file sha256); never ckpt/last.pt
def build_rand_primary(cfg: RunConfig, run_dir: Path, *, device) -> Path
    # X2: torch.manual_seed(init_seed(cell, Arm.RAND, k)); build_encoder(load_recipe(bb), spec); primary.pt =
    # {"encoder": state}; when runs/p{n}-{ds}-{bb}-jepa-s{k}/init.pt exists, a note what=rand_init_equal {equal}
def gpu_stage(run_dir: Path, cfg: RunConfig, *, device, beat) -> dict
    # per planned checkpoint with weights: skip if cache_complete(weights sha) else extract (encode_tokens for the P
    # seed-0 grid primary, tokens kept in RAM; else encode_pooled); audit_views for P primaries -> audit.npz/audit.json;
    # attentive (P seed-0 grid primary): run_protocol(tokens, make_head=attentive_head, device=device, use_test=True);
    # a token re-extraction whose pooled sha differs from meta.json -> refuse (determinism failure)
def majority_shares(y_train, y_val, y_test) -> dict[str, float]   # RD-A8: train-majority class, ties -> smallest index
def cpu_stage(run_dir: Path, cfg: RunConfig, *, threads: int, root: Path = REPO_ROOT) -> int
    # refuses if CUDA_VISIBLE_DEVICES != "" or threads is None; holds the run-dir lock (a second stage on the same
    # run exits 3); RD-A8: a non-finite value in any split of a checkpoint's cache -> no probe is fit, the values come
    # from majority_shares, the counts go in meta.json; else linear run_protocol(use_test=True, threads), knn_correct,
    # audit_stats(cell_int, seed), S head primary.pt["head"] on pooled test -> s_head_test_top1; sweeps:
    # write_point_record (P: probe_seeds=(0,), use_test=False; S: the count from train_log.csv's repr val_metric,
    # never the summary's %.12g); sidecars, then stage_rows (rows stay authoritative, X5)
def reeval(phase: str, *, runs_root: Path, queues: Sequence[Path] | None = None, root: Path = REPO_ROOT) -> int
    # P7: cpu_stage for every done run with missing rows, over the rows of `queues`; None = the committed phase
    # queues sorted(root.glob("configs/queues/p[2-6]*.csv")), i.e. configs/queues/p{2..6}*.csv
def main(argv: Sequence[str] | None = None) -> int
    # python -I -m jepa_mu.eval.stage {cpu RUN_DIR | reeval --phase p7} [--root DIR] [--runs-root DIR]   (R6, R21)
```
**`env.py`:** `"cpu_probe_threads": CPU_PROBE_THREADS`.

- [ ] **Step 1: Write the failing tests.**
  - `test_rd_a8_nonfinite_majority` (A T16): one NaN row gives no probe fit, the majority-class shares, and the counts in `meta.json`.
  - `test_rand_encoder_matches_jepa_init` (A T17, C §6 item 14): on a tiny CPU config, the rand `encoder_sha256` equals a fresh `JepaArm`'s `init.pt` encoder for the same (c, k) and differs for k′ ≠ k. The equality note is written when `init.pt` exists; without it there is no note and no error.
  - `test_cpu_stage_refusals`: a visible CUDA env, `threads=None`, and a held run lock (exit 3).
  - `test_gpu_stage_skips_complete_cache` and `test_gpu_stage_refuses_token_sha_mismatch`.
  - `test_sweep_point_records`: P gives a count equal to the max over LRs of `val_correct[lr][0]` and never reads test. S reads `val_metric` from `train_log.csv` and gives `round(val_metric·n_val)` with `k/n_val == val_metric` bitwise.
  - `test_hfix_diverged_stages_six_rows` (I2): a seed-0 summary with `hfix_path` None plans "hfix", extracts nothing for it, and stages R15's 6 rows next to the primary rows.
  - `test_sidecar_contents`: audit p99.9, `null_degenerate`, `s_head_test_top1`, attentive `n_params`, threads, eval commit and cache-meta sha.
  - `test_stage_cli_root` (R21): `main(["cpu", RUN_DIR, "--root", scratch])` stages `rows.csv` in the run dir, reads configs from scratch, and leaves `REPO_ROOT/results/` byte-unchanged.
  - `test_env_fingerprint_threads_pin`: `cpu_probe_threads == 4`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/eval/test_eval_stage.py tests/runner/test_runner_env.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Sidecars are written before `stage_rows`.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(eval): GPU/CPU eval stages, Arm R primary, P7 re-eval (RD-A8); pin probe threads`.

### Task 18: G3 cost model and projections (RD-D1–D4)

**Digest:** D G-1–G-4 (RD-D1–D4), T-1, T-2, T-4–T-6, T-10, T-20; C G-13 (the ref table); plan R12.

**Files:** Create `src/jepa_mu/analysis/g3_cost.py`, `tests/fixtures/g3_scenario_h.py`. Test: `tests/analysis/test_analysis_g3_cost.py` (it reads `tests/fixtures/p1_runs.py`).

**Interfaces — Consumes:** Task 7 `SPilot`, `late_window_epoch_s`; `analysis.p1.p1_rates`, `shape_rate`, `eval_timing`; Task 9 `budget.spent_h`, `thermal_discount`, `tabular_time_cap`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class Rates: ...                                     # per (slot, backbone, arm, micro_batch) epoch costs
    @classmethod
    def load(cls, rates_csv: Path, d: float, a14: Mapping[str, float | None]) -> "Rates"
def p_run_h(rates, cell, epochs: int) -> float
def s_run_h(rates, cell, pilot: SPilot, cap_p: int) -> float
    # RD-D1: cap_S_proj = the P run's projected cuda GPU-s at the cap; S wall = pilot Σepoch_wall_s / Σgpu_s_epoch;
    # per run min(epochs_trained × S_epoch_wall(dataset, family) / D, cap_S_proj_wall), where the b1 S epoch comes from
    # the pilot and the b2/b3 S epochs from the shape pass; censored -> cap_S_proj_wall; an S sweep point = 0.25 · that
def sc_variant_epoch_s(per_step_s: float, spe: int, val_s: float, snap_s: float, ckpt_s: float) -> float   # RD-D2 (b)
def sweep_h(cells, points: int) -> float
def row13_h(rates, cells, eval_timing: Mapping) -> float
    # RD-D4: per probed checkpoint, extraction = extract_s ÷ (CIFAR b1 jepa train-epoch s) × the cell's train-epoch s
    # × (n_train+n_val+n_test)/n_train, + fits probe_fits_s × n_train/45,000, + attentive and audit
@dataclass(frozen=True)
class CellPlan:                         # the per-cell output Task 28 carries into G3Cell (05:1151–1153)
    cell_id: str; planned_gpu_h_P: float; planned_gpu_h_S: float    # per final run
    planned_sweep_point_h_P: float      # the sweep run's own cost: ceil(cap/4) epochs with no per-epoch val + one truncation train+val extraction (R-T18a; 02:557)
    planned_sweep_point_h_S: float      # 0.25 · cap_S_proj_wall (RD-D1; pr:2041)
    planned_eval_ckpt_h: float          # RD-D4 GPU-stage cost per probed checkpoint (extraction + audit views; X1: fits are uncharged CPU)
    cpu_fit_h: float                    # RD-D4 fits term for the cell, reported only (uncharged, X1); not in cells.csv
    planned_att_h: float                # the attentive delta for the cell's P seed-0 grid primary
def cell_plans(rates, cells, pilots, eval_timing: Mapping) -> tuple[CellPlan, ...]   # sweep_h and row13_h sum these
def row14_h() -> tuple[float, str]                   # RD-D4: (0.0, "continuations counted inside measured epochs")
def matrix_h(combo, rates, pilots) -> float; def allin_h(combo, rates, pilots, budget_csv) -> float
def test_i(budget_csv, matrix: float) -> float; def test_ii(budget_csv, allin: float) -> float
    # RD-D3: (i) = matrix + rows 1–3 spent (incl. row2/g2-debug); (ii) = (i) + projected sweeps + continuations (0)
    # + spent_h("reserve/")
REF_COLUMNS = ("slot", "backbone", "arm", "micro_batch", "img_per_s", "n_epochs", "source")   # source: timing | shape
def ref_table(runs_root: Path) -> list[dict[str, str]]
    # C G-13: median img_per_s over epochs >= 6 (timing), the single row (shape); SC variants use sc35's row
```
`tests/fixtures/g3_scenario_h.py` embeds scenario H's inputs (closure register §4, `docs/superpowers/phase2-prep/closure-register.md`: `CENTRAL` with `tab_timecap=True`), so no test depends on the session copies at `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/phase3-prep/D/{closure_budget_copy,budget_d,vectors,vectors2}.py` (tmpfs; port the arithmetic, not the scripts).

- [ ] **Step 1: Write the failing tests.**
  - `test_thermal_discount_t1` (D T-1, pinned regression): 360 samples at 10 s give 0.85. `test_tabular_time_cap_t2` (D T-2): {30,25,35} → 163; {100,120,140} → None; 97.92×3 → 50; 97.93×3 → None.
  - `test_spe_from_manifests` (D T-4): sc35 331, sc35b 165, sc35c 82.
  - `test_rd_d2_sc_scaling` (D T-5): per_step 0.30, val 20, snap 2, ckpt 1, D 0.85 give a 122.3 s SC-A epoch. An 80-epoch SC-B run is 1.8954 h under (b); the ×0.5 form (a) would give 1.5987 h.
  - `test_sweep_h` (D T-6): L0-A ΣP 32.1667; 3-point 48.25 (> 25, so 2-point everywhere) against 2-point 32.1667; L0-B 26.6667.
  - `test_rd_d1_s_projection` (D T-10, at **D = 1**): cap_S_proj 2,400 GPU-s; a plateau at 120 epochs gives 0.1333 h (120 × 4.0 / 3600; at D = 0.85 it is 0.1569 h); a censored pilot gives 0.8889 h.
  - `test_rd_d1_b2_b3_from_shape_pass`: a b2 S run's epoch cost is the shape pass's, not the b1 pilot's.
  - `test_rd_d3_tests` (D T-20): (i) 12.4, and (ii) adds 1.2.
  - `test_rd_d4_rows_13_14`: row 14 = (0.0, reason). Row 13 follows the formula on a synthetic `eval_timing.json`.
  - `test_cell_plans_sum_to_totals` (scenario H): Σ over cells of points × (`planned_sweep_point_h_P` + `planned_sweep_point_h_S`) equals `sweep_h`, and Σ of n_probed × `planned_eval_ckpt_h` + `planned_att_h` equals `row13_h` (charged, GPU stage only per X1; scenario H's fits term is reported as Σ `cpu_fit_h`, and if scenario H's row-13 figure includes fits the test compares `row13_h` + Σ `cpu_fit_h` to it), each within 1e-9 (n_probed as D T-15 counts: 12 per grid cell, 4 per anchor).
  - `test_throughput_ref_table`: `REF_COLUMNS` exactly; timing median over epochs ≥ 6; the shape single row; sc35b → sc35.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_g3_cost.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement, with the reading IDs in comments.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): G3 cost model and projections (RD-D1–D4), throughput reference table`.

### Task 28: G3 walk, TAB ID, `g3.json`, the G3 tool

Split from Task 18 (R14); placed here for reading order.

**Digest:** D §0 item 1, §1 items 13 and 17, G-9, G-10, G-20 (the per-cell fields), T-7–T-9, T-11, T-13, T-21; rulings X6, X8; plan R12, R19.

**Files:** Create `src/jepa_mu/analysis/g3.py`, `tools/g3.py`. Test: `tests/analysis/test_analysis_g3.py` (it reads `tests/fixtures/{p1_runs,g3_scenario_h}.py`).

**Interfaces — Consumes:** Task 18 (the whole cost model, `CellPlan`, `cell_plans`, `ref_table`); Task 7 `SPilot`, `p1_complete`; `analysis.p1.choose_micro_batch`, `tabular_caps`, `g2_verdict`; Task 9 `budget.spent_h`.

**Interfaces — Produces:**
```python
@dataclass(frozen=True)
class G3Cell:
    cell_id: str; in_grid: bool; n_test: int; epoch_cap: int; micro_batch_P: int; micro_batch_S: int
    planned_gpu_h_P: float; planned_gpu_h_S: float            # per final run, from Task 18's projections
    planned_sweep_point_h_P: float; planned_sweep_point_h_S: float; planned_eval_ckpt_h: float; planned_att_h: float
                                                              # copied from Task 18's CellPlan
@dataclass(frozen=True)
class TabCheck:
    slot: str; feasible: bool
    reason: Literal["ok", "budget_l2c", "time_cap_lt_50", "peak_gt_3.3gib", "oom_mb64", "crash_recurs"]
@dataclass(frozen=True)
class G3Result:
    rows: tuple; choice: str; sweep_points: int; dropped: str | None; swaps: Mapping[str, str]
    cells: tuple[G3Cell, ...]           # the post-swap, pre-drop 26 (R19): what cells.csv needs
    caps: Mapping[str, int]; one_class_domains: tuple[str, ...]; h2_domains_max: int; d_factor: float
    tab: tuple[TabCheck, ...]; longest_epoch_s: float; smoke_h: float
def tab_id(slot: str, *, rates, peaks_gib: Mapping[str, float], crashes: Mapping[str, int], caps) -> TabCheck
    # D §1 item 13 (05:678–720; pr:2227–2249), checked in §1b order: infeasible iff (i)/(ii) fails even in L2-C with
    # that slot and the cheapest other tabular primary; or time-cap < 50; or peak > 3.3 GiB at the G3 micro-batch;
    # or OOM even at micro-batch 64, or a crash that recurs on one re-run
def tab_replacements(checks: Sequence[TabCheck], alternates: Mapping[str, TabCheck]) -> tuple[Mapping[str, str], str | None, bool]
    # (swaps, dropped, trigger): replacements higgs, then aloi, each with its own p1c treatment (RD-D7); none
    # feasible -> the primary is L1's drop; fewer than 2 tabular rows -> trigger fires
def walk(rates, pilots, predictions, budget_csv, *, eval_timing, reserve_h: float, layers_root: Path = CONFIGS,
         manifests_dir: Path = REPO_ROOT / "data/manifests") -> G3Result
    # G3Cell.n_test = manifests_dir/{slug}.json split_counts["test"]; epoch_cap = layers_root/datasets/{slug}.yaml
    # dataset.epoch_cap, or caps[slug] for tabular (null in the layer); micro-batches from choose_micro_batch
    # refuses (G3Refused) unless every domain keeps >= 2 in-grid datasets (D §1 item 17); records the longest
    # measured epoch (05:659)
def write_g3(result: G3Result, *, out_dir: Path) -> list[Path]
    # results/g3/g3.json + inputs.sha256 (p1_rates.csv, baseline, budget.csv, eval_timing.json, S-pilot summaries)
    # + results/throughput_ref.csv (Task 18's ref_table, REF_COLUMNS); never overwrites
def read_g3(path: Path) -> G3Result                  # the exact inverse of write_g3's g3.json
```
**`tools/g3.py`:** refuses unless `p1_complete(...) == []` and the ledger's G2 entry reads pass or "proceed, recorded as failed"; `micro_batch` None refuses with `M4 needed: gen_configs --phase p1mb --retry RUN_ID:128` (X6); D < 0.85 is printed for the user and not applied (X8).

- [ ] **Step 1: Write the failing tests.**
  - `test_walk_scenario_h` (D T-7, **re-pinned**: R-T18a–e supersede the pre-reading digest figures): every value is `tests/fixtures/g3_scenario_h.py` `T28_PINS["T-7"]` (independent oracle, re-derived by review). The choice is **L0-B**, headroom 1.393/32.976; L1 drops jannis (slot cost per pr:2313–2318, including the sweep's truncation extraction); L2-x = L1-x.
  - `test_walk_sc_fix` (D T-8, re-pinned): high validation → L0-C 171.843/197.492; B2/B3 ×1.25 (Arm P only, closure-register mB) → L0-C 178.873/206.334; values from `T28_PINS["T-8"]`.
  - `test_l2_reachable` (D T-9): L1-A (ii) = 243 ✗ and L2-A (ii) = 235 ✓, so the walk picks L2-A.
  - `test_l1_drop_tie` (D T-11): {adult 20.0, helena 20.0, jannis 19.0} → adult; {19.0, 20.0, 20.0} → helena.
  - `test_one_class_domains` (D T-13): 0 under any L1 drop gives ≤ 3 scored domains; {adult, higgs} gives ≤ 2.
  - `test_g2_debug_coupling` (D T-21, re-pinned): +5.0 h of `row2/g2-debug` → L0-B 183.607 ✗, L0-C 172.271 ✓; values from `T28_PINS["T-21"]`.
  - `test_tab_id_clauses`: one synthetic slot per infeasibility reason (L2-C budget, a 49-epoch time cap, a 3.4 GiB peak, OOM at mb 64, a crash that recurs once) gives that `reason`; a feasible slot gives `ok`.
  - `test_tab_replacement_order`: with higgs and aloi both feasible, higgs is chosen; neither feasible → the primary becomes `dropped`; a second infeasible primary → `trigger` True.
  - `test_two_datasets_per_domain`: a swap set leaving a domain with 1 in-grid dataset raises `G3Refused`; `longest_epoch_s` is the maximum measured epoch.
  - `test_read_g3_round_trip`: `read_g3(write_g3(r))` equals `r`, including the 26 `cells` and their six planned figures bitwise.
  - `test_tool_refusals`: incomplete P1, no G2 entry, an existing output, and mb None (the message names the p1mb tool). `test_d_below_085_reported_not_applied` (X8).
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_g3.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): G3 walk, TAB ID, g3.json round trip, G3 tool`.

### Task 19: Throughput guard and the 75% halt check

**Digest:** C G-13, §6 item 12; rulings X8.

**Files:**
- Modify: `src/jepa_mu/train/loop.py` (the `run_training` signature; `_epoch` after `img_per_s` at about :661).
- Create: `src/jepa_mu/runner/throughput.py`.
- Test: `tests/train/test_train_throughput.py`, `tests/runner/test_runner_throughput.py`.

**Interfaces — Consumes:** Task 12's loop (serialized on `loop.py`); Task 18 `REF_COLUMNS` (the layout of `results/throughput_ref.csv`, which Task 28's `write_g3` writes; tests use a fixture CSV).

**Interfaces — Produces:**
```python
class ThroughputGuard:
    def __init__(self, ref: float) -> None
    def observe(self, epoch: int, img_per_s: float, epoch_wall_s: float) -> dict | None
        # throughput_alert {epoch, ratio, window_s, ref} once per episode, when the trailing run of consecutive
        # epochs below 0.6·ref has Σepoch_wall_s > 1800; process-local state (an alert only)
def run_training(..., throughput_ref: float | None = None) -> RunOutcome   # None: no guard (P1, CPU)
# runner/throughput.py
THROUGHPUT_REF_CSV = REPO_ROOT / "results/throughput_ref.csv"
def ref_for(cfg: RunConfig, *, device_type: str, table: Path = THROUGHPUT_REF_CSV) -> float | None
    # img_per_s of the (slot, backbone, arm, micro_batch) row; None for p1 kinds, device != cuda, or no table;
    # SC variants read sc35's row
def run_mean_img_per_s(run_dir: Path, spe: int, batch: int = 256) -> float   # epochs × spe × 256 / Σt_train_s
def throughput_verdict(run_dir: Path, ref: float, spe: int) -> tuple[float, bool]   # (ratio, halt iff ratio < 0.75)
```
- [ ] **Step 1: Write the failing tests** (C §6 item 12).
  - `test_guard_alert_epoch_4`: with ref 1000, 600 s epochs and img/s [550]\*4, the alert fires at epoch 4 (span 2,400 > 1,800). At epoch 3 the span was 1,800, which is not greater.
  - `test_guard_no_alert`: [700, 550, 590, 580, 610] gives no alert.
  - `test_run_mean_halt`: 2 epochs × 12 × 256 / (4.0 + 5.0) = 682.67 img/s → ratio 0.6827 → halt.
  - `test_ref_for_none_on_p1_and_cpu`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/train/test_train_throughput.py tests/runner/test_runner_throughput.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. The guard reads the same `img_per_s` the loop logs (loop.py:661).
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(train): throughput guard; runner throughput reference and 75% verdict`.

### Task 20: Scorecard

**Digest:** B R3, R28, R29, C4, C9, G9, G14, G16; A G-A16; D G-20; rulings §4 (synthetic full grid).

**Files:**
- Create: `src/jepa_mu/analysis/scorecard.py`, `tests/fixtures/synthetic_grid.py`.
- Test: `tests/analysis/test_analysis_scorecard.py`.

**Interfaces — Consumes:** Task 11 (benefit, `attentive_delta`, `knn_rho`), Task 13 (H1, H2), Task 14 (H3, H4, anchor OK), Task 29 (H5, global gate, `frac_eq`) and their result types; Task 9 `ladder_savings`; Task 5 `read_results`; Task 1 `load_predictions`; `mediators.snapshots.trajectory_summary` :199.

**Interfaces — Produces:**
```python
def load_inputs(*, results_csv: Path, cells_csv: Path, runs_root: Path) -> Inputs
    # μ and controls from load_predictions() (sha-checked); cells.csv μ copies must be string-equal (B C4) or refuse;
    # slopes from runs/*/mediators.jsonl via trajectory_summary, asserting one_epoch_slope == rank_slope_e1
def evaluate(inputs: Inputs) -> Verdicts            # h1, h1_leverage, h2, h3(h1_pass=…), h4, anchor_ok, h5, global_gate, frac_eq
def tree_paths(v: Verdicts) -> list[str]           # every 05:1320–1327 row whose condition holds (RD-B7)
def render(v: Verdicts | None, tables, *, interim: str | None) -> str
    # header pins B, keys, the RD-B2 order and the bands; interim: stamp "READ-ONLY INTERIM — thresholds frozen at
    # prereg-v1", benefit table, sign/resolvability table, ρ_dom for complete domains, no H1–H5 verdict
def exports(inputs, out_dir: Path) -> list[Path]   # grid.csv, benefit.csv (var_d_boot and var_delta_boot), predictors.csv
    # render also prints the context tables: the attentive delta per domain with n_params, kNN d and knn_rho (B G9)
def main(argv: Sequence[str] | None = None) -> int
    # python -I -m jepa_mu.analysis.scorecard [--interim PHASE] [--root DIR]; final -> results/scorecard.md;
    # interim -> results/interim/{phase}-{utc}.md; --interim with an output named scorecard.md -> exit 2
```
`synthetic_grid.write(root, *, design)` writes `results.csv`, `cells.csv` and `mediators.jsonl` for 24 grid cells plus 2 anchors. The verdicts are known by construction:
- d is strictly increasing in μ within each domain, so ρ_dom = 1 and **H1 passes**;
- the true signs equal `h2_predicted_positive`, so BA = 1 and **H2 passes**;
- one P run's retrieval flag gives `flagged_k = 1`;
- H3–H5 are constructed too, so every expected tree row is known: d = dataset effect + backbone effect with no interaction (H3 share 1.0, T_B order matched), slopes with ρ = 1 against d (H4 L1 holds), and controls with ρ = 0 (H5 pass).

- [ ] **Step 1: Write the failing tests.**
  - `test_scorecard_synthetic_known_verdicts`: H1, H2, H3, H4 and H5 pass, and exactly the constructed tree rows. `scorecard.md` contains each verdict, the frozen-key header and the attentive and kNN context tables.
  - `test_interim_refuses_scorecard_md` and `test_interim_no_verdicts_stamped`.
  - `test_cells_csv_mu_must_match`: a changed μ copy refuses.
  - `test_exports_regenerated_not_read`: deleting the exports and re-running gives identical bytes, and the inputs never include them.
  - `test_mediator_slope_matches_rank_slope_e1`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_scorecard.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(analysis): scorecard, interim peek, derived exports`.

### Task 21: Runner integration: GPU stage in the child, Arm R child, derived merge, `--root`

**Digest:** A §1 item 19, G-A1, G-A12, §5 A9; C G-7, G-11, G-13; D G-7b, G-18 (smoke shapes), T-16; rulings X1, X2; plan R2, R5, R6, R20, R21.

**Files:** Modify `src/jepa_mu/runner/run.py` (`TRAINABLE_ARMS` :587 unchanged; `config()` :1030–1043; `train()` :1063–1120; `finish()` :1123–1157, the relative-path block :1131–1132; the CLI :1165–1173) and `src/jepa_mu/runner/smoke.py` (docstring :7, where `06:592-594` becomes `06:739–740`; `_targets_from_rows` :239; `smoke_targets` :259; `probe_shape` :593). Test: `tests/runner/test_runner_run.py`, `tests/runner/test_runner_smoke.py`.

**Interfaces — Consumes:** Task 2 `read_run_config(root=, derived=, cells_csv=)`, `required_derived`, `identity_hash`; Task 12 `RunOutcome` fields; Task 27 `gpu_stage`, `build_rand_primary`; Task 19 `ref_for`, `run_training(throughput_ref=)`; Task 23 `write_grid` (test fixture only: the generated P2 queue).

**Interfaces — Produces:**
- **CLI:** `--root DIR` (default `REPO_ROOT`, R21); the existing `--runs-root`, `--data-root`, `--device` are unchanged.
- **`config(root)`:** copies `root/configs/runs/{id}.yaml`; when `required_derived(cfg)` is non-empty (R20) also copies `root/configs/derived/{id}.json` to `run_dir/derived.json`; reads with `read_run_config(copy, root=root/"configs", derived=…, cells_csv=root/"results/cells.csv")`; checkpoint identity uses `identity_hash`; a derived file changed after the start → `IdentityMismatch` (exit 4).
- **`train()`:** arm `rand` → `self.rand_child(...)`, placed **before** the `TRAINABLE_ARMS` refusal, whose text is otherwise unchanged: `build_rand_primary`, then `train_summary.json` with stopped_by None, epochs 0, gpu_s 0.0 and the 4 RunOutcome fields None, then the GPU stage. Grid kinds on cuda pass `throughput_ref=ref_for(cfg, device_type=…, table=root / "results/throughput_ref.csv")`.
- **`finish()`:** summary → `status evaluating` → `gpu_stage(...)` with beats → done fields; the `gpu_sidecar` context closes after the GPU stage. `F_CUDA_GPU_S` stays the trainer's `gpu_s` (R5: nothing is added; the attempt's `wall_s` already covers the stage). `hfix_path` is written relative (`"hfix.pt"`), exactly as `primary_path` (:1131–1132; C G-7). P1 kinds and smoke runs skip the stage. A restart of a run whose summary exists replays the stop as in Phase 2, then the stage skips each complete cache.
- **`smoke.py`:** `_targets_from_rows` skips arm rand; `smoke_targets(phase, *, queues_dir=CONFIGS / "queues")`: `"p1"` also reads `p1c.csv` when it exists (D G-7b; unknown shapes are still refused, smoke.py:775–784), `"p2"` returns 18 shapes (D T-16); `probe_shape` also runs `encode_tokens` on 256 rows, one attentive epoch, one pass of `audit_views` and one CPU linear fit (`fit`, one LR, on the 256 pooled rows: "feature cache + 1 probe fit", A §1 item 19, 06:737).

- [ ] **Step 1: Write the failing tests.**
  - **Review Focus 1** `test_gpu_stage_crash_resume_bitwise` (slow, CPU, test skip outside `runs/`): SIGKILL the child (a) after the primary cache's arrays but before its `meta.json`, and (b) during the attentive fits; restart each time; expect the same stop replayed, an unchanged `primary.pt` sha, identical array shas, the re-extracted pooled sha equal to `meta.json`'s, and exactly one transition to `done`. Wait with `run_in_background` or an exit marker (Global Constraints).
  - `test_rand_child_eval_only`: the trainer is never called; the `primary.pt` sha follows the `init_seed` rule; the summary has 0 epochs; the GPU stage ran; the equality note appears only when P's `init.pt` exists.
  - `test_derived_copied_and_identity` (C1): a P final and an S final copy their derived file; a P sweep, an anchor and a rand run copy none and start; a changed derived file → exit 4.
  - `test_cuda_gpu_s_is_trainer_clock` (I1): the summary's `F_CUDA_GPU_S` equals the trainer's `gpu_s`; `gpu_stage.json` holds the stage's `wall_s` separately.
  - `test_hfix_path_relative`: the summary holds `"hfix.pt"`.
  - `test_root_flag` (R21): with `--root scratch` the config, derived file and `cells.csv` come from scratch; nothing under `REPO_ROOT/configs` or `REPO_ROOT/results` changes.
  - `test_p1_finish_unchanged`: P1 kinds run no stage, and the summary keys are the Phase-2 set plus the 4 RunOutcome fields.
  - `test_smoke_grid_targets_18`: a P2 queue generated by `write_grid` into `tmp_path` gives 18 shapes through `queues_dir`. `test_smoke_p1_reads_p1c`: a `p1c.csv` adds its shapes. `test_probe_shape_one_linear_fit`.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_run.py tests/runner/test_runner_smoke.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): GPU eval stage in the child, Arm R eval-only child, derived-layer merge, --root`.

### Task 22: Queue: evaluation actions, uncharged rows, bench patterns, `--root`, throughput halt

**Digest:** A G-A1, §5 "D (queue)"; D G-12, G-13; C G-13; rulings X0.4, X1; plan R4, R5, R10, R11, R21.

**Files:** Modify `src/jepa_mu/runner/queue.py` (actions :175–180, `OPERATIONAL_FLAGS`/`TRAIN_FLAGS` :201–202, `BenchCommand` :206–211, `BENCH_COMMANDS` :216, `read_queue` :246–296, `_rows_state_phase2` :369, `reconcile` :375–464, `child_command` :613, `child_env` :641, `finish` :1036–1155, `startup` :1297–1318, `loop` :1328, `run_queue` :1364) and `tools/runqueue.py` (`--root`; the CPU refusal at :88). Test: `tests/runner/test_runner_queue.py` (it already covers `tools/runqueue.py`).

**Interfaces — Consumes:** Task 9 `UNCHARGED`; Task 5 `commit_staged`, `expected_rows`, `missing_rows`, `hfix_diverged`; Task 4 `gc_cache`; Task 15 `POINT_FILE`; Task 27's `eval.stage` CLI; Task 19 `throughput_verdict`; Task 23 `write_grid` (test fixture only: the generated P2–P7 queues).

**Interfaces — Produces:**
```python
OPERATIONAL_FLAGS = ("--device", "--data-root", "--runs-root", "--budget", "--root")
TRAIN_FLAGS = frozenset({"--device", "--data-root", "--runs-root", "--root"})
@dataclass(frozen=True)
class BenchCommand: argv: tuple[str, ...]; flags: frozenset[str]; charged: bool = True   # P1 entries unchanged
BENCH_PATTERNS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], BenchCommand]], ...]
    # flags={"--root","--runs-root"}, charged=False for all three:
    # ^p[2-5]-lrsel-([a-z0-9]+)-(b[123])-(jepa|sup)$ -> python -I -m jepa_mu.runner.sweep lrsel ID
    # ^p[2-5]-cap-([a-z0-9]+)-(b[123])$             -> python -I -m jepa_mu.runner.sweep cap ID
    # ^p7-reeval$                                   -> python -I -m jepa_mu.eval.stage reeval --phase p7
def bench_command(run_id: str) -> BenchCommand | None   # BENCH_COMMANDS dict first (P1 rows unchanged), then patterns
def rows_state(run_dir: Path, row: QueueRow, *, root: Path) -> Literal["staged", "missing", "committed", "none"]
    # final/anchor/rand: rows.csv present and not yet in root/results/results.csv -> staged; expected_rows (with
    # hfix_diverged from the summary, I2) not all present -> missing; else committed.
    # sweep: POINT_FILE absent -> missing, else committed. P1, smoke, bench: none
def make_rows_state(rows: Mapping[str, QueueRow], *, root: Path) -> Callable[[Path], str]
    # binds rows_state to the reconcile seam, whose signature Callable[[Path], str] stays as Phase 2 has it (:382)
def cpu_stage_env(commit: str) -> dict[str, str]
    # child_env(commit, device="cpu") + OMP/MKL/OPENBLAS_NUM_THREADS = CPU_PROBE_THREADS
def run_queue(..., results_root: Path | None = None, ...) -> int
    # R21: None = REPO_ROOT and no --root is forwarded (P1 argv unchanged); else every child and stage gets --root
```
**Pinned behaviour.**
- `read_queue`:
  - accepts category `uncharged` only on a bench row whose `bench_command(...)` has `charged=False`; otherwise the category must be in `CATEGORIES`;
  - an unknown bench id is refused;
  - the `max_resumes` rule (bench 1, train 3) is NOT enforced here: Task 23's `queue_rows` writes those values, and the committed `p1a.csv` (`p1-rebench` 0, 49 rows with 1) still reads (X0.4, I3).
- `child_command` forwards `--root` and `--runs-root` to train rows and to every `charged=False` pattern, per its `flags`; P1 bench rows get exactly the flags they get today.
- Uncharged rows launch with `child_env(commit, device="cpu")`, so they never see the GPU (X1).
- `finish`: a `charged=False` row is never passed to `budget.charge`. Its wall time goes into status and history, plus a `note` event with `what=uncharged_row` and `wall_s`.
- **Evaluation actions.** After a train row's exit 0, and at startup for every reconciled row, the queue runs them synchronously, before the next launch. This replaces the :1318 "nothing done here" line.
  - `RE_EVAL` = `nice -n 10` + `UV_RUN python -I -m jepa_mu.eval.stage cpu RUN_DIR [--root ROOT]` under `cpu_stage_env(commit)`, started **without** `start_new_session`, so it stays in the queue's process group and dies with a SIGKILL'd queue (no second stage on one run dir after a restart). A non-zero exit sets the row `blocked` with cause `re_eval` and halts the queue (`QUEUE_HALT`). If only the queue pid died, an orphan stage can still hold the run lock: before any RE_EVAL (at startup or later) the queue checks `run_lock_held(run_dir)`, and when it is held the row is skipped on this pass with a `note` event `what=re_eval_lock_held`, neither blocked nor halting; its dependents wait (`rows_state` is not `committed`), and each later pass, before the next launch, retries the row's actions from its `rows_state` once the orphan has exited.
  - `COMMIT_STAGED` = `results_io.commit_staged`.
  - `GC` = `cache.gc_cache` + state `gc` + a `gc` event, only on rows with expected rows (final, anchor, rand); sweeps, P1, smoke and bench rows are never collected.
- **Dependents.** A row whose dependency is a final, anchor or rand row launches only when that dependency is `done` with `rows_state == committed`; a dependency on a sweep row needs its point record. P1 dependencies keep the Phase-2 rule (`done`).
- **The reconcile table edit** (queue.py:456): `evaluating` + dead + staged → `RE_EVAL` (re-run the stage; the dead child may have staged before its sidecars or GPU work finished), replacing `COMMIT_STAGED`; the docstring table changes with it. `done` + staged → `COMMIT_STAGED` and `done` + missing → `RE_EVAL` are unchanged. P1 rows reconcile exactly as in Phase 2 (`rows_state` is `none`).
- **Throughput.** After a cuda grid train row's exit 0, `throughput_verdict` runs. On halt, the queue stops before the next launch with cause `throughput`. CPU runs and P1 rows are never checked.
- **`tools/runqueue.py`:** `--root DIR` (default `REPO_ROOT`) → `run_queue(results_root=…)`. `--device cpu` with the default root is refused (exit 2), mirroring the budget refusal at :88 (a CPU queue must not write `results/`).

- [ ] **Step 1: Write the failing tests.**
  - **Review Focus 3** `test_cpu_rows_never_charged_gpu_stage_in_wall`:
    - set up a scratch queue: a train row (fake child that writes `gpu_stage.json` with `wall_s` 30 and a trainer `gpu_s` of 100), a `p2-lrsel-…` row, a `p2-cap-…` row and a `p7-reeval` row, plus the RE_EVAL/COMMIT_STAGED/GC actions;
    - SIGKILL the queue mid-RE_EVAL, then restart it;
    - `budget.csv` gains exactly one row per train attempt; its `wall_s` covers the child's whole life including the stage, and its `cuda_gpu_s` equals the trainer's 100 with nothing added (R5); zero rows for everything else.
  - `test_read_queue_uncharged_only_for_cpu_bench`, and `test_read_queue_p1a_unchanged`: `read_queue(configs/queues/p1a.csv)` passes as committed.
  - `test_bench_regex_lookup`: every pattern maps to its argv and flags; the P1 `BENCH_COMMANDS` entries and their `child_command` argv are byte-identical to Phase 2; an unknown id is refused.
  - `test_child_command_root`: with a root set, a train row and an lrsel row both get `--root` and `--runs-root`, and `p1-rebench` gets only `--budget`; with none set, every P1 row's argv equals Phase 2's.
  - `test_uncharged_env_hides_gpu`: the lrsel row's env has `CUDA_VISIBLE_DEVICES == ""`.
  - `test_rows_state_contract`: one case per kind and state, through `make_rows_state`, including an hfix-diverged seed-0 final whose 6 rows count as complete.
  - `test_reconcile_evaluating_dead_staged_reruns`: the table returns `RE_EVAL`; `done` + staged still returns `COMMIT_STAGED`.
  - `test_reeval_commit_gc_order_and_restart`: a queue killed after staging commits and then GCs on restart; a sweep row is never GC'd.
  - `test_reeval_failure_blocks_and_halts`: the stage exits 1 → the row is `blocked` with cause `re_eval`, the queue returns `QUEUE_HALT`, and no later row launches.
  - `test_reeval_lock_held_skips`: a held run lock at RE_EVAL time starts no stage, leaves the row `done` (not `blocked`), returns no halt and writes the note; after the lock is released the next pass commits the orphan's staged rows (or re-runs the stage).
  - `test_reeval_dies_with_queue`: the stage's pgid equals the queue's; SIGKILL of the group leaves no stage process.
  - `test_dependents_need_committed_rows`: a P final `done` with staged rows does not release its `cap` row; after commit it does; an S sweep waits for its point record.
  - `test_generated_queues_valid` (moved from Task 23, I5): every P2–P7 queue that `write_grid` writes into `tmp_path` reads with `read_queue`.
  - `test_throughput_halt` (C §6 item 12): ratio 0.6827 → halt with cause `throughput`; a CPU run is unchecked.
  - `test_cpu_stage_env`: `CUDA_VISIBLE_DEVICES == ""`, thread variables 4, `nice -n 10` in the argv.
  - `test_runqueue_cpu_needs_scratch_root`: `--device cpu` without `--root` exits 2; with a scratch `--root` and `--budget` it proceeds.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_queue.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. Keep the seams Phase 2 used: `launch`, `preflight_fn` and `reconcile(rows_state=)`.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): queue eval actions, uncharged CPU rows, bench patterns, --root, throughput halt`.

### Task 23: Grid generator, cells.csv, manifests, amendment-1 draft

**Digest:** D G-5 (RD-D5), G-12, G-14, G-18, G-20, G-21, T-12, T-14–T-16; C G-4 (RD-C4), G-5 (RD-C5), G-15; rulings X0.3, X0.4, X3; plan R4, R16, R19, R21, R22.

**Files:**
- Create: `src/jepa_mu/runner/grid.py`.
- Modify: `tools/gen_configs.py`, adding `--phase grid --g3 results/g3/g3.json [--layers-root DIR] [--results-root DIR]` (default `REPO_ROOT/results`; `cells.csv` goes there), `--micro-batch-override CELL:ARM:N --amendment N` and `--ladder-drop-hfix --amendment N`.
- Test: `tests/runner/test_runner_grid.py`.

**Interfaces — Consumes:** Task 28 `G3Result`, `G3Cell`, `read_g3`; Task 16 `genset.write_set`; Task 9 `category_for`; Task 2 `read_cell_positions`, `SWEEP_LRS`; Task 1 `READINGS`, `load_predictions`.

**Interfaces — Produces:**
```python
def cells_rows(g3: G3Result) -> list[dict[str, str]]
    # RD-D5, R19: always exactly 26 rows (dropped cells in_grid=false; anchors are domain "anchor"), from g3.cells, sorted by cell_id bytes; position = row index; columns position,
    # cell_id, domain, dataset, backbone, in_grid, n_test, epoch_cap, micro_batch_P, micro_batch_S,
    # planned_gpu_h_P, planned_gpu_h_S, planned_sweep_point_h_P, planned_sweep_point_h_S, planned_eval_ckpt_h,
    # planned_att_h (from G3Cell, read by Task 9), then the μ/control columns copied from predictions-v1 = CELLS_COLUMNS
def grid_runs(g3: G3Result, *, layers_root: Path = CONFIGS) -> dict[str, dict[str, dict]]
    # phase -> run_id -> config dict, amendment 1; layers_root holds the datasets layer (R22: the rehearsal's scratch one)
    # RD-C4: sweep points carry lr (SWEEP_LRS), the anchor 1e-3; finals lr null; S sweeps and S finals cap null
def queue_rows(phase: str, runs: Mapping[str, dict]) -> list[dict[str, str]]
    # 05's 6 steps (P sweep -> P lrsel -> P finals -> cap -> S sweep -> S lrsel -> S finals -> rand), then cell
    # position, then point lrA<lrB<lrC or seed; deps: lrsel <- its points; finals <- lrsel; cap <- 3 P finals;
    # S points <- cap; S lrsel <- S points; S finals <- S lrsel; rand none. Categories via budget.category_for;
    # lrsel/cap/p7-reeval `uncharged`. max_resumes: bench 1, train 3 (I3). P6: 6 anchor finals, no sweep.
    # P7: one `p7-reeval` row
def write_grid(g3: G3Result, *, out_root: Path, layers_root: Path = CONFIGS, results_root: Path = REPO_ROOT / "results") -> list[Path]
    # writes results_root/cells.csv FIRST, then validates every config through from_dict(d, cells_csv=that file)
    # (C3), then via genset.write_set: out_root/runs/p{2..7}-*.yaml, MANIFEST-p{2..7}.sha256, out_root/queues/p{n}a.csv;
    # refuses any changed byte
def draft_amendment(g3: G3Result, *, out_dir: Path) -> Path
    # R16: results/g3/amendment-1-draft/{amendment-1-g3-grid-freeze.md, MANIFEST-v1.1.sha256.draft}; the draft
    # manifest = MANIFEST-v1 + amendment + cells.csv + p{2..7}a.csv + the per-phase manifests; READINGS verbatim
def micro_batch_override(spec: str, *, amendment: int, out_root: Path) -> list[Path]
    # RD-C5: CELL:ARM:N re-emits the WHOLE (cell, arm) set, sweep included, under the new amendment number
def drop_continuation(phases: Sequence[str], *, amendment: int, out_root: Path) -> list[Path]   # C G-15, ladder item 3
```
- [ ] **Step 1: Write the failing tests.**
  - `test_rd_d5_cells_csv_positions` (D T-12, via the generator):
    - base adult 0–2, audiomnist 3–5, cifar100 b1/b3 6/7, elecdev 8–10, forda 11–13, helena 14–16, jannis 17–19, pendigits 20–22, sc35 23–25;
    - sc35→sc35b gives 23–25;
    - adult→higgs gives higgs__b1 14, helena__b1 11, audiomnist__b1 0;
    - the header equals `CELLS_COLUMNS`, the four sweep/eval/attentive planned figures included;
    - `read_cell_positions` round-trips, and an L1 drop still gives 26 rows with the dropped cells `in_grid=false` (R19);
    - the swap cases validate: `write_grid` passes its own `cells.csv` to `_check`, so sc35b's `cell_int` 23 is accepted (C3).
  - `test_queue_row_counts` (D T-14): P2 162/180 (2-/3-point); P3 and P4 54/60; P5 162/180 (L1 108/120); P6 6.
  - `test_run_totals` (D T-15): GPU training runs L0 294/342, L1 258/300; finals 198/174; rand 72/63; probed checkpoints 296/260.
  - `test_queue_shape` (D T-16; the `read_queue` check moved to Task 22, I5): every queue has `QUEUE_COLUMNS` as its header, order 0..n−1, dependencies on earlier rows only, `max_resumes` bench 1 / train 3, and no id appears in two phase files.
  - `test_layers_root` (R22): a scratch datasets layer with forda `epoch_cap: 16` gives P sweeps at max 4 epochs and S finals at max 48, and the configs validate.
  - `test_rd_c4_frozen_layer_lrs`.
  - `test_rd_c5_override_needs_amendment`: without `--amendment` the tool exits 2; with it, the whole (cell, arm) set is re-emitted under new hashes.
  - **Review Focus 4** `test_grid_generation_leaves_p1_bytes`: after `write_grid` into a temporary copy of `configs/` and `results/`, `sha256sum -c MANIFEST-p1.sha256` passes there and every p1 file is byte-identical.
  - `test_amendment_draft_readings_verbatim`: every `READINGS` text appears verbatim (27 when this plan was written, more since), and nothing is written under `prereg/`.
  - `test_ladder_drop_hfix`: later phases' seed-0 P configs get `hfix: false` under the amendment; already-started runs are untouched.
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/runner/test_runner_grid.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(runner): grid generator, cells.csv (RD-D5), per-phase manifests, amendment-1 draft (RD-C4, RD-C5)`.

### Task 24: Ledger renderers, weekly report, scoop tool

**Digest:** D G-15, G-16, G-17, §0 item 9, T-18; rulings §3.

**Files:**
- Create:
  - `src/jepa_mu/analysis/gate_blocks.py`, `src/jepa_mu/monitor/weekly.py`, `src/jepa_mu/analysis/scoop.py`;
  - `tools/{gate_block,weekly,scoop_sweep}.py`;
  - `tests/fixtures/scoop/{q1,q8,id_list}.xml`.
- Test: `tests/analysis/test_analysis_gate_blocks.py`, `tests/monitor/test_monitor_weekly.py`, `tests/analysis/test_analysis_scoop.py`.

**Interfaces — Consumes:** Task 28 `G3Result`, `read_g3`; Task 9 `Projection`, `LadderPlan`, `phase_projection`, `CATEGORIES`; `analysis.p1.g2_verdict` :680; `runner.budget.spent_h`; `monitor.disk.check` :118.

**Interfaces — Produces:**
```python
# gate_blocks.py — print markdown; never append to results/gate-ledger.md, tag or switch (D §0 item 7)
def g2_block(verdict, budget_csv, rates_sha: str) -> str
def g3_block(g3: G3Result) -> str          # (i)/(ii) per combination, 25 h test, swaps, micro-batch, caps, one-class domains, shas
def g4_block(sweep: ScoopSweep) -> str     # exact query strings, dates, counts, XML shas, 2610.02344's version
def phase_block(phase: str, proj: Projection, plan: LadderPlan, completeness: Mapping, interim_md: str) -> str
    # §5.5 items 1–7; every human field rendered as "TODO(user): …"
def weekly_block(report: "WeeklyReport") -> str   # tools/gate_block.py {g2,g3,g4,phase,weekly} (D G-15)
# monitor/weekly.py
@dataclass(frozen=True)
class ThermalWeek: median_c: float; p95_c: float; throttled_min: float; derate: float
def thermal_week(gpu_log_all: Path, baseline: Mapping, start: datetime, end: datetime) -> ThermalWeek
@dataclass(frozen=True)
class WeeklyReport:
    thermal: ThermalWeek; spent: Mapping[str, float]   # per category, every CATEGORIES key (0.0 if none)
    projection: Projection | None; disk: DiskState; scoop: ScoopSweep | None
def weekly(budget_csv: Path, gpu_log_all: Path, baseline: Mapping, *, now: datetime,
           projection: Projection | None, disk_check=disk.check, scoop: ScoopSweep | None = None) -> WeeklyReport
    # D G-16: the thermal block, the budget block (spent per category + the G-8 projection, None before G3) and
    # monitor.disk.check; tools/weekly.py [--scoop] prints it; --scoop adds sweep() and its new hits (network, by hand)
# scoop.py
QUERIES: tuple[tuple[str, str], ...]       # (id, search_query) q1–q8, transcribed verbatim from review-1:26–36
def queries(prev_date: date, now: datetime) -> list[dict[str, str]]   # + max_results and submittedDate windows
@dataclass(frozen=True)
class Hit: arxiv_id: str; version: int; title: str; submitted: date; query_id: str
@dataclass(frozen=True)
class ScoopSweep:
    date: date; out_dir: Path; queries: tuple[Mapping[str, str], ...]   # id, search_query, max_results, window
    counts: Mapping[str, int]; xml_sha256: Mapping[str, str]; hits: tuple[Hit, ...]; new: tuple[Hit, ...]
    watched_version: int                                              # 2610.02344's current version
# DiskState is monitor.disk's (disk.py:51–56): level Literal["ok","warn","halt"]; free_b: int; usage_b: int; detail: str
def parse_atom(xml: bytes) -> list[Hit]; def new_hits(prev: Sequence[Hit], cur: Sequence[Hit]) -> list[Hit]
def sweep(out_dir: Path, *, fetch: Callable[[str], bytes], sleep_s: float = 3.0) -> ScoopSweep
    # raw XML + sha256 under results/scoop/{date}/; plus id_list=2610.02344 version check; free arXiv API only
```
**Transcription** (D G-17). Confirm each string against review 1 before pinning it:
- q1 `all:"stability ratio" AND all:"JEPA"`;
- q2 `abs:"stability ratio" AND cat:cs.LG` with `submittedDate:[202601010000 TO <now>]`;
- q3 `abs:"JEPA" AND abs:"transferability"` with max_results 20;
- q4 `abs:"joint-embedding" AND abs:"when pretraining helps"`;
- q5 `abs:"JEPA" AND abs:"before training"`, 2026-only;
- q6 `abs:"JEPA" AND (abs:"time series" OR abs:"tabular")`, over review 1's Sep–Nov 2026 window;
- q7 `abs:"JEPA" AND abs:"predict" AND abs:"benefit"` with max_results 30;
- q8 `all:"JEPA"` from the previous sweep's date.

- [ ] **Step 1: Write the failing tests.**
  - `test_thermal_week_t18` (D T-18): busy temperatures [60,70,80,80,85,90] give a median of 80.0 and a p95 (linear) of 88.75. Two throttled 10 s samples give 0.3333 min. A clock of 1500 ÷ cold 1800 gives a derate of 0.8333.
  - `test_queries_transcribed`: exact strings and windows for a fixed (prev_date, now).
  - `test_parse_atom_fixture` and `test_new_hits`.
  - `test_weekly_report_scope` (D G-16): on fixtures, the report has the thermal block, one spent value per category, the projection (None before G3), and the injected disk state; without `--scoop`, `fetch` is never called.
  - `test_blocks_todo_user_never_write_ledger`: each block contains `TODO(user)`, and the ledger's mtime and bytes are unchanged.
  - `test_scoop_live` marked `network`. It is deselected by `make check` and never run in this phase (§3).
- [ ] **Step 2:** Run `uv run --frozen --offline --no-sync pytest tests/analysis/test_analysis_gate_blocks.py tests/monitor/test_monitor_weekly.py tests/analysis/test_analysis_scoop.py -q`. Expected: FAIL.
- [ ] **Step 3:** Implement. There are no schedulers: the tools run by hand (D G-16, the user's CLAUDE.md).
- [ ] **Step 4:** The same command, then `make check`. Expected: PASS.
- [ ] **Step 5:** Commit `feat: gate-block renderers, weekly thermal/budget/disk report, scoop sweep on fixtures`.

### Task 25: Docs, flags, readings guard, user review page

**Files:**
- Modify:
  - `docs/architecture/02-training.md`: sweep mode and the S truncation rule (R3); hfix mechanics and outcome fields; lr null and the derived layer; the throughput guard.
  - `docs/architecture/04-evaluation.md`:
    - the GPU/CPU stage split (X1), the cache, and the kNN and audit numerics;
    - attentive internals, non-finite features and Arm R (X2);
    - the sidecar and mediator columns.
  - `docs/architecture/05-experiments.md`:
    - the §6.2 schema: `probe_lr` col 33, the 7-key, `val_top1_acc`, `balanced_acc` dropped, `hard_ceiling` verbatim, rand ids in-phase;
    - the row count of 4,884 (B C10);
    - categories, queue rows, uncharged rows, `p7-reeval` (R4), `cells.csv` columns, `position` and its 26 rows (R19);
    - the stale "05 §5.1/§5.2" references (D §0 item 10).
  - `docs/architecture/06-engineering.md`:
    - the queue actions, `rows_state`, the reconcile-table edit, bench patterns, the CPU-stage env, `--root` (R21) and PF07b with `required_derived` (R20);
    - the throughput halt and the new tools;
    - the stale thermal-baseline path (D §0 item 10).
  - `docs/architecture/99-redteam-report.md`: a new "## 10. Phase-3 implementation findings".
  - `docs/00-PROJECT.md` §3.
- Create: `docs/superpowers/phase3-user-review.md`, `tests/test_phase3_readings.py`.

- [ ] **Step 1: Write the doc changes.**
  - Each change goes in the body text, with a `## Flags for red-team` entry and a line in 99 §10.
  - Explain the why for each, in the existing learner-facing style.
  - No new citations.
- [ ] **Step 2: Write `tests/test_phase3_readings.py`.**
  - `test_every_reading_id_in_owner_source`: each `READINGS[rid].owners` file contains `rid`. RD-C1 is exempt and points to RD-D5.
  - `test_user_page_lists_every_reading_in_stakes_order`: every `READINGS` ID appears on the page (the count is read from `READINGS`, never hard-coded), and the reading sections follow `READINGS` sorted by the stakes `Literal`'s order (verdict, seed, g3, secondary, values, bookkeeping, interpretation), so the first four are RD-B1–B4.
  - Run `uv run --frozen --offline --no-sync pytest tests/test_phase3_readings.py -q`. Expected: FAIL until Step 3, then PASS.
- [ ] **Step 3: Write `docs/superpowers/phase3-user-review.md`**, modelled on `phase2-user-review.md`.
  - **"What this is"**, then **"The short version"** table (when / items / your time / what it unblocks).
  - **Each reading** gets its question, the recommendation, why, the cost if wrong, and the cost to change. Before P2's first run the cost to change is one task's rework plus an amendment-1 entry; after it, an amendment that re-runs data, or impossible. The readings are ordered by stakes:
    1. **RD-B1–B4** (`verdict`). Each can flip H1 or H2 at the knife edge. Use B's worked disagreements: order A −0.00218 vs order B +0.00932; two-stage +0.00619 vs fixed −0.00535; 0.566667 vs 0.380952; true-class vs predicted-class bounds 0.5 vs 0.70.
    2. **RD-D5 (with RD-C1)** (`seed`). Positions after a swap: free before P2, impossible after. adult→higgs moves 17 cells.
    3. **RD-D1–D4, RD-D6–D8** (`g3`). The G3 choice and the phase-gate rule.
    4. **RD-B5–B8** (`secondary`). Secondary verdicts: T18's not-estimable vs falsified.
    5. **RD-A8** (`values`). A few runs' values.
    6. **RD-C2–C5** (`bookkeeping`). Training and sweep bookkeeping.
    7. **RD-A2, A3, A4, A7, A9** (`interpretation`). Interpretation only.
  - **Budget headroom, stated plainly** (D §0 items 2–4):
    - At the central estimate, ≤ 180 h closes by 4.9 h: L0-B 175.1/201.8.
    - SC-B's full 9,981-clip val split makes the literal ×0.5 under-project by 3.5 h (178.6/205.3, 1.4 h headroom). Counting row 14 inside the measured epochs saves 3.0 h (175.6/202.3). The SC fix plus high validation gives L0-C (171.8/195.7).
    - G2 debugging is paid out of test (i). The 10 GPU-h escalation point is twice the headroom: beyond ≈ 4.9 h of debugging L0-B fails, and the walk picks L0-C, with SpeechCommands at 25% (180.1 ✗ / 167.1 ✓). Decide the escalation before G2.
    - Arm S decides G3. A censored S pilot is projected at 100% of cap_S. If every pilot is censored, nothing passes (L2-C 223.3/242.4) and the pilot-budget trigger fires.
    - A §0.1's charged CPU probes (1.6–7 h) are already fixed by X1.
  - **Other decisions for the user:**
    - the fingerprint `--replace` before P2 (R13);
    - X8's D < 0.85 rule;
    - that Phase 3 ran no GPU and spent 0 GPU-h;
    - what P2 then costs (≈ 16.2 GPU-h at scenario H; the Global Constraints table).
- [ ] **Step 4:** Run `make check`. Expected: PASS. Then run `env -i HOME=$HOME PATH=$PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen --offline --no-sync python -I -m jepa_mu.mu.verify --hash-only`. Expected: rc 0.
- [ ] **Step 5:** Commit `docs: phase-3 spec changes and flags, readings guard, user review page`.

### Task 26: End-to-end CPU rehearsal (rulings §4, R21, R22)

**Files:** None in the repo. The driver and every output live in the session scratchpad, under `rehearsal-p3/`, which is outside `<repo>/runs`. Every tool gets `--root <scratch>` and `--runs-root <scratch>/runs` (R21), so nothing under the repo's `configs/` or `results/` is written.

**Horizon arithmetic** (forda b1 on real data, R22). forda b1 has 31 tokens and spe 12. Scaling Phase 2's cifar100 b1 CPU rate (≈ 10 s/step at 4 threads, 64 tokens) gives ≈ 5 s/step, so ≈ 60 s per epoch. With the scratch layer's E = 16: warmup 36 steps = 3 epochs, patience 8, floor 11, P sweep 4 epochs, S max 48.

| Rows | Epochs (P-epoch equivalents) | Minutes at 5 s/step |
|---|---|---|
| P sweep, 2 points × 4 | 8 | 8 |
| P finals: s0 to the cap with hfix (16), s1–s2 to their plateau (11–16 each) | 38–48 | 38–48 |
| S sweep, 2 points × 0.25 · cap_S (cap_S ≈ 11–16 epochs) | 5.5–8 | 6–8 |
| S finals, 5 × ≤ cap_S | 55–80 | 55–80 |
| Eval (13 probed checkpoints, 3 rand, 2 sweep records; CPU probes) | | ≈ 15 |
| Child start-up for 18 rows plus the two kill-and-replay restarts | | ≈ 15 |
| **Total** | 106–144 | ≈ 137–174 (2.3–2.9 h) |

So the ≲ 2 h target holds only at ≈ 3.1–4.2 s/step, which is unmeasured for forda. The plateau must fire by epoch 15 (best epoch ≤ 7, JEPA val loss at REL 1e-3) for the continuation to be exercised; on real data that is not guaranteed.

- [ ] **Step 1: Build the scratch phase.**
  - Write a synthetic `g3.json` (L0-B, 2-point sweep, scenario-H rates) with `write_g3`, and a scratch datasets layer: `configs/datasets/` copied, with forda's `epoch_cap: 16`.
  - Run `tools/gen_configs.py --phase grid --g3 <scratch>/g3.json --layers-root <scratch>/configs --results-root <scratch>/results --out <scratch>/configs`, so `cells.csv` lands in `<scratch>/results`.
  - Keep only `forda__b1`'s 18 rows of the scratch `p2a.csv`, renumbered 0–17.
- [ ] **Step 2: Drive the real queue.**
  - Use a scratch driver over `run_queue`'s `launch`/`preflight_fn` seams, as in Phase 2 (ledger 15b r2), with `results_root=<scratch>`. Its `preflight_fn` calls `preflight.pf07b(run_id, root=<scratch>)` explicitly for every train row and returns its lines (the child's own preflight is test-skipped, I17).
  - Settings: `--device cpu`, a scratch `--budget`, children with `JEPA_MU_TEST_SKIP_PREFLIGHT=cpu-only-test`, `CUDA_VISIBLE_DEVICES=""` and `OMP_NUM_THREADS=4`.
  - The order: P sweep lrA/lrB → `lrsel` → P finals s0–s2 (s0 with hfix) → `cap` → S sweep → S `lrsel` → S finals s0–s4 → Arm R s0–s2. Each train row runs its GPU stage on the CPU, then RE_EVAL → COMMIT_STAGED → GC.
  - After the first P sweep row, project the total from its measured s/step with the table above. Past 3 h projected, stop and report before continuing.
  - SIGKILL the driver once during seed 0 after its plateau epoch (or, if the plateau has not fired, during its last epochs; record which) and once during an RE_EVAL, then restart it each time. To land the second kill, poll (bounded, 120 s, 1 s apart) for a run whose `status.json` reads `done` while `runner.run.run_lock_held(run_dir)` is true (only the CPU stage holds the lock then), then SIGKILL the queue's process group; if the stage finishes first, try on the next row. Wait with `run_in_background` or an exit marker, never a `pgrep -f` loop.
- [ ] **Step 3: Expect.**
  - All 18 rows are done.
  - `<scratch>/results/sweeps/forda__b1__{jepa,sup}.json` exist, with derived files whose shas match `<scratch>/results/derived.csv`; the driver's PF07b returns no line on restart.
  - `cell_budgets.csv` holds cap_S. `hfix.pt` exists for s0 if the plateau fired; otherwise `primary_stopped_by=epoch_cap`, e_p = 16, and the continuation is reported as not exercised (Task 12's scripted test covers it).
  - `missing_rows` is empty for every run, and `<scratch>/results/results.csv` holds exactly 198 rows.
  - `features/*.npy` are GC'd.
  - The scratch `budget.csv` holds train attempts only: no uncharged row, no RE_EVAL; each row's `cuda_gpu_s` is the trainer's.
  - The rand note shows equality with P's `init.pt`.
  - `python -I -m jepa_mu.analysis.scorecard --interim p2 --root <scratch>` writes a stamped interim (ρ_TS undefined with one cell) and refuses `scorecard.md`.
- [ ] **Step 4: Run the synthetic full grid.** Write `tests/fixtures/synthetic_grid.py` output to scratch and run `scorecard --root <scratch2>`. Expected: the constructed verdicts (H1–H5 pass, the known tree rows), and the exports regenerate byte-identically on a second run.
- [ ] **Step 5: Check and record.**
  - `sha256sum -c configs/runs/MANIFEST-p1.sha256` → OK; `env -i HOME=$HOME PATH=$PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --frozen --offline --no-sync python -I -m jepa_mu.mu.verify --hash-only` → rc 0; `git status --short` → clean, and the repo's `results/` and `configs/derived/` are byte-unchanged.
  - Record the measured s/step, the wall times, the kills, whether the plateau fired, and any deviation for the controller's Phase-3 ledger.
  - No commit: the rehearsal writes nothing to the repo.

---

## Verification (end-to-end)

1. `make check` passes on the CPU, offline, with the `network` and `gpu` markers deselected.
2. `verify --hash-only` gives rc 0, and `sha256sum -c configs/runs/MANIFEST-p1.sha256` gives OK. `git diff --stat main..HEAD -- $(cut -c67- prereg/MANIFEST-v1.sha256)` is empty.
3. Every `READINGS` ID is in its owner's source and on the user page (`tests/test_phase3_readings.py`).
4. Task 26's rehearsal and the synthetic full-grid scorecard both complete as expected.
5. **Not validated in this phase, by design:**
   - any CUDA path: the GPU stage on cuda, attentive VRAM, extraction speed;
   - the real thread-pin timing (1.6–7 h);
   - the G3 walk on real P1 outputs;
   - the live arXiv sweep;
   - the 75% halt on a real slowdown.

## Out of scope (rulings §3)

- Paper figures and text: B C8's per-domain H3 shares belong to the paper phase.
- Running G3, which needs P1's real outputs.
- Any network call in tests.
- Scheduled or background work.
- Recording the env baseline or tagging `prereg-v1.1`: those are the user's and the controller's, after G3.
