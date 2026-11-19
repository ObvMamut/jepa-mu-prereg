# Phase 3 prep: controller rulings (2026-11-19)

**Inputs.** The four digests in `digests/`, written against `main` at 79adaa8.

**Default.** Every gap's *recommended ruling* in digests A–D is adopted as written. The exceptions are the overrides and cross-digest resolutions below, which take precedence over any digest text.

**Format.** Each ruling gives: what was decided, why, and the cost if wrong.

## 0. Rules that frame the whole phase

- **X0.1 CPU only.**
  - No step of Phase 3 runs anything on the GPU.
  - Every test hides the GPU (`tests/conftest.py`).
  - The CPU rehearsals use the test-only skip outside `<repo>/runs`, exactly as Phase 2 did.
  - The cost if wrong is that the user's review of Phase 2 is bypassed, which is unacceptable. This rule cannot be overridden.
- **X0.2 One implementation per frozen reading, with no switches.**
  - Every `[frozen-reading → user]` gap is implemented with its recommended reading only. No flag, no config key, no alternative code path.
  - Each reading gets a stable ID, `RD-<digest>-<n>` (for example RD-B1), in `analysis/frozen.py` (or in the module that owns it) and in the user review page.
  - If the user rejects a reading, that becomes a code change plus its test before any grid data exists, and it is recorded in amendment 1.
  - *Why:* a switch that can compute both readings makes shopping for a reading possible after the data arrive. With one path, the choice is visibly made blind to the outcome.
  - *Cost if wrong:* a rejected reading costs one task's rework.
- **X0.3 Readings are filed before any grid data exists.**
  - The frozen readings (27 when these rulings were written; later rulings filed more, so the count is always `len(analysis.frozen.READINGS)`, never a constant (99 §10)) go on `docs/superpowers/phase3-user-review.md`, which the plan's last docs task writes.
  - The G3 amendment-1 draft (D G-14) incorporates the confirmed set verbatim, so the readings are timestamped by the `prereg-v1.1` tag before P2's first run.
  - *Cost if wrong:* none, provided the order holds.
- **X0.4 P1 bytes are untouchable.**
  - `configs/runs/MANIFEST-p1.sha256` must keep passing. No P1 config, P1 queue or P1 run-id may change meaning.
  - Every change is additive: optional regex groups, widened types, new files, or code gated on the new kinds.
  - A test runs `sha256sum -c` over the P1 manifest (digest C finding 10).
- **X0.5 The frozen set is untouchable.**
  - `jepa_mu.mu.verify --hash-only` stays at rc 0.
  - No Phase-3 module is imported by the frozen set, and none imports `jepa_mu.mu.predict`. The existing import-graph test is extended to cover the new modules.

## 1. Cross-digest resolutions

- **X1 Where evaluation runs (A G-A1 (b), adopted and extended).**
  - **GPU stage**, inside the run child, before `done`:
    - extraction for every retained checkpoint;
    - the audit views;
    - the attentive fits (on CUDA);
    - the sweep's train+val extraction.
  - **CPU stage:** the linear fits, kNN, the audit null and flag, the S-head number, and row staging.
    - It runs as a queue action (`RE_EVAL`, then `COMMIT_STAGED`, then `GC`), synchronously, before the next launch.
    - It runs as a subprocess with `CUDA_VISIBLE_DEVICES=""`, the G3 thread pin, and no GPU charge.
  - **Extension:** every CPU-only queue row is never charged to the GPU ledger: `lrsel`, `cap`, the CPU eval stage, and the audit's CPU part. Each one declares `charged=False`. Its wall time goes into status.json and events only.
  - *Why:* the prereg says "CPU probes cost 0 GPU-h", and D22 charges whatever holds the GPU slot. A CPU-only row holds nothing.
  - *Cost if wrong:* the GPU idles, uncharged, for < 1% of grid wall time.
- **X2 Arm R (A G-A12 over C G-12).**
  - Arm R is an **eval-only child**: kind `rand`, with an in-phase run id `p{n}-{ds}-{bb}-rand-s{k}` (A C6; 05 P2's order). It has a run dir, `primary.pt` built from `init_seed(cell, Arm.RAND, k)`, and `train_summary.json` (0 epochs, gpu_s 0).
  - Its extraction runs on the GPU, the same device as the other arms.
  - C's bitwise check against `init.pt` of the matching P run is a logged equality event when that file exists. It is never a dependency.
  - `TRAINABLE_ARMS` is unchanged: rand is a separate eval-only path.
  - B's "rand ids are p7-…" is superseded by the in-phase ids.
  - *Why:* one run gives one directory and one set of expected rows, and keeping the device the same keeps the protocol the same.
  - *Cost if wrong:* launch overhead, already projected in row 13.
- **X3 Cell positions after a G3 swap (D G-5 over C G-1).**
  - The position is the 0-based row index in `results/cells.csv`, with the cells sorted by `cell_id` in byte order. It is taken over the full 26-row list *after* any swap and *before* any drop.
  - It is stored in an explicit `position` column.
  - `seed_cell_int` reads `position` for p2–p7 (D T4), and falls back to `GRID_CELLS_PRE_G3` when no `cells.csv` exists.
  - *Why:* pr:2071–2074 is literal: "its 0-based row index in `results/cells.csv`, sorted by `cell_id` in byte order … before any gate-3 drop". C's slot inheritance contradicts "sorted by `cell_id`".
  - Tag `[frozen-reading → user]` (RD-D5).
  - *Cost if wrong:* free before P2, impossible after.
- **X4 `hard_ceiling` in `results.csv` (B C5).**
  - Stored **verbatim**. The 05 §6.2 schema enumerates it, and that wording is more specific and later than ledger ruling 16a c2b ("maps it to epoch_cap"), which this supersedes.
  - The analysis treats `hard_ceiling` as censored wherever it treats `epoch_cap` as censored.
  - *Cost if wrong:* one mapping line.
- **X5 The `results.csv` schema (B G11 + A).**
  - Use B's 33 columns, with `probe_lr` as column 33.
  - The dedupe key is `(run_id, endpoint, probe_seed, layer, checkpoint, metric, probe_lr)`.
  - Add `val_top1_acc` rows (9 per probed checkpoint).
  - Drop `balanced_acc` from the enum.
  - The degenerate flag lives on the rows (B G12).
  - `expected_rows` comes from B G15, extended for hfix and attentive. The totals to check are 198 per grid cell, 66 per anchor cell, and 4,884 overall (4,290 after a drop).
  - A's `runs/{id}/eval/{checkpoint}.json` sidecar (G-A15) is kept as the evidence file. It holds the audit null p99.9, `null_degenerate`, the S-head number, the attentive `n_params`, threads, the eval commit and the cache-meta sha. The rows stay authoritative.
- **X6 Micro-batch (C G-5, C G-14, D G-9).**
  - The P1 fallback becomes a tool: an `-mb128`/`-mb64` run-id group (p1 only), plus `gen_configs --phase p1mb --retry RUN_ID:N`.
  - D G-9's "None halts G3 with 'M4 needed'" now names that tool instead.
  - A mid-grid OOM follows C G-5 (a): an environmental re-execution, then an amendment that re-runs the whole (cell, arm).
- **X7 Budget categories (D G-13 + C G-16).**
  - Use D's row list.
  - Sweep GPU runs charge the category 05:1086–1087 names. The plan writer reads that line and picks the exact spelling within `CATEGORIES`' `prefix/name` form.
  - CPU-only rows are uncharged (X1).
- **X8 Throughput (C G-13).** Adopted. The reference rate, its unit and its location are as C rules. If D < 0.85 at G3, that is reported to the user, not auto-applied.
- **X9 Eval for sweeps (C G-8/G-10 + A G-A13).**
  - The sweep child's GPU stage extracts train+val from the truncation weights.
  - The CPU stage runs `run_protocol(..., probe_seeds=(0,), use_test=False)` and writes the sweep point record.
  - The `lrsel` CPU row calls C's `select_lr` over the point records and writes D's derived files plus `results/derived.csv`.
  - The integer counts and tie rules are C's.

## 2. Analysis readings (B), confirmed as recommended

- **RD-B1** True-class strata.
- **RD-B2** The `resample_cell` draw order as written, plus the order-statistic "MC-fragile" band (report only).
- **RD-B3** Two-stage resampling, with probe seeds nested, everywhere.
- **RD-B4** Drop incomplete cells from the rank statistics, and report them as "incomplete".
- **RD-B5** v̄ = Var\*(Δ\*)/s²_pooled, held at its full-data value in the replicates. Both variances are filed.
- **RD-B6**, **RD-B7** The verdicts for H3 and H4.
- **RD-B8** `frac_unstable_eq` as written.

**Cost if wrong:** B1–B4 can flip a confirmatory verdict. That is why they are filed before any data (X0.3) and listed first on the user page.

## 3. Out of scope for Phase 3

- Paper figures and the paper text (they belong to the analysis or paper phase).
- Running G3 itself. That needs P1's real outputs.
- Any network call in tests. The scoop tool is built and tested on fixture XML, and any live test is marked `network`.
- Scheduled or background work. The weekly and scoop tools are run by hand (D G-16; the user's CLAUDE.md).

## 4. Verification

**Per task:** test-first. Show RED, then GREEN. Run `make check`.

**Final task: an end-to-end CPU rehearsal of a miniature grid phase**, on synthetic data in scratch, through the real queue. It covers:

- an Arm P sweep, then `lrsel`, then the finals with seed-0 hfix;
- then `cap`, then the Arm S sweep, `lrsel` and the S finals;
- then Arm R;
- each with its GPU stage on the CPU, then `RE_EVAL`, `COMMIT_STAGED` and `GC`;
- then `expected_rows` complete, then `scorecard --interim`.

**Plus:** an end-to-end `scorecard` run on a synthetic full grid whose verdicts are known by construction.
