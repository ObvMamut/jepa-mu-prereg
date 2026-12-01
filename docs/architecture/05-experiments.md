# 05 — Experiments: the Run Matrix, Operationalized

**Role:** architecture spec (experiments) · **Date:** 2026-11-09
**Binding inputs:** `research/question/experiment-design.md` (source of truth for datasets,
arms, budgets, endpoints — this document *operationalizes* it and never redefines it),
`research/question/research-question.md` (H1–H5 and all pre-registered thresholds),
`research/question/decision-memo.md` §4–§5 (gates, switch triggers, fallback),
`research/constraints.md` (hardware numbers).
**Companion:** `06-engineering.md` (the substrate this plan runs on: env, src layout,
config system internals, logging, monitoring, tests, laptop playbook).
**Citation discipline:** every arXiv ID below already appears in `research/` files; none is
cited from memory.

---

## 0. What this document is (and is not)

`experiment-design.md` answers *what experiments and why*. This document answers *how they
actually get executed on this laptop, in what order, under what names, with what paper
trail*. The distinction matters for a pre-registered study: the scientific design is frozen
before compute is spent, so the execution layer must be able to prove, months later, that
what ran is what was registered. Everything here is therefore built around three ideas:

1. **Every run has one name, one config file, one directory, and one row-set in
   `results.csv`** — a bijection you can audit with `grep`.
2. **The freeze is mechanical, not ceremonial** — git tags, commit hashes, and content
   hashes, recorded in a document that cannot silently drift (§4).
3. **Gates are cheap and early** — the plan already orders phases
   cheapest-decisive-first; this document adds the explicit go/no-go check at each
   boundary, so a doomed plan dies after hours, not weeks.

If anything here appears to contradict `experiment-design.md`, that file wins and the
discrepancy belongs in §9 (Flags for red-team), not in a silent local fix.

---

## 1. Execution overview

### 1.1 Why this order (the teaching version)

The phase order is inherited verbatim from experiment-design §6 and exists for one reason:
**information per GPU-hour is front-loaded**. P0 costs zero GPU and can kill the whole
question (pipeline trigger). P1 costs ~10 h and retires the two assumptions worth >100 h of
swing (SpeechCommands tokenization cost; tabular slot class) while also checking, via the
CIFAR μ-boundary smoke test, that our μ implementation reproduces the theory's home-regime
behavior — if it cannot, every later number would be uninterpretable. P2 (time series) is
the cheapest complete domain (~14 h) and directly engages the backbone-dependence puzzle of
arXiv:2609.31680, so after ~25 h total we either have a live first domain or an early,
cheap reality check. The expensive blocks (SpeechCommands, tabular) run only after a
two-domain interim picture exists. The anchor (CIFAR-100) runs last because its go/no-go
weight was already carried by the week-one smoke test; the 200-epoch version is reporting
and tie-in, not a gate.

### 1.2 Phases and gates at a glance

```mermaid
flowchart TD
    accTitle: Execution phases and gates
    accDescr: Phases P0 through P7 run in order. Week-one gates G1 to G4 sit between P0, P1 and the grid phases. Each grid phase ends in a quality-control and budget gate. Three standing triggers - scoop, pilot-budget, pipeline - can divert to the fallback question at any gate.

    P0["P0 μ-freeze + pre-registration<br/>(CPU only, 0 GPU-h)"] --> G1{"G1: pipeline frozen,<br/>predictions filed,<br/>μ non-degenerate?"}
    G1 -- "degenerate: user rules" --> FB["USER-RULED SWITCH: fallback question<br/>(trigger fired)"]
    G1 -- ok --> P1["P1 pilot: 8 slot timings +<br/>2 μ-boundary smoke runs +<br/>thermal re-bench<br/>(~10.4 GPU-h + ≈ 5.2 timing pass, est.)"]
    P1 --> G2{"G2: pilot measured;<br/>smoke test reproduces<br/>home-regime boundary?"}
    G2 -- "code bug" --> FIX["debug μ/train code,<br/>re-run smoke (reserve)"] --> G2
    G2 -- ok --> G3{"G3: matrix ≤ 180 h and all-in ≤ 240 h<br/>after the degradation rule,<br/>with ≥2 datasets/domain?"}
    G3 -- "no: user rules" --> FB
    G3 -- ok --> G4{"G4: commit-time scoop<br/>re-sweep clean?"}
    G4 -- "scoop ruled by user" --> FB
    G4 -- ok --> P2["P2 time series: 27 P + 45 S (~14 h)"]
    P2 --> QC2{"QC/budget gate"} --> P3["P3 AudioMNIST: 9 P + 15 S (~15.5 h)"]
    P3 --> QC3{"QC/budget gate +<br/>two-domain interim (read-only)"} --> P4["P4 SpeechCommands: 9 P + 15 S (~45 h)"]
    P4 --> QC4{"QC/budget gate"} --> P5["P5 tabular: 27 P + 45 S (~54 h)"]
    P5 --> QC5{"QC/budget gate"} --> P6["P6 anchor CIFAR-100: 6 P (~30 h)"]
    P6 --> P7["P7 final eval sweep + audits (~5 h)"]
    P7 --> AN["Scorecard: H1–H5 + mediator chain<br/>+ variance decomposition (§8)"]

    classDef gate fill:#dbeafe,stroke:#2563eb,color:#1e3a5f
    classDef warn fill:#fee2e2,stroke:#dc2626,color:#7f1d1d
    class G1,G2,G3,G4,QC2,QC3,QC4,QC5 gate
    class FB,FIX warn
```

The three standing triggers (scoop / pilot-budget / pipeline, decision-memo §5) are
evaluated at every gate and weekly during long phases (§8.3). GPU-hour figures are the
planning numbers from experiment-design §6; **every one of them is replaced by a measured
number at G2/G3 before grid training starts.**

---

## 2. Identity: cells, runs, names

### 2.1 Why naming is a scientific instrument here

With ~208 training runs, 2,664 linear plus 216 attentive probe fits, and a pre-registration that must survive
adversarial reading, "which run is this?" cannot depend on anyone's memory. The naming
scheme below makes every artifact self-describing and collision-free: the run id *is* the
config filename *is* the run directory *is* the join key in `results.csv`. A reviewer (or
a future Claude session) can reconstruct the entire study from filenames alone.

### 2.2 Vocabulary (canonical slugs)

| Entity | Slugs | Notes |
|---|---|---|
| Domain | `ts`, `audio`, `tab`, `anchor` | anchor is outside the 24-cell grid |
| Dataset | `forda`, `elecdev`, `pendigits`, `sc35`, `audiomnist`, `cifar100`; tabular slots are `TAB-1..3` until gate 3, then become their OpenML-name slugs (e.g. `adult`, `helena`, `jannis`) recorded in the gate-3 amendment. Pool-only slugs (alternates, smoke settings) are defined in `03-data.md` §1b.2; slugs are `[a-z0-9]+`, so `sc35-b` is `sc35b` | pinned versions per experiment-design §1 |
| Backbone | `b1` (ViT-Tiny-class), `b2` (Conv/TCN), `b3` (Mixer/MLP) | recipes per experiment-design §3 |
| Arm | `jepa` (Arm P), `sup` (Arm S), `rand` (Arm R) | `rand` is probe-only, near-free |
| Cell | `{dataset}__{backbone}` e.g. `forda__b1` | 24 grid cells = 8 datasets × 3 backbones; anchor cells `cifar100__b1`, `cifar100__b3` |
| Phase | `p0`…`p7` | per experiment-design §6 |

### 2.3 Run naming scheme

```
run_id := {phase}-{dataset}-{backbone}-{arm}-s{seed}[-{suffix}]
```

Examples:

| run_id | Meaning |
|---|---|
| `p1-forda-b1-jepa-s0` | pilot timing run, FordA, ViT family, JEPA arm, seed 0 |
| `p1-cifar100-b1-jepa-s0-mulo` / `-muhi` | the two μ-boundary smoke runs: the predictor init gain of the smallest-gain \|U\| = 0 setting (`-mulo`) and the largest-gain \|U\| > 0 setting (`-muhi`) of 07 D13's init-gain grid, as P0 writes them to `smoke_pair.json` (user ruling 2026-11-09; this replaces "via the mask-ratio knob") |
| `p1-forda-b2-sup-s0-shape` | a P1 shape-pass run: one short timed full-protocol measurement of FordA × B2 × `sup` (P1 below; plan ruling R4) |
| `p2-elecdev-b3-jepa-s2` | grid pretraining run |
| `p2-elecdev-b3-sup-s4` | matched scratch run (5 scratch seeds: s0–s4) |
| `p2-elecdev-b3-jepa-s0-lrA` | LR-sweep tuning run, point A of 3 (§5.3) — **tuning runs never produce `results.csv` endpoint rows** |
| `p6-cifar100-b3-jepa-s1` | anchor run |

Rules:

- Lowercase, hyphen-separated, no free text except the controlled suffixes
  `-lrA/-lrB/-lrC` (tuning), `-mulo/-muhi` (smoke test) and `-shape` (the P1 shape pass).
  - *`-shape` (Phase 2, plan ruling R4; digest 05 G-1; Flag 18).* Without it the run ids
    collide: the shape pass's (b1, `sup`) run of a slot and that slot's Arm S plateau pilot
    would both be `p1-{slot}-b1-sup-s0`, and one name would mean two runs, two configs and one
    directory. The suffix goes on all 40 shape-pass runs (and R16's anchor B3 shape run), and
    the 8 plateau pilots keep the plain id. `runner.plan` enforces the closed list.
  - *The thermal re-bench is a queue row, not a run.* It appears in P1's queue as
    `p1-rebench` (kind `bench`, P1 below). It has no config and no run directory of its own,
    so it is outside this grammar.
- `run_id` is immutable. A failed run that must be re-executed keeps its `run_id`
  (same seed — seeds are never rotated, §7); the old attempt's directory is renamed
  `runs/{run_id}.failed.{n}` and kept (it is evidence, and its GPU-hours still count
  against the budget ledger).
- Evaluation jobs are not runs: a probe fit is identified by
  `(run_id, endpoint, probe_seed, layer, checkpoint, metric, probe_lr)` (§6.1, Flag 23) and lives
  only as rows in `results.csv` plus its sidecar in the owning run's directory (04 §3.5).
- *Phase 3 additions (Flag 23).*
  - **`-mb128` / `-mb64`** are P1 only: the micro-batch fallback after an out-of-memory run at
    256 (ruling X6), `gen_configs --phase p1mb --retry RUN_ID:N`.
  - **Arm R** has its own eval-only runs, `p{n}-{ds}-{bb}-rand-s{k}`, in the phase of its cell
    (ruling X2).
  - **CPU-only bench rows** sit outside the grammar, as `p1-rebench` does. They have no config
    and are never charged to the GPU ledger (ruling X1; 06 §8.1):
    - `p{n}-lrsel-{ds}-{bb}-{arm}` (the sweep's LR selection);
    - `p{n}-cap-{ds}-{bb}` (cap_S), for n = 2–5;
    - `p7-reeval` (P7's re-evaluation).

### 2.4 The cell ledger

`results/cells.csv` is generated at gate 3 and lists all 24 grid cells + 2 anchor cells
with: `cell_id, domain, dataset, backbone, in_grid (bool), n_test, epoch_cap,
planned_gpu_h_P, planned_gpu_h_S, mu_unstable_count, mu_secondaries..., controls...`
(μ columns are copied verbatim from the frozen P0 predictions — the join of predictions
to outcomes happens in analysis code, never by hand).

Rows are sorted by `cell_id` in byte (C-locale) order, the same order as
`prereg/predictions-v1.csv`. A cell's integer position is its 0-based row index in that
order, which is fixed at G3. A gate-3 drop removes rows without renumbering the
survivors: positions are assigned over the full 26-row list before any drop
(controller pin, 2026-11-18). *Why:* the training seed streams (06 §6.2) and the analysis
seeds (04 §7) both key on this integer, so it must not shift when a slot is dropped.

P1 runs come before this file exists, so they key on a separate integer: 1000 + the
training cell's data row in `prereg/predictions-v1.csv` (Phase 2, plan ruling R3; 02 §7.3).
The two ranges cannot meet, so no P1 run replays a grid run's streams.

*As built (Phase 3, `runner.grid`; RD-D5, rulings X3 and R19; Flag 23).*

- **Always 26 rows.** A slot dropped at L1 keeps its three rows with `in_grid=false`, as the two
  anchors do. That is the prereg's "full 26-row list" (pr:2071–2075), and it departs from digest
  D G-20, which left dropped rows out. *Why:* a position can then always be checked against the
  file it came from.
- **After a swap** (an SC variant or an alternate), the row index is taken over the post-swap,
  pre-drop list, re-sorted by `cell_id`. It is stored in an explicit **`position`** column, which
  `seed_cell_int` reads for p2–p7. Before G3 it falls back to `GRID_CELLS_PRE_G3`. This is RD-D5,
  the prereg's literal wording. It agrees with slot inheritance for the SC swaps, and moves 14 or
  17 cells for the alternates that land elsewhere in byte order (digest D T-12). It is free
  before P2 and impossible after.
- **The columns**, in order (`grid.CELL_COLUMNS`):
  `position, cell_id, domain, dataset, backbone, in_grid, n_test, epoch_cap, micro_batch_P,
  micro_batch_S, planned_gpu_h_P, planned_gpu_h_S, planned_sweep_point_h_P,
  planned_sweep_point_h_S, planned_eval_ckpt_h, planned_att_h`, then the prediction columns
  copied verbatim from `prereg/predictions-v1.csv`. The four `planned_*` columns after
  `planned_gpu_h_S` are G3's per-cell plan, which the phase gates compare measured spend against
  (RD-D8, ruling R-T9a). `in_grid` is written as exactly `true` or `false`.

---

## 3. Config file convention

The rationale for the config *system* (plain YAML + typed dataclasses, no Hydra) lives in
`06-engineering.md` §3. Here is the convention the experiment layer sees:

```
configs/
  base.yaml              # trainer defaults: optimizer, AMP, checkpoint cadence, logging
  datasets/{slug}.yaml   # data manifest ref, tokenizer, mask spec, classes, epoch cap, n_test
  backbones/{b1,b2,b3}.yaml
  arms/{jepa,sup,rand}.yaml
  runs/                  # GENERATED: one fully-resolved YAML per run_id (flat, no includes)
```

- A run's config is produced by `tools/gen_configs.py` as
  `deep-merge(base ← datasets/X ← backbones/Y ← arms/Z ← per-run fields)` and written to
  `configs/runs/{run_id}.yaml`. **The resolved file is flat and self-contained** — you can
  read one file and know everything about the run, with no include-chasing.
- Per-run fields are exactly: `run_id`, `seed`, `lr` (the sweep winner, §5.3), `phase`,
  (scratch arms only) `compute_cap_gpu_s` (§5.4), and (the two P1 smoke runs only)
  `pred_init_gain`. Of these, `lr` and `compute_cap_gpu_s` only exist mid-grid, so they
  are not in `configs/runs/`: the runner writes them to `configs/derived/` (see "Two
  layers" below).
  - `pred_init_gain` is the gain g of the selected setting, copied from
    `prereg/mu-v1/smoke_pair.json`: `mulo_gain` for `-mulo` and `muhi_gain` for `-muhi`.
  - The runner multiplies `in_proj.weight` and `out_proj.weight` by g once, after
    initialization and before the optimizer is built (07 D6; 02 §1.8).
  - Every other run omits the field, which means 1.0, and the runner asserts it.
  - The anchor's P6 runs use the D6 init, std 0.02.
- The generated set for the grid is a **gate-3 artifact**: committed in one commit, listed
  file-by-file with SHA-256 in the gate-3 pre-registration amendment (§4.4). After that
  commit, editing a run config requires a new amendment — there is no such thing as a
  quiet config tweak.
  - **Two layers (pre-freeze closure).** G3 freezes `configs/runs/*.yaml` with every
    field except `lr` and `compute_cap_gpu_s`. Those two are written by the runner to
    `configs/derived/{run_id}.json` (sweep winner; cap_S) when they become known. Each
    derived file's sha256 is recorded in the ledger when written. The preflight checks
    the frozen layer against the G3 manifest and each derived file against its ledger
    record. *Why:* the preflight demands a G3 hash, but these two values only exist
    mid-grid, so every Arm S run would otherwise be refused.
  - **P1's configs (Phase 2, plan rulings R12 and R19, and a ledger ruling from the Task 2
    review; Flag 19).** P1 runs before G3, so its configs are pinned by their own manifest,
    `configs/runs/MANIFEST-p1.sha256`, which preflight check PF07 reads (06 §7.3).
    `tools/gen_configs.py` writes them in two phases. `p1a` (51 configs: the smoke pair, the 8
    timing runs, the 40 shape runs and R16's anchor B3 shape run) exists now. `p1b` (the 8
    Arm S plateau pilots) is generated mid-P1, because the tabular pilots' ceiling is the
    time-cap that P1 itself measures (digest 05 G-21). *Two rules, and why:* the generator
    refuses to overwrite a pinned config whose bytes differ (changing a pinned config is a
    deliberate delete, never a side effect), and rewriting the manifest for one phase **never
    re-hashes the other phase's files**: it carries their entries over after checking the files
    still match them. Otherwise regenerating `p1a` after someone edited a `p1b` file would
    silently pin the edit. P1 has no derived layer: its LR is the fixed 1e-3 of the unswept
    runs (02 §9, A25) and no P1 run sets a compute cap, so both values sit in the committed
    file.
- At launch, the runner copies the resolved config into `runs/{run_id}/config.yaml` and
  records its hash in `runs/{run_id}/meta.json`; the copy is what the run actually reads.
  **Why the copy:** if a bug is ever found in `gen_configs.py`, we can prove which runs
  executed under which exact bytes.

**Why no CLI overrides anywhere:** a shell-history override is invisible to the
pre-registration audit trail. Every knob either lives in a committed YAML file or does not
exist. (This is the operational half of the forking-paths defense — review 1 §4.4.)

---

## 4. Pre-registration freeze mechanics

### 4.1 Why the mechanics are this heavy

The study's core claim is "predictions were filed *before* any GPU run." That claim is only
as strong as its paper trail. Everything below is local and free (constraints.md: no
services, no credentials) and takes under an hour of work; it buys the ability to hand a
skeptic a commit hash and a set of content hashes and say: *check them yourself*.

### 4.2 What gets frozen, in two stages

**Stage A — gate 1 (the μ-freeze, before any GPU run).** Frozen artifact set:

1. **μ pipeline code**: the **computed transitive in-repo import closure** of
   `jepa_mu.mu.*` (predict, verify, reader, spectrum, predictor_side, aggregate, controls), plus
   `src/jepa_mu/data/tokenizers.py` and `masks.py`, plus every file under `configs/mu/` and
   `configs/backbones/`. It is computed by `jepa_mu.mu.verify.frozen_paths()` (Task 13), not
   listed by hand, so §4.3's `sha256sum` step takes its file list from that function.
   *Why:* the pipeline includes its inputs' definitions, or the freeze is a fiction, and
   `models/recipes.py` turns the hashed YAML into μ's d_fam, pred_dim and std, so it is an
   input too. A hand-written list would miss it, and the hostile re-run would no longer
   be a re-run of what was hashed (01 §6.6 item 7; 01 Flag 24).
2. **Pipeline spec**: tokenizer and mask tables (experiment-design §2), aggregation
   statistic (= unstable-mode count, primary), the pre-listed secondaries (max μ,
   fraction μ > 1) and side-ablated variants (data-only, predictor-only).
3. **Predictions**: `prereg/predictions-v1.csv` — one row per (dataset-candidate ×
   backbone), produced by running the frozen pipeline on CPU. **Candidate-pool rule:**
   the rows are exactly those of **`03-data.md` §1b, the authoritative pool** (37 slugs:
   8 primary, 1 anchor, 11 alternate, 17 smoke — 7 mask-ratio rows, report-only, and 10
   predictor init-gain rows, the G2 candidates; 77 CSV lines), not a list kept here. It contains the 8
   primary slots *and every pre-listed alternate* from experiment-design §1
   (StarLightCurves, Wafer, TwoPatterns, Crop, MelbournePedestrian, SpokenArabicDigits,
   the SC-v2 12-class view — which is 11 classes, slug `sc11` — and the next-cheapest
   T-JEPA tabular sets, which resolve to Higgs and ALOI), plus the anchor, plus — for
   SpeechCommands — **all three pre-listed variants** (SC-A full, SC-B 50% subsample,
   SC-C 25% subsample, subsample seed 0 — `03-data.md` §6), plus both smoke grids' settings
   (B1 only), and `smoke_pair.json`, which names the selected G2 pair (07 D13). The tokenizer, mask, p_tgt and split of every row are pinned in §1b before
   the freeze; a row added after P0 is a deviation.
   *Why:* gate 3 may swap a slot based on pilot timing; because every swap target's
   prediction is already filed, no swap can ever require a post-hoc μ computation. This is
   what keeps the pre-registration intact under slot changes.
4. **Thresholds**: the H1–H5 quantitative predictions and falsification criteria, copied
   verbatim from `research-question.md` §4 into `prereg/preregistration.md`, together with
   the H2 sign-threshold calibration rule (home-regime boundary + CIFAR anchor cell,
   frozen before grid runs) **stated explicitly as a two-stage freeze** — rule at gate 1,
   numeric θ\* instantiated at gate 3, never revised (04-evaluation §7.3). As ruled on
   2026-11-09, θ\* is in `frac_unstable` units, and the rule is calibrated on the paper's
   tabular boundary (Fig. 4) plus 07 D13's init-gain smoke pair, which gives θ\* = 0. It is
   recorded at gate 3 only if G2 passes (04 Flag 9 notes what this implies for H2).
   *Superseded at the second checkpoint (user ruling 2026-11-09; 07 D13, §8 item 12):*
   the freeze is **single-stage**. θ\*_dom is the median `frac_unstable` of each domain's
   primary cells, computed from μ alone at P0 and frozen at gate 1, in
   `predictions-v1.csv` (`theta_star_domain`, `h2_predicted_positive`) and quoted in
   `prereg/preregistration.md`. The smoke pair no longer sets it, and no later gate
   recomputes it.
5. **Controls**: computed values of the H5 trivial baselines per candidate cell (dataset
   size, spectral-decay slope, intrinsic dimension via MST estimator — arXiv:2606.03338)
   — these are CPU quantities and freeze with the predictions so no control can be
   "re-tuned" after outcomes are visible.
6. **Recipe parametrization** (red-team addition 2026-11-09; amended Phase 1 Task 2):
   - the three backbone families' predictor dims and depths;
   - the predictor init distribution (`07-mu-estimator.md` D6), and the pre-listed
     init-gain grid for the two smoke runs (07 D13);
   - the EMA schedule (m₀ = 0.996 → 1.0, linear over the epoch cap).

   The predictor dims and the init distribution are μ's predictor-side inputs
   (`01-model.md` §4; 07 D5–D6). The depths and the EMA schedule are frozen recipe pins
   that do not enter μ (07 D5, D12; Flag 10). All of them must be in the frozen set, or
   the predictions' provenance is incomplete.
7. **Measurement protocol** (red-team addition 2026-11-09): the frozen endpoint and
   mediator definitions of `04-evaluation.md` copied into the prereg — probe
   architecture + fixed layer + the 3-point LR grid, kNN config, retrieval-audit
   procedure (mask seeds 1001/1002), snapshot cadence + medprobe subset seeds, the
   realized-count definition (κ = 1, t = epoch 5), the L1 early-rank-slope window
   (epochs 0–5), the one-epoch-diagnostic window (epoch 1), and the report-only leverage
   diagnostic (04-evaluation §7.2). H1–H5 are scored on these instruments; they freeze
   with the thresholds.
8. **AudioMNIST license-contingent swap rule** (red-team addition 2026-11-09): the
   license recorded at download; if it proves research-restrictive, AU-2 swaps to a
   pre-listed alternate under the standard logged-deviation procedure (`03-data.md`
   §2.2 + Flags) — the rule itself is prereg text so the swap can never look ad hoc.
9. **Training protocol** (closure register, 2026-11-18). The [PIN:G1] rules of
   `02-training.md` are copied into prereg §10.7. That covers:
   - the loss and target normalization (§1.1);
   - the optimizer, weight-decay groups, LR schedule formula, batch and the
     gradient-accumulation fallback (§1.2);
   - the epoch and mask-draw definitions (§1.3);
   - the EMA schedule and its index (§1.4);
   - the validation split and its mechanics (§1.5);
   - the plateau rule and the fixed-horizon re-read (§1.6);
   - the Arm S recipe, augmentation = none, and cap_S accounting (§2.1–§2.2);
   - the LR-sweep protocol (§4.2);
   - snapshot cadence and step rule (§6.2), precision (§7.1), the divergence policy and
     the seed scheme (§7.3).

   Values only gate 3 can fill are frozen here as *rules* and instantiated in amendment
   1: the tabular epoch caps, the per-(cell, arm) micro-batch, the sweep grid size and
   the SC variant. *Why:* the question itself promises "plateau-stopped,
   total-compute-matched, equal-tuning-budget arms" (research-question, the
   question statement), so the rules that implement those words must be as frozen as the
   thresholds. Without this item nothing carried them into the freeze.

**Stage B — gate 3 (the grid-freeze, after the pilot, still before any grid run).**
Frozen: final slot membership (which named candidates fill TAB-1..3, the SC variant),
`configs/runs/*.yaml` for the whole grid, `results/cells.csv`, the queue order
(`queue.csv`), the per-cell epoch caps, and the degradation ladder (§5.6). Stage B is an
**amendment** — it never modifies a Stage-A file.

### 4.3 How the freeze is recorded (exact procedure)

The subtlety: a document cannot contain the hash of a commit that contains the document.
The ordering below resolves it — *hashes certify files, the commit certifies the document,
the tag certifies the commit*:

1. Compute SHA-256 of every file in the frozen set:
   `sha256sum <files> > prereg/MANIFEST-v1.sha256` (sorted, relative paths).
2. Write `prereg/preregistration.md`: the thresholds (§4.2 item 4), the pipeline spec, the
   predictions table (inlined or referenced by hash), and the full contents of
   `MANIFEST-v1.sha256`.
3. `git add` the frozen set + manifest + prereg doc; **one commit**, message
   `prereg: freeze mu pipeline + predictions (gate 1)`.
4. `git tag -a prereg-v1 -m "<commit hash>; <date -u>; sha256(MANIFEST-v1)=<hash of the manifest file itself>"`
   — the annotated tag stores the commit hash and the manifest hash in its message.
5. Append the tag name, commit hash, and UTC timestamp to `results/gate-ledger.md`
   (§5.5) — the one place where all gate events accumulate.

Verification later is mechanical: `git verify-tag` is not needed (no signing
infrastructure); `git show prereg-v1`, then `sha256sum -c prereg/MANIFEST-v1.sha256` at
that commit must pass bit-for-bit.

**Honesty note (also in §9):** a local git timestamp is good evidence, not proof — a
determined forger can backdate commits. Pushing the tag to a private free remote is a
freeze step (prereg §2, step 5): an independent server records the receipt time, and the
user names the remote at freeze time. OpenTimestamps on the manifest stays optional (free,
but an external service) and is not assumed. The paper will describe exactly what was done
and claim no more.

### 4.4 Amendments

Amendments are **append-only**: `prereg/amendment-{n}-{reason}.md` + an updated manifest
`MANIFEST-v1.{n}.sha256` + tag `prereg-v1.{n}` (same procedure as §4.3). The gate-3
grid-freeze is amendment 1. Any later deviation (a dataset swap under the pre-listed
alternates rule, a degradation-ladder activation) is its own numbered amendment stating
*what changed, why, which pre-listed rule authorized it, and what was already observed at
the time*. The last clause is the anti-fooling device: an amendment filed after seeing
partial results must say so, and the analysis treats anything it touched as exploratory.

Every amendment is drafted by the executor and takes effect only after the user approves
it in writing. The approval is its own ledger line (date, approver, amendment number).
This covers amendment 1 (G3) and every ladder activation. If the user refuses
amendment 1 at G3, G3 applies the next degradation level instead and nothing else
changes (executor reading — for user confirmation at G1).

A training-code bug found mid-grid is fixed on a new commit and filed as an amendment.
The amendment lists the affected runs (those whose code path the fix touches) and what
had been observed. The affected runs are re-executed from step 0 with their original
seeds, funded from the reserve, and unaffected completed runs stand. The preflight
accepts a new `code_commit` only for a run config that carries the amendment number.

---

## 5. Phase-by-phase execution plan

Planning hours below are experiment-design §6's numbers (the source of truth); G3 replaces
them with measured ones. "QC gate" = the standard per-phase checklist in §5.5.

*Reading old references to this section (digest D §0 item 10; Flag 23).* This document has no
§5.1 or §5.2. The phases are named sections (P0 … P7), and the numbered subsections start at
§5.3. The gate ledger is append-only, so its stale references are corrected here:

- `results/gate-ledger.md` line 630's "05 §5.1–§5.2" means **this section's P1 and its "Gate
  G2" block**.
- Lines 27 and 46 ("05 §5.1") mean **§4.3**. The ledger itself already records that correction
  (its lines 577–579).

The phase-gate checklist is §5.5.

### P0 — μ-freeze + pre-registration (0 GPU-h, ~2–3 days of CPU/paperwork)

- **Runs:** none on GPU. CPU jobs: download + manifest-hash all candidate datasets
  (`data/` with per-file SHA-256 manifests; published train/test counts re-verified at
  download time and recorded — experiment-design §1); compute μ + secondaries +
  side-ablations + H5 controls for the full candidate pool; write predictions CSV.
- **Gate G1 (go/no-go):**
  - Freeze procedure §4.3 completed (tag `prereg-v1` exists).
  - **Pipeline trigger check:** the unstable-mode count is non-degenerate across the
    candidate grid — not all-zero and not all-saturated, *and* the same holds for every
    pre-listed secondary (decision-memo §5 trigger 3). If degenerate under every
    statistic: **switch to fallback** having spent 0 GPU-h.
    - *As ruled 2026-11-09 (07 D9, §8 item 2; glossed in decision-memo §5).* A primary
      cell is saturated iff `frac_unstable` ≥ 0.99 (on the unrounded 64-draw mean) and
      zero iff `unstable_count` == 0.
    - The trigger fires iff all 24 primary cells are saturated, or all 24 are zero. G1
      reads `trigger_fires` in `prereg/mu-v1/degeneracy_report.json`.
    - The switch to the fallback stays the user's call. The I.8 readout
      (`frac_unstable_eq`) is report-only and never enters it. *Source of "the user's
      call":* plan Task 14 Step 7, not decision-memo §5, which says "Switch to the
      fallback if any of these fires" (07 D9).
  - **θ\* filed:** `predictions-v1.csv` carries `theta_star_domain` for every `ts`,
    `audio` and `tab` row, and the three values (one per domain) appear in
    `prereg/preregistration.md` (07 D13; 04 §7.3).
  - **Smoke pair selected:** `smoke_pair.json` names `-mulo` and `-muhi` (07 D13). If its
    `pair` is `null`, there is no G2 smoke test to run as pre-registered. The escalation
    goes into the gate ledger and to the user before any GPU time, and the user picks at
    G1 between {run G2 without the smoke test, recorded as a gap in the ledger and the
    paper; fallback} (user decision, 2026-11-18, closure Q8).
  - μ determinism test passes (bitwise-identical outputs on two runs — 06 §7).
- **Output:** `prereg/` tree, `predictions-v1.csv`, dataset manifests.

### P1 — pilot: timings, smoke test, thermal re-bench (~10.4 GPU-h, + ≈ 5.2 timing pass)

- **Runs:** (a) 8 timing runs, one per primary slot, `b1`, `jepa`, seed 0, ≤30 epochs —
  these measure img/s, epoch wall-clock, peak VRAM, and dataloading overhead per slot on
  *this* GPU; (b) 2 μ-boundary smoke runs on CIFAR-100 (`-mulo`/`-muhi`, mask-ratio knob
  pinned to straddle the published boundary of arXiv:2610.02344), 75 epochs, with full
  mediator logging; (c) 1 h sustained thermal re-bench (`tools/bench_gpu.py` variant,
  06 §5) to set the measured throttle discount.
  - *As ruled 2026-11-09 (07 §8 items 1 and 7).* (b) varies the **predictor init gain**,
    not the mask ratio.
  - "The published boundary" is the paper's tabular boundary (Fig. 4) plus 07 D13's
    pair. The two runs use the pair's gains from `smoke_pair.json`, through
    `pred_init_gain` (§3), on the anchor's mask and data. Each is still one B1 run of
    75 epochs (≈ 1.7 h, 3.4 GPU-h for both, unchanged).
  - The B1 training-memory envelope does not depend on the init values, so peak VRAM is
    unchanged: 1.12 GiB at batch 256.
  - **The full-protocol timing pass** (user decision, 2026-11-18, closure Q7; cost
    ≈ +5.2 GPU-h, an estimate). Every timing run measures the full protocol, with
    validation (every epoch, on the full val split), snapshots and checkpoint writes
    inside the timed loop, and timing runs never plateau-stop. The pass covers all 3
    backbone families × both arms, and adds one Arm S plateau run per slot.
    - **The shape pass** (controller pin, 2026-11-18, from closure register §4 budget
      assumptions). Besides the 8 B1/`jepa` timing runs above, every other
      (backbone × slot × arm) combination gets one short timed run: 40 runs, each
      200 optimizer steps (one epoch, if the slot's epoch is shorter) followed by one
      validation, one snapshot and one checkpoint write, ≈ 2 min each. Together with
      the 8 timing runs this gives every (family × arm × slot) one timed full-protocol
      measurement, which is what G3 needs for the per-epoch times, the tabular
      time-cap and the per-(cell, arm) micro-batch (02 §1.2). Budget: ≈ 1.8 GPU-h
      with the validation additions (estimate).
    - **The Arm S plateau runs** (controller pin, 2026-11-18, from closure register §4
      budget assumptions). One per slot, `b1`, `sup`, seed 0, under Arm S's own
      plateau rule with the slot's planned epoch cap as the ceiling (for tabular
      slots, the time-cap above). Each records its plateau epoch and the share of that
      ceiling it used, which G3 uses to project Arm S. Budget: ≈ 2.2 GPU-h for the 8
      runs (estimate). A pilot that reaches its ceiling without a plateau stop is
      projected at **100% of cap_S** for that slot, and tabular pilots use the
      time-cap computed first (executor reading — for user confirmation at G1).
    - *Provenance.* The register's budget scripts take the pass's total (+5.2 GPU-h
      = 1.2 validation in the timing runs + 1.8 shape pass + 2.2 plateau runs) as one
      input and state no datasets or epochs. These two rules are therefore written
      from the §4 row-3 split and the 05/06 audit's T3 pass (200 steps, 1 validation,
      1 snapshot per combination, ≈ 2 min), not from a script. If measured costs
      differ, G3 re-projects from the measured values.
    *Why:* the budget re-derivation (closure register §4) finds that the plan fits the
    caps only if these rates are measured, not assumed equal to B1's. Arm S's real use
    of its cap_S is the largest unmeasured risk: if Arm S trains to its full cap, no
    degradation combination passes. B2 and B3 at 1.25–1.5× B1 would also move G3's
    choice.
- **As built in Phase 2 (plan rulings R12–R16 and ledger rulings; Flag 19).** Phase 2
  spent **0 GPU-h**. The P1 it prepares is ≈ **15.6 GPU-h** (the ~10.4 GPU-h of rows 1–3
  plus the ≈ 5.2 GPU-h timing pass; 5.2% of the 300 GPU-h budget), with peak VRAM projected
  at ≤ 1.82 GiB against 3.3 GiB usable. These are the plan's estimates, not measurements.
  Before P1, the phase smoke (06 §7.2) costs ≈ 0.5–2 GPU-h (estimate, unmeasured: 50 shapes ×
  ~50 steps + a resume replay + per-child start-up, then the probes and the GPU determinism
  test), charged to `reserve/phase-smoke`; P1 + smoke ≈ 16–18 GPU-h ≈ 5.4–5.9% of the 300
  GPU-h budget.
  - *Horizons (R12).*
    - Timing runs: an LR/EMA schedule of their own 30 epochs, never plateau-stopped, with 2
      forced checkpoints at epochs 10 and 20, so checkpoint I/O is inside the timed loop.
    - Shape runs: `max_steps = min(200, spe)` on a 1-epoch schedule, then 1 validation,
      1 snapshot (`jepa` only) and 1 checkpoint write.
    - The smoke pair: 75 epochs, fixed horizon.
    - The Arm S plateau pilots: Arm S's plateau rule, with ceiling = cosine length = the
      slot's planned P cap (TS 300, AudioMNIST 100, SC 80; for tabular slots, the time-cap
      computed mid-P1).

    *Why a timing run uses its own 30-epoch schedule, not the cell's full one:* the cost of a
    step does not depend on where it sits in the schedule (digest 05 G-3), so a schedule the
    run actually finishes measures the same rate. *Cost if wrong:* the timing runs repeat.
  - *The rate G3 reads (R13).* Steady-state s/epoch = the **median full-protocol epoch wall
    time over epochs 6..N**, where full protocol includes validation, snapshots and checkpoint
    I/O (02 §8.6). The full-run mean and the epochs-1–5 mean are recorded beside it. *Why from
    epoch 6, and why a median:* epochs 1–5 each carry 4 quarter-epoch snapshots, and the first
    also starts the loader workers, so they are slower by construction; the median is robust
    to the occasional epoch that holds a checkpoint (digest 05 G-8). A shape run is projected
    to a full epoch from its own per-step, validation, snapshot and checkpoint times
    (`analysis.p1`), which charges one of each to every projected epoch (conservative).
  - *The thermal re-bench (R14).* A 3600 s loop of `tools/bench_gpu.py`'s TinyViT training
    step at batch 256 in bf16, logging img/s per 10 s window; D = min(1, median img/s over
    minutes 40–60 ÷ median over minutes 0–5). The model is a verbatim copy in
    `monitor/rebench.py`, because `bench_gpu.py` is kept unchanged and cannot be imported.
    *Why the same model:* ED row 3 asks for "a re-run of `tools/bench_gpu.py`", and the result
    stays comparable with the 2026-11-08 bench, now under the new driver. The tool refuses to
    start without `--i-confirm-gpu`. It charges every attempt to the budget ledger under the
    next free attempt number, and a setup failure that used no GPU charges nothing (ledger
    ruling, Task 13 review). Its queue row has `max_resumes` 0: a restarted re-bench no longer
    starts on a cold GPU, so a failed one waits for a human.
  - *No test split (R15).* P1 never reads a test split, and the S-pilot head's raw test
    accuracy is skipped. *Why:* P1 produces no endpoints, and the test split is "touched
    once" (03 §0). A test replaces `test.npz` with garbage to prove the loader never opens it.
  - *Two measurement-only additions (R16, for the user's review).* (1)
    `p1-cifar100-b3-jepa-s0-shape`, because the anchor's B3 is otherwise never timed before P6
    (≈ 2 min, an estimate, like every shape run's). (2) An eval-timing pass on both smoke runs' weights:
    pooled extraction of train and val, then the 9 linear CPU fits on train scored on val;
    only seconds are kept. *Why:* row 13 (evaluation) otherwise enters G3 at its planning
    value, unmeasured (digest 04 G21). Both change no protocol and can be dropped. The pass
    loads each smoke run's `primary.pt` (its best-epoch weights; `analysis.p1.eval_timing`),
    not the "final checkpoints" the plan's R16 names. Accepted (controller ruling, Flag 21):
    the timing does not depend on the weight values, and only seconds are kept.
  - *The queue (`configs/queues/p1a.csv`, 53 rows; as built, ledger rulings from the Task 16a
    report and the Task 14b review; Flag 21).*

    | Order | Row | Kind | `depends_on` | `max_resumes` | Budget category |
    |---|---|---|---|---|---|
    | 0 | `p1-rebench` | bench | none | 0 | `row3/rebench` |
    | 1, 2 | the smoke pair `-mulo`, `-muhi` | train | none | 3 | `row2/smoke-pair` |
    | 3 | `p1-evaltiming` | bench | both smoke runs | 1 | `row1/eval` |
    | 4–11 | the 8 timing runs | train | none | 1 | `row1/timing` |
    | 12–52 | the 41 shape runs (40 + R16's anchor B3) | train | none | 1 | `row1/shape` |

    - *Why this order.* The re-bench comes first so it starts on a cold GPU. The smoke pair
      comes before any timing, because a G2 code fix would invalidate every later timing.
      `p1b.csv`, the 8 plateau pilots, follows once the tabular time-caps exist.
    - *Why `max_resumes` differs by row.* 1 for timing, shape and eval-timing rows, because a
      crash that recurs on one re-run makes the slot infeasible (A12); 3 for the smoke pair and
      the pilots (06 §8.1); 0 for the re-bench, which cannot resume on a cold GPU.
    - *The eval-timing row (R16).* `p1-evaltiming` is the bench row that runs
      `tools/eval_timing.py --i-confirm-gpu`, which calls `analysis.p1.eval_timing` on both
      smoke runs' `primary.pt` and writes the seconds to `results/p1/eval_timing.json`. It is
      the only queue row with a `depends_on`: it reads both smoke runs' weights, so a failed
      smoke run holds it back instead of letting it fail on a missing file. It writes no `status.json`
      heartbeat (like the re-bench), the queue's bench timeout supervises it, and the queue
      charges its wall time to `row1/eval`; the tool charges nothing itself.
    - *Which flags a bench row gets (14b M1).* Each bench row's tool is declared in
      `runner.queue.BENCH_COMMANDS` as a `BenchCommand(argv, flags)`, and the queue forwards
      only the operational flags that tool accepts: `--budget` for the re-bench, which charges
      itself, and `--device`, `--data-root` and `--runs-root` for the eval-timing pass, so a
      `--device cpu` rehearsal queue runs it on the CPU. *Why:* a tool given a flag it does not
      define exits 2, which the queue reads as a refusal and stops on.
  - *How an S pilot reports its ceiling.* A pilot that never plateaus stops at its
    `max_epochs` and records `stopped_by = hard_ceiling`, Arm S's name for its epoch horizon
    (02 §1.7); a shape run records `max_steps`.
- **Gate G2 (go/no-go):**
  - All 8 slots measured; any slot that fails to download/parse → pre-listed alternate
    substituted (logged; its prediction is already filed per §4.2).
  - **Smoke test:** the `-muhi` run shows rank growth and the `-mulo` run shows
    collapse-side behavior in the mediator logs, in the direction the theory's home
    regime mandates. Failure here means *our code is wrong, not the theory*
    (experiment-design §1, anchor rationale) → debug and re-run from the reserve (240 h − the all-in projection, ≈ 38 h at the central estimate);
    the executor cannot waive this gate.
    - **The pass statistic** (user decision, 2026-11-18, closure Q8). G2 passes iff
      both smoke runs finish 75 epochs with finite losses, **and** `-muhi`'s
      early-rank slope (epochs 0–5) is greater than `-mulo`'s, **and** `-muhi`'s
      realized unstable count at epoch 5 is greater than `-mulo`'s.
      - *As built (`analysis.p1.g2_verdict`; ledger rulings from the Task 15a review;
        Flag 19).* The verdict gates on **exactly** these three conditions. "Finish 75 epochs
        with finite losses" = 75 epochs trained, `stopped_by = epoch_cap`, and rows 1–75 with
        every train loss and validation loss finite. Both comparisons are strict, so a tie
        fails, and a slope or count that cannot be computed cannot be greater, so it fails
        too. The number of points the slope was fitted on is recorded as a **non-gating
        note** when it differs from the pinned cadence's 21. *Why not a fail reason:* the
        frozen text names no point condition, and adding one would change the statistic. A
        missing snapshot is put in front of the user through the ledger instead. `class_agrees`
        is recorded and never gates (below).
    - **The escalation** (user decision, 2026-11-18, closure Q8). After 10 GPU-h of
      reserve spent on the smoke test, the user chooses between {fallback, as the
      pipeline trigger; proceed, with G2 recorded as failed under the source paper's
      K.2 caveat}.
    - *Reading under the ruling (07 D13, "G2 reading").* The pair is Case 1: `-mulo` has
      |U| = 0 in all 64 draws and `-muhi` has |U| ≥ 1 in all 64.
    - Caveat (I.8): the predictor re-equilibrates to λ_max(W_pᵀW_p) ≈ 0.8–1.1 during
      training, so collapse is **not guaranteed even at |U| = 0**.
    - Caveat (D6): the forward pass sees roughly g where μ sees g².
    - A G2 failure is therefore consistent both with "our code is wrong" and with the
      theory's own scope on images (K.2). The ledger record must say which reading the
      debugging supports.
    - θ\* = 0 is recorded at G3 only if this gate passes (04 §7.3). *Superseded at the
      second checkpoint (07 §8 item 12):* G2 no longer sets or records θ\*, which was
      frozen at G1. The pair is the μ-collapse sanity check only.
    - *Step-0 record (fix round 1; 02 §1.8; 07 D13 caveat 4).* Each smoke run logs its
      own step-0 |U| from its actual torch W_out·W_in, in `runs/{run_id}/step0_mu.json`.
      G2 reads `class_agrees`: a `-mulo` run whose own draw has |U| ≥ 1, or a `-muhi` run
      whose draw has |U| = 0, is recorded in the ledger with the G2 reading. It is never
      a reason to re-seed, because choosing a seed after seeing its |U| would select on μ.
- **Gate G3 (grid-freeze):** re-budget every phase from measured rates (including the
  measured thermal discount); fix TAB-1..3 (≤ 0.5 A100-h class only — the load-bearing
  restriction; *as ruled 2026-11-09, replaced by the pilot-timing rule:* the three IDs
  are fixed at G3 from the measured pilot timing among the filed tabular rows, by the
  TAB ID rule below (fix round 2; executor pin, confirmed by the user at G1, 2026-11-18).
  T-JEPA's Table 11 puts every candidate above 0.5 A100-h: Adult 0.84, Helena 1.03, Jannis 1.27.
  P5 budget risk: scaling row 10 by Table 11 gives ≈ 90 GPU-h instead of 43, so the plan
  rises to ≈ 224 h, or ≈ 236 h if the scratch row scales too. That is above the 180 h
  target, within the 240 h cap and the 300 GPU-h budget. The pilot-budget trigger below
  decides) and the SC variant; record the longest measured epoch. An epoch over ~10 min
  lengthens only the window a crash can lose, and 99 §2.3 row 19 (checkpoints at epoch
  boundaries only) stands; regenerate `configs/runs/`, `cells.csv`, `queue.csv`; freeze
  the degradation ladder (§5.6); file amendment 1. **Go only if** planned total
  ≤ 180 h with ≥ 2 datasets per domain and all power requirements intact (decision-memo
  §4.2 change 4); otherwise **pilot-budget trigger → fallback**. *As decided by the user
  on 2026-11-18:* "planned total ≤ 180 h" is the two-threshold budget test below, (i)
  matrix ≤ 180 h and (ii) all-in ≤ 240 h, applied after the TAB ID rule and the
  degradation rule.
  - **Correction (fix round 1): "within the 240 h cap" was wrong once the reserve items
    are counted.** The +47 / +12 h arithmetic stands: 224 h or 236 h for the matrix rows.
    But experiment-design §6 also charges the LR sweeps (15–20 h) and the fixed-horizon
    continuations (5–8 h) to the reserve. Against the 240 h working cap, that leaves
    16 h or 4 h of headroom before those two items, so committed spend is
    ≈ 224 + 20–28 = **244–252 h**, or 236 + 20–28 = **256–264 h**. Both are **over** the
    240 h cap, which is what holds constraints.md's ≥ 20% margin, though under the 300 h
    budget. At those rates "go only if ≤ 180 h" fails as planned, and without the rule
    below the pilot-budget trigger would fire. *(Pre-closure arithmetic: under the
    tabular time-cap above, row 10 no longer scales with Table 11.)*
  - **The TAB ID rule: which 3 tabular rows enter G3** (fix round 2; **executor pin,
    confirmed by the user at the G1 checklist, 2026-11-18**). experiment-design §1 says
    only that "the exact 3 IDs [are] fixed at gate 3 from pilot timing". Without a pinned rule
    that would be a free choice made after seeing timing. The rule:
    1. **The three pre-listed primaries stand**: `adult`, `helena`, `jannis`.
    2. **Swap only an infeasible primary.** A tabular primary is *infeasible* iff the
       budget test below fails even in the cheapest grid that can contain it: L2-C
       (SC-C, the 2-point sweep) with exactly two tabular slots, that primary plus the
       cheapest other primary by slot cost. An infeasible slot could never be in a
       passing grid, so it is replaced before the degradation rule runs. Its
       replacement is the **next pre-listed tabular alternate in 03 §1b row order**
       (`higgs`, then `aloi`) that is not itself infeasible.
       - An alternate has no P1 timing run. It gets one, of the same shape (b1, `jepa`,
         seed 0, ≤ 30 epochs, ≈ 0.75 GPU-h at row 1's planning rate), charged to the
         reserve. A tabular alternate swapped in also gets the 3-family timing pass
         before its time-cap is computed, because the cap needs all three families
         (executor reading).
       - The VRAM envelope is the **measured peak allocated memory ≤ 3.3 GiB at the
         micro-batch fixed at G3** (constraints.md; 02 §1.2's gradient-accumulation
         fallback), not a token count. An alternate whose timing run exceeds it is
         infeasible (ALOI, at 128 tokens, is the likely case; 01 Flag 14).
       - A P1 timing run that fails for a reason other than download or parse is
         handled by cause. OOM even at micro-batch 64, or a crash that recurs on one
         re-run, makes the slot infeasible, and the TAB ID rule or the alternates swap
         applies. A non-finite loss does not, because the s/epoch measured before it
         stands.
       - A primary is also infeasible if its time-capped epoch count is below 50 (the
         tabular time-cap above; user decision, 2026-11-18, closure Q7).
       - The primaries are checked in §1b order, each against the slot costs measured
         at P1.
    3. **If no feasible alternate remains**, the infeasible primary is dropped. That
       drop *is* L1's drop: the degradation rule below then starts at L1 and drops no
       further tabular slot. **If fewer than two feasible tabular rows remain**, the grid
       cannot keep ≥ 2 tabular datasets, and the pilot-budget trigger fires. (Corrected
       in the pre-G1 docs sync. The earlier wording, "two primaries infeasible and only
       one replacement", miscounted. In that case the remaining primary and the one
       feasible alternate still make two rows, and the grid starts at L1.)
    4. **A download or parse failure** (G2) is replaced the same way, by the next
       pre-listed alternate of that domain in §1b row order (03 §1).
    5. *Why this rule.* It changes the pre-listed slots only when timing proves a slot
       unusable, and then mechanically. Every alternate's μ is already filed (§4.2
       item 3), so a swap needs no new prediction. It reads timing and VRAM only. As
       03 §1 requires, any swap is logged in the pre-registration as a deviation.
  - **How G3 projects, and the tabular time-cap** (user decision, 2026-11-18, closure
    Q7; the figures are estimates).
    - Arm P is projected at its epoch cap, not at a plateau. That is also the horizon
      of the seed-0 fixed-horizon run, so the continuation adds no separate cost.
      Arm S, B2 and B3 are projected from P1's full-protocol pass (P1 above), and
      Arm S from its measured plateau epoch.
    - **Tabular time-cap.** Each tabular dataset's epoch cap = floor(1.6 GPU-h ÷ the
      mean, over the three backbone families, of its measured full-protocol epoch
      time, validation included). 1.6 h is experiment-design §6 row 10's own "~1.6 h"
      per run, turned into a rule. All families of a dataset get the same epoch count,
      so the backbones stay comparable. The epoch time is the **same projected epoch
      time G3 uses (measured ÷ D)**, so row 10 projects to ≈ 1.6 h **per run** (× the slot's runs) at any D
      (executor reading — for user confirmation at G1).
    - A cap below 50 epochs makes the slot infeasible, and the TAB ID rule swaps it.
    - Under the cap, row 10 stays ≈ 43.0 h in every case, so the Table 11 risk
      (≈ +47 h above) no longer applies to the plan.
    - Validation stays as written: every epoch, on the full val split. Its cost (about
      16–26% of an Arm P epoch, 29–46% on AudioMNIST; an estimate) is inside the
      projected rows.
  - **The budget test (user decision, 2026-11-18; supersedes the 2026-11-09 all-in
    reading).** G3 passes iff **both** hold:
    - **(i) the training matrix** (experiment-design §6 rows 1–14) is ≤ 180 h. Rows 1–3
      are counted at their spent values, so the P1 additions count toward (i) (executor
      reading — for user confirmation at G1), and rows 4–14 are projected from measured
      pilot rates with the measured thermal discount D = (median throughput over
      minutes 40–60 of row 3's 1 h re-bench) ÷ (median over minutes 0–5), capped at 1.
      Projected time = measured per-epoch time ÷ D. A family whose full-protocol timing
      pass runs ≥ 40 min uses its own late-window throughput instead (controller pin,
      closure register order A14);
    - **(ii) the all-in projection** is ≤ 240 h: the matrix **plus** the two named
      reserve items projected from the same rates, the LR sweeps (02 §4.2: points ×
      seed 0 × both arms × every grid cell, each at 25% of the arm's budget) and the
      seed-0 fixed-horizon continuations (02 §1.6; 0 h when rows are projected at the
      epoch cap). Test (ii) counts **every GPU-h spent**, the reserve spent before G3
      included (user decision, 2026-11-18, closure Q7). P1 spend (the P1 additions,
      smoke-test debugging and alternate timing runs, all inside rows 1–3 at their spent
      values) is counted once, inside test (i): test (ii) adds only the sweeps and the
      continuations on top of (i)'s total (executor reading — for user confirmation at
      G1). 240 h is the working cap that keeps
      constraints.md's ≥ 20% margin on the 300 h budget.

    *Where this came from.* The user's words at the 2026-11-09 checkpoint were: "If the
    gate-3 pilot projects over 180 h, drop to 2 tabular slots first (still ≥ 2 datasets
    per domain), then cut LR-sweep breadth." Fix round 1 read "over 180 h" as all-in
    spend. That was not the user's word: the controller's brief had paraphrased the
    ruling as "total spend", and the checkpoint question (the I1 finding) had framed the
    overspend all-in. The user then chose this two-threshold test explicitly on
    2026-11-18. It keeps decision-memo §4.2 change 1's ≤ ~180 h as a matrix test and
    adds the cap test that the reserve items need.
  - **The degradation rule (pre-registered, outcome-blind; user ruling 2026-11-09, order
    fixed by the user 2026-11-18; 07 §8 item 13).** G3 walks the combinations below in
    order and takes the **first one at which both (i) and (ii) hold**.
    1. **The levels.**
       - **L0:** as planned: 3 tabular slots, the 3-point sweep {3e-4, 1e-3, 3e-3}.
       - **L1:** drop one tabular slot, leaving 2, so every domain keeps ≥ 2 datasets.
         The dropped slot is the tabular slot with the **highest slot cost**: the sum of
         the projected GPU-h of every run it would add (its P5 pretrain and scratch
         runs, its sweep runs, its continuations). Ties go to the slug that is **first
         in byte order**. *Why the costliest:* it frees the most budget per lost cell,
         and its cost comes from timing alone. *Status:* executor pin, accepted by the
         controller.
       - **L2:** L1, plus the 2-point sweep **{3e-4, 1e-3}** (3e-3 dropped) for every
         cell and both arms. *Status:* user-approved 2026-11-18. It is the grid §5.3
         already pre-registers as the sweep's fallback, so no new grid is introduced.
         Parity holds: both arms get 2 truncated runs (02 §4.2). L2 lowers only (ii),
         because the sweeps are not matrix rows. It therefore acts only when (i) holds
         at L1 and (ii) does not. *How rarely that happens (pre-G1 docs sync):* if the
         measured 3-point sweep S exceeds 25 h, step 3 below already applies the 2-point
         sweep at every level, so L2 equals L1. L2 can therefore change the choice only
         when S ≤ 25 h and, with the matrix ≤ 180 h, the continuations C exceed
         240 − 180 − 25 = 35 h (planning value 5–8 h). Even then it saves S/3 ≤ 8.3 h.
    2. **The order: SpeechCommands shrinks first.** 03 §6's SC rule (A → B → C) runs
       inside each level: L0-A, L0-B, L0-C, L1-A, L1-B, L1-C, L2-A, L2-B, L2-C.
       *Status:* user-approved 2026-11-18. *Why:* subsampling SC keeps every cell,
       while dropping a slot loses three. 03 §6's gate-1 rule is applied unchanged
       inside L0.
    3. **Independent of the level:** if the measured 3-point sweep estimate **for L0-A
       (the full grid, before any cut), computed once at G3**, exceeds 25 h, §5.3's
       2-point sweep applies at every level, as before. *Why once:* each combination
       has a different sweep cost, and without this the comparison could be made per
       combination and give different answers.
    4. **If no combination passes both tests**, the pilot-budget trigger fires →
       fallback (decision-memo §5 trigger 2; §8.2). The switch itself is the user's
       ruling (§8.2).
    5. **Outcome-blind.** Every input is pilot timing (and VRAM, for the TAB ID rule).
       No μ value, accuracy or loss enters. Every candidate's μ was filed at G1, and θ\*
       is not recomputed (07 D13), so no choice the rule makes can bend a prediction.
    6. **The record.** The G3 ledger entry and amendment 1 list (i) and (ii) for every
       combination tried, the slot costs, any TAB swap, the chosen combination, the
       dropped slug if any, and the sweep grid. After a drop the grid has 21 cells; 04
       §7.1 says how each statistic adapts, and 04 §7.3 says what happens if a domain's
       predicted classes become one-sided. The entry also records every domain whose
       filed predictions over its post-G3 cells are all one class, which 04 §7.3 excludes
       as untestable. From that, G3 can state **at most** how many domains H2 will score
       (H2 needs at least 2). It cannot state the exact number, because the edge rule and
       the fewer-than-6-resolvable state depend on grid outcomes, which do not exist yet.
       The thresholds are unchanged (research-question §1 glosses).
  - **The budget re-stated with the rule applied** (planning arithmetic only; the pilot
    replaces it). *This is the plan as specified, before the closure register. The
    corrected estimate below supersedes its figures, and the 15–20 h sweep and 5–8 h
    continuation values in it are pre-closure planning guesses.*
    - *Inputs.* The matrix rows are experiment-design §6's. SC-B and SC-C scale rows 8–9
      by the sample fraction (03 §6). A dropped slot removes its share of rows 10–11, by
      Table 11's A100-h (Adult 0.84, Helena 1.03, Jannis 1.27) or by one third at
      planning rates.
    - *The named items* are held at their planning values: sweeps 15–20 h (3-point) or
      10.0–13.3 h (2-point, 2/3 of the runs), continuations 5–8 h. That makes the
      all-in column conservative for L1, L2, SC-B and SC-C, whose own sweeps would also
      be cheaper.
    - *Reading the all-in ranges.* An all-in entry is a range because the named items
      are: its low end uses 15 + 5 h (L2: 10.0 + 5 h) and its high end 20 + 8 h (L2:
      13.3 + 8 h). At G3 the pilot projects one value, so the rule's choice is a single
      combination. Here it is the same at both ends of every range.
    - ✓ = passes, ✗ = fails, and "✓ low / ✗ high" = passes at the low end only. Values
      are rounded to 0.1 h.

    | Combination | (a) matrix (i) | (a) all-in (ii) | (b) matrix (i) | (b) all-in (ii) | (c) matrix (i) | (c) all-in (ii) |
    |---|---|---|---|---|---|---|
    | L0-A | 176.9 ✓ | 196.9–204.9 ✓ | 223.9 ✗ | 243.9–251.9 ✗ | 235.9 ✗ | 255.9–263.9 ✗ |
    | L0-B | 154.4 ✓ | 174.4–182.4 ✓ | 201.4 ✗ | 221.4–229.4 ✓ | 213.4 ✗ | 233.4–241.4 ✓ low / ✗ high |
    | L0-C | 143.2 ✓ | 163.2–171.2 ✓ | 190.2 ✗ | 210.2–218.2 ✓ | 202.2 ✗ | 222.2–230.2 ✓ |
    | L1-A | 158.9 ✓ | 178.9–186.9 ✓ | 183.8 ✗ | 203.8–211.8 ✓ | 190.2 ✗ | 210.2–218.2 ✓ |
    | L1-B | 136.4 ✓ | 156.4–164.4 ✓ | 161.3 ✓ | 181.3–189.3 ✓ | 167.7 ✓ | 187.7–195.7 ✓ |
    | L1-C | 125.2 ✓ | 145.2–153.2 ✓ | 150.1 ✓ | 170.1–178.1 ✓ | 156.5 ✓ | 176.5–184.5 ✓ |
    | L2-A | 158.9 ✓ | 173.9–180.2 ✓ | 183.8 ✗ | 198.8–205.2 ✓ | 190.2 ✗ | 205.2–211.6 ✓ |
    | L2-B | 136.4 ✓ | 151.4–157.7 ✓ | 161.3 ✓ | 176.3–182.7 ✓ | 167.7 ✓ | 182.7–189.1 ✓ |
    | L2-C | 125.2 ✓ | 140.2–146.5 ✓ | 150.1 ✓ | 165.1–171.4 ✓ | 156.5 ✓ | 171.5–177.8 ✓ |
    | **Rule's choice** | **L0-A**: full SC, 3 tabular slots, 3-point sweep | | **L1-B**: drop `jannis` (1.27, the costliest), SC-B, 3-point sweep | | **L1-B**: drop `jannis`, SC-B, 3-point sweep | |

    (a) is planning rates (row 10 = 43 h). (b) applies Table 11 to row 10 (≈ 90 h). (c)
    applies it to rows 10 and 11 (≈ 90 + 23 h).

    - *The parts, for checking by hand.* The fixed part of every entry is rows 1–3
      (10.4), rows 12–14 (38.0), TS rows 4–5 (14.0) and AudioMNIST rows 6–7 (15.5):
      77.9 h in all. Rows 8–9 are 45.0 / 22.5 / 11.25 h for SC-A / B / C. Rows 10–11 at
      3 / 2 slots are 54.0 / 36.0 h in (a), 101.0 / 60.9 h in (b) and 113.0 / 67.3 h in
      (c).
    - *The arithmetic.* Matrix = 77.9 + rows 8–9 + rows 10–11, and all-in = matrix + the
      named items. L2's matrix equals L1's.
    - *Worked examples.*
      - (a) L0-A = 77.9 + 45.0 + 54.0 = 176.9 ≤ 180 ✓, and all-in 196.9–204.9 ≤ 240 ✓.
      - (b) L1-B = 77.9 + 22.5 + 60.9 = 161.3 ✓, and all-in 181.3–189.3 ✓.
      - (b) L1-A = 77.9 + 45.0 + 60.9 = 183.8 > 180 ✗, which is why SC-B is reached.
    - *What the table says.*
      - **At planning rates the plan passes as designed** (L0-A).
      - At Table 11's rates, (i) is the binding test. Jannis is dropped and SC is halved,
        and the 3-point sweep survives.
      - (ii) holds wherever (i) does in all three cases, so L2 is never reached here.
        *Corrected in the pre-G1 docs sync:* L2 is effectively unreachable, not "live for
        costlier sweeps". A sweep over 25 h already gets the 2-point grid at every level
        (step 3), so L2 can matter only if the continuations exceed about 35 h. For
        example, at (c) L1-B, (ii) fails only if the named items exceed
        240 − 167.7 = 72.3 h. With the sweep at most 25 h, that needs continuations above
        47.3 h.
      - The round-1 all-in-≤-180 reading would instead have forced SC-B or SC-C even at
        planning rates. That reading is superseded.
  - **The corrected estimate** (user decision on the pins, 2026-11-18, closure Q7;
    every figure is a planning estimate from closure register §4, produced by its
    `budget.py`, scenario H, not a measurement). The table above omits costs that the
    training spec already requires (validation, the P1 passes), and the Q7 pins change
    row 10 and the sweep grid. At case (a):
    - Arm P validation, every epoch on the full val split: ≈ +28 h (range +23 to +36).
    - Arm S validation: ≈ +1.3 h. The P1 additions: ≈ +5.2 h.
    - Row 13 (eval): 5.0 → ≈ 3.6 h, with the linear and kNN fits on CPU.
    - The tabular time-cap fixes row 10 at ≈ 43.0 h, so cases (a), (b) and (c)
      coincide.
    - LR sweeps: ≈ 32 h at the 2-point grid for L0-A, which the 25 h rule selects
      because L0-A's 3-point estimate is ≈ 48 h (§5.3). At the chosen L0-B the sweeps
      are ≈ 26.7 h. The seed-0 continuations: 0 h.

    | Combination | matrix (i) | all-in (ii) |
    |---|---|---|
    | L0-A | ≈ 201.3 ✗ | ≈ 233.5 ✓ |
    | L0-B | ≈ 175.1 ✓ | ≈ 201.8 ✓ |
    | L0-C | ≈ 162.0 ✓ | ≈ 185.9 ✓ |
    | L1-A | ≈ 183.2 ✗ | ≈ 210.6 ✓ |
    | L1-B | ≈ 157.0 ✓ | ≈ 178.9 ✓ |
    | L1-C | ≈ 143.9 ✓ | ≈ 163.0 ✓ |
    | L2-A, L2-B, L2-C | = L1-A, L1-B, L1-C | = L1-A, L1-B, L1-C |
    | **Rule's choice** | **L0-B**: SC at 50%, 3 tabular slots, 2-point sweep | |

    - *Reading it.* At these estimates the rule picks L0-B, with ≈ 4.9 h of headroom to
      180, ≈ 38 h to 240 and ≈ 98 h to 300. Test (i) is the one that binds.
    - ***Re-pinned in Phase 3 (Flag 23): the headroom is 1.393 h, not 4.9 h.*** The merged
      G3 cost model applies RD-D1–D4 and prices per-child launch overhead and checkpoint load
      (rulings R-T18a–e). The same scenario then gives L0-A 201.332 ✗ / 235.294, **L0-B
      178.607 / 207.024**, L0-C 167.271 / 192.919, L1-A 182.408 ✗ / 211.358, L1-B 159.683 /
      183.088 and L1-C 148.347 / 168.983. The source is
      `tests/analysis/test_analysis_g3.py::test_walk_scenario_h`. L0-B remains the choice, but
      ≈ 1.4 h of G2 debugging, or a measured launch overhead above ≈ 56 s per child, moves it to
      L0-C. The table above is kept as the pre-reading record. The current figures, their
      term-by-term derivation and their sensitivities are in
      `docs/superpowers/phase3-user-review.md` §1.
    - *What P1 can change (pre-reading figures; the re-pinned ones follow).* If B2 and B3
      cost ≈ 1.25× B1, the choice moves to SC-C (L0-C, ≈ 172.7 / 200.6 h). If they cost
      ≈ 1.5× B1, or Arm S uses about half its cap_S, it moves to L1-C (drop `jannis`,
      SC-C; ≈ 165.2 / 190.7 h and ≈ 173.5 / 192.7 h). If Arm S trains to its full cap_S,
      no combination passes (the closest, L2-C, is ≈ 223.3 / 242.4 h) and the
      pilot-budget trigger fires. That is the reason for P1's full-protocol pass.
    - ***Re-pinned on the merged model (Phase 3, Flag 23).***
      - B2/B3 at 1.25× on Arm P only gives L0-C at **178.873 / 206.334**, so even L0-C keeps
        only 1.127 h of headroom on (i) (`test_walk_sc_fix`).
      - On both arms it gives L0-C 182.915 ✗, and the walk takes L1-B (drop `jannis`) at
        176.578 / 202.209 (`test_user_page_budget_figures`).
      - The 1.5× and half-cap_S cases are not re-pinned.
      - The full-cap_S case now stops earlier. G3 finds every tabular primary over budget
        even at L2-C and asks for an alternate's P1 treatment first, ≈ 1.5 GPU-h each
        (RD-D7; user review page §1.3).
      - With no debugging, L0-B survives iff the measured mean launch overhead is ≤ 56.08 s
        per child. Debugging and launch share the one margin: the debugging L0-B can absorb is
        1.393 − 0.075 × (launch_s − 37.5) GPU-h.
    - Without the time-cap pin, cases (b) and (c) would have no passing combination at
      central estimates.
- **Gate G4 (scoop re-sweep):** re-run review 1's q1–q8 against the arXiv API; check
  2610.02344 for revisions/follow-ups. For every μ-bridge / transplant-benefit-prediction
  hit the executor writes one relevance paragraph into the ledger, and the **user** rules
  scoop or not (user decision, 2026-11-18, closure Q8). A ruled scoop → **scoop trigger →
  fallback**. Clean → record in gate ledger; grid training starts.

### P2 — time series grid (~14 h: 27 `jepa` + 45 `sup` runs + probes)

- **Order within the phase (and every grid phase):**
  1. Arm P LR sweep (§5.3) for every cell;
  2. all `jepa` runs (3 seeds × 9 cells), each followed immediately by its feature-cache +
     probe/kNN fits (so `results.csv` rows exist before scratch runs start);
  3. per-cell compute caps derived (§5.4);
  4. Arm S LR sweep for every cell (each point at 25% of the cell's cap_S);
  5. all `sup` runs (5 seeds × 9 cells), each followed by its own feature-cache +
     probe/kNN fits — the **uniform endpoint rule** (02-training §0, 04-evaluation §2):
     Arm S's supervised head is discarded at eval and the identical frozen probe is refit
     on its frozen trunk, so Δ never mixes readout effects; the head's own test accuracy
     is logged as a secondary sanity number only — endpoint rows written;
  6. `rand` floors (probe-only, minutes).

  *Why the sweeps are split (pre-freeze closure):* the Arm S sweep horizon is 25% of
  cap_S, and cap_S exists only after the cell's Arm P finals (§5.4; 02 §4.2), so one
  up-front sweep for both arms could not be executed.

  *As built (Phase 3, `runner.grid`, `runner.queue`, `runner.budget`; digest D G-12, G-13;
  rulings X1, X7, R4, R10, R11; Flag 23).*

  **The queue.** Each phase's queue `configs/queues/p{n}a.csv` lists the six steps above in order.
  Within a step, rows go by cell position, then by sweep point (`lrA < lrB < lrC`) or seed. The
  steps hand over through two CPU rows:

  - P sweep points;
  - then `p{n}-lrsel-{ds}-{bb}-jepa`;
  - then the P finals;
  - then `p{n}-cap-{ds}-{bb}`;
  - then the S sweep points;
  - then `p{n}-lrsel-{ds}-{bb}-sup`;
  - then the S finals;
  - then the Arm R children.

  Dependencies are run ids: a selection row waits for its points, the finals for their selection
  row, `cap` for the 3 P finals, and the S points for `cap`. Arm R depends on nothing.

  **"Each followed immediately by its probe fits"** is how the queue runs it. After a train row
  exits 0, the queue runs that run's `RE_EVAL` (the CPU evaluation stage, 04 §3.5), then
  `COMMIT_STAGED`, then `GC`, synchronously and before the next launch (06 §8.1).

  **What is charged where.** A train row charges `budget.category_for`'s row:

  | Kind | Category |
  |---|---|
  | sweep point | `reserve/tuning` |
  | grid final | its domain's row: `row4/ts-p`, `row5/ts-s`, `row6/au-p`, `row7/au-s`, `row8/sc-p`, `row9/sc-s`, `row10/tab-p`, `row11/tab-s` |
  | anchor | `row12/anchor` |
  | Arm R | `row13/eval` |

  A final's GPU evaluation stage runs inside its attempt, so it is charged to the final's row,
  and `eval/gpu_stage.json` lets the gate block report it as the row-13 share (ruling R5). The
  `lrsel`, `cap` and `p7-reeval` rows and the CPU stage are **uncharged**: their queue category
  is the marker `uncharged`, which is not a ledger category, and their wall time goes to
  `status.json` and the events only (X1). *Why:* the prereg says CPU probes cost 0 GPU-h, and a
  CPU-only row holds no GPU slot.
- **QC gate (standard checklist §5.5)** + first **read-only interim**: within-domain
  Spearman and sign table computed and written to the gate ledger. *Read-only* means: the
  numbers are recorded, nothing downstream (thresholds, slots, caps) may change in
  response — interim peeks are honest only if they are powerless (the thresholds were
  frozen at gate 1 precisely so a peek cannot bend them).

### P3 — AudioMNIST (~15.5 h: 9 + 15 runs) → two-domain interim

Same internal order as P2. The QC gate adds the **two-domain interim** (TS + AU-2),
recorded read-only in the gate ledger before the two most expensive blocks are committed.

### P4 — SpeechCommands (~45 h: 9 + 15 runs)

The single most expensive transplant block. Runs at the gate-3-pinned variant
(32×32 log-mel, or the pre-listed subsample option if that is what G3 fixed). QC gate.

### P5 — tabular (~54 h: 27 + 45 runs)

The noise-limited-risk domain runs last among transplant domains by design: if its cells
prove sign-unresolvable (expected risk — arXiv:2609.25541's ~1 pt spreads), the two-domain
core is already banked. QC gate. If G3's degradation rule dropped a tabular slot, P5 runs
the 2 remaining slots: 18 `jepa` + 30 `sup` runs.

### P6 — anchor (~30 h: 6 `jepa` runs, CIFAR-100 × {b1, b3} × 3 seeds)

**No scratch arm**: the anchor exists to tie link L1 to the theory's validated home regime
(if L1 fails *here*, our code is wrong, not the theory), not to add a benefit cell. Its
rows carry mediator trajectories + probe endpoints for the L1 analysis only, and its cells
are marked `in_grid = false`.

### P7 — final eval sweep + audits (~5 h total, partially interleaved)

Probe/kNN fits actually execute *inside* each phase (step 2 above) so interims exist; P7
is the terminal pass that (a) re-runs any missing/failed fits, (b) runs the
retrieval audit (MRR against a permutation null, 04 §3.4; arXiv:2608.20516) on every primary checkpoint, flagging —
never silently dropping — degenerate cells, (c) computes attentive-probe deltas once per
domain (arXiv:2506.10178), and (d) runs `rand` floors anywhere still missing. The 5 h
budget line in experiment-design §6 covers the *sum* of interleaved and terminal eval
work (interpretation flagged in §9).

*As built (Phase 3; plan ruling R4, rulings R-T22b and R-T27c; Flag 23).* Phase 3 moved (b),
(c) and (d) into each run's own stages:

- **(b) and (c)** run in the run's GPU stage: the audit views and the attentive fits (04 §3.5).
- **(d)** is in the phase: Arm R is an eval-only child in its cell's phase (X2).

So **P7 is one uncharged queue row, `p7-reeval`**, which does only (a). It re-evaluates every
done run whose rows are still missing, commits and garbage-collects each one itself (R-T27c),
and is bounded by `P7_REEVAL_TIMEOUT_S` = 37,800 s, i.e. 1.5 × the 7 h upper estimate of the CPU
stage's total (R-T22b). It has no config and so no manifest (R-T23f).

### 5.3 Tuning protocol (operationalizing "equal tuning budget")

Experiment-design §4 mandates a 3-point LR sweep on seed 0 per cell per arm, winner reused
for all seeds (arXiv:2003.08505 discipline). The matrix does not carry an explicit cost row
for this (flagged in §9), so the sweep is specified here to be cheap and is charged to the
reserve:

- Sweep points: the pinned absolute grid **{3e-4, 1e-3, 3e-3}** at batch 256 — canonical
  per `02-training.md` §4.2 (an earlier draft here used a relative {÷4, ×1, ×4} grid
  around a pilot-set base; superseded: the absolute grid is identical for both arms and
  owes nothing to pilot data, the cleaner parity story).
- Sweep runs truncate at **25% of the arm's budget** — Arm P: 25% of the epoch cap;
  Arm S: 25% of cap_S GPU-seconds (`02-training.md` §4.2); suffix `-lrA/B/C`.
- **Selection metric** (user decision, 2026-11-18, closure Q4). Arm P picks by
  validation linear-probe top-1 at the truncation checkpoint: features are extracted
  there and the endpoint probe (04 §2: BN + Linear, its own 3-LR grid) is fit with probe
  seed 0 only, and the highest val top-1 wins, with ties going to the lower LR. Arm S
  picks by val top-1 of its own head. *Why:* a partly collapsed encoder can reach a low
  JEPA loss, so a loss-based pick could choose the collapsed run in exactly the cells
  μ predicts will collapse. Both arms are tuned on the same kind of number.
- The winner's LR is written by the runner to `configs/derived/{run_id}.json` for the
  cell's three (or five) real runs when the sweep finishes (§3, "Two layers"). The
  frozen `configs/runs/` layer does not carry it.
- Cost estimate at planning rates: 3 short runs per cell-arm (2 under the 2-point grid),
  24 cells × 2 arms — **from the reserve** (240 h − the all-in projection, ≈ 38 h at the central estimate), re-estimated at G3 with measured rates.
  By 02 §4.2's own formula, points × 0.25 × Σ_cells(one Arm-P run) × (1 + f), where
  f ≤ 1 is Arm S's share of cap_S actually used, the estimate at the G3 case-(a) rates
  and f = 1 is ≈ 48 GPU-h (3-point) or ≈ 32 GPU-h (2-point), and ≈ 43 h or ≈ 29 h at
  f = 0.8 (estimates, closure register §4). The earlier "~15–20 GPU-h" was a harmonized
  guess (99 §2.3 row 23) and is superseded. The 25 h rule below therefore selects the
  2-point grid at planning rates. If the measured estimate exceeds 25 h, the
  pre-registered fallback is a 2-point sweep ({3e-4, 1e-3}) — this choice belongs to G3
  (computed once, for L0-A: G3 degradation rule, step 3), not to mid-grid discretion.
- The same 2-point sweep is level L2 of G3's degradation rule (user ruling 2026-11-09;
  the grid and its place in the order were confirmed by the user on 2026-11-18; P1 → G3
  above). Either rule can select it, only at G3, and it then applies to every cell and
  both arms (`02-training.md` §4.2). Because sweeps are not matrix rows, L2 lowers only
  G3's all-in test (ii).
- Tuning runs produce no endpoint rows; their GPU-h land in the budget ledger under
  `tuning`, spelled `reserve/tuning` in the ledger's `prefix/name` form (ruling X7; Flag 23).
  Parity holds by construction: both arms get exactly one sweep of identical
  shape.

### 5.4 Compute caps (operationalizing "total-compute-matched")

After a cell's three `jepa` seeds finish: `cap_gpu_s(cell) = mean over seeds of
(pretrain GPU-seconds + probe GPU-seconds)`. The cell's `sup` configs are then generated
with `compute_cap_gpu_s` set; the supervised trainer stops at plateau *or* cap, whichever
first (`stopped_by` records which; when both fire at one boundary it records `plateau`, by
the priority plateau > compute_cap > hard_ceiling of 02 §2.2, Phase 2 ruling R11). GPU-seconds = **accumulated CUDA-event time
bracketing each training step (plus probe-fit steps)**, persisted in every checkpoint —
canonical per `02-training.md` §2.2 (red-team ruling: event-bracketed accounting is
identical machinery for both arms, survives suspends by construction, and excludes
dataloader/logging stalls that differ between arms; 06 §5's earlier
wall-clock-while-context-held phrasing is superseded). Cooldown pauses between runs do
not count by construction.
Caps are recorded in `results/cell_budgets.csv`. *Why mean rather than min/max:* the cap
models "the compute a practitioner would have spent pretraining," and the mean over seeds
is the unbiased version of that; min/max would couple the cap to seed luck.

*As built (Phase 3; RD-C3, plan ruling R20; 02 §2.2; Flag 23).* The S configs are not
regenerated. They are frozen at G3 with `compute_cap_gpu_s: null`, and the uncharged
`p{n}-cap-{ds}-{bb}` row writes the value into each S run's derived file. Each P seed
contributes its GPU-s at its primary stop decision (`primary_gpu_s`), so seed 0's continuation
is never counted. The probe term is 0, because the probes run on the CPU (X1).

### 5.5 The standard QC/budget gate (end of every grid phase)

Checklist, recorded as a block in `results/gate-ledger.md` (one markdown file, append-only,
committed after each gate — the human-readable spine of the whole study). The ledger
exists from the pre-freeze design checkpoint on: entry 1 (2026-11-09) records the user's
gate-1 rulings, and the entry format is defined at its top. G1–G4 and every phase gate
append entries in that format.

1. **Completeness:** every planned run of the phase has `status=done` and all its
   endpoint rows exist (dedupe-key count check against the queue).
   A run that reaches `failed` (3 attempts, 06 §8.1) blocks only its dependents (its
   cell's cap_S and S configs), never other cells.
   - If the cause is environmental, it is re-executed under the same seed and config,
     keeping `.failed.{n}`.
   - If the cause is code, the mid-grid fix rule of §4.4 applies.
   - A run that still cannot complete is reported as missing, and completeness counts
     it as resolved for gating. Its cell is scored under the Q1 reading (user decision,
     2026-11-18, closure Q1): a cell without a complete seed set at analysis time is
     *not resolvable* and stays in the 24 (or 21) denominator. The thresholds are
     unchanged.
2. **Audit flags:** retrieval audit (MRR against the permutation null) run on the phase's primary checkpoints; degenerate
   cells flagged with `status=flagged_degenerate` in `results.csv` (kept, flagged — never
   deleted).
3. **Variance sanity:** per-cell seed SDs within the planning envelope (~1–2 pts,
   experiment-design §8). SDs wildly larger → power assumptions broken → pause and review
   before the next phase (this is a *review* trigger, not a threshold change — thresholds
   are frozen). "Wildly larger" = a cell's seed SD above 4 pts (twice the planning
   envelope's upper 2 pts). The review may only look for a bug (§4.4) or record the
   fact. It never changes thresholds, seeds or arms.
4. **Budget:** cumulative measured GPU-h vs plan; projected total =
   spent + Σ(remaining planned × measured-rate/planned-rate). Projected > 240 h →
   activate degradation ladder (§5.6). Projected > 240 h even after the full ladder →
   the grid **finishes if the projection is ≤ 300 h**, and the breach of the 240 h
   working cap is disclosed in the ledger and the paper. Above 300 h the grid stops and
   the fallback switch goes to the user (§8.2). *(User decision, 2026-11-18, closure Q8.
   The late case can spend up to 60 GPU-h beyond 240 h, which uses constraints.md's
   ≥ 20% margin, kept for failed runs and debugging.)*
   *Fix rounds 1–2:* "remaining planned" includes the named reserve items still to run
   (LR sweeps, fixed-horizon continuations). This is therefore the same all-in quantity
   as G3's test (ii), and it is tested against the same 240 h cap (P1 → G3). G3's test
   (i), matrix ≤ 180 h, is a gate-3 planning test and is not re-run at phase gates.
5. **Thermal/throughput:** weekly thermal summary from the monitor (06 §5); sustained
   throughput < 75% of pilot rate → investigate before continuing. 06's 60% alert is a
   logged alert only. A run whose mean throughput is < 75% of the pilot rate stops the
   queue at the next run boundary. The investigation may fix the environment (thermal,
   background load), never the protocol.
6. **Scoop watch:** weekly during P2–P6 (and at every gate): re-run the q1–q8 sweep;
   log "clean" or escalate the scoop trigger.
7. **Read-only interim** (P2, P3 only): within-domain tables appended to the ledger.

### 5.6 The degradation ladder (frozen at G3)

When the budget gate demands cuts, they come from this pre-registered list, in order,
never from improvisation — cutting *after seeing results* is otherwise a selection bias
machine:

1. Drop the P6 anchor `b3` cell (keep `b1`): −~15 h. L1-home-regime tie-in survives on b1.
2. Drop attentive-probe deltas (secondary endpoint): −~1.5–3.5 GPU-h (estimate; 216 GPU
   fits, closure register A44).
3. Drop fixed-horizon sensitivity re-reads: seed 0 then stops at its plateau like seeds
   1–2. This saves seed 0's continuation (≈ 5–8 GPU-h at planning rates, 02 §1.6) and 26
   probe sets, so it saves training compute, not only re-eval time.
4. Skip the optional held-out confirmation (it was always reserve-conditional).

**Never cuttable:** seeds (3/5/3 floors), arms, any of the 3 domains, ≥2 datasets per
domain, mediator logging, the retrieval audit. If the ladder cannot save the plan, the
grid is never weakened. The projection decides (§5.5 item 4; user decision, 2026-11-18,
closure Q8): at ≤ 300 h the grid finishes and the breach of the 240 h working cap is
disclosed, and above 300 h the grid stops and the user rules the fallback switch (§8.2).

*How this ladder relates to G3's degradation rule (fix rounds 1–2).* They are two
different instruments. G3's rule (P1 → G3) acts **once**, at G3, before any grid run,
against the two-threshold test (matrix ≤ 180 h and all-in ≤ 240 h): it may shrink SC,
drop one tabular slot and cut the sweep to 2 points. This ladder acts
**at later phase gates**, against the 240 h cap, on whatever grid G3 froze. The two never
re-decide each other's choices. A slot G3 dropped is not restored, and this ladder never
drops a second dataset: "≥ 2 datasets per domain" is never cuttable, and after a G3 drop
the tabular domain has exactly 2. SC is subsampled only at G3: re-subsampling or
re-tokenizing after gate 3 is prohibited (03 §6; prereg §11), so the ladder carries no SC
item.

---

## 6. How results accumulate: `results.csv`

### 6.1 Design decisions, explained

One **append-only** file, `results/results.csv`, long ("tidy") format: **one row per
evaluation measurement**. Training-run-level facts (epochs, GPU-h, mediator summaries) are
*denormalized* onto each of the run's rows. Why tolerate the duplication: at 4,884 rows
(198 per grid cell, 66 per anchor cell; 4,290 after an L1 drop; digest B C10, ruling X5, and
`results_io.expected_rows`, Flag 23; this used to say "~1,500", before the validation rows existed)
the cost is zero, and the benefit is that every analysis is a single `pandas.read_csv` +
`groupby` with no joins to get wrong at 2 a.m. Derived quantities — benefit Δ, effect size
d, Spearman ρ, anything H1–H5 — are **never stored in results.csv**; they are recomputed
by analysis code from raw rows every time (a stored derived number is a number nobody
recomputes, and a hand-edit waiting to happen). μ and the controls live in `cells.csv`
(frozen at G3) and are joined by `cell_id` in analysis code only.

Write discipline: only the eval code path appends rows, via an atomic
append-with-file-lock (06 §4); humans never edit the file; the dedupe key is
`(run_id, endpoint, probe_seed, layer, checkpoint, metric, probe_lr)` and a second write of an
existing key is an error, not an overwrite.

*As built (Phase 3, `analysis.results_io`; ruling X5, digest B C1, C3, G11; Flag 23).* The key
used to be the first five fields. Two were missing:

- **`metric`**, because every audited run writes a retrieval `mrr` row *and* a `top1_acc` row,
  and under the five-tuple the second would collide with the first.
- **`probe_lr`**, because the probe's LR is chosen on validation accuracy, which this file never
  stored, so nobody could re-check the choice. Each probed checkpoint now writes 9
  `val_top1_acc` rows (3 LRs × 3 probe seeds; `n_test` holds n_val) and its 3 test rows name the
  chosen LR.

**The rows are staged, then committed.** The CPU evaluation stage writes a run's rows to
`runs/{run_id}/rows.csv`. The queue's `COMMIT_STAGED` action appends them in one all-or-nothing
batch. `expected_rows` is the one statement of which rows a run must have, and `GC` runs only
after they verify (06 §8.1). Every read-time rule is also enforced on write, so no sequence of
appends can produce a file the reader refuses. *Why so strict:* the file is append-only for the
life of the study, so its schema cannot change after the first row, and a bad row can never be
taken back.

### 6.2 Schema (columns, in order)

| # | Column | Type | Allowed values / format | Meaning |
|---|---|---|---|---|
| 1 | `row_id` | str | sha1-12 of dedupe key | stable row identity |
| 2 | `timestamp_utc` | str | ISO-8601 Z | when the row was written |
| 3 | `phase` | str | `p1`…`p7` | phase of the *training* run |
| 4 | `run_id` | str | §2.3 grammar | owning training run. Arm R floors are eval-only runs with **in-phase** ids `p{n}-{ds}-{bb}-rand-s{k}` (ruling X2; the earlier synthetic `p7-…` ids are superseded; Flag 23) |
| 5 | `cell_id` | str | `{dataset}__{backbone}` | join key to `cells.csv` |
| 6 | `domain` | str | `ts\|audio\|tab\|anchor` | |
| 7 | `dataset` | str | §2.2 slugs | |
| 8 | `backbone` | str | `b1\|b2\|b3` | |
| 9 | `arm` | str | `jepa\|sup\|rand` | |
| 10 | `train_seed` | int | 0–4 | |
| 11 | `endpoint` | str | `linear\|knn10\|knn20\|knn200\|attentive\|retrieval` | `linear` is the primary endpoint |
| 12 | `probe_seed` | int | 0–2; `-1` if endpoint has none (kNN, retrieval) | |
| 13 | `layer` | str | `enc_final_meanpool` (fixed, pre-registered) | frozen probe layer |
| 13b | `checkpoint` | str | `primary\|hfix` | which retained checkpoint was evaluated: the plateau-stopped primary, or the seed-0 fixed-horizon sensitivity checkpoint (02-training §1.6); part of the dedupe key |
| 14 | `metric` | str | `top1_acc\|val_top1_acc\|mrr` | `retrieval` rows carry `mrr` and `top1_acc` from the audit (04-evaluation §3.4); no bits. `val_top1_acc` is a probe's validation accuracy at one LR and probe seed (X5). `balanced_acc` is dropped: no endpoint produces it, and H2's BA is a derived domain statistic (digest B C2; Flag 23) |
| 15 | `value` | float | | the measurement |
| 16 | `n_test` | int | | test-set size backing the value |
| 17 | `epochs_trained` | int | | actual, not cap |
| 18 | `stopped_by` | str | `plateau\|epoch_cap\|compute_cap\|hard_ceiling\|diverged\|max_steps\|manual`, or empty for Arm R, which trains nothing (02 §1.7; Phase 2 ruling R11 added `hard_ceiling` and `max_steps`) | the stopping rule is part of the measurement (arXiv:2609.25541). `hard_ceiling` is stored **verbatim** and read as censored wherever `epoch_cap` is (ruling X4; Flag 23). An Arm P primary row carries `primary_stopped_by` (04 §3.6) |
| 19 | `train_gpu_h` | float | | measured, this run |
| 20 | `peak_vram_gib` | float | | torch allocator peak |
| 21 | `throttle_pct` | float | 0–100 | share of monitor samples with thermal throttle active (06 §5) |
| 22 | `median_sm_clock_mhz` | int | | thermal context for the run |
| 23 | `rank_slope_e1` | float | NaN for `sup`/`rand` | epoch-1 **centred**-RankMe OLS slope (5 snapshots) — the H5 one-epoch diagnostic (04-evaluation §5) |
| 24 | `rankme_final` | float | NaN for `sup`/`rand` | uncentred (arXiv:2210.02885) |
| 25 | `rankme_c_final` | float | NaN for `sup`/`rand` | centred variant (two-sided monitoring, arXiv:2610.09647) |
| 26 | `realized_unstable_count` | int | NaN for `sup`/`rand` | realized counterpart of μ's prediction (L1) |
| 27 | `config_hash` | str | sha256-12 | the run's identity, `resolve.identity_hash`: of `runs/{run_id}/config.yaml`, combined with the bytes of `runs/{run_id}/derived.json` when the run has a derived file (frozen + `b"\0"` + derived; C G-11, flag 22); equal to the config file's sha256-12 when it has none |
| 28 | `code_commit` | str | git short hash | HEAD at launch; dirty tree forbidden by preflight (06 §7) |
| 29 | `env_fingerprint` | str | sha256-12 | torch+cuda+driver+lock hash (06 §1) |
| 30 | `status` | str | `ok\|flagged_degenerate\|excluded_prereg` | exclusions only by pre-registered rule; reason in `note`. `excluded_prereg` has no reason vocabulary yet and is never written (no pre-registered exclusion rule produces it); a later amendment can add one |
| 31 | `note` | str | `""\|nonfinite_features\|hfix_diverged\|retrieval_flag` | a closed vocabulary (Phase 3; Flag 23): `retrieval_flag` on an audit-flagged primary (RD-A3), `nonfinite_features` on a checkpoint whose cache is non-finite (RD-A8), `hfix_diverged` on a diverged seed 0's H_fix rows (RD-C2). One note per row; when several apply, `hfix_diverged` > `nonfinite_features` > `retrieval_flag` (04 §3.6) |
| 33 | `probe_lr` | str | `0.0003\|0.001\|0.003`, or empty | the probe LR a linear or attentive row was read at: a val row's own LR, a test row's chosen LR; empty for kNN, retrieval and a diverged H_fix row. Part of the dedupe key (X5, digest B G11; Flag 23) |

*Counting the columns:* `probe_lr` is numbered 33 because it is the 33rd column by position.
13b shifts every later column one place, so the labels 14–31 sit at positions 15–32
(`results_io.COLUMNS` holds the 33 names in this order).

Full mediator *trajectories* (the per-snapshot SVD series) stay in each run's
`mediators.jsonl` (06 §4) — time series do not belong in a flat results table; analysis
code reads them directly for the L1/L2 link tests.

---

## 7. Seed policy

- **Literal seed sets, fixed forever:** `jepa` arms: {0, 1, 2}. `sup` arms:
  {0, 1, 2, 3, 4}. Probe fits: {0, 1, 2}. Pilot and tuning: seed 0 only. kNN and
  retrieval audits: deterministic, no seed.
- **One seed, one run, forever.** A crashed run is re-executed with the *same* seed
  (§2.3). No seed is ever added, dropped, or swapped; nothing is reported below 3 seeds
  (constraints.md). *Why so rigid:* a cherry-picked seed is worth ~1 SD of fake
  improvement (arXiv:2109.08203), and the only robust defense is to make seed choice a
  constant of the study, decided before outcomes existed.
- **What a seed controls:** everything stochastic in the run derives deterministically
  from the base seed via separate `SeedSequence` streams (02 §7.3; mechanics in 06 §6):
  model init, data order, mask sampling, probe init. Augmentation is none in both arms
  (02 §2.1). **Data order and mask draws intentionally vary across seeds** — per-seed variance is supposed to *include* those sources
  (arXiv:2103.03098: run-to-run variance accounting requires randomizing them, or the
  reported SD understates reality).
- **Seed-split reliability:** the disattenuation companion estimate (experiment-design §8)
  consumes split-seed benefit estimates; the procedure is **all 30 disjoint splits**
  (3 ways to split the `jepa` seeds 1-vs-2 × 10 ways to split the `sup` seeds 2-vs-3),
  averaged and Spearman–Brown-corrected — canonical per `04-evaluation.md` §7.6 (an
  earlier draft here pinned one arbitrary split; superseded: averaging all splits is
  less noisy and leaves no choice to make at all).

---

## 8. Decision-tree branches, operationalized

### 8.1 Scientific branches (experiment-design §9's tree, with execution semantics)

The tree is evaluated **once, after P7**, by `src/jepa_mu/analysis/scorecard.py`, which
reads only `results.csv`, `cells.csv`, `mediators.jsonl` and the frozen thresholds in
`prereg/preregistration.md`, and emits `results/scorecard.md` — the pass/fail per
hypothesis, every CI, and the resolved tree path. Interim computations (P2/P3) use the
same code in `--interim` mode, which stamps every output `READ-ONLY INTERIM — thresholds
frozen at prereg-v1` to make misuse embarrassing. Branch → action:

| Tree outcome | Paper framing (bound by research-question §5) | Execution consequence |
|---|---|---|
| L1 fails in ≥ 1 domain (anchor OK) | theory-scoping null | no new runs; optional reserve spend only on *verifying* the failure (re-run flagged cells' probes), never on rescuing it |
| L1 holds, L2 fails | mechanism-level null | same |
| H1+H2 pass, H5 passes | full positive | *optional*: pre-registered 2-dataset held-out confirmation from the ≤ 10 h reserve (new amendment: datasets named from the pre-listed alternates with filed predictions, before their first GPU run) |
| H1+H2 pass, H5 fails (1-epoch diagnostic ties μ) | honest demotion: mediator chain is the headline | no new runs |
| Mixed / tabular unresolvable | scoped-validity map | no new runs |
| H3 interaction-dominated | theory-native structural negative | no new runs |

*Row 4's printed label, as built (`analysis/scorecard.py`, `row4_outcome`; Task X102, B3; Flag
24).* RD-B10 makes row 4 hold whenever H1 and H2 pass and H5 does not pass, falsified **or** not
supported. The table's parenthetical "(1-epoch diagnostic ties μ)" describes only one of those
outcomes, so the scorecard prints the label with what actually decided H5:

- **H5 falsified** (some control's one-sided bound ≤ 0, "ties or beats μ", pr:1591): the
  falsifying controls are named. The parenthetical "1-epoch diagnostic ties μ" is printed iff C6
  is among them, word for word as above when it is alone (other falsifiers follow it: "C2 also
  ties or beats μ"). Without C6 the label reads, for example, "H1+H2 pass, H5 fails (C1 ties or
  beats μ)".
- **H5 not supported** (no bound ≤ 0, but some control is not beaten by the 0.10 margin, or its
  comparison is undefined): "H1+H2 pass, H5 not supported (no control ties μ; Δρ̂ below the 0.10
  margin against C6)". A margin shortfall is not a tie, so "ties" is never printed for it.

*Why:* the prereg ties "one-epoch-diagnostic parity" to C6 alone (pr:1111-1114). A label that
said the 1-epoch diagnostic tied μ when C1 decided would put a false sentence in the paper. The
row's condition (RD-B10) and its framing and consequence columns are unchanged.

"Anchor OK" means both anchor cells' early-rank-slope CIs lie above 0 (CI read as in the
closure's Q2 reading). If the ladder drops `b3`, the one remaining cell decides (user
decision, 2026-11-18, closure Q5).

The H2 *underpowered* declaration (< 12 of 24 cells sign-resolvable, or fewer than 2
scored domains; the verdict order is in 04 §7.3) is computed by the same script and
reported as such — never spun (research-question H2). *(User decision, 2026-11-18,
closure Q1.)*

### 8.2 Non-scientific triggers → switching to the runner-up question

The three standing triggers (decision-memo §5, verbatim conditions):

1. **Scoop trigger** — any sweep (G4, weekly, or commit-time) finds a μ-bridge /
   transplant-benefit-prediction paper, or 2610.02344 gains a revision/follow-up with
   transplant-benefit experiments. A hit is a candidate: the executor writes one
   relevance paragraph per hit, and the trigger fires only when the user rules it a
   scoop in the ledger (user decision, 2026-11-18, closure Q8).
2. **Pilot-budget trigger** — G3 cannot hold ≤ ~180 h with ≥ 2 datasets/domain and the
   power requirements; or a later budget gate projects over the 300 GPU-h budget
   even after the full ladder (§5.5 item 4; a projection between 240 h and 300 h
   finishes the grid with the breach disclosed, user decision 2026-11-18, closure Q8).
   *As ruled 2026-11-09 and decided by the user on 2026-11-18:* at G3 this means
   that no combination of the degradation rule (L0–L2 × SC-A/B/C, after the TAB ID rule)
   passes both tests, (i) matrix ≤ 180 h and (ii) all-in ≤ 240 h (P1 → G3).
3. **Pipeline trigger** — μ degenerate at G1 under every pre-listed statistic; or the
   smoke-test escalation path in G2, where the user chooses fallback at the 10 GPU-h
   escalation. *As ruled 2026-11-09:* "degenerate" means all 24 primary cells saturated
   (`frac_unstable` ≥ 0.99) or all 24 zero (`unstable_count` == 0), read from `degeneracy_report.json`'s `trigger_fires` (07 D9).

**Every switch is the user's ruling** (user decision, 2026-11-18, closure Q8). The
triggers fire on their own conditions, but the switch itself is never automatic: the
decision-memo's "switch to the fallback if any of these fires" is read this way, and so
is G1's trigger check.

**Switch procedure (so the decision is auditable, not a mood):**

1. Append a trigger record to the gate ledger: which trigger, the evidence (arXiv IDs /
   budget table / degeneracy table), date.
2. Tag `switch-to-fallback-{date}`; archive `runs/`, `results/`, `prereg/` read-only
   (they are evidence and may still be publishable as a note).
3. The fallback is **`jepa-scaling-down-phase-diagram` in review 3's repaired form**
   (decision-memo §5): 0.4M–13M band, dose-response-first headline, tuning parity across
   sizes, 5 seeds in boundary-straddling cells, screening at 75–100 epochs, ≤ 225 h
   bench-rate inside the 240 h cap. It gets its own question/experiment-design/05/06
   documents; **not** a patch of these.
4. What carries over at ~no loss (decision-memo §5): the CIFAR-scale ViT JEPA training
   loop, the SVD/mediator instrumentation, probe/kNN eval, the whole 06-engineering
   substrate (env, logging, monitor, runner, tests). The μ pipeline is archived with the
   tag.
5. `predictor-carries-the-value` is explicitly *not* the fallback (decision-memo §5);
   if both the winner and the fallback die, `sigreg-failure-map` requires its own
   adversarial review + live scoop sweep before any compute.

### 8.3 Standing cadence during the run window (3–4 weeks)

- **Daily (automated):** queue advances; monitor logs; heartbeats (06 §8).
- **Weekly (manual, ~30 min):** scoop sweep q1–q8; thermal + budget summary into the gate
  ledger; disk check.
- **At every gate:** the §5.5 checklist.

---

## 9. Flags for red-team

**Resolved 2026-11-09 — adjudications in `docs/architecture/99-redteam-report.md`
(§Flag resolutions); body text above reflects the rulings (sweeps at 25% horizon from
reserve, now named in experiment-design §6's budget verdict; P7-distributed eval
confirmed; results.csv grain confirmed with a `checkpoint` column added; anchor
no-scratch confirmed; GPU-seconds harmonized to 02 §2.2's CUDA-event definition).**

1. **LR-sweep cost is not an explicit row in experiment-design §6's matrix.** The matching
   rules (§4 there) mandate a 3-point sweep on seed 0 per cell per arm, but no budget line
   carries it. This document operationalizes it at 25% horizon and charges ~15–20 h to the
   63 h reserve (§5.3). *Pre-freeze closure, 2026-11-18:* 02 §4.2's formula gives
   ≈ 29–48 h (estimate), so the 2-point grid applies at planning rates (§5.3). If the
   design intended sweeps to be inside the per-run estimates, the reserve charge is
   double-counting caution (harmless); if it intended full-length sweeps, the matrix
   underbudgets by ~50–70 h and G3 must resolve it. Red-team should rule on the intended
   reading.
2. **P7 interpretation.** Experiment-design row 13 budgets ~5 h for "P7 eval" as one
   phase; this document executes probe fits *interleaved* within each phase (so interims
   exist and scratch compute-caps can include probe cost) and treats P7 as the terminal
   catch-up/audit pass, with the 5 h covering the sum (§5.5, P7). Same total, different
   placement — confirm this is acceptable.
3. **`results.csv` grain is my design decision** (one row per evaluation, run-level facts
   denormalized, derived quantities never stored). Nothing in the research docs mandates
   this; check it supports every pre-registered analysis (notably: the cluster bootstrap
   needs per-seed rows — it has them; the variance decomposition needs seed replicates —
   it has them).
4. **Anchor cells have no scratch arm** (6 `jepa` runs only, per the §6 matrix row and the
   anchor's L1-only purpose). If any sibling doc assumed an anchor benefit cell, that is a
   conflict to resolve — the matrix's 6-run count supports the no-scratch reading.
5. **Decision-memo §2 says "72-cell matched pretrain-vs-scratch benefit grid"**; the
   binding question and experiment-design both say 24 cells (8 datasets × 3 backbones).
   72 is presumably 24 cells × 3 pretrain seeds. Harmless, but the memo's wording should
   not leak into the paper.
6. **Local git timestamps are forgeable** in principle; §4.3 says so. *Resolved in the
   pre-freeze closure (2026-11-18):* pushing the tag to a private free remote is a freeze
   step (prereg §2, step 5), and the user names the remote at freeze time. OpenTimestamps
   stays optional and is not assumed, to honor the all-local/free constraint.
7. **Docs 01–04 did not exist when this document was written** (directory empty at
   authoring time). Cross-references to model/training/data/eval specs use
   experiment-design.md sections instead. If sibling docs change module or endpoint
   names, §2's slugs and §6's schema enums must be reconciled — the *values* here follow
   experiment-design.md and should win on content.
8. **SE formula sanity (verified, no action):** experiment-design §8's
   SE(Δ) ≈ √(σ²ₚ/3 + σ²ₛ/5) ≈ 0.9–1.5 pts at σ = 1–2 pts checks out
   (σ=1.5 → √(0.75+0.45) ≈ 1.1). Matrix totals also re-verified: 208 runs, 176.9 ≈ 177 h.
9. **SpeechCommands μ under the subsample option**: §4.2's candidate-pool rule computes μ
   for both SC variants at P0 so a G3 subsample choice cannot break the prereg. If the
   subsample is *random*, μ's data-side spectrum is estimate-stable, but the subsample
   seed must be pinned (seed 0) in the prereg — included in §4.2 item 3; red-team should
   confirm no other gate-3 degree of freedom can alter a filed prediction.
10. **§4.2 item 6 amended (Phase 1 Task 2, 2026-11-09).** The EMA is a frozen recipe pin,
    not a μ input, and the predictor init distribution joins the frozen set
    (`07-mu-estimator.md` D6, D12). Related open items for the user checkpoint:
    - the smoke-pair rule of 07 D13 (`-mulo`/`-muhi` from a pre-listed 7-setting
      mask-ratio grid, selected on `frac_unstable` with a separation rule, or the
      predictor-scale alternative of 07 §8 item 1);
    - its ordinal "Case 2", which 07 D13 now proves is forced on the mask-ratio grid, and
      which changes how G2's "collapse-side behavior" is read. That wording is left
      unchanged here until the user rules (07 §8 items 1 and 7).

    Proposed adjudication: `99-redteam-report.md` §6. *Ruled 2026-11-09:* option B, the
    init-gain pair (Case 1), so G2's wording stands as Case 1 reads it, with the I.8
    caveat (Flag 12).
11. **§4.2 item 3 now points at `03-data.md` §1b (Phase 1 Task 3, 2026-11-09).** The pool
    list lives in one place. The named "SC-v2 12-class" alternate is an 11-class view
    (03 Flag 20), the "next-cheapest T-JEPA tabular sets" are Higgs and ALOI, and MNIST,
    also on that list, is not admitted (03 Flag 17). Proposed adjudication:
    `99-redteam-report.md` §6.3.
12. **The gate-1 checkpoint rulings written in (Phase 1 Task 3b, 2026-11-09).** These
    are the knock-ons in this document:
    - §2.3: the smoke runs vary the predictor init gain.
    - §3: the per-run field `pred_init_gain`, smoke runs only.
    - §4.2 items 3, 4 and 6: 37 pool slugs, θ\* in fraction units with θ\* = 0, and the
      init-gain grid in the frozen set.
    - G1: the ruled trigger reading and the `smoke_pair.json` check.
    - P1 and G2: the init-gain pair, with the I.8 and LayerNorm caveats.
    - G3: the TAB restriction replaced by the pilot-timing rule, with the P5 budget risk
      (≈ +47 h, or +59 h with scratch).
    - §5.5: the ledger exists from entry 1.
    - §8.2 trigger 3: the ruled reading.

    The research-file wording is changed only by marked glosses there. Proposed
    adjudication: `99-redteam-report.md` §6.4.
13. **Fix round 1 (Task 3b, 2026-11-09): the second checkpoint and the review's
    findings.** The knock-ons in this document:
    - §4.2 item 4: θ\* is a single-stage freeze at G1, the per-domain median (07 §8
      item 12).
    - G1: θ\* filed; "the user's call" now cites plan Task 14 Step 7.
    - G2: no longer sets θ\*; each smoke run's step-0 |U| is read (02 §1.8).
    - G3: the 240 h headroom corrected (committed ≈ 244–264 h at Table 11's rates), the
      degradation rule written in, and the budget re-stated with it applied.
    - §5.3, §5.5 item 4, §5.6, §8.2 trigger 2, P5 and the §1.2 diagram follow.
    - Executor pins inside the user's rule, to check: the all-in reading of "total
      spend", the slot-cost definition, the SC nesting, and holding the named items at
      planning values in the table (07 Flag 30). The TAB selection rule among the filed
      rows ("fixed at G3 from pilot timing") is still not pinned exactly. That gap
      predates this round and is carried in the ledger.

    *Fix round 2 (2026-11-18; the user's budget decisions):*
    - G3's test is now two thresholds: (i) matrix ≤ 180 h and (ii) all-in ≤ 240 h. That
      supersedes round 1's all-in-≤-180 reading, and the misattributed "total spend"
      quote is corrected in G3.
    - SpeechCommands shrinks first, with SC nested in each level (user-approved).
    - The slot cost and its byte-order tie-break are an executor pin, accepted by the
      controller. L2's grid {3e-4, 1e-3} reuses §5.3 and is user-approved.
    - The named items stay held at planning values in the table.
    - The budget table now gives (i) and (ii) with a pass or fail for each. The rule
      picks L0-A at planning rates and L1-B (Jannis dropped, SC-B) at Table 11's rates.
    - The **TAB ID rule** is now pinned in G3 and 03 §1b. It is an executor pin,
      confirmed by the user at the G1 checklist (2026-11-18).
14. **Pre-G1 docs sync (2026-11-18): two corrections to the round-2 text.** Both came
    from the scoped re-review of round 2, and both are wording fixes inside rules
    already ruled.
    - *TAB ID rule, step 3.* The trigger condition is now "fewer than two feasible
      tabular rows remain". The old "two primaries infeasible and only one
      replacement" fired the trigger in a case that still keeps two tabular datasets.
      03 §1b.2 says the same.
    - *L2's reach.* L1 → L2 changes the choice only if S ≤ 25 h and C > ~35 h, and then
      saves at most 8.3 h, because a sweep over 25 h is already cut at every level. G3
      level 2 and "What the table says" now state this instead of "L2 stays live". The
      rule itself is unchanged; it only acts less often than round 2 implied.

    Adjudication: `99-redteam-report.md` §6.4 lines 43 and 45.

15. **§4.2 item 1 — the frozen code set is computed (pre-G1 docs batch 2, 2026-11-18).**
    The hand-written list ("everything under `src/jepa_mu/mu/` plus the tokenizer and mask
    files") is replaced by the import closure from `frozen_paths()`, which also covers the
    backbone recipe YAMLs and `models/recipes.py`. This is a controller ruling. The
    manifest in §4.3 step 1 is therefore generated, and `verify` fails when the closure
    holds a file the manifest does not list. For the user: the number of frozen files is a
    computed fact, and `prereg/MANIFEST-v1.sha256` is its record. Adjudication:
    `99-redteam-report.md` §6.5 line 19.

16. **User confirmation of the TAB ID rule, and the reader (pre-G1 docs batch 3,
    2026-11-18).**
    - *The TAB ID rule (§3 G3 text above and 03 §1b.2)* was an executor pin. The user
      **confirmed** it at the G1 checklist. Nothing in the rule changed. The user also
      confirmed H2's absolute 12 after a drop, and decided that a domain left one-sided by
      a gate-3 drop, swap or SC choice is excluded, not scored (04 §7.3, Flag 13).
    - *§4.2 item 1.* The computed closure now excludes `data/registry.py`, `data/splits.py`
      and sklearn, because μ reads its training data through the frozen `mu/reader.py`
      (01 Flag 25; 03 Flag 38). The closure is 21 files, and §4.3 step 1 still takes its
      list from `frozen_paths()`.
    - *Narrowing and minimum (batch 4 review, 2026-11-18).* The one-sided exclusion that
      G3 records has an outcome-blind trigger: the filed predictions over the post-G3
      scored cells are all one class (04 §7.3, Flag 13). A domain that is two-sided
      post-G3 but one-class only among its resolvable cells is scored as filed. H2 also
      needs at least 2 scored domains (user decision, 04 §7.3 item 3). G3 therefore
      records at most the count of scored domains, never the exact count. Wording only.
    Adjudication: `99-redteam-report.md` §6.4 line 47 and §6.5 line 26 (the narrowing: line 28; the minimum: line 30).

17. **Pre-freeze closure, 2026-11-18.** Class A work orders from
    `docs/superpowers/phase2-prep/closure-register.md` §3.1, applied to this document:
    - A01: §4.2 Stage A item 9, the freeze vehicle for 02's training pins.
    - A02: P2's order within the phase, with the Arm S sweep after the caps.
    - A04: G3's 25 h sweep comparison is made once, for L0-A.
    - A05: the two-layer config freeze (§3, generated set).
    - A06: ladder items 2 and 3 re-costed and item 4 deleted (03 §6 and prereg §11 already
      forbid re-subsampling SC after G3); the stale "item 4 is spent" sentence follows it.
    - A07, A08: amendment approval and the mid-grid code-fix rule (§4.4).
    - A09: failed runs (§5.5 item 1). The clause that scores the cell was held back until
      Q1 was answered (see part 2).
    - A10: the variance and throughput reviews (§5.5 items 3 and 5).
    - A11: the tag push is a freeze step (§4.3).
    - A12: the VRAM envelope and timing-run failures (G3, TAB ID rule).
    - A13: no mid-epoch checkpointing (G3).

    Part 2 (2026-11-18, after the user answered closure Q1–Q8 with option 1):
    - A03 and A14, held back above, are applied: the §5.3 sweep estimate (≈ 29–48 h,
      an estimate) and the thermal discount D in G3 test (i). The G3 table keeps the
      plan as specified and gains a corrected estimate (closure register §4).
    - A09's held-back clause is applied (Q1: an incomplete cell is not resolvable and
      stays in the denominator).
    - Q5 lands as the "anchor OK" reading in §8.1. Q1 lands as the H2 underpowered
      wording in §8.1.
    - Q7 lands in P1 (the full-protocol timing pass) and G3 (projection at the epoch
      cap, the tabular time-cap with its 50-epoch floor in the TAB ID rule, test (ii)
      counting every GPU-h spent).
    - Q8 lands in G1 (`pair: null`), G2 (pass statistic, 10 GPU-h escalation), G4
      (scoop judgment), §5.5 item 4 (late trigger) and §8.2 (every switch is the user's
      ruling).
    - Two stale spots are fixed: `lr` and `compute_cap_gpu_s` live in
      `configs/derived/` (§3, §5.3), and Flag 6 now records the tag push as a freeze
      step.
    Each of these is marked in the text as a user decision (2026-11-18) with its
    closure question. The figures from closure register §4 are estimates, not
    measurements.

    Review r1 fixes (2026-11-18, docs batch 5 review):
    - §5.3 states the sweep selection metric (Q4). §5.6 and the §1.2 diagram now follow
      the Q8 late trigger, and every fallback switch is shown as the user's ruling.
    - R-b (the time-cap uses G3's projected epoch time, measured ÷ D), R-c (a censored
      Arm S pilot is projected at 100% of cap_S), R-e (a refused amendment 1 applies the
      next level), R-f (P1 spend counts toward test (i)) and R-g (a swapped-in tabular
      alternate gets the 3-family timing pass) are written into P1, G3 and §4.4.
    - The ≥ 40-min late-window clause is relabelled as register order A14.
    - Wording follows A43 (retrieval audit, `retrieval` endpoint, no bits), A32 (`diverged`
      in `stopped_by`) and A33/A35 (seed streams, no augmentation). The sweep figure for
      L0-B (≈ 26.7 h, estimate) is added, and the "63 h reserve" is restated as
      240 h − the all-in projection (≈ 38 h at the central estimate).
    - For the user to confirm at G1: A04, A06, A07, A12, R-b, R-c, R-e, R-f and R-g.

**Added 2026-11-19 (Phase 2, Task 16a: the P1 run set as built; adjudication in
`99-redteam-report.md` §7 "Phase-2 implementation findings").** Sources: the plan's rulings
R1–R20 (`docs/superpowers/plans/2026-11-19-phase2-train-stack.md`) and the Phase-2 ledger's
`Ruling:` lines (`.superpowers/sdd/2026-11-19-phase2-train-stack/progress.md`, a local working
file). No threshold, hypothesis or filed prediction changes; the G2 statistic is applied as
frozen.

18. **The `-shape` suffix (§2.3; R4, digest 05 G-1).** The closed suffix list gains `-shape`,
    because the shape pass's (b1, `sup`) run and the Arm S plateau pilot of each slot would
    otherwise share the id `p1-{slot}-b1-sup-s0`. The thermal re-bench is the queue row
    `p1-rebench`, kind `bench`, outside the run-id grammar because it is not a run. Cost if
    wrong: a rename.
19. **P1 as built (§2.4, §3, P1, G2; R3, R12–R16, R19, ledger rulings from the Task 2, 13 and
    15a reviews).**
    - *Configs and seeds:* 51 `p1a` configs now and 8 `p1b` plateau-pilot configs after the
      tabular time-caps, pinned by `configs/runs/MANIFEST-p1.sha256` (PF07); a manifest
      rewrite never re-hashes the other phase's files. P1 keys its seeds on 1000 + the
      prediction row (R3). P1 has no derived layer: LR 1e-3 and no compute cap are in the
      committed file.
    - *Horizons (R12), the rate G3 reads (R13), the re-bench (R14), no test split (R15)* as
      written in P1. R12 and R13 are controller rulings inside the user's Q7 pins, not new
      measurements, so their costs if wrong are a repeat of the timing runs and a different
      summary statistic.
    - *R16 (for the user):* the anchor B3 shape run and the smoke-pair eval-timing pass are
      additions to the P1 contents the user fixed at Q7. They are measurement-only and
      removable. `phase2-user-review.md` item 3.
    - *The queue:* re-bench first, then the smoke pair, the timing runs and the shape runs;
      `max_resumes` 1 / 3 / 0 by row kind.
    - *G2:* the verdict gates on exactly the frozen three-part statistic. The slope's point
      count is a non-gating note, never a fail reason.
20. **`stopped_by` (§5.4, §6.2 row 18; R11).** The enum gains `hard_ceiling` (Arm S's runaway
    guard, which 02 §2.2 already had but the schema did not) and `max_steps` (the P1 shape
    pass's step horizon). At one Arm S boundary the priority is plateau > compute_cap >
    hard_ceiling. `results.csv` rows are Phase-3 work; the enum is fixed now so that P1's
    `train_summary.json` files already use it.

**Added 2026-11-19 (Phase 2, Task 16c: the P1 queue as merged; adjudication in
`99-redteam-report.md` §7, items 13 onward).** Sources: `runner/p1.py`, `runner/queue.py`,
`tools/eval_timing.py` and `analysis/p1.py` on `phase2-train`, and the ledger rulings made
after Task 16a. No threshold, hypothesis or filed prediction changes.

21. **The eval-timing row and the bench flags (P1 queue; R16, ledger rulings from the Task 16a
    report and the Task 14b review).** R16's eval-timing pass is the queue row
    `p1-evaltiming` (order 3, kind `bench`, depending on both smoke runs, `max_resumes` 1,
    `row1/eval`), which runs `tools/eval_timing.py` and writes `results/p1/eval_timing.json`.
    `p1a.csv` was regenerated for it; the configs and `MANIFEST-p1` are byte-identical, since
    the manifest pins configs only. Each bench row declares the operational flags its tool
    accepts (`BenchCommand`). An Arm S pilot at its ceiling records `hard_ceiling`. The pass
    times each smoke run's `primary.pt` (best-epoch weights), not R16's "final checkpoints";
    the controller accepted this, because the timing does not depend on the weight values.
    The phase smoke before P1 is ≈ 0.5–2 GPU-h (estimate, unmeasured), charged to
    `reserve/phase-smoke`; P1 + smoke ≈ 16–18 GPU-h ≈ 5.4–5.9% of 300. Flag 19's
    queue bullet ("re-bench first, then the smoke pair, the timing runs and the shape runs")
    gains the eval-timing row after the smoke pair.

**Added 2026-11-19 (Phase 3, Task 21: the grid run child).** Source: `runner/run.py` on
`phase3-grid`. No threshold, hypothesis or filed prediction changes.

22. **Column 27 is the run's identity, not the bare config hash (§6.2 row 27; C G-11, R20).**
    A P final (`lr`), an S sweep point (`compute_cap_gpu_s`) and an S final (both) read
    values decided mid-grid from `configs/derived/{run_id}.json`, which the child copies to
    `runs/{run_id}/derived.json` at its first start. `meta.json`'s `config_hash`, the
    checkpoint identity and so row 27 are `resolve.identity_hash`: sha256-12 of the frozen
    config bytes + `b"\0"` + the derived bytes. For every run without a derived file (P1, P
    sweeps, anchors, Arm R) it equals the config file's sha256-12, as before. Red-team: a
    reader that recomputes row 27 from `config.yaml` alone will disagree for exactly those
    three kinds, by design; nothing in the pipeline compares the two.

**Added 2026-11-19 (Phase 3, Task 25: the docs re-read against the merged grid stack;
adjudication in `99-redteam-report.md` §10).** Sources: the merged docstrings of
`analysis/results_io.py`, `runner/grid.py`, `runner/queue.py`, `runner/budget.py`,
`runner/sweep.py` and `eval/stage.py`, digests B–D, rulings X1–X7, and the Phase-3 ledger
rulings. No prereg file, threshold or μ byte changes. RD-D5 is filed in
`analysis.frozen.READINGS` and put to the user on `docs/superpowers/phase3-user-review.md`.

23. **The results table, the cell ledger and the grid queues as merged (§2.3, §2.4, P2, P7,
    §5.3, §5.4, §6.1, §6.2).**
    - *`results.csv` (X5):*
      - the dedupe key gains `metric` and `probe_lr` (B C1, C3);
      - `val_top1_acc` rows make the LR choice re-checkable, and `balanced_acc` is dropped (B
        C2);
      - `probe_lr` is the 33rd column;
      - `hard_ceiling` is stored verbatim (X4), and Arm R's `stopped_by` is empty;
      - `note` has a closed vocabulary, and `excluded_prereg` has none yet;
      - rows are staged and committed in one batch.

      The total is 4,884 rows, not "~1,500" (B C10). Cost if wrong: the file is append-only, so
      any later change is a migration.
    - *Arm R ids are in-phase* (X2). This supersedes "p7-…".
    - *`cells.csv` (RD-D5, R19):* always 26 rows, an explicit `position` column over the
      post-swap, pre-drop list, and G3's per-cell plan columns (R-T9a). It departs from digest
      D G-20, which left dropped rows out. Cost if wrong: every grid seed stream; free before
      P2, impossible after.
    - *The queues:* the six steps with `lrsel` and `cap` rows between them, `RE_EVAL` →
      `COMMIT_STAGED` → `GC` after each run, `category_for`'s ledger rows, uncharged CPU rows
      (X1, X7). P7 is one `p7-reeval` row (R4), because (b)–(d) now run inside each phase.
    - *cap_S* is written to the derived layer from `primary_gpu_s` (RD-C3), not by regenerating
      configs.
    - *Stale references:* the gate ledger's "05 §5.1" and "05 §5.1–§5.2" are resolved in §5's
      preamble (digest D §0 item 10). The ledger is append-only, so the correction lives here.
    - *The G3 worked table (P1 → G3) is re-pinned:* L0-B is 178.607 / 207.024, so the headroom on
      (i) is 1.393 h, not ≈ 4.9 h (RD-D1–D4, R-T18a–e; `test_walk_scenario_h`). The choice is
      unchanged. Red-team: this is the figure that most needs checking against P1's
      measurements. Most of the change in (i), 2.81 of its 3.48 h, is launch overhead at an
      assumed 37.5 s per child, which P1 has not measured yet.

**Added 2026-11-30 (Task X102: the analysis code aligned with the pre-registration).** Source:
`analysis/scorecard.py` on `fix/analysis-prereg`, and the results-template report's §2 (item B3).
No prereg file, threshold, filed prediction or frozen reading changes, and no tree row's
condition changes.

24. **§8.1, tree row 4's printed label (B3).** RD-B10 holds row 4 for any H5 that does not pass,
    but the table's label says "(1-epoch diagnostic ties μ)", which prereg §5 H5
    (pr:1111-1114) ties to C6 parity only. The scorecard now prints a label that names the
    deciding control(s) and keeps the parenthetical only when C6's one-sided bound is ≤ 0
    (§8.1's as-built note). Red-team: the framing column, "honest demotion: mediator chain is
    the headline", is still printed when C1–C5 alone decide, or when a margin shortfall does.
    The prereg's reframe is C6-specific, so no pre-registered framing exists for those cases;
    that is a question for the paper's outcome map, not for the code. Cost if wrong: one label
    string.

    *Kept asymmetry (X102 review M1).* The label says C1–C5 "tie or beat μ", but C6 always
    "ties μ", because it keeps §8.1's words for C6. Both say the same thing, a one-sided
    bound ≤ 0, so C6 can beat μ outright (say a Δρ̂ of −0.25 with a bound of −0.4) and the
    label still says "ties". This is the prereg's own reading: pr:1112 calls this branch
    "one-epoch-diagnostic parity", which is why the code keeps it. Red-team: if the paper's
    outcome map words this branch, it should say "ties or beats μ", and quote C6's Δρ̂ beside
    it.
