# Phase 3 review: what you decide before the grid

**What this is.** Phase 3 built the grid stack: everything gate 3 (G3) and the grid phases P2–P7
need, from the G3 cost model and walk to the evaluation stages, the results schema, the
confirmatory and secondary analyses and the scorecard. It is on the branch `phase3-grid`. It ran on
the CPU only and spent **0 GPU-h**. Nothing in it has touched the GPU, and nothing will until you
have read this page and the Phase-2 page before it (`docs/superpowers/phase2-user-review.md`,
which covers P1).

The page has three parts:

- **The budget, bad news first** (§1). The grid still fits, but with much less room than the
  digests said.
- **The frozen readings** (§2–§8). Where the frozen text (prereg, 04, 05) can be read two ways,
  Phase 3 implemented exactly one reading, with no switch to the other, and filed it in
  `src/jepa_mu/analysis/frozen.py` as `READINGS`. Amendment 1, which G3 drafts, files that registry
  verbatim, so what you confirm here is the text that gets timestamped. The readings are ordered by
  how much each one can move, verdict-flipping ones first.
- **Other decisions and notes** (§9–§10). These are choices that are not readings of frozen text,
  but have a price you should know.

*Why this page exists:* every ruling below was made while you were away, so none of them is your
decision yet. A pre-registered study stays honest only if the person who owns it sees each such
choice and its price before any data that could tempt a change exists. Rulings X0.2 and X0.3
(`docs/superpowers/phase3-prep/rulings.md`) are the reason the readings are implemented one way
and filed before P2. With one code path, the choice is visibly made blind to the outcome. Every
number on this page names its source. All budget figures are **projections at planning rates
(scenario H)**; G3 recomputes all of them from P1's measurements.

## Measured after P1 (2026-11-20): read this first

**Decided the same day.**
- **The user's decisions:**
  - the user delegated every reading on this page to Claude, and each was taken as recommended (gate ledger Entry 9);
  - approved the disk plan (below);
  - ruled G4 clean (Entry 11);
  - approved amendment 1 (Entry 12).
- **What followed:**
  - the real G3 ran and matched the dry run byte for byte (Entry 10);
  - amendment 1 was filed as `prereg-v1.1`.

What this section said before those decisions follows.

P1 is finished. Several projections on this page now have measured answers. The sections below
still give the pre-P1 projections, because they explain how each figure is computed. Where they
disagree, this section wins. Details are in the gate ledger, Entry 8 (`results/gate-ledger.md` in
the main checkout, uncommitted until you approve it).

- **G2 passed.** `-muhi`'s early-rank slope is 0.902 against `-mulo`'s 0.466, and its unstable
  count at epoch 5 is 70 against 20. Both runs finished 75 epochs with finite losses. No G2
  debugging was spent, so the §1 question of how much debugging the headroom allows is moot.
- **P1 cost 7.968 GPU-h** (2.7 % of 300). The roadmap planned ≈ 10.4. Every run fitted at
  micro-batch 256, with a peak of 1.83 GiB. D = 0.906, so X8's D < 0.85 rule (§9.2) does not fire.
  The tabular time caps are adult 399, helena 206 and jannis 91 epochs.
- **The budget is no longer thin.** A G3 dry run of the real `tools/g3.py` on P1's measured files
  picks **L0-A**: the full grid, a 2-point sweep, no swaps, all three tabular IDs ok. Its
  headroom is **(i) 48.6 h** (matrix 131.4 h ≤ 180) and **(ii) 86.1 h** (all-in 153.9 h ≤ 240).
  §1's 1.393 h at L0-B was the pre-P1 projection at planning rates, and it is superseded. This was
  a dry run only: it used this branch's unmerged code and copies of the inputs in a scratch
  root, and it wrote nothing into the repository. *Since then:* the real G3 ran on `phase3-grid`
  and gave the same record, byte for byte (Entry 10).
- **The bad news is now disk, not GPU time.** On the L0-A grid, the phase-gate disk projection is
  **97.5 GB against the 60 GB cap** in `research/constraints.md`: 46.7 GB in use now plus 50.8 GB
  for the 366 remaining runs. The per-run sizes are scaled from T26's rehearsal. The one measured
  P1 b1 run agrees, at ≈ 278 MB once its `prev.pt` is pruned. What frees space:

  | Lever | Frees | Whose call |
  |---|---|---|
  | Delete the `.pt` files of the two phase-smoke directories `runs/smoke/*` (446 files); their verdicts stay in `results/smoke/*.json` | 22.2 GB | yours |
  | Prune `ckpt/prev.pt` of finished runs: the existing rule, 02:616-617, `tools/gc.py --apply` | 1.66 GB | spec'd, but irreversible, so yours to start |
  | Prune P1's pilot `ckpt/last.pt` after G3 (06 §8.3, this branch's `tools/gc.py`) | ≈ 5.7 GB | spec'd, after G3 |
  | §9.6: delete grid runs' `ckpt/last.pt` and `best.pt` at `gc` | ≈ 24.6 GB of the 50.8 | yours (it replaces 06 §8.3's keep rule) |
  | Raise the 60 GB cap (the drive has ≈ 150 GB free) | none | yours (`constraints.md` is binding) |

  §9.6 frees ≈ 24.6 GB, not the ≈ 30 GB §9.6 itself quotes. That figure counted the sweep points'
  checkpoints, and sweep points never reach `gc` (M4, Flag 26), so §9.6 never touches them. The
  projected usage at the grid's end:

  | Deleted | Projected |
  |---|---|
  | nothing | 97.5 GB |
  | the spec'd prunes only (`prev.pt`, then P1's `last.pt` after G3) | 90.1 GB |
  | the smoke `.pt` files and the spec'd prunes | 67.9 GB, over the cap |
  | the smoke `.pt` files and §9.6 | 50.6 GB, just over the warn |
  | **the smoke `.pt` files, §9.6 and the spec'd prunes** | **43.2 GB, under the 50 GB warn** |

  **Recommendation: approve all three before P2.** Delete the smoke `.pt` files, approve §9.6,
  and let the spec'd prunes run (`prev.pt` now, P1's `last.pt` after G3). If you would rather
  keep checkpoints, raising the cap is the alternative. §9.6 could also be extended to the sweep
  points' `ckpt/last.pt` once their point record exists, which frees ≈ 6.8 GB more (that would be
  a new rule, not built).

  *Since then:* all three were approved.
  - The smoke `.pt` files, `prev.pt` and P1's `last.pt` are deleted, 29.6 GB in all, and usage is 16.9 GB.
  - §9.6 is implemented and reviewed: Task X96, commits `06831e6` and `e31c1be`.
  - On the frozen L0-A queues, the remaining runs' projection falls from 50.763 GB to 26.124 GB.
- **An incident to disclose.** A CPU test campaign run beside the `p1b` pilots exhausted RAM, and
  the OOM killer killed the SpeechCommands pilot once. It resumed from its checkpoint and
  finished at its plateau. About one epoch was lost (Entry 8). The cause was a bad call by the
  controller (Claude), now guarded against.

## The short version

| When | Items | Your time (a guess) | What it unblocks |
|---|---|---|---|
| **Now, before G2** | §1: the budget headroom, which G2 debugging and P1's launch overhead share; how far debugging can go before it changes the grid; whether G3 should measure alternates when every tabular primary fails only on budget (§1.3) | ≈ 20 min | an informed G2 escalation call |
| **Before G3** | §2 (RD-B1, RD-B2, RD-B3, RD-B4, RD-B9): readings that can flip H1 or H2 | ≈ 25 min | amendment 1 |
| **Before G3** | §3 (RD-C1, RD-D5): seed positions after a swap; the 26-row `cells.csv` | ≈ 5 min | the grid configs (free before P2, impossible after) |
| **Before G3** | §4 (RD-D1, RD-D2, RD-D3, RD-D4, RD-D6, RD-D7, RD-D8) and §4.9: how G3 prices the grid | ≈ 20 min | G3 itself |
| **Before amendment 1 is tagged** | §5–§8 (RD-B5, RD-B6, RD-B7, RD-B8, RD-A8, RD-C2, RD-C3, RD-C4, RD-C5, RD-C6, RD-A2, RD-A3, RD-A4, RD-A7, RD-A9, RD-B10): secondary, values, bookkeeping, interpretation | ≈ 30 min | amendment 1 (`prereg-v1.1`) |
| **Before G3** | §9.1 the attentive cost; §9.2 X8's D < 0.85 rule | ≈ 5 min | G3's inputs |
| **Before the first GPU run on the merged code** | §9.3: the environment baseline is recorded, or re-recorded with `--replace` | 2 min, one command | every launch (PF11) |
| **Before P2 and P3** | §9.4–§9.8: ladder drops block the GPU until filed; halts and the stage timeout; **deleting finished grid runs' checkpoints (your call: the grid likely crosses the disk halt without it)**; the smoke's load window; `--root` | ≈ 15 min | P2, then P3 |
| Optional | §10: implementation notes (row vocabulary, two wrong spec texts, the scoop windows) | ≈ 5 min skim | nothing unless you overturn one |
| After this page | G2, then G3, then amendment 1, then the P2 smoke and P2 | P2 ≈ 21.9 GPU-h projected (§1.5) | the grid |

The default for every reading is **confirm**. Rejecting one before P2's first run is cheap. It
costs one task's rework (the code and its test, X0.2) plus an entry in amendment 1, and it is honest,
because no grid data exist yet. After P2's first run, the same change is an amendment that re-runs
data, or it is impossible (RD-D5 changes every seed stream), or, for an analysis reading, it is a
post-data deviation that has to be disclosed as one.

### How the stakes classes are ordered

Each reading carries one stakes class (`analysis.frozen.Stakes`). The page follows that order,
which `tests/test_phase3_readings.py` enforces:

| Stakes | What a wrong reading can do | Readings |
|---|---|---|
| `verdict` | flip H1 or H2, the confirmatory hypotheses, at the knife edge | RD-B1, RD-B2, RD-B3, RD-B4, RD-B9 |
| `seed` | change every grid seed stream | RD-C1 (superseded), RD-D5 |
| `g3` | change G3's choice of grid scale, or a phase gate's ladder call | RD-D1, RD-D2, RD-D3, RD-D4, RD-D6, RD-D7, RD-D8 |
| `secondary` | flip the label of a secondary hypothesis (H3–H5) | RD-B5, RD-B6, RD-B7, RD-B8 |
| `values` | change a few runs' numbers | RD-A8 |
| `bookkeeping` | change training or sweep bookkeeping, with no verdict at stake | RD-C2, RD-C3, RD-C4, RD-C5, RD-C6 |
| `interpretation` | change an interpretation-only flag or reported context | RD-A2, RD-A3, RD-A4, RD-A7, RD-A9, RD-B10 |

### Where each decision binds

```mermaid
flowchart LR
    now["Now: read §1"] --> g2["G2 (pilot verdict)<br/>debugging is paid<br/>out of test (i)"]
    g2 --> g3["G3: tools/g3.py<br/>applies RD-D1..D8"]
    g3 --> grid["gen_configs --phase grid<br/>cells.csv (RD-D5),<br/>amendment-1 draft"]
    grid --> a1["amendment 1 filed,<br/>tag prereg-v1.1<br/>(READINGS verbatim)"]
    a1 --> smoke["P2 smoke"] --> p2["P2: first grid data"]
    p2 --> later["P3..P7, phase gates<br/>(RD-D8)"]
    later --> analysis["analysis and scorecard<br/>(RD-B*, RD-A*)"]
```

A reading is cheapest to change left of `p2`. The `g3` readings act at G3. The analysis readings
act only at the end, but they must be filed before `p2` all the same: a rule chosen after the data
exist cannot be shown to be outcome-blind.

## After this page, in order

1. **Your answers.** Write any rejected reading, or any changed decision in §9, into the gate
   ledger as a dated line. A rejected reading becomes one task's rework (code and test) before G3,
   then an amendment-1 entry.
2. **P1, G2 and G3** as the Phase-2 page and 05 describe them. G3 is
   `uv run --frozen --offline --no-sync python -I tools/g3.py`, a CPU tool that writes
   `results/g3/g3.json` and refuses unless every P1 row is done.
3. **The grid configs and the amendment-1 draft:**
   `uv run --frozen --offline --no-sync python -I tools/gen_configs.py --phase grid --g3 results/g3/g3.json`.
   It writes `results/cells.csv`, the P2–P6 configs, the queues, the manifests and the draft under
   `results/g3/amendment-1-draft/`. It never writes `prereg/`. You file the amendment and tag it
   `prereg-v1.1`.
4. **The environment baseline** (§9.3), if it was recorded before Phase 3 merged.
5. **The P2 smoke**:
   `uv run --frozen --offline --no-sync python -I tools/smoke.py --phase p2 --device cuda --i-confirm-gpu`.
   That covers 18 shapes. It is charged to `reserve/phase-smoke`.
6. **P2**, started by hand from `configs/queues/p2a.csv` with `tools/runqueue.py`, as P1 was.

---

## 1. The budget, stated plainly (bad news first)

### 1.1 The central estimate: L0-B passes test (i) by 1.39 h

G3 picks the grid's scale with two tests (05 G3; pr:2303–2310):

- **(i)**: the projected training matrix plus the P1 spend must be ≤ 180 h;
- **(ii)**: the all-in total, which is (i) plus the LR sweeps and the reserve spent before G3,
  must be ≤ 240 h.

It walks the combinations in a fixed order and takes the first that passes both:

- `L0` is the full grid with 26 cells;
- `L1` drops one tabular slot;
- `-A`, `-B` and `-C` train SpeechCommands on 100%, 50% or 25% of its training clips.

The source for the table is `tests/analysis/test_analysis_g3.py::test_walk_scenario_h` (pins
`T28_PINS` in `tests/fixtures/g3_scenario_h.py`). It runs scenario H, the closure register's
central planning case, through the real cost model and walk:

| Combination | (i) matrix, h | (ii) all-in, h | Result |
|---|---|---|---|
| L0-A (SC at 100%) | 201.332 | 235.294 | fails (i) |
| **L0-B (SC at 50%)** | **178.607** | **207.024** | **passes: the choice** |
| L0-C (SC at 25%) | 167.271 | 192.919 | would pass |
| L1-A | 182.408 | 211.358 | fails (i) |
| L1-B | 159.683 | 183.088 | would pass |
| L1-C | 148.347 | 168.983 | would pass |

L0-A's 3-point sweep estimate is 50.943 h, which is above 25 h, so the 2-point sweep applies at
every level and L2 equals L1 (05 G3 step 3).

**The headroom on (i) is 180 − 178.607 = 1.393 h.** On (ii) it is 32.976 h. Test (i) is the
binding one. The digests said 4.9 h (digest D §0 item 2), and that figure is now stale.

**That 1.393 h is one margin, and two unknowns share it:** the G2 debugging you spend, and the
launch overhead P1 measures. Every second of mean launch overhead per child above the assumed
37.5 s costs 0.075 h of (i), so each one leaves less room for the other (§1.3 has the line).

### 1.2 Why the headroom shrank from 4.9 h to 1.39 h

Scenario H as filed gave L0-B 175.125 / 201.792. The merged model gives 178.607 / 207.024. The
term-by-term move is pinned in
`tests/analysis/test_analysis_g3_cost.py::test_scenario_h_under_the_readings`. In plain words:

| Change | Effect on (i) | Why |
|---|---|---|
| Row 14 (snapshots) is 0 h, not 3.0 h (RD-D4) | −3.0 h | every projected epoch already contains a snapshot, so a separate row counted it twice |
| Row 13 (evaluation) from its parts | −0.05 h | 3.55 h of components against the filed 3.6 h |
| SC-B projected honestly (RD-D2) | +3.415 h (P), +0.222 h (S) | SC-B trains on half the clips but still validates on the full 9,981-clip split, so halving the whole epoch under-projected it |
| One launch overhead per child: 198 finals and anchor runs, 72 Arm R runs, at 37.5 s each | +2.0625 h, +0.75 h | every child process pays start-up (R-T18c/e); the filed arithmetic never had it |
| `load_s`, 1.0 s per probed checkpoint × 296 | +0.0822 h | building the encoder and loading the checkpoint for each evaluation (R-T18d) |
| **Total** | **175.125 → 178.607** | |

Test (ii) carries all of that, plus:

- the sweep re-pricing (R-T18a), 27.183 h against 26.667 h;
- 96 sweep-point launches, +1.0 h;
- the truncation extraction of the 48 P sweep points, +0.1244 h;
- SC-B's rescaled S wall ratio (R-T18b), +0.1103 h.

The two biggest moves pull in opposite directions. The honest SC-B projection costs about what
removing the double-counted row 14 saves. What tips the balance is **launch overhead**, a cost
that was real all along and simply not counted.

### 1.3 What tips L0-B over

| Change | Result | Source |
|---|---|---|
| **G2 debugging**, charged to `row2/g2-debug`, which test (i) counts (RD-D3) | (i) rises hour for hour: 5.0 h gives L0-B 183.607 ✗, and the walk picks L0-C at 172.271 ✓. **≈ 1.39 h of debugging tips L0-B over** | `test_g2_debug_coupling` (D T-21, re-pinned) |
| **Launch overhead.** L0-B passes (i) only if P1's measured mean launch overhead is **≤ 56.08 s per child** (with no debugging). At 60 s, L0-B gives 180.294 ✗ and the walk picks L0-C (168.959 / 195.206) | the scenario's 37.5 s is the midpoint of digest A §5's range, 0.3–1.2 h for 72 Arm R launches, i.e. 15–60 s per launch. It is **not a measurement**; P1 measures it (the mean of fresh done attempts' `wall_s` minus their epochs, R-T18e) | `tests/analysis/test_analysis_g3.py::test_user_page_budget_figures` (bisection on L0-B's (i), to 0.01 s; the ledger's T18 re-review had 56.1 s) |
| **High validation cost** (the closure register's variant) | L0-C, 171.843 / 197.492 | `test_walk_sc_fix` (D T-8) |
| **B2/B3 epochs 1.25× slower on Arm P only** | L0-C, 178.873 / 206.334, so even L0-C keeps only **1.127 h** of headroom on (i) | `test_walk_sc_fix` (D T-8) |
| **B2/B3 epochs 1.25× slower on both arms** | L0-C fails (i) at 182.915; the walk picks **L1-B, 176.578 / 202.209**, which drops a tabular slot (jannis, the highest marginal slot cost, §4.9) | `tests/analysis/test_analysis_g3.py::test_user_page_budget_figures` (every b2/b3 Arm S time × 1.25 on top of T-8's Arm P scaling; the ledger's T18 review had the figure first) |
| **Every S pilot censored** (projected at 100% of cap_S) | digest D: nothing passes (L2-C 223.3 / 242.4), so the pilot-budget trigger fires and the fallback becomes your ruling. **On the merged model G3 stops one step earlier, and that step costs GPU-h:** see the note under this table | digest D §0 item 4, **before the readings**. Not re-pinned on the merged model (a scratch run, below). The direction is certain; the exact figures are not |

**The sensitivity line.** Test (i) counts one launch for each of 270 children (198 finals and
anchor runs, 72 Arm R runs), so it moves 270 / 3600 = 0.075 h per second of mean launch overhead.
G2 debugging is also paid out of (i), hour for hour. L0-B therefore survives iff the debugging
spent is at most **1.393 − 0.075 × (launch_s − 37.5) GPU-h**:

- at 15 s, the low end of digest A's range, ≈ 3.08 h of debugging fits;
- at the assumed 37.5 s, 1.39 h fits;
- at 56.08 s, none fits;
- at 60 s, L0-B fails with **zero** debugging.

*Source:* `tests/analysis/test_analysis_g3.py::test_user_page_budget_figures`, which pins the slope at 270/3600 and the headroom at 15 s.

**The censored case, step by step.** This is a scratch run on the fixture, with every non-tabular
S pilot censored and the tabular pilots as planned. It is not a pinned test.

- The grid is now so far over budget that the TAB ID rule's budget clause finds even L2-C failing
  with each tabular primary. It judges all three (adult, helena, jannis) infeasible, reason
  `budget_l2c`, and not because a measurement failed.
- G3 then refuses with `AlternateNeeded` and asks for higgs's P1 treatment (RD-D7).
- Each alternate's treatment costs ≈ 1.5 GPU-h (`row1/alt-timing`). The rule asks for higgs, then
  aloi, before it can reach a grid or the pilot-budget trigger. That is up to ≈ 3 GPU-h of
  measurement on a grid that may stay infeasible whatever those measurements show.
- The scratch run stops at the first refusal, so whether an alternate would pass is not known.

**Flag for you.** You may want to rule now that when every tabular primary fails only the budget
clause, G3 fires the pilot-budget trigger without measuring alternates. As built, it measures them
first (RD-D7, TAB ID, `analysis/g3.py`).

What L0-C costs scientifically: SpeechCommands trains on 25% of its clips (SC-C). Every cell stays
in the grid, but the three SC cells' runs are noisier, so they carry less power (digest D G-2). L1
loses three cells outright and the tabular domain keeps two datasets. The walk's order (shrink SC
first, then drop a slot) was approved on 2026-11-18 (05 G3 step 2).

One older piece of bad news is already fixed. Digest A §0 item 1 found that running the CPU
probes inside the GPU child would charge them, ≈ 1.6 h measured (≈ 6–7 h in the Phase-2 audit),
against the frozen "CPU probes cost 0 GPU-h". Ruling X1 moved them to an uncharged CPU stage, so
none of the figures above contain them.

### 1.4 What you decide: G2 debugging, before G2

**Question.** If the G2 smoke pair fails, how many GPU-h of debugging are you willing to spend,
knowing what each hour does to G3?

**Recommendation.** Decide it now, before G2 starts, and write it in the gate ledger. The prereg's
escalation point is 10 GPU-h of reserve (05:630–633; `budget.G2_ESCALATION_GPU_H`). That is about
7.2× the 1.39 h headroom, so at the escalation point G3 would already have moved to L0-C (the
L0-C headroom is 180 − 167.271 = 12.729 h). The prereg rule stays as it is. What you decide is
whether you accept SC at 25% as the price of up to ≈ 12.7 h of debugging, or whether you would
rule earlier.

How much debugging L0-B itself can absorb depends on P1's launch measurement, which P1 delivers
before any G2 debugging would start: **1.393 − 0.075 × (launch_s − 37.5) GPU-h** (§1.3's
sensitivity line). If P1 measures 56 s or more, L0-B is gone with no debugging at all. The question
is then only how far into L0-C's 12.7 h you would go.

**Why.** The tools never stop debugging for you, and they never choose a fallback (digest D §0
item 7). If the decision is made mid-debugging, the sunk hours bias it. Made now, it is blind.

**Cost if wrong.** Spend without a plan and G3 drops SpeechCommands to 25%, or with more than
≈ 12.7 h a tabular slot, with no one having chosen that.

**Cost to change.** None. This is a decision about future spend, not a reading.

### 1.5 What Phase 3 spent and what P2 costs

- **Phase 3: 0 GPU-h.** Every test hides the GPU (`tests/conftest.py`), and no command in Phase 3
  touched it (X0.1).
- **P2, the 9 time-series cells, ≈ 21.9 GPU-h at scenario H, L0-B.** This splits into:
  - 16.925 h of training finals (3 P runs and 5 S runs per cell, with their launches);
  - 3.611 h of sweep points (2 per cell and arm);
  - 1.322 h for row 13's GPU stage (extraction, `load_s`, the audit views, the attentive fits and
    the Arm R children).

  *Source:* `tests/analysis/test_analysis_g3.py::test_user_page_budget_figures`. It splits the walk's own cell plans (`analysis.g3_cost.cell_plans` on
  `g3_scenario_h.model_inputs("B")`) by phase. The five phases' splits rebuild the walk's matrix
  and sweeps exactly and sum to 191.424 h. With P1's 15.6 h they give the pinned 207.024 h.
  The brief and the plan's Global Constraints table quote **16.2 h**. That is digest D §7's figure
  for P2's training finals alone, before the readings and launch overhead. It leaves out the sweeps
  and row 13, so it understates what the P2 queue charges by ≈ 5.7 h.
- **The P2 smoke** is extra: ≈ 0.2–0.7 GPU-h, i.e. 18 of the 50 grid smoke shapes priced at the P1
  smoke's own 0.5–2 GPU-h *unmeasured* estimate (`analysis.g3.smoke_projection_h`; G-18). Smokes
  are never part of test (ii). The phase-gate projection counts them.

---

## 2. Readings that can flip H1 or H2 (stakes: verdict)

These five decide how the confirmatory hypotheses are computed. For RD-B1 to RD-B4, digest B
(`docs/superpowers/phase3-prep/digests/B-analysis.md`) has a worked example in which the two
readings give **opposite verdicts on the same data**. RD-B9 decides what happens when a statistic
lands exactly on a threshold. All five must be fixed before any benefit value exists.

### RD-B1: H2's bootstrap strata are the true classes

**Question.** H2 scores how well μ predicts which cells benefit. Its bootstrap "resamples the
positives and negatives separately". Are the positives the cells that truly benefit (benefit > 0),
or the cells μ predicted to benefit?

**Recommendation.** Confirm the filed reading: the true classes.

**Why.** The prereg's sentence names "benefit > 0" as its positive class. Only true-class strata
keep the true-positive and true-negative rates defined in every replicate. The frozen rule for a
domain where μ predicts one class only ("balanced accuracy 0.5, CI {0.5}") is computable only
under this reading. Digest B G1's worked case: a domain with BA = 0.75 gets a lower bound of
exactly **0.500** under true-class strata (it counts toward falsification) and **0.700** under
predicted-class strata. Two such domains make H2 *falsified* under one reading and *pass* under
the other.

**Cost if wrong.** The confirmatory H2 verdict flips.

**Cost to change.** Before P2: one function (Task 6 and Task 13) plus an amendment-1 entry. After
the data exist, the change is a disclosed post-data deviation of the primary analysis.

<details><summary>Filed text of RD-B1 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: In H2's "positives and negatives resampled separately", are the positives the cells
with benefit > 0, or the cells predicted positive?

Reading: True-class strata: the positives are the cells with benefit > 0 (the sentence's own
positive class). TPR* and TNR* are then always defined, and a one-predicted-class domain gives
BA* = 0.5 in every replicate, as the frozen rule "scored as filed: balanced accuracy 0.5, CI
{0.5}" requires.
```

</details>

### RD-B2: the order of the random draws inside a bootstrap replicate

**Question.** The prereg pins the bootstrap's key, its B and "replicates outermost", but not the
order in which one replicate draws its datasets, runs and probe seeds. Does that order matter?

**Recommendation.** Confirm the filed order: one `resample_cell` for every cell, Phase 2's
analysis-1 order, plus a report-only "MC-fragile" band around each decisive bound.

**Why.** It matters at the knife edge. Digest B G2's worked case is a synthetic grid with the
filed μ counts. Order A gives H1's pooled lower bound as **−0.00218 (falsified)**; order B gives
**+0.00932 (pass)**. The Monte Carlo SD is ≈ 0.009, so the draw order alone can decide H1. With one
pinned order, any re-implementation reproduces the verdict bit for bit, which is the stated aim of
the pinned key (R11). The band then shows when a verdict is that close: the threshold falls between
the order statistics at ranks [219, 281] (2.5%) or [941, 1059] (10%, H5), for B = 10,000.

**Cost if wrong.** A knife-edge H1 or H2 verdict flips.

**Cost to change.** Before P2: a few lines (Tasks 6, 13, 14, 29). After the data: impossible to
do honestly, because choosing a draw order after seeing the result is indistinguishable from
shopping for a seed (digest B G2).

<details><summary>Filed text of RD-B2 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: The prereg pins the key, B and the replicate-outermost order, but not the order of the
dataset, P-run, P-probe, S-run and S-probe draws inside a replicate, whether an unscored H2
domain consumes draws, or whether H4's slope and d share P-run indices. Which order?

Reading: One `resample_cell(rng, cell)` for every cell, drawing in this order: `ip =
integers(0,3,3)` (P runs), `jp = integers(0,3,(3,3))` (P probes), `iS = integers(0,5,5)` (S
runs), `jS = integers(0,3,(5,3))` (S probes). Ids 2, 5, 6 and 7: in each replicate and each
domain, draw `pick = integers(0,n_ds,n_ds)` over the datasets in byte order, then for each copy
in pick order call `resample_cell` on its cells in b1, b2, b3 order. Id 4 (H3) draws no datasets
and calls `resample_cell` on every grid cell, in domain order, then `cell_id` order. Id 3 (H2):
in each replicate, every domain whose BA is defined (not excluded, both strata non-empty) draws,
scored or not: the positives with `integers(0,n,n)`, then the negatives, each in `cell_id`
order. Id 9 (anchor OK) draws `integers(0,3,3)`. H4 and H5: the slope, C6 and d reuse the same
`ip`. Also report, with no extra randomness, the order-statistic band around each decisive bound
(`order_band`): sorted indices [219, 281] at 2.5% and [941, 1059] at 10% (H5), for B = 10,000;
flag "MC-fragile" (report only) when the threshold falls inside the band.
```

</details>

### RD-B3: probe seeds are resampled inside training seeds everywhere

**Question.** The prereg says the nested analyses resample "with probe seeds nested"; 04 §7.2
names only training seeds. Do ids 2–7 resample probe seeds too?

**Recommendation.** Confirm: two-stage resampling (training seeds, then probe seeds within them)
in every analysis.

**Why.** The prereg outranks 04, and analysis 1 already does this. Digest B G3's worked case
(grid 297): two-stage gives H1's lower bound as **+0.00619 (pass)**, while holding the run means
fixed gives **−0.00535 (falsified)**. Ignoring the probe-seed noise makes the interval too narrow
in some grids and shifts it in others. Either way, it is not the noise the study actually has.

**A side effect in H1's line, not a bug.** Resampling cannot raise a Spearman of 1, so when a
domain's ρ sits at 1 H1's percentile CI can exclude its own point estimate (a CPU rehearsal's
scorecard showed pooled ρ 0.8357 with CI [0.5879, 0.8336], its tab ρ at 1.0000), and this
attenuation of the nested bootstrap makes the lower-bound test conservative.

**Cost if wrong.** A knife-edge H1 flip.

**Cost to change.** Before P2: one task's rework (Task 6's `resample_cell` is shared). After the
data: a post-data deviation.

<details><summary>Filed text of RD-B3 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: Does "with probe seeds nested" bind analysis ids 2 to 7, or only analysis 1? (04 §7.2
names only training seeds.)

Reading: Two-stage resampling (training seeds, then probe seeds within them) in ids 2 to 7, as
analysis 1 already does: the prereg outranks 04.
```

</details>

### RD-B4: a cell with an incomplete seed set is dropped and reported

**Question.** A cell's effect size d is defined with exactly 3 Arm P and 5 Arm S runs. If a run is
lost for good (it cannot be resumed), the cell has no d as defined. Outside H2 (which has its own
rule), what happens to it?

**Recommendation.** Confirm: drop it from every rank statistic, list it as "incomplete" with its
partial Δ and d, and count only complete cells in the weights. **Two parts were appended in fix
rounds, so read them in the filed text below:**

- *Per-replicate weights* (ruling R-T13a): in a bootstrap replicate, each domain's weight is the
  number of complete cells *that replicate* resampled for it.
- *H3 with a missing cell* (ruling R-T14b): the grid is then unbalanced, and H3's variance
  components come from Henderson's method III ("fitting constants"). This is the unbiased
  estimator for an unbalanced two-way layout, and it reduces to the filed formula on a full grid.
  With one cell missing from 3 × 8, k_B = 7.5 and k_D = 20/7.

**Why.** Keeping the cell would mean computing d from fewer runs than the definition pins
(pr:1786). Digest B G4's worked case: with 9 time-series cells, keeping the 9th (d from 2 P runs)
gives ρ_TS = **0.566667**; dropping it gives **0.380952**. With the other domains as given, H1
*passes* under "keep" and is *not supported* under "drop". Henderson III instead of the frozen
balanced coefficients matters because the frozen ones bias σ²_B and σ²_D by ≈ 5–6% toward the
falsifier when a cell is missing (ledger, R-T14b).

**Cost if wrong.** A threshold flip on H1, H3, H4, H5 or the global gate. It is rare: a run is
lost only if it cannot be resumed.

**Cost to change.** Before P2: one task's rework per analysis module (Tasks 11, 13, 14, 29). After
the data: a post-data deviation.

<details><summary>Filed text of RD-B4 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: A cell with an incomplete seed set has no d as defined (n_P = 3 and n_S = 5 are
pinned). Outside H2, what is it in rho_dom, rho_pooled, H3's balanced layout, H4, H5 and the
global gate?

Reading: Drop it from every rank statistic and report it as "incomplete", with its partial Δ and
d. The weights count the cells used; in a replicate a dataset contributes its complete cells
only, and an incomplete cell draws nothing. For H3, compute the mean squares without the cell
and disclose it. In a bootstrap replicate each domain's weight is the number of complete cells
that replicate resampled for it. For H3 the grid without the cell is unbalanced. Its mean
squares come from the least-squares additive fit d = m + α_b + β_c on the N cells used
(Henderson's method III, 'fitting constants'): MS_B for backbones adjusted for datasets, MS_D
for datasets adjusted for backbones, and MS_BC the residual on N − n_B − n_D + 1 df. The
components solve that layout's expected mean squares: σ²_B = (MS_B − MS_BC)/k_B and σ²_D = (MS_D
− MS_BC)/k_D, with k_B = (N − n_D)/(n_B − 1) and k_D = (N − n_B)/(n_D − 1); σ²_BC = MS_BC − v̄.
On a full grid, k_B = n_D and k_D = n_B, which is the filed formula. With one cell missing from
3 × 8, k_B = 7.5 and k_D = 20/7. The cell is listed and disclosed.
```

</details>

### RD-B9: a statistic that ties a threshold exactly

**Question.** The prereg states each threshold as an exact inequality and says which side a tie
falls on. Floating-point arithmetic can land one unit in the last place (ulp) on the wrong side of
an exact tie: 0.6 − 0.5 computes to 0.09999999999999998, which is below 0.10 (ledger, Task 29
review). A Spearman ρ with tied ranks is irrational, so exact arithmetic is not available either.
How does a computed statistic meet a threshold?

**Recommendation.** Confirm: |x − θ| ≤ 1e-9 counts as x = θ, and the prereg's own inequality then
decides (≥ and ≤ include the tie; > and < exclude it). It is implemented in
`analysis.stats.at_least`, `above`, `at_most` and `below`, and every decisive comparison (H1–H5,
the global gate, a cell's sign call) goes through them. Integer counts compare exactly. The
scorecard's header discloses it.

**Why.** The tolerance does not move any threshold. It makes the computed verdict equal the
exact-arithmetic verdict when a statistic ties a threshold exactly. Ruling X10a puts 1e-9 far
below the ≈ 5e-5 gap that separates a non-tie from a threshold, and far above the ≈ 4e-13 float
error. **It touches H1's confirmatory bound.** H1 passes only on a lower bound strictly above 0, so
an exactly-zero bound means falsified. Before the fix, an exactly-zero bound could compute as a
pass (ledger, Task X10, RED test shown).

**Cost if wrong.** A verdict within 1e-9 of a threshold flips. Without an exact tie in the data,
that has probability zero.

**Cost to change.** Before P2: one constant and its tests (Task X10). After the data: a post-data
deviation.

<details><summary>Filed text of RD-B9 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: The prereg states every threshold as an exact inequality and says on which side a tie
falls, but a statistic that ties a threshold exactly (a pooled ρ of 0, a Δρ of 0.10) can compute
one ulp to the wrong side, and a Spearman with tied ranks is irrational, so exact arithmetic is
not available. How does a computed statistic meet a threshold?

Reading: Every decisive comparison of a real-valued statistic with a frozen threshold (H1–H5,
the global gate, a cell's sign call) treats |x − θ| ≤ 1e-9 as x = θ, and the prereg's own
inequality settles the tie (≥ and ≤ include it; > and < exclude it). The tolerance moves no
threshold: it makes the computed verdict equal the exact-arithmetic one when a statistic ties a
threshold exactly, which float rounding can otherwise break by one ulp. Integer counts compare
exactly. Engineering pin; disclosed in the scorecard header.
```

</details>

#### Related ruling, not a filed reading: a constant cell is undefined (X10b)

**Question.** If every run of an arm gives the same accuracy, the float mean and variance can come
out a hair off the exact values. Should such a cell count as resolvable?

**Recommendation.** Accept X10b. A constant vector's mean, sum of squares and variance are computed
exactly (`stats.arm_mean`, `sum_sq`, `var1`). A degenerate cell is then undefined, never
resolvable. Non-constant data stays bit-identical.

**Why.** Before the fix, a degenerate cell was wrongly "resolvable" for H2. That is a verdict-class
bug, found and fixed with its RED test shown (ledger, X10).

**Cost if wrong.** None for non-constant data.

**Cost to change.** It is an engineering fix, not a reading. Reverting it would bring back the H2
bug.

---

## 3. Seed identity (stakes: seed)

### RD-C1, superseded by RD-D5: a cell's position after a gate-3 swap

**Question.** Each grid cell's random seeds derive from its *position*, an integer. G3 may swap a
dataset: SpeechCommands for its 50% or 25% variant, or a failing tabular slot for an alternate.
What position does the swapped-in cell take? Digest C proposed that it inherits the replaced slot's
position (RD-C1). Digest D proposed the literal row index of the re-sorted list (RD-D5).

**Recommendation.** Confirm RD-D5. The position is the 0-based row index in `results/cells.csv`,
sorted by `cell_id` in byte order, over the full 26-row list after any swap and before any drop. It
is stored in an explicit `position` column. RD-C1 is filed for the record as superseded (rulings X3
and R17) and has no code of its own.

**Also confirm (ruling R19):** `cells.csv` always has 26 rows. A dropped slot keeps its three
rows with `in_grid=false`, as the anchors do. This departs from digest D G-20, which left dropped
rows out, and matches the prereg's "full 26-row list" (pr:2071–2075). Positions are taken before
any drop either way, so nothing moves. Keeping the rows makes every position checkable against the
file it came from.

**Why.** The prereg is literal: "its 0-based row index in `results/cells.csv`, sorted by `cell_id`
in byte order … before any gate-3 drop" (pr:2071–2075). Slot inheritance contradicts "sorted by
`cell_id`". The two readings agree for the SC swaps (sc35 → sc35b stays at 23–25), for
helena/jannis → higgs and for adult → aloi. They disagree for **adult → higgs (17 cells move)**,
helena → aloi (14) and jannis → aloi (17) (digest D T-12). The choice is outcome-blind because it
is fixed before any grid run.

**Cost if wrong.** Every grid seed stream changes. The statistics are unaffected, since every
integer gives independent streams. The audit trail is what breaks.

**Cost to change.** Free before P2 (regenerate the configs); **impossible after P2's first run**,
because the runs already made are tied to their seeds.

<details><summary>Filed text of RD-C1 (superseded by RD-D5; filed for the record)</summary>

```text
Question: Which seed cell integer does a swapped-in dataset (sc35b, sc35c, sc11 or a tabular
alternate) take?

Reading: Digest C's ruling was slot-keyed: the variant inherits the replaced slot's position
(`sc35b__b1` takes 23, the position of `sc35__b1`), `cells.csv` keeps the slot's `cell_id` and
records the trained slug in `dataset`. Superseded: the controller ruled RD-D5 (the literal row
index in `cells.csv`) over it, so RD-C1 has no implementation of its own.
```

</details>

<details><summary>Filed text of RD-D5 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What is a cell's position (its seed identity) after a gate-3 swap (§16.4 item 16):
re-sort the list, or inherit the replaced slot's position?

Reading: The literal row index (0-based) in `results/cells.csv`, sorted by `cell_id` in byte
order, over the full 26-row list after any swap and before any drop, stored in an explicit
`position` column (pr:2071-2075). `seed_cell_int` reads it for p2 to p7 and falls back to
`GRID_CELLS_PRE_G3` when no `cells.csv` exists. Free to change before P2, impossible after:
every grid seed stream depends on it.
```

</details>

---

## 4. How G3 prices the grid (stakes: g3)

These readings decide the numbers in §1. Each is a reading of how the prereg's "project from the
pilots" turns measured seconds into planned GPU-h.

### RD-D1: projecting Arm S and cap_S at G3

**Question.** The prereg says Arm S is projected "from its measured plateau epoch", but G3 runs
before any Arm P final exists, so cap_S (the GPU-seconds Arm S may spend, matched to Arm P) is not
known yet. How does G3 price an S run?

**Recommendation.** Confirm the filed reading:

- cap_S_proj is the P run's projected GPU-s at its epoch cap. That is conservative, because the
  real cap_S uses the plateau GPU-s, which can only be lower.
- An S run costs min(its stop epoch × the S epoch wall, cap_S in wall terms).
- A censored pilot costs the whole cap.
- An S sweep point costs a quarter of the cap, plus one launch per child.

**Why.** It is the literal reading. The alternative, an S run as a share of cap_S, prices S epochs
at P's rate, ≈ 2.5× too high (digest D G-1). The appended variant-ratio clause (R-T18b) keeps the
SC-B/SC-C wall-to-GPU ratio honest, because validation does not shrink with the subsample.

**Cost if wrong.** This term decides G3. Under the share reading with half-share pilots, the walk
falls to L1-C (05:915–917).

**Cost to change.** Before G3: one task's rework (Task 18). After G3 and before P2: re-run G3 (a
CPU tool) and redraft amendment 1. After P2: an amendment for the remaining phases only.

<details><summary>Filed text of RD-D1 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: How does gate 3 project Arm S and cap_S from "Arm S from its measured plateau epoch":
how a plateau epoch becomes GPU-h, what cap_S is before any P final exists, how b2/b3 S runs
project (the pilot is b1 only), and how a wall projection meets a GPU-s cap?

Reading: cap_S_proj is the P run's projected `cuda_gpu_s` at its epoch cap (conservative: the
real cap_S uses plateau GPU-s, which are <= that), converted to wall with the S pilot's sum of
`epoch_wall_s` / sum of `gpu_s_epoch`; for an RD-D2 subsample variant (SC-B, SC-C) that ratio is
rescaled to the variant, ratio_v = ratio_pilot x (epoch_wall(v, b1, sup) / epoch_wall(sc35, b1,
sup)) / (spe_v / spe_sc35), from the P1 sup shape rows, because validation does not shrink with
the subsample (RD-D2). An S run costs min(`epochs_trained` x S_epoch_wall(dataset, family)/D,
cap_S_proj_wall), with the stop epoch because that is what a run pays, D the thermal discount,
and the b2/b3 S epochs taken from the shape pass. A censored run (`stopped_by` not `plateau`,
divergence included) costs cap_S_proj_wall; an S sweep point costs 0.25 x cap_S_proj_wall. Every
S final and every S sweep point also pays one per-child `launch_s` (R-T18c/R-T18e, the mean, as
measured), on top of these costs.
```

</details>

### RD-D2: SC-B and SC-C scale only their per-step part

**Question.** SC-B and SC-C train on 0.5 and 0.25 of SpeechCommands' clips. Is the whole SC-A
epoch scaled by 0.5 or 0.25, or only part of it?

**Recommendation.** Confirm: only the sample-dependent part (steps per epoch) scales. Validation,
snapshot and checkpoint time stay as measured.

**Why.** Every variant validates on the full 9,981-clip val split (pr:2279) and shares sc35's
tokenization. The literal ×0.5 under-projects SC-B by ≈ 3.5 h. In digest D's figures (G-2,
computed before the other readings and the launch terms), it would make (i) pass at 175.1 against
an honest 178.6, and P4 would then eat the reserve. Digest D's 178.6 is close to the merged
model's 178.607 only by coincidence: the two are built from different sets of terms. On the merged model
the honest scaling costs +3.415 h (P) and +0.222 h (S) (§1.2).

**Cost if wrong.** Under the literal reading, a grid that does not fit is chosen. Under this
reading, if it were wrong, SC-C might be chosen where SC-B would have passed, costing power on 3
cells.

**Cost to change.** As RD-D1.

<details><summary>Filed text of RD-D2 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: How are the SC-B and SC-C variants (0.5 and 0.25 of the SC-A epoch) projected: scale
the whole SC-A projection, or only part of it?

Reading: Scale only the sample-dependent part: `per_step_s x spe(variant) + val_s + snap_s +
ckpt_s` from `shape_rate`'s decomposition, with spe 165 (SC-B) or 82 (SC-C). Validation is on
the full val split at any fraction (pr:2279), and the variants share sc35's tokenization, so the
per-step rate and micro-batch carry over.
```

</details>

### RD-D3: which reserve spend test (i) counts

**Question.** Test (i) counts what P1 spent. Does it also count the reserve spent before G3 (the
G2 debugging, the phase smoke, re-executions)?

**Recommendation.** Confirm: (i) counts the `row1/`, `row2/` and `row3/` categories, which include
`row2/g2-debug`. (ii) adds the projected sweeps and everything under `reserve/`.

**Why.** It meets both stated aims of pr:2309–2310: the matrix test sees every GPU-h that bought a
pilot measurement, and the all-in test sees everything. It is also why G2 debugging tips L0-B
(§1.3).

**Cost if wrong.** The alternative counts the reserve spent before G3 in test (i) too. The P1
phase smoke alone is 0.5–2 GPU-h (unmeasured), so it could exceed the 1.393 h headroom by itself
and flip L0-B to L0-C before any debugging. Under this reading that spend shows only in (ii),
which has 32.976 h of room.

**Cost to change.** As RD-D1.

<details><summary>Filed text of RD-D3 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What does gate 3's test (i) count as pre-G3 reserve spend (C-2)?

Reading: (i) counts `spent_h(row1/) + spent_h(row2/) + spent_h(row3/)`; (ii) = (i) + projected
sweeps + continuations (0 h) + `spent_h(reserve/)` at G3. This meets both of pr:2309-2310's
stated aims.
```

</details>

### RD-D4: rows 13 (evaluation) and 14 (snapshots)

**Question.** How are budget rows 13 and 14 projected?

**Recommendation.** Confirm:

- Row 14 is 0 h, with the reason recorded.
- Row 13 is priced per probed checkpoint (296 at L0, 260 at L1), plus the attentive deltas, the
  audit and one launch per Arm R child.
- Only the GPU stage is charged. The linear and kNN fits run in the uncharged CPU stage (X1).

**Why.** Every projected epoch already contains one snapshot (the shape projection charges one per
epoch, `analysis/p1.py`), so a separate 3.0 h counts it twice. **A caveat (ledger, T18):** that
premise holds fully for shape-projected epochs, but only half for the timing and smoke rows. Their
median epoch usually carries no snapshot. Setting row 14 to 0 is therefore slightly optimistic
for those rows, while every shape-projected epoch carries a checkpoint and a validation it would
not always pay, which is pessimistic. The ledger judged the net effect conservative. This page
cannot pin the size of either side.

**Cost if wrong.** Under the alternative (row 14 at its filed 3.0 h), test (i) is 178.607 + 3.0 =
**181.607 ✗**. L0-B fails and the walk takes L0-C (167.271 + 3.0 = 170.271). The 3.0 h is more
than twice the 1.393 h headroom, so this reading alone decides L0-B against L0-C.

**Cost to change.** As RD-D1.

<details><summary>Filed text of RD-D4 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: How are budget rows 13 (evaluation) and 14 (snapshots) projected?

Reading: Row 14 is 0 h, with the reason recorded: every projected epoch already contains a
snapshot (analysis/p1.py:55-65), so a separate 3.0 h double-counts. Row 13 is per probed
checkpoint (296 at L0, 260 at L1): extraction = `extract_s` / the CIFAR b1 jepa projected
full-protocol epoch s x that cell's Arm P projected full-protocol epoch s x (n_train + n_val +
n_test)/n_train, plus `load_s` (encoder build, checkpoint load and device move; the R16 median,
as measured); fits = `probe_fits_s` x n_train/45,000; plus the attentive deltas (A44, 1.5-3.5 h,
priced at the 2.5 h midpoint, 1/24 on each grid cell's P seed-0 primary), the audit (digest A,
0.05 h over the 78 P runs) and one `launch_s` (R-T18c/R-T18e, the mean, as measured) per Arm R
child, 3 per grid cell. Charged row 13 is the GPU stage only (X1): extraction, `load_s`, the
audit views, the attentive fits and the Arm R launches; the linear and kNN fits run in the
uncharged CPU stage and are reported, never charged.
```

</details>

### RD-D6: A14's late window

**Question.** A long run slows down once the laptop heats up. Rule A14 projects such runs from
their late window (2,400–3,600 s of wall time). Which runs and which epochs qualify?

**Recommendation.** Confirm the filed rule. A run qualifies if one attempt ran ≥ 2,400 s. Its
epoch is the median of the epochs wholly inside the window. It applies to the sc35 B1 timing run
and the smoke pair, never to the 2-minute shape runs.

**Why.** A resume resets the thermal clock, so only one continuous attempt shows the late
behaviour. The median is robust to the occasional heavy epoch.

**Cost if wrong.** A few percent on SC and the anchor, ≈ 2–4 h of (i) (digest D G-6), which is more
than the headroom.

**Cost to change.** Before G3: one task's rework (Task 7). After G3: as RD-D1.

<details><summary>Filed text of RD-D6 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: Which runs and which epochs does A14's late window (2,400 to 3,600 s) project from?

Reading: A run qualifies iff one attempt's sum of `epoch_wall_s` is >= 2,400 s (a resume resets
the thermal clock, so a resumed run gets the discount / D). Its projected epoch is the median
`epoch_wall_s` of the epochs wholly inside [2,400, 3,600) s of cumulative wall, with no further
/ D (an empty window takes the / D). It applies to any rate source that long: the sc35 B1 timing
run (about 83 min) and the smoke pair (the anchor b1 rate), never the 2-min shape runs.
```

</details>

### RD-D7: measuring a swapped-in alternate

**Question.** If G3 must swap in an alternate dataset, the prereg gives it a timing run but no
S pilot. How is it measured?

**Recommendation.** Confirm the full P1 treatment: a timing run, the 5 shape runs and an S pilot
(`row1/alt-timing`, ≈ 1.5 GPU-h each), disclosed in amendment 1. **Note (ledger, Task 16):** the
filed question names a *tabular* alternate, but the tool (`gen_configs --phase p1c --alternate`,
`runner.p1.write_p1c`) accepts every one of the 11 pre-listed alternates (time-series and audio
too), per the brief's "per alternate". The reading is the same for all of them.

**Why.** Without a pilot, the only conservative projection is 100% of cap_S, ≈ +20 h for that slot.
That makes the alternate the costliest slot, so L1 would drop the very row the swap added.

**Cost if wrong.** ≈ 0.5 GPU-h of measurement saved, against a walk biased against alternates.

**Cost to change.** Before G3: one task's rework (Task 16) plus an amendment-1 entry. After G3:
impossible, because the alternate's measurements have already priced the grid. After P2's first run,
the grid they priced is running.

<details><summary>Filed text of RD-D7 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: How is a swapped-in tabular alternate measured, given the prereg gives it a timing run
plus R-g's pass and no S pilot (pr:2230-2234)?

Reading: The full P1 treatment: a timing run, the 5 shape combinations and an S pilot at its
time cap (`row1/alt-timing`, about 1.5 GPU-h each), disclosed in amendment 1. Without a pilot
the only conservative projection is 100% cap_S (about +20 h for that slot), which would make the
alternate the costliest slot and let L1 drop the very row the swap added.
```

</details>

### RD-D8: the phase-gate projection and the degradation ladder

**Question.** After each grid phase, the gate re-projects the remaining spend from measured rates
and may propose cutting work, the degradation ladder: drop the b3 anchor, drop the attentive probe,
drop the seed-0 continuations, and so on. How fine is that projection, and how much ladder does it
propose?

**Recommendation.** Confirm the filed rule:

- **The ratio.** One measured/planned ratio per arm, over completed grid finals.
- **Arm P's finals at their own continuation ratio** (rulings R-X12f and R-X12g, Task X12 and
  the final fix round). Arm P's ratio is split in two: the continuing ratio, over finals that ran
  with `hfix: true`, and the non-continuing ratio, over the others. A remaining P final is
  projected at the continuing ratio while it continues (`hfix: true`), and at the non-continuing
  ratio otherwise. A finished final is measured into the same two by the same bit. So executing
  ladder item 3 removes exactly the saving it was priced at (§9.4).
- **Above 240 h.** Propose the shortest ladder prefix that gets back to ≤ 240 h.
- **After the whole ladder.** If the total is ≤ 300 h, finish and disclose; above 300 h, stop and
  you rule.

**Why.** A ratio per arm separates Arm P's and Arm S's different epoch mixes. Within Arm P, the
two continuation ratios separate a run that continues to the cap from one that stops at the
plateau. Without that, item 3's saving was priced but never applied, and later gates would
escalate when they need not (ledger, R-X12f). Measuring by the same bit keeps a seed-0 final that
item 3 re-emitted (it stops at the plateau, like seeds 1–2) out of the continuing ratio, which it
would otherwise pull down (R-X12g). The shortest prefix cuts the least science that restores the
cap.

**Cost if wrong.** A science-cutting ladder item fires too early or too late. Ladder item 1 drops
the b3 anchor first.

**Cost to change.** Before P2: one task's rework (Tasks 9 and X12). After P2: an amendment before
the next gate.

<details><summary>Filed text of RD-D8 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What is the granularity of the phase-gate projection (measured-rate / planned-rate),
and how much ladder is proposed (05:1143-1144)?

Reading: One ratio per arm: the sum of measured `wall_s` over the sum planned, over completed
grid finals only (sweeps use their arm's ratio, evaluation its own); planned values from
`cells.csv`'s `planned_gpu_h_P/S` plus the remaining sweeps and phase smokes. Arm P's ratio is
split by continuation, measured and projected alike: the continuing ratio (finals run with
`hfix: true`) and the non-continuing ratio. Each remaining Arm P final is projected at the
continuing ratio while it continues, the non-continuing ratio otherwise, so an executed item 3
removes exactly the saving it was priced at. Above 240 h propose the shortest ladder prefix
reaching <= 240 h; after the full ladder, <= 300 h is "finish, disclose" and > 300 h is "stop;
user rules". Item 3's saving = remaining seed-0 P planned x (continuing ratio - non-continuing
ratio).
```

</details>

### 4.9 G3 rulings next to RD-D1–D8 (not filed readings)

These are rulings made during implementation that move the §1 numbers. You should know them,
though none is a reading of frozen text.

- **R-T18a–e, the per-child costs.**
  - *R-T18a:* a P sweep point costs ceil(cap/4) epochs without per-epoch validation, plus one
    train+val extraction of the truncation weights.
  - *R-T18b:* the SC-B/C wall ratio is rescaled to the variant (appended to RD-D1).
  - *R-T18c/e:* every child pays the **mean** launch overhead measured on P1's fresh attempts. It
    is the mean, not the median, because the total over 270–366 launches is what is charged, and a
    median under-projects a right-skewed overhead.
  - *R-T18d:* `load_s` is in every probed checkpoint.

  One known over-projection: Arm S sweep points are priced with RD-D1's per-epoch validation,
  which a sweep point does not run. On the merged model this is **≈ 0.64 h at L0-B**:

  - 0.423 h on the non-SC cells;
  - 0.220 h on SC-B's three cells, where R-T18b's variant ratio gives the full-split validation a
    larger share.

  *Source:* `tests/analysis/test_analysis_g3.py::test_user_page_budget_figures`. The ledger's ≈ 0.53 h (Task 18 review) predates R-T18b. Sweeps are in test (ii)
  only, so this never touches the 1.393 h margin, and it is conservative.
  `extract_s` and `probe_fits_s` are R16 medians.
- **The slot cost (R-T28c).** L1 drops the tabular slot with the highest *marginal all-in* cost.
  That is the all-in total with the slot minus the total without it: every run it would add,
  including its GPU stage, Arm R, its share of row 13, its sweeps and the truncation extraction
  (pr:2315). In scenario H the three slots differ only by their splits, and the margins are tiny:
  jannis 23.936088252 h, jannis − helena **1.06e-6 h**, helena − adult 2.79e-6 h, so jannis is
  dropped (`tests/analysis/test_analysis_g3.py::test_slot_cost_is_the_marginal_allin`). *A
  correction:* the brief and the ledger's user-page note say "≈ 1e-7 h". The pinned test says
  1.06e-6 h. Either way this is a near tie, decided by the exact manifest split counts, and by
  byte order if they ever tie exactly. No tolerance is applied (ledger, T28 review).
- **TAB crash-settled (R-T28a).** A tabular run that keeps crashing is replaced under the TAB ID
  rule only if it is settled. That means its state is `failed` **and** the last two counted causes
  are `crash`, with the same rule for out-of-memory. Before the fix, a run that crashed twice and
  then finished was judged a recurring crash, which would have been a silent wrong swap.
- **What `smoke_h` is.** The P2–P6 phase smokes are priced from P1's measured smoke rate, ×
  (2n + 2)/50 shapes. They are an engineering gap that is never part of test (ii), and the phase
  gates count them (G-18, ratified).

---

## 5. Secondary hypotheses (stakes: secondary)

### RD-B5: H3's v̄ is the bootstrap variance of Δ on the d scale

**Question.** H3 splits the variance of d into backbone, dataset and interaction parts, and
subtracts a "mean within-cell seed variance of d", v̄. Which variance is v̄?

**Recommendation.** Confirm v̄ = Var*(Δ*)/s²_pooled, held at its full-data value inside the
replicates. Both variances are filed in `benefit.csv`.

**Why.** The model's error term is the sampling noise of the cell mean, on the d scale.
Var*(d*) also absorbs the noise of d's denominator, which has only 6 df and a heavy tail. Digest B
T18: on the same synthetic grid, v̄ = 3.089428 (the d* reading) makes H3 **not estimable**, while
v̄ = 0.359567 (this reading) makes it **falsified**.

**Cost if wrong.** A secondary verdict flips. H1 and H2 are untouched.

**Cost to change.** Before P2: one task's rework (Tasks 11, 14). After the data: a disclosed
deviation on a secondary hypothesis.

<details><summary>Filed text of RD-B5 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: H3's v-bar is "the mean within-cell seed variance of d". Which variance: Var*(d*),
Var*(Δ*)/s^2_pooled, or an analytic one?

Reading: v-bar = Var*(Δ*)/s^2_pooled (the audit-04 F-B4 form): the model's error term is the
sampling noise of the cell mean, on the d scale, and Var*(d*) absorbs the denominator's
heavy-tailed noise. File both `var_d_boot` and `var_delta_boot` in `benefit.csv`. Inside the B =
2,000 replicates, hold v-bar at its full-data value (the known error stratum).
```

</details>

### RD-B6: H3's overall verdict

**Question.** H3 has two parts: (a) the variance split and (b) a per-domain match. How do they
combine into one verdict?

**Recommendation.** Confirm "pass iff (a) AND (b) in ≥ 2 of 3 domains", with falsified, not
estimable and not supported as filed, mirroring H1 and H2. **Edge reading appended (ledger, Task 14):**
H3b is *undefined*, meeting neither clause, when a backbone has no usable cell in a domain.

**Why.** 04:1284 says "AND". An undefined domain cannot count as either a match or a mismatch
without inventing data.

**Cost if wrong.** The label on a secondary hypothesis.

**Cost to change.** Before P2's first run: one task's rework (Task 14) plus an amendment-1 entry.
After the data exist: a post-data deviation on a secondary hypothesis, disclosed as one.

<details><summary>Filed text of RD-B6 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What is H3's overall verdict from its parts (a) and (b)?

Reading: Pass iff (a) passes AND (b) matches in at least 2 of 3 domains (04:1284, "AND").
Falsified iff sigma^2_BC > sigma^2_B + sigma^2_D, OR (at least 2 domains mismatch AND H1
passes). Not estimable iff every component is <= 0 and (b) does not falsify. Not supported
otherwise, mirroring H1 and H2. H3b is undefined (meets neither clause) when a backbone has no
usable cell in a domain.
```

</details>

### RD-B7: H4's overall verdict and its localizing outcomes

**Question.** H4 checks, per domain, two links (L1, L2) and a mediation inequality. How do they
combine, and what does each failure tell you?

**Recommendation.** Confirm the filed verdict and its localizing rows. **Edge readings appended
(ledger, Tasks 14 and 20):**

- an L1/L2 link with ρ ≥ 0.4 but no defined replicate is *undefined*;
- mediation is undefined when ρ(μ, d) or ρ(slope, d) is NaN;
- the summary label is pass, else scoping_null, else mechanism_null, else not_supported;
- the localizing call is reported in every case, pass included.

**Why.** "Uninformative" mediation counts as holding because the prereg says it "then holds
automatically" (pr:1042–1043). Undefined is kept apart from fail, so that a missing number is never
read as evidence.

**Cost if wrong.** The label on a secondary hypothesis.

**Cost to change.** Before P2's first run: one task's rework (Tasks 14, 20) plus an amendment-1
entry. After the data exist: a post-data deviation on a secondary hypothesis, disclosed as one.

<details><summary>Filed text of RD-B7 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What is H4's overall verdict from its per-domain links?

Reading: Pass iff L1 holds in all 3 domains AND, in every domain, the mediation inequality holds
or is uninformative (|rho(mu, d)| < 0.1 "then holds automatically", pr:1042-1043). Localizing
outcomes, per domain: L1 fails gives the scoping null; L1 holds and L2 fails gives the mechanism
null. The "mu consistently beats the realized trajectory" flag follows B R22: it means every
informative domain, with at least 2 informative domains. The tree rows (05:1320-1327) overlap:
report every row whose condition holds. An L1/L2 link with ρ ≥ 0.4 but no defined replicate is
undefined (meets neither hold nor fail). Mediation is undefined when ρ(μ, d) is NaN. The summary
label is pass iff L1 holds in all 3 domains AND, in every domain, the mediation inequality holds
or is uninformative, else scoping_null if L1 fails in any domain, else mechanism_null, else
not_supported; `localizing` is reported in every case, including under pass. Mediation is also
undefined when ρ(slope, d) is NaN.
```

</details>

### RD-B8: `frac_unstable_eq` is reported, never tested

**Question.** How is the exploratory `frac_unstable_eq` reported (prereg §16.4 item 11)?

**Recommendation.** Confirm: a per-domain Spearman with d and the pooled value, each with a CI
from RD-B2's draw order, with no threshold and no verdict.

**Why.** It is exploratory by the prereg's own label. A threshold would make it a test that was
never registered.

**Cost if wrong.** Nil.

**Cost to change.** Before P2's first run: one task's rework (Task 29) plus an amendment-1 entry.
After the data exist: a post-data deviation on a reported, untested quantity, disclosed as one.

<details><summary>Filed text of RD-B8 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: How is the exploratory `frac_unstable_eq` reported (already pr §16.4 item 11)?

Reading: The per-domain Spearman with d and the pooled 9/6/9 value, each with a CI from analysis
id 7 in RD-B2's draw order. No threshold, no verdict, never promoted.
```

</details>

---

## 6. A few runs' values (stakes: values)

### RD-A8: a checkpoint with non-finite features

**Question.** The spec says non-finite features are "probed like any other", but one NaN
poisons batch norm and makes the argmax arbitrary. What does such a checkpoint get?

**Recommendation.** Confirm the train-majority predictor. Linear, kNN and attentive report the
majority class's share of test. Retrieval files NaN and `flagged_degenerate`. The rows carry
`note=nonfinite_features`. **Also confirm the producer rule (ledger, Task 17):** if the audit views
are non-finite while the train/val/test cache is finite, the whole checkpoint counts as non-finite,
because the audit files live in the checkpoint's cache, and "any split of the checkpoint's cache"
covers them.

**Why.** A BN+Linear probe on a constant, zero-information representation converges to exactly
this predictor. It also keeps the seed, where a NaN would make the cell unresolvable
(pr:1813–1815).

**Cost if wrong.** A few runs' values. The audit-only case is ultra-rare. If it happens, that
checkpoint gets majority-class values instead of real probe values.

**Cost to change.** Before P2: one task's rework (Tasks 17, 27). After the rows exist: rows are
immutable, so a change re-evaluates the affected checkpoints under an amendment.

<details><summary>Filed text of RD-A8 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: The spec says non-finite features are "probed like any other", but a NaN poisons batch
norm and makes the argmax arbitrary. What does a checkpoint with non-finite features get?

Reading: If any value in any split of the checkpoint's cache is non-finite: linear, kNN and
attentive predict the train-majority class (ties to the smallest index), so each value is that
class's share of test; retrieval files NaN and `flagged_degenerate`; the rows carry
`note=nonfinite_features` and the counts go in `meta.json`. A BN+Linear probe on a constant
representation converges to exactly this predictor, and it keeps the seed (a NaN would make the
cell unresolvable). To be declared before P2.
```

</details>

---

## 7. Training and sweep bookkeeping (stakes: bookkeeping)

### RD-C2: seed 0 diverges and leaves no H_fix checkpoint

**Question.** Seed 0 of each Arm P cell trains on to the epoch cap (H_fix) after its primary stop.
If it diverges first, what is the H_fix row?

**Recommendation.** Confirm: there is no `hfix.pt`. Six `hfix` rows are staged with empty
values, `stopped_by=diverged` and `note=hfix_diverged`. That cell's Δ_fix is missing and reported.
The primary is unaffected.

**Why.** H_fix is defined as the epoch cap. A checkpoint at another epoch measures a different
quantity.

**Cost if wrong.** Δ_fix is missing for up to 26 checkpoints. It is a sensitivity row only, so no
hypothesis changes.

**Cost to change.** Before P2: one task's rework (Tasks 5, 12, 17). After: rows are immutable, so an
amendment.

<details><summary>Filed text of RD-C2 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What is the H_fix row when seed 0 diverges after e_p (during the continuation) or
before e_p (so it never continues), leaving no H_fix checkpoint?

Reading: There is no `hfix.pt` (H_fix is defined as the epoch cap; a checkpoint at another epoch
is a different quantity). The primary is unaffected: the frozen best weights are still the e*
weights. The run stages exactly 6 `hfix` rows (linear test rows for probe seeds 0 to 2 with
`probe_lr=""`, plus knn10/20/200), each `value=""`, `stopped_by=diverged`, `note=hfix_diverged`,
no val rows. That cell's Δ_fix is missing and reported (up to 26 checkpoints; a sensitivity row
only).
```

</details>

### RD-C3: cap_S when a P seed did not stop at a plateau

**Question.** cap_S is "GPU-seconds at the plateau stop", averaged over the 3 P seeds. What does a
seed that hit the cap, or diverged, contribute?

**Recommendation.** Confirm: its GPU-seconds at its primary stop decision (`primary_gpu_s`), with
the mean still over 3 seeds.

**Why.** That is the compute that produced the primary, which is what "pretrain compute matched"
intends.

**Cost if wrong.** One cell's cap_S, and so its 5 Arm S runs, must be recomputed. That is cheap only
before that cell's S sweep starts.

**Cost to change.** Before P2: one task's rework (Task 15). After that cell's S runs: re-run them
under an amendment.

<details><summary>Filed text of RD-C3 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: cap_S is "GPU-seconds at the plateau stop". What does a seed whose primary stop is not
a plateau (cap reached, or diverged) contribute?

Reading: Its GPU-seconds at its primary stop decision: e_p if the plateau fired, the cap epoch
if `epoch_cap`, the divergence epoch if `diverged` (`primary_gpu_s` in the summary; for seeds 1
and 2 it equals `RunOutcome.gpu_s`). The mean is still over 3 seeds (A32: the cell keeps its
seed count).
```

</details>

### RD-C4: which values live in the frozen layer

**Question.** The prereg says the frozen configs hold "every field except `lr`". Do the sweep
points' known LRs and the anchor's 1e-3 go in the frozen configs, or in derived files?

**Recommendation.** Confirm: in the frozen layer. Derived files hold only values that appear
mid-grid: the finals' winning `lr`, and `compute_cap_gpu_s` for Arm S.

**Why.** The reason the prereg gives for the exception is that "the two values exist only
mid-grid". A value known at G3 is stronger evidence inside the G3 manifest than in a side file.

**Cost if wrong.** About 78 more derived files. No numeric effect.

**Cost to change.** Before P2's first run: regenerate the configs (Tasks 15, 23) plus an amendment-1
entry. After it: the runs already made keep their layer, so a change is an amendment for the
remaining phases, or one that re-runs the runs already made.

<details><summary>Filed text of RD-C4 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: Do the sweep points' `lr` (lrA/B/C) and the anchor's 1e-3 go in the frozen layer or in
a derived file (pr:2083 says "every field except `lr`")?

Reading: In the frozen layer (`configs/runs/`). Derived files hold only values that appear
mid-grid: the finals' winning `lr`, and `compute_cap_gpu_s` for S sweeps and S finals. A
G3-known value in a ledger-hashed side file would be weaker evidence than the G3 manifest.
```

</details>

### RD-C5: a grid run runs out of memory at its G3 micro-batch

**Question.** The micro-batch is fixed at G3 for a cell's sweep and all its seeds, and never
changed mid-run. What happens if a grid run runs out of memory?

**Recommendation.** Confirm: first re-execute it unchanged (an environmental failure, A09). If the
OOM recurs, an amendment lowers that (cell, arm)'s micro-batch and re-runs the **whole** set from
step 0, sweep included. The tool for this is `gen_configs --micro-batch-override CELL:ARM:N
--amendment N`.

**Why.** Seeds at different micro-batches are not one protocol. Accumulation is mathematically
exact but not bitwise.

**Cost if wrong.** At most 3 P runs plus their sweep, or 5 S runs plus theirs. It is unlikely: the
projected peaks are ≤ 1.82 GiB against 3.3 GiB. **See also §9.4:** an override blocks every GPU run
until its amendment is tagged.

**Cost to change.** Before P2's first run: one task's rework (Task 23) plus an amendment-1 entry.
After it: an amendment for later overrides. A run already re-emitted and trained at a lower
micro-batch cannot be changed without re-running it.

<details><summary>Filed text of RD-C5 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: What happens if a grid run OOMs at the micro-batch fixed at gate 3 (never changed
mid-run, versus ED's "fallback at any OOM: b128")?

Reading: Treat it as environmental (A09): re-execute with the same config, keeping
`.failed.{n}`. If the OOM recurs, an amendment lowers that (cell, arm)'s micro-batch and re-runs
the whole (cell, arm) set, sweep included, from step 0 (generator flag `--micro-batch-override
CELL:ARM:N`, used only with an amendment number; the config carries it in the optional
`run.amendment` field, so P1 bytes are unchanged). Lowering it for the failing seed only is
rejected: seeds at different micro-batches are not one protocol.
```

</details>

### RD-C6: how ladder items 1 and 2 are carried out on a frozen grid

**Question.** A phase gate can propose ladder item 1 (drop the P6 `b3` anchor) or item 2 (drop
the attentive-probe deltas) from 05 §5.6, but the grid's configs are frozen. Which runs change,
when is a drop refused, and how does a config say that a run fits no attentive probe?

**Recommendation.** Confirm. Both items work the way item 3 already did: as a re-emit gated by
an amendment (N ≥ 2), with the old bytes kept under `configs/runs/superseded/amendment-N/`.

- **Item 1** (`gen_configs --ladder-drop-anchor-b3 --amendment N`) removes every
  `cifar100__b3` row from `p6a.csv`. Its configs, the old queue and the old `MANIFEST-p6` move to
  the amendment's record and are never deleted. The live manifest pins `b1` only.
- **Item 1 is refused once any b3 run has started**, meaning a run directory or a retired
  `.failed.{n}` exists. The anchor is dropped whole or not at all.
- **Item 2** (`--ladder-drop-attentive PHASE ... --amendment N`) re-emits only the Arm P seed-0
  finals that have not started, in the phases named, with `eval.attentive: false`. A started run
  keeps its config.
- **The bit** `eval.attentive: false` is legal only on an Arm P seed-0 final, from amendment 2
  on. Absent means true. With it false, the run expects no attentive rows, the GPU stage fits no
  attentive probe, and `eval/primary.json` has no attentive block.
- **The next gate reads each activation back** from the configs and the queues, never from a
  flag file, so an item already done saves 0. One amendment carries every item that one gate
  activates (§9.4).

**Why.** RD-B10 reads a b3 anchor with no rows as dropped, and one with rows but no slopes as
not evaluable. A partial drop would therefore turn the decision tree's anchor check into "not
evaluable", which is worse than either keeping or dropping the anchor. A started run keeps its
config because nothing changes mid-run. A bit that is absent by default leaves every committed
byte as it is: the P1 manifest and the grid digests did not change (ledger, X12 review).

**Cost if wrong.** Small. In the normal order, a gate names only phases that have not started, so
the started rule changes nothing. It guards a gate that is re-run partway through a phase. Under
the other reading, item 2 could also cut a started run's attentive fit, which runs at the end of
that run: a share of item 2's ≈ 1.5–3.5 GPU-h (05 §5.6, an estimate). Item 1 has no cheaper
partial form, for the reason above.

**Cost to change.** Before P2's first run: one task's rework (Task X12's executors and their
tests) plus an amendment-1 entry. After it, and until a gate has activated an item: the same code
rework plus an amendment entry, because no item runs before a phase gate proposes it. Once an
item has run, undoing it is another amendment that re-emits the moved bytes. For item 2, the
dropped attentive fits would also have to be made afterwards, on the GPU.

<details><summary>Filed text of RD-C6 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: A phase gate can propose ladder items 1 (drop the P6 b3 anchor) and 2 (drop the
attentive-probe deltas) of 05 section 5.6, but the grid is frozen. How is each carried out:
which runs change, when is it refused, and how does a config say that a run fits no attentive
probe?

Reading: Each is an amendment-gated re-emit, as ladder item 3 is (C G-15): a numbered amendment
N >= 2, the old bytes kept under `configs/runs/superseded/amendment-N/`, and amendment N's draft
prereg manifest. Item 1 (`--ladder-drop-anchor-b3`) removes every `cifar100__b3` row from
`p6a.csv`; its configs, the old queue and the old `MANIFEST-p6` are moved to the amendment's
record, never deleted, and the live manifest pins b1 only. Item 1 is refused once any b3-anchor
run has started (a run directory, or a retired `.failed.{n}`): RD-B10 reads a b3 anchor with no
rows as dropped and one with rows but no slopes as not evaluable, so a partial drop is never
made. Item 2 re-emits only the Arm P seed-0 finals not yet started, in the phases named
(`--ladder-drop-attentive PHASE ...`), with `eval.attentive: false`; a started run keeps its
config. `eval.attentive: false` is legal only on an Arm P seed-0 final, at amendment >= 2;
absent means true (R1), so no P1 or G3 byte changes. With the bit false the run expects no
attentive rows (`results_io.expected_rows`), the GPU stage fits no attentive probe and its
`eval/primary.json` has no attentive block. The budget projection reads the activation from the
configs and the queues, never a flag file, so a done item saves 0. One unfiled amendment N
carries every ladder item one gate activates, in any order: N records each config and each
per-phase manifest once, at its first change to it, never rewrites that record, and a later
change under N starts from the live bytes; once N is filed, the next change needs N + 1.
```

</details>

---

## 8. Interpretation only (stakes: interpretation)

These cannot move any hypothesis. They decide flags and reported context.

### RD-A2: exact collapse and the degeneracy flag

**Question.** The retrieval audit flags a cell as degenerate when its MRR is below the 99.9th
percentile of a permutation null. If a representation collapses exactly, the observed MRR equals
every permuted MRR, so "below" is false, and a fully collapsed cell is never flagged. What then?

**Recommendation.** Confirm: keep the strict `<`, and add the recorded, exploratory
`null_degenerate` diagnostic. Every MRR is summed with `math.fsum`, so that permutations of one
multiset give the same double.

**Why.** Changing `<` to `≤` would need an amendment to frozen text. With `np.mean` instead of
`fsum`, the diagnostic would silently never fire (digest A G-A2).

**Cost if wrong.** None for any verdict. The flag is interpretation-only.

**Cost to change.** Before P2's first run: one task's rework (Task 8) plus an amendment-1 entry.
After it: rows are immutable and the feature caches are garbage-collected once they commit, so a
change is an amendment that re-evaluates every affected checkpoint (re-extraction on the GPU), or
impossible for a checkpoint no longer on disk.

<details><summary>Filed text of RD-A2 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: With index tie-breaks, exact collapse gives an observed MRR equal to every permuted
MRR, so "below the 99.9th percentile" is False. Which comparison flags a cell?

Reading: Keep the strict `<` and add a diagnostic. Every MRR, observed and null, is
`math.fsum(1.0/ranks)/n` (correctly rounded, so every permutation of one multiset gives the same
double; `np.mean` would silently break the diagnostic). Flagged = `mrr < np.percentile(null,
99.9, method="linear")`. `null_degenerate = bool(null.max() == null.min())` is recorded and
labelled exploratory.
```

</details>

### RD-A3: one cell flag from three run audits

**Question.** Each cell has 3 Arm P runs, each with its own audit. When is the cell flagged?

**Recommendation.** Confirm: each run's primary rows carry its own flag. The cell is flagged
(derived in the analysis, never stored) iff at least 1 of the 3 runs is, and k/3 is reported.

**Why.** Rows are immutable, and the audit precedes the CPU stage, so no row is rewritten. "Any"
is the conservative reading of an interpretation-only flag.

**Cost if wrong.** The interpretation tables only.

**Cost to change.** Before P2's first run: one task's rework (Task 17) plus an amendment-1 entry.
After it: the per-run flag is in immutable rows, so changing it is an amendment that re-evaluates
the affected checkpoints; the cell flag is derived from those rows at analysis time, so changing its
rule is a post-data deviation on an interpretation-only flag, disclosed as one.

<details><summary>Filed text of RD-A3 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: The prereg flags a cell degenerate iff its MRR is below the null's 99.9th percentile,
but each cell (and each anchor backbone) has 3 Arm P runs, each with its own audit. How does one
cell flag come from three run audits?

Reading: Per run: `status=flagged_degenerate` on every row of that run's primary checkpoint
(linear, kNN, attentive, retrieval); hfix rows stay `ok`, because the audit reads only the
primary. Rows are immutable and the audit precedes the CPU stage, so no row is rewritten. Per
cell: derived in the analysis, never stored; flagged iff at least 1 of the 3 runs is (the
conservative reading of an interpretation-only flag), and k/3 is reported.
```

</details>

### RD-A4: the audit's n for small alternates

**Question.** The audit says "n = 2,048", but four alternates have smaller medprobe splits. What
is n?

**Recommendation.** Confirm n = len(medprobe).

**Why.** It is the only reading that can be implemented. It matters only if G3 substitutes one
of those alternates.

**Cost if wrong.** None for the 24 frozen cells.

**Cost to change.** Before P2's first run: one task's rework (Task 8) plus an amendment-1 entry.
After it: rows are immutable and the feature caches are garbage-collected once they commit, so a
change is an amendment that re-evaluates every affected checkpoint (re-extraction on the GPU), or
impossible for a checkpoint no longer on disk.

<details><summary>Filed text of RD-A4 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: The audit says "n = 2,048", but medprobe is the whole train split for StarLightCurves,
Wafer and TwoPatterns (900 rows) and MelbournePedestrian (1,075). What is n?

Reading: n = len(medprobe): the permutations run over n and the masks are built for n rows (4
batches of 256, the last of 132 at n = 900). It is the only reading that can be implemented, and
it matters only if gate 3 substitutes an alternate.
```

</details>

### RD-A7: the attentive probe's internals

**Question.** The attentive probe is not fully specified. Which LayerNorm, attention form, init
order and parameter count?

**Recommendation.** Confirm the filed internals: one LayerNorm and `nn.MultiheadAttention(d, 4)`
parameters, a pinned init order, and every parameter counted, from 84,771 to 367,204 per cell.

**Why.** V-JEPA-style poolers normalize once, and a second LayerNorm would add 2d parameters. The
folded forward is the same function at ≈ d/16 of the FLOPs (digest A G-A6), and it is what makes
the attentive cost small (§9.1).

**Cost if wrong.** A disclosed difference in the parameter count. The attentive delta is context
only.

**Cost to change.** Before P2's first run: one task's rework (Task 10) plus an amendment-1 entry.
After it: an amendment that re-runs the attentive fits on the GPU for every affected seed-0
checkpoint, re-extraction included, or impossible for a checkpoint no longer on disk.

<details><summary>Filed text of RD-A7 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: The attentive probe's internals are not fully specified. Which LayerNorm, attention
parameterization, init and parameter count?

Reading: One `nn.LayerNorm(d)` (affine, eps 1e-5) on the token set, feeding both keys and
values; queries are not normalized. The `nn.MultiheadAttention(d, 4, bias=True)`
parameterization. Init in this order from the probe's torch generator on the CPU: (1) queries
plain `normal_(0, 0.02)`, not truncated; (2) `in_proj_weight` `xavier_uniform_`; (3)
`out_proj.weight` `kaiming_uniform_(a=sqrt(5))`; (4) the head Linear by `_init_linear`. Biases
start at 0 and the LN at 1/0, as in MHA's `_reset_parameters`; then move to the device. The
reported count is every parameter, b_k included (its gradient is zero): 4d + 2d + (4d^2 + 4d) +
(4dC + C), per cell, from 84,771 to 367,204.
```

</details>

### RD-A9: pooling the masked views on B2 and B3

**Question.** On B2 and B3 the encoder also returns mask-filled positions. Does the audit's
pooled view average over them?

**Recommendation.** Confirm: the mean over every position the encoder returns (`encode_pooled`,
unchanged).

**Why.** It is the literal "mean over tokens". Including the filled positions adds view-specific
noise, which makes flags more likely, and that is the conservative direction.

**Cost if wrong.** The B2/B3 MRR scale and the flag only.

**Cost to change.** Before P2's first run: one task's rework (Task 8) plus an amendment-1 entry.
After it: rows are immutable and the feature caches are garbage-collected once they commit, so a
change is an amendment that re-evaluates every affected checkpoint (re-extraction on the GPU), or
impossible for a checkpoint no longer on disk.

<details><summary>Filed text of RD-A9 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: How are the masked views pooled on B2 and B3, where the encoder also returns
mask-filled positions?

Reading: The mean over every position the encoder returns: the visible tokens for B1, all T for
B2 and B3 (mask-filled ones included); `encode_pooled` with `visible_idx`, unchanged. It is the
literal "global average pool / mean over tokens"; keeping only the visible outputs would add
view-specific noise and make flags more likely. It affects the B2/B3 MRR scale and the flag
only.
```

</details>

### RD-B10: when each row of the interpretation tree holds

**Question.** 05:1320–1327's interpretation tree names its rows by outcome ("L1 fails", "H5
fails", "Mixed"), but not the verdict fields each row reads. When does each row hold?

**Recommendation.** Confirm the filed conditions. The rows are not exclusive and are listed in
order. **Also confirm the anchor rule in the same text (ruling R-T20c):**

- a b3 anchor with **no rows** counts as *dropped* (ladder item 1);
- an anchor with rows but missing its 3 slopes makes "anchor OK" *not evaluable*, so row 1 does not
  hold;
- a final scorecard without b1 anchor rows is refused.

**Why.** H5 has three verdicts where the rows name two, so "H5 fails" had to be read as "H5 does
not pass", naming the deciding control. The anchor rule keeps a planned ladder drop distinct from a
broken run.

**Cost if wrong.** The wording of the interpretation. No hypothesis moves.

**Cost to change.** Before P2's first run: one task's rework (Task 20) plus an amendment-1 entry.
After the data exist: a post-data deviation on the interpretation, disclosed as one.

<details><summary>Filed text of RD-B10 (amendment 1 files it verbatim from analysis/frozen.py)</summary>

```text
Question: 05:1320-1327 names the tree's rows by their outcomes ("L1 fails", "H5 fails", "Mixed",
"interaction-dominated") but not the verdict fields each reads, and H5 has three verdicts where
the rows name two. When does each row hold?

Reading: The 05:1320–1327 tree rows hold as follows: row 1 iff some domain's L1 fails and anchor
OK is true; row 2 iff some domain's H4 localizing call is mechanism_null; row 3 iff H1 and H2
pass and H5 passes; row 4 iff H1 and H2 pass and H5 does not pass (falsified or not supported),
naming the control(s) that decided it; row 5 iff not both H1 and H2 pass (pr:1944); row 6 iff H3
is interaction-dominated. Rows are not exclusive and are listed in the table's order.
Engineering reading; disclosed in the scorecard. Anchor OK reads the anchors in the study: the
b3 anchor with no rows counts as dropped (ladder item 1, 05:1330); an anchor with rows but
missing its 3 slopes makes anchor OK not evaluable, so row 1 does not hold; a final scorecard
without b1 rows is refused.
```

</details>

---

## 9. Other decisions

### 9.1 The attentive cost at G3 (your call)

**Question.** G3 prices the attentive probe at A44's midpoint, 2.5 GPU-h for the 24 grid cells.
Digest A projects the folded implementation (RD-A7) at 0.2–0.5 h. Which should G3 use?

**Recommendation.** Keep A44's filed midpoint. It is ≈ 2.15 h conservative against digest A's
estimate (2.5 h against the 0.35 h midpoint of 0.2–0.5 h; ledger, T18). No P1 run measures the
attentive probe on the grid's shapes.

**Why.** Digest A's figure is a FLOP-count projection, not a measurement. With 1.39 h of headroom,
using it would turn an unmeasured saving into budget room.

**Cost if wrong.** If the folded estimate is right, ≈ 2.15 h of (i) is held back. That is more
than the whole 1.393 h headroom, so this choice is not neutral:

- at scenario H as pinned (no debugging, 37.5 s launches), it changes no choice;
- it decides L0-B against L0-C whenever G2 debugging is between 1.39 and 3.54 h;
- equally, whenever the measured launch overhead is between 56 and 85 s.

The ranges come from §1.3's sensitivity line with 2.15 h added to the margin. If the folded figure
is right and G3 uses it, L0-B survives in those ranges. If it is wrong and G3 uses it, L0-B is
chosen and then runs over (i).

**Cost to change.** Before G3: one constant (`g3_cost.ATTENTIVE_H`) plus its re-pinned tests.

### 9.2 X8: a thermal discount D below 0.85

**Question.** The throughput guard halts a run whose mean training rate falls below 75% of the
pilot's raw rate. If the laptop's measured thermal discount D (late ÷ cold throughput) is below
0.85, a merely warm run sits within ten points of that halt line. Should the guard compare against
ref × D instead?

**Recommendation.** As ruled (X8): `tools/g3.py` prints D < 0.85 for you and does not apply it.
`results/throughput_ref.csv` keeps the raw rate, and you rule then. The projections divide by D as
always.

**Why.** 05 states the raw rate. Applying D silently would loosen a budget guard on an outcome you
have not seen.

**Cost if wrong.** Spurious throughput halts (at worst one per run, each restarted by you), or a
missed slowdown.

**Cost to change.** None until G3 prints it.

### 9.3 The environment baseline must be recorded after Phase 3 merges (R13)

**Question.** Phase 3 pins the CPU stage's probe threads (`eval.protocol.CPU_PROBE_THREADS` = 4),
because the probe fits' result bits depend on the thread count. That value is part of
`env_fingerprint`, so the fingerprint changes when Phase 3 merges. What has to happen?

**Recommendation.** Merge Phase 3 into `main` only with no P1 run in flight (ruling R13):

- If the baseline has **not** been recorded yet, record it once, after the merge.
- If it **has** been recorded (P1 ran on the Phase-2 code), first ledger the cohort boundary,
  then, before P2 or any further GPU run, run
  `uv run --frozen --offline --no-sync python -I tools/env_baseline.py --record --replace "<reason citing that ledger entry>"`.

**Claude never runs `--record`** (contract): the baseline is yours.

**Why.** PF11 compares every launch against the baseline and refuses on any mismatch, so this is
loud, never silent. The replacement is a cohort boundary (D14), which is why it goes through the
ledger first.

**Cost if wrong.** Every launch is refused until it is done.

**Cost to change.** None. It is a procedure.

### 9.4 Ladder drops and micro-batch overrides block the GPU until filed

**Question.** RD-C5's micro-batch override and the ladder items rewrite frozen config bytes. The
items are 1 (drop the b3 anchor), 2 (drop the attentive probe) and 3 (drop the seed-0
continuations). What happens to the queue? Which amendment number does each change take? And
what if the machine crashes partway through one?

**Recommendation.** Accept the design as Task X12 merged it (`runner/grid.py`, `runner/genset.py`,
`runner/budget.py`):

- **The queue blocks.** Each change moves the old bytes to `configs/runs/superseded/amendment-N/`
  and redrafts `results/amendment-N-draft/MANIFEST-v1.N.sha256.draft`. It then prints that **PF05
  refuses every queue row until amendment N is filed and tagged** (ruling R-T23d). Amendments are
  filed in order: N is refused while a lower amendment that has records is still unfiled.
- **One amendment per activation (ruling R-X12a).** One unfiled amendment N carries every ladder
  item that one gate activates, in any order. Two examples: items 2 and 3 on one phase, or items
  1 and 3 on P6. N records each config and each per-phase manifest once, at its first change to
  it, and never rewrites that record. A later change under N starts from the live bytes. Once N
  is filed, the next change needs N + 1. The reason is 05:406–407, which makes a ladder activation
  one numbered amendment.
- **A crash partway through resumes only through the same call (rulings R-X12c, R-X12e).** A
  config that no longer matches its pin is accepted only if it states N, N has a record of it,
  and undoing the rerun call's own edit gives the pinned bytes. Undoing means: item 3's
  `horizon.hfix` back to true, item 2's `eval` block removed, or RD-C5's micro-batch back to the
  record's value or a fallback above the call's. The rerun then re-pins the config. Anything else
  is refused with "if a ladder call crashed, rerun it with its amendment; otherwise restore it".
  That covers a
  hand edit, even one that sets another ladder field to its target value, and the crashed edit of
  a different call.
- **Started runs are left alone.** Items 2 and 3 skip a run that has started (a run directory or
  a retired `.failed.{n}`), and item 1 is refused once any b3 run has started (RD-C6). RD-D8's
  ladder savings count only what an executor can still drop, using the same `started` check
  (ruling R-X12b). Once a b3 run has started, item 1 saves 0, and b3's seed-0 continuation counts
  under item 3 instead.
- **The next gate reads each activation back from the files (ruling R-X12d).** Item 3 is read
  from each P seed-0 run's `horizon.hfix`, item 2 from its `eval.attentive`, and item 1 from the
  P6 queue. Nothing is read from a flag file. So an item already done saves 0 at the next gate,
  and its dropped H_fix probe sets leave the planned evaluation.
- **Item 3's saving is applied, not only priced (rulings R-X12f and R-X12g).** RD-D8 projects
  each remaining P final at the continuing ratio while it continues (`hfix: true`), and at the
  non-continuing ratio otherwise, and it measures each finished final into the same two ratios by
  the same bit. Executing item 3 therefore removes exactly the saving it was priced at. RD-D8's
  filed text in §4 changed with these rulings.

**Why.** Frozen config bytes changed. Running on them before the amendment is filed would break
the prereg's audit trail. The resume rule is narrow on purpose. The only drift that cannot be told
apart from a crash is a byte-exact copy of the call's own edit, and that is what the call writes
anyway (ledger, X12 re-review 3: every cross-call crash order is refused or ends on clean bytes).

**Cost if wrong.** A blocked queue that you unblock by filing the amendment. Two edges of the
projection were known; the final fix round closed the first and made the second visible:

- The measured P ratios are now split by `hfix`, the same bit the projection uses (ruling
  R-X12g), not by seed. Before the fix, a finished seed-0 run that item 3 re-emitted stopped at
  the plateau yet counted in `P_s0`, which biased the continuing ratio down, the
  non-conservative direction. It now counts in `P_s12`. The figures are identical until item 3
  runs, so no pinned G3 figure moved (`test_rd_d8_measured_ratios_bucket_by_continuation`).
- If `P_s0 < P_s12`, item 3's training saving is clamped at 0 (R-T9c), but executing it would
  raise the projection by what the clamp left out. Its H_fix probe-set saving can still make it
  look worth proposing. The gate block's ladder line now says when the clamp binds, and how many
  hours it leaves out: `remaining_s0_p × (P_s12 − P_s0)`.

**Cost to change.** None. It is a safety interlock.

### 9.5 Halts, and the stage timeout to re-pin before P3

**Question.** The queue can halt itself for several reasons: a throughput halt; a post-run halt
(`re_eval`, `commit_staged`, `gc`); or a CPU stage that exceeds `STAGE_TIMEOUT_S` = 5,400 s
(ruling R-T22a). How do you resume, and is 5,400 s right?

**Recommendation.** Any queue restart overrides a halt, so read the halt's cause before you
restart. **Before P3, re-pin `STAGE_TIMEOUT_S` from P2's measured `re_eval` wall time.** 5,400 s is
a bound, not a measurement. The P7 re-evaluation row has its own bound, 37,800 s (1.5 × the 7 h
upper CPU-stage total, R-T22b).

**Why.** A hung CPU stage would otherwise idle the GPU indefinitely on an unattended queue. Too
short a bound halts healthy stages, and too long a bound wastes days.

**Cost if wrong.** A halt that you restart, or idle GPU hours.

**Cost to change.** A one-constant code change with its test, before P3.

### 9.6 Disk: delete finished grid runs' checkpoints at `gc` (your call, before P2)

**Decided 2026-11-20: approved by the user** (gate ledger Entry 9); implemented on `phase3-grid` (Task X96, commits `06831e6` and `e31c1be`).

**Question.** Should a grid run's `ckpt/last.pt` and `ckpt/best.pt` be deleted once it reaches
the `gc` state, keeping `init.pt`, `primary.pt` and `hfix.pt`?

**Recommendation.** **Approve it before P2.** Without it the grid is likely to stop on the disk
halt around P5–P6. Nothing implements the deletion yet: it waits for your answer, because it
contradicts a written rule (below).

**The measured numbers** (final whole-branch review, I2; 06 §8.3 and Flag 25).

- Task 26's CPU rehearsal (forda b1) listed its finished runs' checkpoint files. A P final keeps
  `ckpt/last.pt` 140.2 MB and `ckpt/best.pt` 45.7 MB, and an S final 85.8 MB and 21.4 MB. A P
  sweep point keeps `last.pt` 94.4 MB, and an S sweep point 64.4 MB. A b1 cell's `ckpt/` is
  1.41 GB.
- `init.pt`, `primary.pt` and `hfix.pt` have the same writer as `best.pt`, and hold the same
  modules, so each is `best.pt`'s size.
- Scaled by parameter count (b2 ≈ 0.69 of b1, b3 ≈ 1.0), the 24 grid cells and 2 anchors give
  **≈ 31 GB of `ckpt/`** and ≈ 20 GB of weights files. With `data/` at 11.4 GB, the total is
  **≈ 62 GB, against the 58 GB halt and the 60 GB cap**. These are estimates: the direction is
  robust, the exact figure is not.
- Deleting `last.pt` and `best.pt` at `gc` frees ≈ 30 GB, which brings the estimate to ≈ 32 GB.
- Every phase gate now prints a disk projection from the sizes actually measured on `runs/`
  (`tools/gate_block.py phase`). Until a class of run has finished, it uses the numbers above
  and says "estimated".

**Why nothing reads `ckpt/` after `gc`.** A run reaches `gc` only once its rows are committed
to `results.csv` and its pooled feature arrays are deleted.

- It never resumes: `gc` is a done state, and the queue looks at `ckpt/` only for a dead
  running or evaluating run.
- Re-evaluation never reads `ckpt/`. The CPU stage and P7 read the feature cache; only the
  GPU stage extracts features, and it reads `primary.pt` / `hfix.pt`, never `ckpt/last.pt`
  (`eval.stage`, G-A14).
- No code reads `ckpt/best.pt`. It is written for readers, and `primary.pt` holds the same
  best weights.
- The scorecard reads the summaries and `mediators.jsonl`; `lrsel` and `cap` read the point
  records and the summaries.

**It contradicts 06 §8.3's "finished runs keep `last.pt` + `best.pt`".** That rule was written
when a finished run was thought to keep O(100 MB) (06 §8.3, corrected). Approving the deletion
replaces it. It also loses the ability to continue a finished run's training past its stop,
which no planned step needs.

**What already exists.** `tools/gc.py` prunes P1's pilot checkpoints after G3, as 06 §8.3
specified: `ckpt/last.pt` of every done P1 run, once `results/g3/g3.json` exists. It keeps
P1's `ckpt/best.pt`, because every GC rule keeps weights files; your approval here could extend
to it. The tool is a dry run unless given `--apply`, and lists every file and its bytes.

**Cost if wrong.** If you decline, the queue halts on the disk (PF08 refuses every launch above
58 GB) and you free space mid-grid, under time pressure. If you approve, a finished run's
training state is gone; its weights, rows and logs stay.

**Cost to change.** Before P2: one small task, a rule in the queue's `GC` (or in `tools/gc.py`)
with its test. Mid-grid: the same task, run on the runs already collected.

### 9.7 The smoke's evaluation-load window is 192 s

**Question.** The evaluation stage loads a whole eval split in one silent call, while the queue
kills a child that has not sent a heartbeat for 300 s (`HANG_S`). Does a full SpeechCommands or
CIFAR-100 load fit?

**Recommendation.** Accept R-T21c. The phase smoke times the load and fails the shape above
0.8 × (`HANG_S` − `heartbeat_s`) = **192 s**. It is unmeasured until the CUDA smoke.

**Why.** A load near 300 s would make the queue kill healthy evaluations in a loop that burns
charged GPU time.

**Cost if wrong.** A false smoke failure, which you can see in `results/smoke/{phase}.json`.

**Cost to change.** None until the smoke reports.

### 9.8 `--root` is for CPU rehearsals only

`runner.run` and `tools/runqueue.py` both refuse `--root DIR` with `--device cuda` (ruling R21,
commits `b95fcc1` and `495a520`). A rehearsal tree can never charge the real ledger or write the
real `results/`. Nothing to decide.

---

## 10. Implementation notes (optional)

- **Row vocabulary** (`analysis/results_io.py`).
  - `excluded_prereg` has no reason vocabulary yet. A later amendment can add one.
  - `retrieval_flag`, the note on an audit-flagged row, appears in no digest. It was introduced
    with the row schema (ledger, Task 5).
  - CUDA-trained rows with an empty thermal block are accepted (they are unrecoverable after a run
    finishes, R-T17b), but **the weekly report and the gate blocks count them** rather than hide
    them (`monitor/weekly.py`, `analysis/gate_blocks.py`).
- **Two spec texts are wrong.**
  - Digest A's audit test vectors say "V1 = V2 = X" with raw views. The audit enforces unit-norm
    views (tolerance 1e-5, zero rows allowed) and never re-normalizes, because re-normalizing
    moves bits (ruling T8).
  - Digest A said the CIFAR-100 anchor keeps "6–8" of its 64 tokens. Task 8 measured 6–15
    ({6, 7, 8, 9, 10, 13, 15}), and digest A was corrected in `02de6f9`.
- **One ruling's estimate is low.** Ruling X1 says the GPU idles for "< 1% of grid wall time"
  while the CPU stage runs.
  - The stage runs synchronously, before the next launch. Its grid total is ≈ 2 h central, with
    an upper estimate of ≈ 7 h (R-T22b).
  - P2–P6 are ≈ 191.4 GPU-h, and the idle time adds to the wall clock. So the share is
    2 / 193.4 ≈ 1% to 7 / 198.4 ≈ 3.5% of grid wall time, idle included: up to about 7 hours of
    calendar time.
  - It is never budget, so nothing changes (04 Flag 17).
- **The scoop windows** (`analysis/scoop.py`, `tools/scoop_sweep.py`; R-T24c).
  - q8, the freshness query, starts 7 days before the previous sweep's date. This departs from
    G-17's literal text, to close the arXiv announcement-lag hole.
  - q6 keeps review 1's fixed Sep–Nov 2026 window, so from December it finds nothing new by
    construction. q8 covers new papers instead.
  - Both are run by hand. Nothing is scheduled.
- **Where `phase3-grid` stands.** Task X12 has landed: it added RD-C6 and the rules in §9.4. The
  final whole-branch review and its fix round are done: ruling R-X12g (RD-D8's filed text, §4),
  the disk projection and §9.6, and the parked minors. A later change to a reading must change
  this page with it: `tests/test_phase3_readings.py` fails when a reading's filed text and this
  page disagree.
- **Task 26's CPU rehearsal: what it showed, and two things it did not.** It ran forda b1 through
  the real queue, 18 of 18 rows, with both kill-and-replay checks clean. But:
  - **The seed-0 continuation was not exercised end to end.** The plateau never fired in the
    rehearsal, so no run went through the plateau, its forced checkpoint and then `hfix`
    across the queue. Task 12's scripted two-process test is the continuation's only
    cross-process coverage.
  - **Sweep points keep their feature caches.** `GC` collects finals, anchors and rand runs
    only. A P sweep point keeps `features/primary/{train,val}`, ≤ 1.56 GB over the grid
    (06 Flag 26). That is a decision left as built, not an oversight.
  - **Recommendation, before P2:** a forced-plateau CPU mini-rehearsal of one P seed-0 final
    (patience 1 on a rehearsal layer, scratch `--root`), so that the plateau, the forced
    checkpoint, `hfix.pt` and the H_fix rows go through the queue once. Not run yet: P1 holds
    the GPU, and this needs the machine quiet.
  - *Since then (2026-11-20, Task X97): run, all clean, but "patience 1" was wrong.*
    - **Why it was wrong.** Patience is not a layer value: it is the pre-registered rule in code,
      `max(8, ceil(cap/10))` (prereg §10.7), so it can never be below 8, and nothing was changed to
      get round it.
    - **Why the plateau never fired.** The learning rate follows a cosine schedule annealed over
      the cap, so improvement stalls only in the schedule's tail. At Task 26's cap of 16 a run
      cannot collect 8 non-improving epochs before it ends.
    - **What ran instead.** A synthetic G3 record with forda's cap at 60, in two scratch roots
      (one killed once, one uninterrupted), on `phase3-grid` 5010b21.
    - **What it showed, through the real queue:**
      - the plateau fired at epoch 27 (last improvement at 19);
      - the seed-0 continuation trained to H_fix = 60, so `primary.pt` ≠ `hfix.pt`;
      - s0 wrote 44 result rows (29 `primary`, 15 `hfix`), none missing;
      - the run killed 3 epochs into the continuation resumed from `ckpt/last.pt`;
      - the weights, `train_log.csv` and the rows were bitwise identical to the uninterrupted run;
      - §9.6's GC deleted `last.pt`, `best.pt` and a real `prev.pt` and kept `init.pt`,
        `primary.pt` and `hfix.pt`, while the sweep points kept `last.pt`.
    - **Two notes.**
      - The killed run's final `ckpt/last.pt` was 64 bytes larger than the reference's. A
        load-and-save round trip of a checkpoint is byte-stable, so the difference comes from the
        resumed process's in-memory state. The file is resume-only and GC deletes it; nothing
        else differed. Parked.
      - A killed attempt is charged GPU-seconds up to its last 60 s heartbeat, so a kill can
        leave up to a minute of compute out of `budget.csv`. That is the documented rule, but it
        matters when reading P2's budget after a crash.
    - **Report:** the SDD workspace's `task-X97-report.md`.
- **A second CPU last-bit divergence (2026-11-19, Task 25).** `test_sup_resume_equivalence`
  failed once during a niced 17-minute suite while P1 trained on the GPU, and passed when rerun
  alone. Epoch 3's loss moved by one float32 ulp of one step (2^-26 in the epoch mean), the same
  signature as Phase 2's event; whether the killed or the resumed process moved cannot be told
  from the evidence. Cause unknown
  (`docs/superpowers/ledgers/2026-11-19-phase2-debug-determinism.md`). GPU training is a separate
  path and is not implicated. CPU paths (probe fits, rehearsals) may rarely differ in their last
  bits between two runs, so no Phase-3 check relies on a bitwise CPU rerun of training. Nothing
  to decide.
  - *The evidence:* the three child logs (reference, killed, resumed), kept outside git with
    this round's review notes, and Task 25's failing assertion,
    `last.pt[weights].encoder.embed.pos`. The two finished runs agree on every outcome field but
    timing; the killed child's log is empty, since it prints its outcome only at the end.
  - *What changed so the next one is informative:* the three two-process resume tests now
    compare `prev.pt` (the epoch the killed process wrote) before `last.pt`, so a failure says
    whether the killed process had already diverged. A failure also prints the test's run
    directories; pytest keeps them for 3 more sessions, so copy them out before that.
