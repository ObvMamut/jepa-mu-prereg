# Engineering audit of the completed runs, P1–P4 (2026-11-30)

**Status: done.** 1,542 of 1,544 check items pass. The two exceptions are both
ledger-reconciliation items in check 7, and neither shows a run breaking a frozen rule.

- **Auditor:** a Claude agent working independently of the controller. The audit was read-only on
  the main checkout (`main` at `5b64eab`, P4 live).
- **Purpose:** evidence for the paper's reproducibility appendix that every completed run did
  what the frozen rules say.
- **Script:** `docs/audits/scripts/engineering_audit_2026_11_30.py`. It is deterministic: two
  runs gave byte-identical output.
- **Scope:** every queue row of P1, P2 and P3, plus the two P4 rows whose status was `done` when
  the audit ran (`p4-sc35-b1-jepa-s0-lrA` and `p4-sc35-b1-jepa-s0-lrB`). The P4 scope is pinned
  in the script, so a re-run audits the same rows even after P4 moves on.

## Summary

| # | Check | Rule's source | Items checked | Pass | Exceptions |
|---|---|---|---|---|---|
| 1 | Stopping rule, replayed from each `train_log.csv`, plus cap_S | prereg §10.7; 02 §1.6 (A15), R5, §2.2 (A26), R11, C G-6, C G-8 | 217 (205 runs + 12 cap_S cells) | 217 | 0 |
| 2 | Resume integrity | 02 §8 (R9, D21); `train/loop.py` `_restore`/`_rewind` | 3 resumes | 3 | 0 |
| 3 | Budget ledger | 06 §1.8 (D22); `runner.budget.category_for` (D G-13); X1/R10; Entries 8, 15, 16 | 806 | 806 | 0 |
| 4 | Provenance: commit, environment, config hash | 05 §5.1; PF01/PF02; Entry 13 (cohorts); C G-11 (`identity_hash`); `MANIFEST-p*.sha256`, `prereg/MANIFEST-v1.1` | 279 queue rows | 279 | 0 |
| 5 | Checkpoint GC | §9.6 (Entry 9); `runner/queue.py` GC action | 132 | 132 | 0 |
| 6 | Determinism-warning exposure | 06 §7.2; Entry 16 (the capture defect) | 4 phases | 4 | 0 |
| 7 | Thermal and throughput | 06 §5.3; 05 §5.5 item 5 (05:1157); Entries 8, 15, 16 | 103 | 101 | **2** |

**Exceptions** (both in check 7; details under check 7):

1. **Entry 15's P2 throughput median does not match.** Entry 15 prints 1.231; the median of
   the 108 verdict ratios is **1.233**. Entry 15's 1.231 is the *lower* median. The count, the
   minimum and the maximum all match, and so does the pass/fail outcome.
2. **Entry 8's whole-of-P1 thermal sentence does not reproduce** from
   `results/gpu_log_all.csv`. Entry 8 says 1,821 of 2,177 samples were in software slowdown and
   the maximum was 82 °C. The aggregate log over the P1 queue window gives **2,417 of 2,556**
   samples and a maximum of **84 °C**.
   - The qualitative claims hold: no hardware slowdown, and AC online throughout.
   - Entry 8 cites `results/p1/gpu_log.csv`, which is outside this audit's read set, so the
     cause of the difference is not settled here.

---

## Why this audit exists

A pre-registration fixes the rules before the data exist. The appendix still has to show that
the code *obeyed* them, run by run. The code has its own tests, but a test checks the code. This
audit checks the **records the runs left behind**, rebuilt by an independent implementation of
the rules. Three things make that more than a formality:

- **Runs crash and resume.** A resume that silently dropped or doubled an epoch would shift
  e\* (the best epoch), and with it the primary checkpoint. Check 2 shows that did not happen.
- **The stop rule has five interacting clauses.** They are the relative threshold, patience,
  the warmup floor, the seed-0 continuation and Arm S's compute cap. A plausible
  re-implementation can disagree with the recorded stop in a few runs. Check 1 replays all of
  them. A mutation test then shows the replay fails when any single clause is wrong.
- **The budget is a hard cap**, and the gate decisions were taken on totals the ledger printed.
  Check 3 rebuilds those totals from the raw ledger rows.

## Integrity boundary: what was read

The study is mid-grid, so the audit must not see outcomes. The script enforces that in code, not
by convention:

- **`results/results.csv`** is parsed with `read_csv_columns(path, RESULTS_ALLOWED)`. That keeps
  14 named columns and drops every other cell as the row is parsed: `run_id`, `phase`, `arm`,
  `train_seed`, `epochs_trained`, `stopped_by`, `train_gpu_h`, `peak_vram_gib`, `throttle_pct`,
  `median_sm_clock_mhz`, `config_hash`, `code_commit`, `env_fingerprint`, `status`. `value`,
  `metric`, `rank_slope_e1`, `rankme_*`, `realized_unstable_count` and `probe_lr` are never
  stored, printed or computed on.
- **`train_log.csv`** is parsed with five columns only:
  - `epoch` and `val_metric`, the plateau rule's input;
  - `best_epoch`, the rule's recorded output;
  - `step`, which gives steps per epoch and so W_ep;
  - `gpu_s_cum`, the input of Arm S's compute-cap clause.

  `val_metric` values are compared inside the replay and never printed.
- **Read from the run directories:** `events.jsonl`, `status.json`, `meta.json`, `config.yaml`,
  `train_log.csv` (as above), `child.log`, `gpu_log.csv`, and the `ckpt/` listing.
- **Read elsewhere:** `results/budget.csv`, `results/gpu_log_all.csv`,
  `results/env_baseline.json`, `configs/` (queues, run configs, derived layer, manifests),
  `prereg/MANIFEST-v1.1.sha256` (hashes only), and the queue and smoke console logs.
- **Never opened:** `results/interim/`, `results/derived.csv`, any benefit or predictor CSV,
  `train_summary.json`, `rows.csv`, `eval/`, `features/` and `mediators.jsonl`.
- **The ledger.** Entries 7–16 were read for their engineering content: bodies, checklist items
  1, 2, 4, 5 and 6, and the two weekly blocks. Two interim passages passed across the screen
  while those entries were read: Entry 15's item-3 variance review and one bullet of Entry 16's
  outcome. Nothing from either is used or repeated here.
- **One slip during exploration.** The first two rows of one P1 pilot's `train_log.csv`
  (`p1-sc35-b1-sup-s0`, every column) were printed once, before the column filter existed. P1
  pilots are not grid data, and nothing from those rows is used.

```mermaid
flowchart LR
  subgraph read["Read (engineering only)"]
    RD["runs/&lt;id&gt;/<br/>events · status · meta · config<br/>train_log (5 cols) · child.log · gpu_log · ckpt/ listing"]
    RS["results/<br/>budget.csv · gpu_log_all.csv · env_baseline.json<br/>results.csv (14 named cols)"]
    CF["configs/<br/>queues · runs · derived · MANIFEST-p*"]
    LG["gate-ledger.md<br/>Entries 8, 15, 16 figures"]
  end
  RD --> A["audit script<br/>(independent replay)"]
  RS --> A
  CF --> A
  LG --> A
  A --> J["JSON results<br/>→ this report"]
  X["interim/ · derived.csv · benefit CSVs<br/>value / metric / rank* / probe_lr"] -. never opened .-> A
```

## Scope

| Phase | Queue rows | Training runs (Arm P/S) | Arm R (eval-only) | Bench rows | Queue start commit |
|---|---|---|---|---|---|
| P1 | 61 (`p1a` 53, `p1b` 8) | 59 | 0 | 2 (`p1-rebench`, `p1-evaltiming`) | `p1a` b3429ec, `p1b` 8dc10f3 |
| P2 | 162 | 108 (72 finals, 36 sweep points) | 27 | 27 uncharged (`lrsel`, `cap`) | 8578bfd (2 sessions) |
| P3 | 54 | 36 (24 finals, 12 sweep points) | 9 | 9 uncharged | 75e3b2e |
| P4 (pinned) | 2 | 2 sweep points | 0 | 0 | 5b64eab (2 sessions) |
| **Total** | **279** | **205** | **36** | **38** | |

`results.csv` holds 2,376 rows for 132 runs: the P2 and P3 finals and Arm R. P1 runs and sweep
points have no rows by design, since a sweep point probes nothing. For those, the recorded stop
is read from the `stop` event and from `status.json`.

---

## Check 1: the stopping rule

### The rule, as frozen

The plateau rule (prereg §10.7; 02 §1.6, "Rule, exactly (A15)"):

- **Improvement.** Epoch e improves iff v_e < best · (1 − 1e-3), strictly. Arm S uses the
  mirror rule on validation top-1: a_e > best · (1 + 1e-3).
- **Bookkeeping.** On an improvement, best ← v_e and e\* ← e. Otherwise nothing moves, so a
  sub-threshold gain does not reset the count. best is initialised at epoch 1.
- **Stop** at the end of epoch e iff e − e\* ≥ patience **and** e ≥ W_ep + patience.

The constants:

- **patience** = max(8, ceil(0.1 · cap)). That gives TS 30, AudioMNIST 10, SpeechCommands 8
  and the anchor 20 (02 §1.6).
- **W_ep** = ceil(W / spe), with W = max(3·spe, round_half_up(0.05 · spe · cap)) (A23;
  ruling R5). spe is the number of steps per epoch, len(train) // 256.
  - *Why the ceiling:* W is a step count. "e ≥ W_ep + patience" needs a whole epoch, and the
    ceiling keeps the floor out of the warmup.

The rest of the horizon rules:

- **Seed 0's continuation** (C G-6; 02 §1.6, "Fixed-horizon sensitivity re-read").
  - The plateau firing at e_p is not a stop. The run writes a forced `plateau` checkpoint and
    freezes e\*, so the primary checkpoint stays at e\*.
  - It then trains on to **H_fix = the epoch cap**, where it stops as `epoch_cap`.
- **Arm S** (02 §2.2, A26 and ruling R11).
  - It stops at the first of plateau, then compute cap, then hard ceiling.
  - The compute cap fires at a boundary iff cum + (cum / e) / 2 ≥ cap_S, the boundary nearest
    cap_S. Here cum is `gpu_s_cum`.
  - The hard ceiling is max_epochs = 3 × the Arm P cap.
- **Sweep points** (C G-8; 02, "Schedule" and "Plateau stop" rows).
  - Arm P stops at ceil(cap / 4) as `epoch_cap`.
  - Arm S stops at the first boundary with cum ≥ cap_S / 4, as `compute_cap`.
  - A sweep has no plateau rule. It decides its stop before validating, and validates **only
    at the stop**.
- **P1 kinds** (each frozen config's own horizon):
  - timing: 30 epochs, `epoch_cap`;
  - the smoke pair: 75 epochs, `epoch_cap`;
  - shape passes: `max_steps`;
  - Arm S plateau pilots: the rule above, with the slot's Arm P cap as their ceiling (R12).

```mermaid
flowchart TD
  E["end of epoch e<br/>(v_e and gpu_s_cum logged)"] --> SW{"sweep point?"}
  SW -- yes --> T["stop iff P: e = ceil(cap/4)<br/>S: gpu_s_cum ≥ cap_S/4<br/>(validated only at the stop)"]
  SW -- no --> I{"v_e beats best by 1e-3<br/>(relative, strict)?"}
  I -- yes --> U["best ← v_e, e* ← e"]
  I -- no --> N["nothing moves"]
  U --> P{"e − e* ≥ patience<br/>and e ≥ W_ep + patience?"}
  N --> P
  P -- "yes, P seed 0 final" --> H["e_p = e: forced plateau checkpoint<br/>freeze e*, continue to H_fix = cap"]
  P -- "yes, any other final" --> PL["stop: plateau"]
  P -- no --> C{"Arm S: cum + (cum/e)/2 ≥ cap_S?"}
  C -- yes --> CC["stop: compute_cap"]
  C -- no --> M{"e = max_epochs?"}
  M -- yes --> EC["stop: epoch_cap (P) / hard_ceiling (S)"]
  M -- no --> E
```

### The constants, per run group

Read from each run's `config.yaml`. spe is from the log's `step` column: step_e = e · spe was
checked on every row, and spe was also checked against the queue's `throughput` note.

| Phase | Slot | Arm / kind | cap (= schedule) | max_epochs | spe | W (steps) | W_ep | patience | floor W_ep + p | runs |
|---|---|---|---|---|---|---|---|---|---|---|
| P2 | forda | P final / P sweep | 300 | 300 / 75 | 12 | 180 | 15 | 30 | 45 | 9 / 6 |
| P2 | forda | S final / S sweep | 300 | 900 | 12 | 180 | 15 | 30 | 45 | 15 / 6 |
| P2 | elecdev | P final / P sweep | 300 | 300 / 75 | 31 | 465 | 15 | 30 | 45 | 9 / 6 |
| P2 | elecdev | S final / S sweep | 300 | 900 | 31 | 465 | 15 | 30 | 45 | 15 / 6 |
| P2 | pendigits | P final / P sweep | 300 | 300 / 75 | 26 | 390 | 15 | 30 | 45 | 9 / 6 |
| P2 | pendigits | S final / S sweep | 300 | 900 | 26 | 390 | 15 | 30 | 45 | 15 / 6 |
| P3 | audiomnist | P final / P sweep | 100 | 100 / 25 | 78 | 390 | 5 | 10 | 15 | 9 / 6 |
| P3 | audiomnist | S final / S sweep | 100 | 300 | 78 | 390 | 5 | 10 | 15 | 15 / 6 |
| P4 | sc35 | P sweep | 80 | 20 | 331 | 1324 | 4 | 8 | 12 | 2 |
| P1 | adult | S pilot | 399 | 399 | 137 | 2733 | **20** | 40 | 60 | 1 |
| P1 | helena | S pilot | 206 | 206 | 183 | 1885 | **11** | 21 | 32 | 1 |
| P1 | jannis | S pilot | 91 | 91 | 235 | 1069 | **5** | 10 | 15 | 1 |
| P1 | forda / elecdev / pendigits | S pilot | 300 | 300 | 12 / 31 / 26 | 180 / 465 / 390 | 15 | 30 | 45 | 3 |
| P1 | audiomnist / sc35 | S pilot | 100 / 80 | 100 / 80 | 78 / 331 | 390 / 1324 | 5 / 4 | 10 / 8 | 15 / 12 | 2 |
| P1 | cifar100 | smoke pair (P) | 75 | 75 | 175 | 656 | 4 | 8 | 12 | 2 |
| P1 | 8 slots | timing (P) | 30 | 30 | 12–331 | 3·spe | 3 | 8 | 11 | 8 |
| P1 | 9 slots | shape pass | 1 | 1 (`max_steps` 12–200) | — | — | 3 | 8 | 11 | 41 |

The three tabular S pilots are the only runs where the exact W_ep reading matters, because their
caps (399, 206, 91) are not multiples of 20.

- For adult, W = round_half_up(137 · 399 / 20) = round_half_up(2733.15) = 2733, and
  2733 / 137 = 19.95, so W_ep = 20.
- The replay uses exact rational arithmetic for this step.

The grid configs also match the spec:

- epoch_cap is G3's cap for the slot (Entry 10's table);
- schedule_epochs equals the cap;
- a P sweep's max_epochs is ceil(cap / 4), and Arm S's is 3 × cap;
- `plateau_stop` is true exactly on finals;
- `hfix` is true exactly on Arm P seed-0 finals;
- every Arm S run has a `compute_cap_gpu_s` in its derived layer.

### Method

For each of the 205 training runs, the script replays the rule epoch by epoch over the logged
`val_metric`, using the run's own constants. It is a fresh implementation; it does not import
`jepa_mu.train.stopping`. The derived stop (epoch, reason), e\* and, for seed 0, e_p must equal
every record of them:

- the `stop` event (`epoch`, `stopped_by`, `best_epoch`; exactly one per run);
- the last logged epoch, with no row after the derived stop, and the log's `best_epoch` there;
- `status.json` (`exit_cause = "finished: stopped_by=…"`, `epoch`);
- for seed 0, the epoch of the forced `plateau` checkpoint event. It must be e_p, or absent if
  the plateau never fired.
- for finals, the set of (`epochs_trained`, `stopped_by`) pairs in `results.csv`:
  - a non-continuing final has one pair;
  - a seed-0 final has {(e_p, plateau), (cap, epoch_cap)}, its primary and H_fix rows.

The replay also checks the logs themselves:

- every epoch is present exactly once, 1..N;
- every non-sweep epoch has a `val_metric`;
- a sweep point's `val_metric` is blank on every epoch except its stopping one.

### Results: 205 of 205 runs agree

| Phase | Run kind | Recorded stop | Runs |
|---|---|---|---|
| P1 | timing (P) | epoch_cap at 30 | 8 |
| P1 | smoke pair (P) | epoch_cap at 75 | 2 |
| P1 | shape pass (P 17, S 24) | max_steps | 41 |
| P1 | S plateau pilot | plateau | 8 |
| P2 | P sweep / S sweep | epoch_cap at 75 / compute_cap | 18 / 18 |
| P2 | P final seed 0 (continuation) | epoch_cap at H_fix = 300 | 9 |
| P2 | P final seeds 1–2 | plateau 17, epoch_cap 1 | 18 |
| P2 | S final | plateau 36, compute_cap 9 | 45 |
| P3 | P sweep / S sweep | epoch_cap at 25 / compute_cap | 6 / 6 |
| P3 | P final seed 0 (continuation) | epoch_cap at H_fix = 100 | 3 |
| P3 | P final seeds 1–2 | plateau | 6 |
| P3 | S final | plateau 8, compute_cap 7 | 15 |
| P4 | P sweep | epoch_cap at 20 | 2 |

No run hit Arm S's hard ceiling, and no run diverged. The P1 S pilots stop at forda 119,
elecdev 109, pendigits 102, sc35 48, audiomnist 27, adult 60, helena 39 and jannis 22,
which are exactly Entry 8's plateau epochs.

**The seed-0 continuation.** All 12 seed-0 Arm P finals ran to their cap. In 11 of them the
replay's e_p equals the epoch of the forced `plateau` checkpoint and the primary row's
`epochs_trained` in `results.csv`.

| Run | e\* | e_p (plateau decision) | Stop |
|---|---|---|---|
| p2-elecdev-b1-jepa-s0 | 11 | 45 | 300 |
| p2-elecdev-b2-jepa-s0 | 45 | 75 | 300 |
| p2-elecdev-b3-jepa-s0 | 30 | 60 | 300 |
| p2-forda-b1-jepa-s0 | 15 | 45 | 300 |
| p2-forda-b2-jepa-s0 | 31 | 61 | 300 |
| p2-forda-b3-jepa-s0 | 104 | 134 | 300 |
| p2-pendigits-b1-jepa-s0 | 17 | 47 | 300 |
| p2-pendigits-b2-jepa-s0 | 295 | never fired (295 + 30 > 300) | 300 |
| p2-pendigits-b3-jepa-s0 | 27 | 57 | 300 |
| p3-audiomnist-b1-jepa-s0 | 3 | 15 | 100 |
| p3-audiomnist-b2-jepa-s0 | 9 | 19 | 100 |
| p3-audiomnist-b3-jepa-s0 | 7 | 17 | 100 |

**The warmup floor is exercised.** In 15 runs, e\* + patience fell before the floor
W_ep + patience, so the floor set the plateau epoch:

- `p1-adult-b1-sup-s0`: e\* 10, stop 60, not 50;
- `p2-elecdev-b1-jepa-s0/s1/s2`; `p2-elecdev-b3-sup-s3/s4`; `p2-forda-b1-jepa-s1/s2`;
  `p2-forda-b2-sup-s2`; `p2-forda-b3-sup-s0`; `p2-pendigits-b1-jepa-s1`: stop or e_p at 45;
- `p3-audiomnist-b1-jepa-s0/s1/s2`; `p3-audiomnist-b2-jepa-s2`: stop or e_p at 15.

Every one stopped where the floor says, not where e\* + patience says.

**cap_S, the compute cap (check 1b): 12 of 12 cells exact.** A26 sets
cap_S = fmean of the three Arm P finals' GPU-s at the primary's stop decision:

- for seed 0, its `plateau` checkpoint at e_p;
- for seeds 1–2, their `stop`.

For every P2 and P3 cell, the replay checks that the recorded value sits at the epoch it
derived (equal to the log's `gpu_s_cum` there, to 1e-10). The mean of the three recorded values
then equals `configs/derived/<S run>.json` **bit for bit**, for all 7 S runs of the cell
(2 sweep points and 5 finals). One P2 seed-0 run, `pendigits__b2`, never plateaued, so its
stop at the cap is its decision point.

| Cell | cap_S (GPU-s) | Cell | cap_S (GPU-s) |
|---|---|---|---|
| forda\_\_b1 | 73.272 | pendigits\_\_b1 | 108.593 |
| forda\_\_b2 | 184.031 | pendigits\_\_b2 | 480.297 |
| forda\_\_b3 | 223.997 | pendigits\_\_b3 | 155.274 |
| elecdev\_\_b1 | 105.247 | audiomnist\_\_b1 | 268.695 |
| elecdev\_\_b2 | 126.982 | audiomnist\_\_b2 | 228.355 |
| elecdev\_\_b3 | 168.250 | audiomnist\_\_b3 | 313.266 |

**The mutation test shows the check is not vacuous.** A replay that passes everything proves
nothing unless it would *fail* under a wrong rule. `--mutation-test` changes one clause at a
time and re-runs the 217 items:

| Perturbation | Items failing (of 217) |
|---|---|
| REL = 0 (any gain resets e\*) | 24 |
| REL = 1e-2 | 67 |
| patience + 1 | 120 |
| no warmup floor (W_ep = 0) | 26 |

**Exceptions: none.**

**Observation (not an exception).** `p2-pendigits-b2-jepa-s2` stopped at the 300-epoch cap
too, with e\* = 279 (279 + 30 > 300). It is seed 2, not a continuing run. Entry 15's open item
names only seed 0 of `pendigits__b2` as a run that never plateaued. The rule ran as written in
both. The analysis's "may not have converged at the cap" note should cover both runs.

---

## Check 2: resume integrity

### Rule

On resume (02 §8; R9, D21; `train/loop.py` `_restore`, `_rewind`):

- `train_log.csv` keeps the rows with epoch ≤ the checkpoint's epoch;
- the `resume` event lists every dropped row;
- the run re-trains from the checkpoint;
- a checkpoint written under another commit is refused (`code_commit_saved`).

### Method

Every run with more than one attempt in `status.json` was checked. There were 3, and they hold
the only 3 `resume` events in scope; there were no fresh-start drop notes. For each resume:

- **The resume point.** Its (epoch, step, gpu_s) must equal the prior attempt's last
  `checkpoint` event, because `loaded_from = last`.
- **The dropped epochs** must be contiguous from checkpoint epoch + 1.
- **No dropped mediator step** may be at or before the snapshot cursor.
- **The final `train_log.csv`** must have every epoch exactly once, 1..N, re-logging every
  dropped epoch.
- **The commit.** `code_commit` must equal `code_commit_saved`, the queue's start commit, and
  `meta.json` `starts[attempt].code_commit`.

### Results: 3 of 3 pass

| Run | Cause | Resumed from | Dropped log epochs | Final log | Commit (= saved = queue) | Ledger |
|---|---|---|---|---|---|---|
| p1-sc35-b1-sup-s0 | OOM kill (exit 137) | last, epoch 17, step 5627 | 18 (1) | 1–48, no gap or duplicate | 8dc10f3 | Entry 8: "resumed … at epoch 17, dropping the partial epoch-18 log row" |
| p2-elecdev-b3-jepa-s0 | power-off (reboot) | last, epoch 60, step 1860 | 61–216 (156) | 1–300 | 8578bfd | Entry 14: same epochs, and 31 mediator steps dropped |
| p4-sc35-b1-jepa-s0-lrB | machine down (an `ac_lost` event at 2026-11-22T00:35:46Z; relaunched 2026-11-30T08:39:46Z) | last, epoch 7, step 2317 | 8–13 (6) | 1–20 | 5b64eab | not yet ledgered (Entry 17) |

- **The P2 resume ran through the continuation path.** Its checkpoint at epoch 60 is that run's
  forced `plateau` checkpoint (e_p = 60). So this resume also exercised the seed-0
  continuation's restart path, and the run still reached H_fix = 300 with a gap-free log.
- **The P4 resume is a sweep point.** After the resume, its log still validates only at
  epoch 20.

**Corroboration, not a pass criterion.** The dropped range can also be checked against the
budget. An interrupted attempt is charged its last heartbeat's CUDA seconds, which lag the last
epoch boundary by at most one 60 s beat. So that charge should sit within about one epoch of
the GPU-s the re-logged epochs give for the same range.

| Run | Prior attempt's charged CUDA-s | Re-logged GPU-s by the last dropped epoch |
|---|---|---|
| p1-sc35-b1-sup-s0 | 1253.50 (= the epoch-17 checkpoint's gpu_s) | 1327.35 (one epoch of ≈ 70 s more) |
| p2-elecdev-b3-jepa-s0 | 521.07 | 536.20 (≈ 6 short epochs) |
| p4-sc35-b1-jepa-s0-lrB | 1055.44 | 1047.01 (the re-run epochs 8–13 were 1.8 % faster) |

All three agree to within one epoch's GPU time.

**Exceptions: none.**

---

## Check 3: the budget ledger

### Rule

D22 and `runner/queue.py`:

- Every GPU attempt is charged one row keyed (run_id, attempt).
- Its category is the queue row's, or `reserve/lost` if the attempt made no new checkpoint.
- `wall_s` is the budget clock, and `spent_h` sums it.
- `cuda_gpu_s` is the cap clock and is never summed.
- The queue row's category is `runner.budget.category_for(kind, arm, domain, dataset)`
  (D G-13).
- The CPU-only bench rows (`lrsel`, `cap`) are `uncharged` (X1, R10). They must never reach
  `budget.csv`; their wall time goes to `status.json` and an `uncharged_row` note.

### Method and results: 806 of 806

| Sub-check | Checked | Pass |
|---|---|---|
| (a) Each attempt in `status.json` history has exactly one row, matching on category, outcome, `wall_s` and the queue's commit. `wall_s` is compared to 1e-10 relative, since `status.json` stores 12 significant digits. `p1-rebench` charges itself, so its `wall_s` is not compared. | 246 attempts (P1 62, P2 136, P3 45, P4 3) | 246 |
| (b) No orphan rows: every in-scope row is a queue attempt or a phase-smoke row | all in-scope rows | 0 orphans |
| (b′) Phase-smoke rows: category `reserve/phase-smoke`, commit = a smoke console's start commit | 307 | 307 |
| (c) Each grid train row's queue category equals `category_for`, imported from the main checkout | 182 (P2 135, P3 45, P4 2) | 182 |
| (d) Uncharged rows: no budget row, `status.json` `cuda_gpu_s` = 0, an `uncharged_row` note for every attempt | 36 | 36 |
| (e) Totals reconciled with Entries 8, 15 and 16 (below) | 35 figures | 35 |

The rows with `cuda_gpu_s` = 0 are:

- all 36 Arm R rows (`row13/eval`, eval-only children);
- `p1-evaltiming` (`row1/eval`);
- 265 of the 307 phase-smoke rows.

No row is charged `reserve/lost`: every interrupted attempt in scope had made a checkpoint.

### Reconciliation with the ledger

The figures come from `runner.budget.spent_h`, the ledger's own function. It was run on
filtered copies of `budget.csv` written outside the repository.

| Ledger figure | Ledger (h) | Audit (h) | Note |
|---|---|---|---|
| Entry 8, P1 total | 7.968 | 7.9676 | all P1 rows, both P1 phase smokes included |
| Entry 8, `row3/rebench` · `row2/smoke-pair` · `row1/timing` | 1.002 · 1.923 · 2.000 | 1.0018 · 1.9232 · 2.0004 | |
| Entry 8, `row1/shape` · `row1/eval` · `row1/s-pilot` · `reserve/phase-smoke` | 0.271 · 0.036 · 1.887 · 0.848 | 0.2709 · 0.0360 · 1.8875 · 0.8479 | `row1/s-pilot` is 1.88745, which rounds to 1.887 |
| Entry 15, checklist "spent" | 13.903 | 13.9027 | P1 + P2, both P2 smokes included |
| Entry 15, weekly block total | 13.911 | 13.9106 | see below |
| Entry 15, weekly block, 11 categories | (each) | all 11 match to 3 dp | |
| Entry 16, "spent" (checklist and weekly) | 19.140 | 19.1399 | P1 + P2 + P3 |
| Entry 16, weekly block, 13 categories | (each) | all 13 match to 3 dp | |

**Why Entry 15 prints two totals.** The checklist's 13.903 h and the weekly block's 13.911 h
differ by 0.0079 h. That is exactly the P3 smoke's first two attempts (21.474 s + 7.093 s),
which ended at 14:51:41Z. The third attempt ended at 14:52:02Z and is not in it.

- The weekly block was evidently rendered at about 14:52Z, while the P3 smoke ran.
- Its thermal window agrees: it reproduces only when the 14:51 minute is included (check 7).
- Both figures are correct for their moment.

**Per phase.**

| Phase | Total (h) | Phase smoke (h) | P4 note |
|---|---|---|---|
| P1 | 7.968 | 0.848 | |
| P2 | 5.935 | 0.196 | |
| P3 | 5.237 | 0.062 | |
| P4 (pinned scope) | 1.265 | 0.080 | the other 1.185 h is 3 attempts in `reserve/tuning`, including lrB's interrupted attempt 1 (1160.9 s) |

**Exceptions: none.**

---

## Check 4: provenance

### Rule

- **One commit per queue.** The queue refuses to launch if HEAD moved (PF02). Every row runs
  the commit in the console's `start:` line.
- **The environment** must match the recorded baseline (PF11). There are two cohorts (Entry 13):
  - P1 and its smoke ran under `8d6376bccf12`;
  - P2 onward runs under `b53193c155ca`.

  They differ only in `cpu_probe_threads`: null in P1, then pinned to 4 by G-A17, which is the
  `replaces` record's stated reason. The audit checks this directly. Each P1 run's
  `env_fields` must equal the current baseline's fields with that one field set to null.
- **The config identity** is `resolve.identity_hash` (C G-11):
  - sha256-12 of the frozen config's bytes;
  - with `b"\0"` and the derived layer's bytes appended when the run has one.

### Method

Each of the 279 queue rows was checked against all of the following:

- the `attempt_start` events' `commit` (bench rows included);
- `meta.json` `code_commit` and every `starts[]` entry;
- `env_fingerprint` and `env_fields`, against `results/env_baseline.json` (P1 against its
  `replaces` record, with `cpu_probe_threads` = null);
- the sha256 of `configs/runs/<id>.yaml` *and* of the run's own `config.yaml` copy, against the
  phase's `MANIFEST-p*.sha256` line;
- `meta.json` `config_hash`, against an independently recomputed `identity_hash`. 120 runs have
  a derived layer: P finals, S sweep points and S finals.
- the `code_commit`, `env_fingerprint` and `config_hash` columns of every `results.csv` row.

The chain of custody was checked as well. `MANIFEST-p2..p4.sha256` and `configs/queues/p2a..p4a.csv`
hash to the lines pinned in `prereg/MANIFEST-v1.1.sha256` (tag `prereg-v1.1`). P1's manifest and
queues predate amendment 1 and are not pinned there, as expected.

### Results: 279 of 279

| Phase | Rows | Queue sessions → commit | meta.json commits | Environment fingerprint | results.csv rows |
|---|---|---|---|---|---|
| P1 | 61 | `p1a` 1 → b3429ec; `p1b` 1 → 8dc10f3 | b3429ec × 51, 8dc10f3 × 8 | 8d6376bccf12 × 59 (cohort 1) | — |
| P2 | 162 | 2 → 8578bfd (before and after the power-off) | 8578bfd × 135 | b53193c155ca × 135 | 1,782 |
| P3 | 54 | 1 → 75e3b2e | 75e3b2e × 45 | b53193c155ca × 45 | 594 |
| P4 | 2 | 2 → 5b64eab (before and after the outage) | 5b64eab × 2 | b53193c155ca × 2 | — |

The bench rows have no `meta.json`. Their `attempt_start` commit is still the queue's.

**Exceptions: none.**

---

## Check 5: checkpoint GC (§9.6)

### Rule

§9.6 was approved by the user in Entry 9 and is implemented in the queue's `GC` action. Once a
final or Arm R run's rows are committed, GC deletes `ckpt/last.pt`, `ckpt/best.pt`,
`ckpt/prev.pt` and the feature caches. It keeps `init.pt`, `primary.pt` and `hfix.pt`. A sweep
point is never collected.

### Method

For every in-scope run with a `gc` event, the audit checked:

- that the `ckpt/` listing holds no `last.pt`, `best.pt` or `prev.pt`;
- that `status.json` reads `gc`;
- that `primary.pt` exists, and `hfix.pt` on every continuing run.

It also checked that every P2–P4 final and Arm R run *was* collected, and that no sweep point
was.

### Results: 132 of 132

| Item | Value |
|---|---|
| Runs collected | 132 (P2 99, P3 33): every final and Arm R run. No sweep point |
| `last.pt` / `best.pt` / `prev.pt` left in a collected run's `ckpt/` | 0 |
| Kept weights present | `primary.pt` 132, `init.pt` 96 (Arm R has none: its primary *is* its random init), `hfix.pt` 12 (every seed-0 final) |
| **Bytes freed by GC** (sum of the `gc` events' `bytes`: checkpoints plus feature caches) | **12,667,488,541 B = 12.67 GB** |
| Collected runs on disk now | 6,181,928,543 B = 6.18 GB, of which the kept `.pt` files are 6.05 GB |
| Sweep points (never collected, by design) | 50, all still holding `ckpt/last.pt`: 6,912,654,110 B = 6.91 GB |
| P1 (outside §9.6) | `ckpt/` holds `best.pt` in all 59 training runs, which Entry 9 says stays. P1 has 59 `gc` events: 46 deleted `last.pt`, and 13 deleted `last.pt` and `prev.pt` |

**Exceptions: none.**

---

## Check 6: determinism-warning exposure (for Entry 17)

### Background

Entry 16 found a capture defect. The trainer records a warn-only determinism warning as a
`determinism_warning` event only when it matches PyTorch's generic wording, "does not have a
deterministic implementation". SDPA's fused-attention backward warns in its own words, so it was
never recorded. The fix is being built during P4. This check counts the exposure that the
appendix and Entry 17 should state.

### Method

`child.log` of every in-scope run directory was searched for each literal message, and the
`determinism_warning` events were counted. The three attention messages are the three strings
of this torch build, as the fix branch lists them.

"Attention training runs" is defined from the config, not from the logs: every Arm P run (the
predictor is a transformer on every backbone) and Arm S on b1 (ViT trunk). Arm R never runs a
backward.

### Results

| Phase | Run dirs | Training runs | Attention training runs | "Flash Attention defaults to a non-deterministic algorithm." | "Memory Efficient attention …" | "cuDNN Attention …" | generic "does not have a deterministic implementation" | `determinism_warning` events |
|---|---|---|---|---|---|---|---|---|
| P1 | 61 | 59 | 43 | **43** | 0 | 0 | 0 | 0 |
| P2 | 162 | 108 | 66 | **66** | 0 | 0 | 0 | 0 |
| P3 | 54 | 36 | 22 | **22** | 0 | 0 | 0 | 0 |
| P4 (pinned) | 2 | 2 | 2 | **2** | 0 | 0 | 0 | 0 |

- **The message tracks attention exactly.** It appears in every attention training run and in
  no other run. That matches the explanation of the warning's source.
- **The counts match Entry 16's**: "43 of 61 P1 runs and 66 of 162 P2 runs, and every P3 run
  with attention".
- **Only the Flash kernel warned.** That fits Entry 16's profiler finding (`flash_attn_backward`
  in every shape).
- **Zero events**, as expected before the fix. That zero is the defect, not evidence of
  determinism.
- **What makes reproducibility plausible** is Entry 16's separate measurement, not this count:
  34 of 34 attention shapes bitwise identical over 10 repeats.
- **Every P1–P4 run had the same blind spot.** The capture code in `train/loop.py` (the
  `_DETERMINISM` pattern, its warnings filter and its match) is identical at all five queue
  start commits, b3429ec through 5b64eab.

**Exceptions: none.**

---

## Check 7: thermal and throughput

### Thermal, per phase

The definitions are `monitor/gpu_log.py`'s (K16):

- a busy sample has `utilization_gpu` ≥ 50;
- `throttle_pct` is the share of busy samples with software or hardware thermal slowdown;
- the clock is the median busy SM clock.

The audit re-implements them and evaluates each training run's own `gpu_log.csv` up to
`meta.json` `end_utc`. That is the end of training; the GPU eval stage that follows is outside
it. This window reproduces **every one of the 96 non-empty `results.csv` thermal cells
exactly**: 72 P2 finals and 24 P3 finals.

| Phase | Training runs with a busy sample | throttle_pct min / median / max | Median SM clock, min / median (MHz) | results.csv finals: throttle min / median; clock min / median |
|---|---|---|---|---|
| P1 | 41 of 59 (see below) | 0.0 / 60.0 / 100.0 % | 712 / 1241 | — |
| P2 | 108 of 108 | 0.0 / 88.8 / 100.0 % | 1016 / 1250 | 50.0 / 90.9 %; 1016 / 1237 |
| P3 | 36 of 36 | 0.0 / 76.1 / 98.0 % | 1054 / 1226 | 55.6 / 76.1 %; 1170 / 1226 |
| P4 (pinned) | 2 of 2 | 83.4 / 88.9 / 94.3 % | 1192 / 1211 | — |

The 18 P1 runs without a busy sample are shape passes of 6–15 s of wall time. The sidecar samples every
10 s, and their few samples are idle or below 50 %.

The 36 Arm R runs have empty thermal cells in `results.csv` by design, because they are not
trained. The weekly blocks say the same: "CUDA-trained runs with empty thermal cells: 0".

**The weekly thermal blocks** (from `results/gpu_log_all.csv`):

| Block | Ledger | Audit |
|---|---|---|
| Entry 15, window ending 2026-11-21T14:51Z | 4445 busy, 692.6667 min throttled, derate 0.9574 | reproduced with the 14:51 minute included: 4445, 692.6667, 0.9574. With it excluded: 4443, 692.6667, 0.9574 |
| Entry 16, window ending 2026-11-21T21:54Z | 6249 busy, 946.5000 min, derate 0.9697 | reproduced exactly: 6249, 946.5, 0.9697 |

### Throughput, per phase

The queue's verdict compares each grid train run's mean img/s with G3's reference
(`throughput_ref.csv`). The row is blocked if the ratio is below 0.75 (05:1157). P1 runs are
not guarded (C G-13).

Each verdict line of the queue console was counted once: the main console holds every session.
Each was cross-checked against the queue's own `throughput` note event, which agrees to 12
digits.

| Phase | Checks | Min | Median | Max | < 0.75 | Halts | `throughput_alert` events (in scope) | Ledger |
|---|---|---|---|---|---|---|---|---|
| P1 | 0 (unguarded) | — | — | — | — | — | 0 | — |
| P2 | 108 | 0.979 | **1.233** | 1.810 | 0 | 0 | 0 | Entry 15: 108, 0.979–1.810, median **1.231** |
| P3 | 36 | 0.903 | 0.996 | 1.040 | 0 | 0 | 0 | Entry 16: 36, 0.903–1.040, median 0.996 ✓ |
| P4 (pinned) | 2 | 0.871 | 0.952 | 1.033 | 0 | 0 | 0 | not yet ledgered |

### Results: 101 of 103

The 103 items are:

- 96 `results.csv` thermal cells;
- 4 phases of throughput verdicts;
- 2 weekly blocks;
- Entry 8's P1 thermal sentence.

**Exceptions:**

1. **The P2 throughput median.**
   - Entry 15 item 5 says "median 1.231". The median of the 108 ratios is 1.2331.
   - 1.231 is the lower median (`statistics.median_low` = 1.23096), equal to the median of the
     first 107 checks.
   - The count, the minimum, the maximum and the verdict ("none below 0.75, no halt") all
     match.
   - Correct the figure in the next ledger entry; nothing downstream depends on it.
2. **Entry 8's whole-of-P1 thermal sentence.**
   - **What Entry 8 says:** software thermal slowdown in 1,821 of 2,177 samples, maximum 82 °C.
   - **What the aggregate log gives.** Over the P1 queue window (2026-11-19T21:02:27Z to
     2026-11-20T04:24:11Z), `results/gpu_log_all.csv` has 2,556 samples:
     - 2,417 (94.6 %) in software slowdown;
     - 0 in hardware slowdown;
     - 0 off AC;
     - a maximum of **84 °C**.
   - **Where the 83–84 °C samples are:** all 19 are in `p1-sc35-b1-sup-s0`'s attempt 1,
     2026-11-20 02:55–03:03Z. That attempt ended at 03:03:11Z in the OOM kill Entry 8
     describes.
   - Entry 8 cites `results/p1/gpu_log.csv`, outside this audit's read set, so the difference is
     unexplained here. The qualitative claims hold: sustained software slowdown, no hardware
     slowdown, AC online throughout.
   - The appendix should quote the aggregate-log figures, or the controller should reconcile
     the two files.

---

## Outside the scope, but relevant now

**The running P4 row is far below its reference.** `p4-sc35-b2-jepa-s0-lrA` is running and so
was not audited.

- **The alert.** It logged a `throughput_alert` at epoch 8 (2026-11-30T09:37:17Z): ratio 0.235
  over a 1,919 s window, against the reference 1,495 img/s. Its status reads about 368 img/s
  (≈ 0.25) at epoch 17.
- **What happens at its exit.** Unless its run mean recovers, the queue's 75 % rule will block
  the row with cause `throughput` and halt P4.
- **Two facts for whoever reads that halt:**
  - The reference for `sc35, b2, jepa` comes from a P1 **shape** row (`n_epochs` 1, source
    `shape`), not from a full epoch.
  - This run's busy GPU samples show 99–100 % utilisation at about 1,540 MHz but only about
    19.6 W, with the software power-cap reason (0x04) active in all 395 of them. The P4 b1
    rows averaged 27–31 W.

**For Entry 17.** The P4 outage is recorded as an `ac_lost` event at 2026-11-22T00:35:46Z in
`p4-sc35-b1-jepa-s0-lrB`, followed by a relaunch on 2026-11-30 at 08:39:46Z. The run resumed
cleanly (check 2), and its interrupted attempt is charged to `reserve/tuning` as `interrupted`
(1160.9 s).

## Limitations

- **The replay rests on recorded `val_metric`s.** It proves that the recorded stops follow the
  rule applied to the recorded values. It cannot show that those values are what a
  re-validation would compute. That is the smoke's bitwise resume test's job (Entries 7, 14
  and 15).
- **Arm S's compute-cap clause uses the recorded `gpu_s_cum`**, which is a machine measurement.
  The audit checks that the rule was applied to it, not that the timer is right.
- **The resume corroboration** (charged CUDA-s against the re-logged GPU-s) is approximate by
  construction, so it is reported, not scored.
- **Thermal and throughput for P1 and P4** have no ledger figure to match, apart from Entry 8's
  sentence (exception 2). The P4 figures cover two rows.
- **`results/p1/gpu_log.csv` was not read** (outside the read set), so exception 2 is left
  unexplained.

## Reproduce

From the main checkout, with the GPU hidden, niced, as one process:

```sh
cd /home/mamut/all/programming/JEPA-RESEARCH
CUDA_VISIBLE_DEVICES= nice -n 10 uv run --frozen --offline --no-sync python -I -B \
  .claude/worktrees/paper-drafts/docs/audits/scripts/engineering_audit_2026_11_30.py \
  --json /path/outside/repo/audit.json --tmp /path/outside/repo
# the mutation test of check 1:
CUDA_VISIBLE_DEVICES= nice -n 10 uv run --frozen --offline --no-sync python -I -B \
  .claude/worktrees/paper-drafts/docs/audits/scripts/engineering_audit_2026_11_30.py --mutation-test
```

- **Output.** JSON on stdout, and with `--json` also written to a file. Each check carries
  `checked`, `passed`, `exceptions` and its detail tables.
- **Run on 2026-11-30.** Exit 0; two runs gave byte-identical output.
- **What it reads.** The only package import is `jepa_mu.runner.budget`. Its `spent_h` reads
  filtered copies of `budget.csv`, so the live ledger's lock is never taken.
