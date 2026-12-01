# P5 launch-readiness memo (Task C4, 2026-11-30)

**Question.** Once P4 ends, the controller plans to:

1. merge `fix/det-capture` (195104c), `paper/figures` (3e75bfc), `fix/analysis-prereg` (456537e) and `paper/drafts-r2` (22d70de) into `main`, in that order;
2. run `make check`;
3. run the P5 smoke;
4. launch P5.

What could block or invalidate that sequence?

**Answer, in one paragraph.** As planned, the sequence stops twice. Step 1 hits a merge conflict at the fourth merge, and step 2 fails on the linter before any test runs. Both fixes are small and docs-only or config-only. Two more things must happen before step 4, or P5's evidence is at risk:

- a power guard for P5 must be in place, because the runner detects neither the firmware power clamp nor a mid-run loss of mains power;
- the gate-day scoop sweep must run if the P4 gate falls on a UTC date after 2026-11-30.

Nothing in the prereg certification, the frozen P5 configs or the preflight's commit checks blocks P5. The new code commit is allowed, but only on the strength of the Entry 16 ruling, so Entry 17 has to ledger it.

**Counts: 4 BLOCKER, 10 RISK, 12 OK.**

**How this was checked.** I worked read-only on the main checkout.

- I cloned the repository into a scratch directory: `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/c4/sim`.
- I replayed the four merges there, in order. The union-resolved result is scratch commit `9c53333`.
- I ran `sha256sum -c` on the merged tree.
- I ran the venv's `ruff` binary (with `--no-cache`) on the scratch trees.
- Everything else comes from reading code, configs, the ledger and the logs.

No pytest, no `mu.verify`, no GPU and no `nvidia-smi` were run. §7 lists what I did not verify, and §8 lists the process disclosures.

---

## Words used below (explained once)

| Term | Meaning here |
|---|---|
| **HEAD** | The commit the main checkout is on now (5b64eab). The P4 queue refuses to launch its next row if HEAD moves (`runner/queue.py:1997-1998`). |
| **Merge commit** | A commit with two parents that joins a branch into `main`. It keeps the branch's own commit IDs, which GitHub's push receipts name. |
| **Preflight, PF01–PF11** | The checks `runner/preflight.py` runs before every launch, in the queue process and again in the child. *Integrity* failures (PF01–PF07b, PF11) block the row and stop the queue. *Transient* ones (PF08 disk, PF09 mains power, PF10 GPU busy) make the queue re-check every 300 s (`runner/queue.py:50-53, 251`). |
| **Manifest** | A `sha256sum` file that pins files' bytes. `prereg/MANIFEST-v1.1.sha256` certifies the frozen μ pipeline and the G3 grid. `configs/runs/MANIFEST-p5.sha256` pins the P5 run configs. |
| **`make check`** | `uv run --frozen ruff check . && uv run --frozen ruff format --check . && uv run --frozen pytest -q` (`Makefile:3-4`). `ruff` is the linter and formatter. Because of the `&&`, a ruff failure stops the chain before pytest runs. |
| **Smoke** | `tools/smoke.py --phase p5`: every P5 model *shape* trains a few steps, is killed, resumes, and gets one probe fit. It must pass "on the exact commit that will run it" (06:739-741). |
| **SDPA bitwise check** | New in `fix/det-capture` (`runner/sdpa_check.py`). It repeats each attention shape's forward and backward 10 times on CUDA and hashes every output. If the hashes are identical, the "Flash Attention defaults to a non-deterministic algorithm" warning did no harm at that shape. |
| **Arm P / Arm S** | Arm P is JEPA pretraining. Arm S is supervised from scratch. |
| **GPU-s / cap_S** | GPU-s is GPU seconds, timed with CUDA events. **cap_S**, Arm S's compute cap, is Arm P's measured `primary_gpu_s` (`runner/sweep.py:666-692`, RD-C3). Arm S sweep points get cap_S/4 (`sweep.py:735-741`). A slowed GPU inflates Arm P's GPU-s and shrinks Arm S's epochs per GPU-s, so both sides of the compute matching depend on a GPU running at its normal power. |
| **EC clamp** | The laptop firmware (the EC, its embedded controller) cuts the GPU's enforced power limit from 35 W to 20 W when Dell's CPU sensor nears about 90 °C. The GPU drops to performance state P5 with memory at 810 MHz, and training runs about 4× slower. |
| **Sidecar** | `monitor/gpu_log.py`. An `nvidia-smi` loop that runs beside each run, writes a 10 s sample to `gpu_log.csv` and `results/gpu_log_all.csv`, and writes `ac_lost`/`ac_restored` events. |
| **Throttle-reason bitmask** | NVML's `clocks_event_reasons.active`, logged as `event_reasons_active`. `0x04` = SW power cap, `0x20` = SW thermal slowdown, `0x40` = HW thermal slowdown. NVML is the driver library `nvidia-smi` reads; querying it creates no CUDA context. |
| **Evidence fix vs §4.4 amendment** | An evidence fix changes what is *recorded or guarded*, not what any run computes, and is ledgered (the Entry 16 precedent). A §4.4 amendment is for a training-code bug: the affected runs are re-executed, and it needs a numbered prereg amendment. |

---

## 1. Recommendations (in the order the controller meets them)

Each item gives the action, the finding it closes, and the **cost if this recommendation is wrong**.

1. **Let P4 end cleanly, then commit its records before any merge.**
   - "Cleanly" means `runs/p4a.exit` reads 0 ("every row done") and no row is blocked after exit 0.
   - Commit the three modified `results/*.csv`, `configs/derived/p4-*`, `results/sweeps/sc35__*` and `results/scoop/2026-11-30/`. Leave the four `results/*.lock` files untracked. (R9, O8, O9)
   - *Cost if wrong:* committing the lock files only adds 4 empty files. Merging while a P4 row still has post-run actions means a later P4 queue restart runs them under the merged commit.
2. **At the gate, run the gate-day scoop sweep if the UTC date is no longer 2026-11-30.**
   - Run `tools/scoop_sweep.py`, then `tools/gate_block.py g4`.
   - Write a relevance read of any new hits. The user rules on both the 2026-11-30 sweep (gate page D22) and the gate-day sweep. (B1)
   - *Cost if wrong:* about 10 minutes of network and a triage, against a gate record missing 05 §5.5 item 6, or a scoop missed before 2–3 days of P5 compute.
3. **Write Entry 17 to cover the code change and the open rulings.**
   - (a) `fix/det-capture` is merged as the **evidence fix** Entry 16 ruled. Name the merge commit, the P5 start commit and 06 Flag 28's CPU before/after bitwise check. (R2)
   - (b) P4's smoke commit fa5182f differs from its queue commit 5b64eab, and that diff is `results/` only. (R3)
   - (c) The ADJ-1b ruling on where derived-file hashes live. (R6)
   - (d) The user's acceptance of the analysis rulings *before* `fix/analysis-prereg` merges. (R5)
   - *Cost if wrong:* a paragraph, against an auditor reading 05:419-423 and finding an unexplained new `code_commit`.
4. **Merge with `--no-ff` in the planned order, and resolve the one conflict by keeping both sides.**
   - At merge 4 (`paper/drafts-r2`), `docs/architecture/99-redteam-report.md` conflicts.
   - Keep `fix/det-capture`'s "### 10.6 During P4" block first, then `paper/drafts-r2`'s "## Adjudications 2026-11-30" section. (B2)
   - The scratch merge `9c53333` shows the resolved file, and no other path conflicts.
   - *Cost if wrong:* docs only, since a bad resolution drops one of two sections. No code or config path is involved.
5. **Before `make check`, commit one `pyproject.toml` change that adds `"docs/paper"` to `[tool.ruff] extend-exclude`.**
   - Do **not** run `ruff --fix` or `ruff format` on those files. `docs/paper/exploratory/e3/e3_redraw.py` has a recorded pre-run sha256 (`docs/paper/exploratory/e3/pre-run-record.txt`, `exploratory-plan.md:471-473`). (B3)
   - *Cost if wrong:* `docs/paper/latex/build.py` loses lint coverage. Fixing that file by hand is the alternative.
6. **Run `make check` niced, as the only heavy process, with the GPU idle and nothing writing to `results/`.**
   - A failure of the "test reads the live repository" kind gets a test-only fix, as X101 did, and then a re-run. (R1)
   - *Cost if wrong:* about 26 min per run (2454 tests at 772ddce took 25:46).
7. **Arm a power guard for P5 before the launch.** (B4)
   - Option (a), for P5: a P5 copy of `scratchpad/p4-guard.sh` with the `p5a`/`p5-` patterns, no 12-hour expiry, and an alert regex that cannot trip on normal console lines.
   - Option (b): the queue-side power pause of §4, merged before the smoke. It needs its own review and `make check` pass.
   - I recommend (a) for P5 and (b) before P6, unless the user wants the code now.
   - *Cost if wrong:* (a) needs a manual relaunch after each stop, so the GPU idles while nobody watches. (b) delays P5 by a review round. Neither option risks the evidence. No guard at all does.
8. **Before the smoke and again before the launch, confirm mains power is on and `enforced.power.limit` is 35 W.**
   - `make check` heats the CPU, and the CPU sensor triggers the clamp. (R7)
   - *Cost if wrong:* minutes of waiting, against P5's first rows being throughput-blocked or, worse, an inflated cap_S.
9. **Optional: run `tools/sdpa_bitwise.py --device cuda --phase p5 --i-confirm-gpu` once on the merged head, outside `runs/smoke/`, before the smoke.**
   - Disclose its seconds, as Entry 16 did for the 85 s run. (R4)
   - *Cost if wrong:* about 1.5 GPU-min, against a failed smoke that cannot be re-run at the same commit.
10. **Run the P5 smoke, then check `results/smoke/p5.json` by hand.**
    - It needs `pass: true`, `sdpa_bitwise.passed: true` and `commit` equal to HEAD. No code enforces this (06 Flag 22).
    - Expect **non-zero `attention_kernel` counts**. They are not a regression (Q3).
    - *Cost if wrong:* none.
11. **Launch P5 on the smoke's commit.**
    - Keep the smoke record uncommitted until P5 ends, as P2 did. Otherwise, ledger the `results/`-only diff. (R3)
    - *Cost if wrong:* one disclosure line.
12. **Install no system updates (driver, CUDA, kernel modules) until P6 ends.** (R8)
    - *Cost if wrong:* a PF11 stop, plus an Entry-13-style cohort entry.

```mermaid
flowchart TD
    A["P4 queue exits<br/>p4a.exit = 0"] --> B["Commit P4 records<br/>(not *.lock)"]
    B --> C{"Gate UTC date<br/>after 2026-11-30?"}
    C -- yes --> D["Gate-day scoop sweep<br/>+ G4 block + triage"]
    C -- no --> E
    D --> E["User rulings at the gate:<br/>scoop (2), analysis items, ADJ-1b"]
    E --> F["Entry 17 committed<br/>(evidence-fix line, smoke/queue commit note)"]
    F --> G["Merge 1-3 (--no-ff): clean"]
    G --> H["Merge 4: resolve 99-redteam<br/>by keeping both sections"]
    H --> I["Commit: ruff extend-exclude docs/paper"]
    I --> J["make check (niced, alone)"]
    J --> K{"AC on and<br/>limit = 35 W?"}
    K -- no --> K
    K -- yes --> L["P5 smoke at HEAD<br/>(first CUDA SDPA check)"]
    L --> M["Arm the P5 power guard"]
    M --> N["Launch P5 on the smoke commit"]
    accTitle: Corrected P4-to-P5 sequence
    accDescr: The planned four steps, with the added records commit, gate-day scoop sweep, ledger entry, conflict resolution, ruff exclusion, power check and power guard inserted where each must happen.
```

---

## 2. Findings at a glance

| ID | Severity | Finding |
|---|---|---|
| B1 | **BLOCKER** (if the gate is after 11-30 UTC) | The gate needs its own scoop sweep and a user ruling, and the plan has no step for it. |
| B2 | **BLOCKER** | Merge 4 (`paper/drafts-r2`) conflicts with `fix/det-capture` in `docs/architecture/99-redteam-report.md`. |
| B3 | **BLOCKER** | `make check` fails on the merged head: ruff check finds 68 errors and ruff format flags 9 files, all under `docs/paper/` from `paper/drafts-r2`. |
| B4 | **BLOCKER** | No power guard covers P5. The runner neither detects the EC clamp nor acts on a mid-run loss of mains power, and the external guard is P4-only with a 12 h lifetime. |
| R1 | RISK | The full suite has never run on the four-branch combination, and some tests read live repository state. |
| R2 | RISK | 05 §4.4's `code_commit` clause is unimplemented. P5's new commit is covered only by the Entry 16 ruling and must be ledgered. |
| R3 | RISK | "Smoke and queue on the same commit" is not enforced, and P4 already deviated (results-only diff). |
| R4 | RISK | The P5 smoke is the promoted SDPA check's first CUDA run, and a failed smoke cannot be re-run at the same commit. |
| R5 | RISK | Merging `fix/analysis-prereg` before the user accepts its gate-page items would pre-empt those rulings. |
| R6 | RISK | ADJ-1b (derived-file hashes are in `derived.csv`, while the prereg says the ledger) is still unruled. It should be settled before P5 writes about 90 new derived files. |
| R7 | RISK | Thermal state: `make check` heats the CPU right before the smoke and the launch. P5's GPU-s-capped rows begin early in its queue. |
| R8 | RISK | A rolling-release update before P5 would change the PF11 fingerprint. |
| R9 | RISK | P4 must be fully done before the merges. A P4 queue restarted later would treat the merged HEAD as its start commit. |
| R10 | RISK | Evidence gap: the sidecar's columns cannot show a clamp directly, and adding columns breaks the shared log's header check. |
| O1 | OK | The prereg certification is intact on the merged tree (PF03, PF04, PF04b, PF05 inputs). |
| O2 | OK | No check compares HEAD with a commit recorded in configs, derived files, manifests or earlier phases. |
| O3 | OK | P5's queue, its 135 configs and MANIFEST-p5 exist since G3 (c88f9a7). The merges leave them unchanged, and none needs regenerating. |
| O4 | OK | The environment fingerprint is unchanged by the merges, and the loaded driver equals the baseline. |
| O5 | OK | The determinism fix changes no P5 computation, and nothing at grid time reads the new events. |
| O6 | OK | Budget: 23.21 h charged, 67.14 h projected, under 240 h even at unscaled planning rates. |
| O7 | OK | Disk: the project uses 31 GB of its 60 GB cap (warn 50, halt 58), with 336 GB free on the filesystem. |
| O8 | OK | The `results/*.lock` files are empty flock targets. They are safe, and should be left alone and uncommitted. |
| O9 | OK | Main's uncommitted changes are P4's live records, and no merge touches those paths. |
| O10 | OK | P5's data and throughput references are present, and PF01's scope is clean right now. |
| O11 | OK | The analysis modules the merges change are not on P5's train, eval or queue path. |
| O12 | OK (note) | `make check` will likely rebuild the editable `jepa-mu` package (pyproject changed). PF06 and PF11 do not look at it. |

---

## 3. The findings in detail

### Q1 — Does a new code commit after P4 block or invalidate P5?

**O2 (OK). No preflight check compares HEAD with a commit recorded anywhere.**

- PF02 compares HEAD with `expected_commit` (`runner/preflight.py:282-291`). The queue sets that to *its own start commit*, read once at queue start:
  - `runner/queue.py:830-841` (`default_preflight`), `:2094` and `:2156`;
  - the child receives it through `JEPA_MU_QUEUE_COMMIT` (`queue.py:252, 897`).
- Between rows the queue halts if HEAD moved since *it* started (`queue.py:1813-1814, 1997-1998`).
- Nothing reads a commit from `configs/runs/*.yaml`. Those files carry `run.amendment: 1`, which is used only to gate ladder items (`runner/resolve.py:508-509, 563-598`).
- Nothing reads a commit from `configs/derived/*.json`, from `results/derived.csv` (columns `run_id, sha256, fields, written_by, written_utc, inputs_sha256`), from `results/sweeps/*.json` (they carry `inputs_sha256`) or from `results/smoke/p4.json`.
- The checkpoint identity explicitly lets `code_commit` differ on resume (`train/checkpoint.py:106-130`).
- `results_io` only checks the *format* of `code_commit` (`analysis/results_io.py:464-468`).
- Each phase already ran on a different commit: P2 on 8578bfd, P3 on 75e3b2e, P4 on 5b64eab (`results/budget.csv` column `code_commit`).

**O1 (OK). The merged diff touches no file that the prereg manifest certifies.** These were run on the scratch merge `9c53333`:

- `sha256sum -c prereg/MANIFEST-v1.1.sha256` (138 files) and `-c prereg/MANIFEST-v1.sha256` (124 files) both pass.
- sha256 of `MANIFEST-v1.1.sha256` = `cec9087c…` and of `prereg/preregistration.md` = `b946e3a8…`. Both equal the values in tag `prereg-v1.1`'s message, so PF04 and PF04b are unaffected.
- `prereg-v1` is still an ancestor of HEAD and peels to `8051120…` (PF03, `preflight.py:94`).
- `git diff 5b64eab 9c53333` touches nothing under `src/jepa_mu/{mu,data,models,utils}/`, `configs/`, `data/`, `prereg/`, `results/` or `uv.lock`.
- So the μ import closure that `mu.verify --hash-only` walks (PF05) is byte-identical. It cannot gain an UNLISTED file. This is inferred from unchanged bytes; I did not run verify.
- `configs/runs/MANIFEST-p2..p6.sha256` all pass `sha256sum -c` (PF07).

**Branch diffs** (`git diff --stat 5b64eab <branch>`):

| Branch | Code / config files it changes | Docs / other |
|---|---|---|
| `fix/det-capture` 195104c | `src/jepa_mu/runner/sdpa_check.py` (new, 858 lines), `runner/smoke.py` (+412/−), `train/loop.py` (+34), `runner/queue.py` (one docstring line), `tools/smoke.py`, `tools/sdpa_bitwise.py` (new), `pyproject.toml` (ruff exclude `results/determinism`), and 4 test files | `docs/architecture/06-engineering.md`, `99-redteam-report.md` |
| `paper/figures` 3e75bfc | `src/jepa_mu/analysis/figures.py` (new), `tools/figures.py` (new), 2 test files | `docs/paper/figures.md` |
| `fix/analysis-prereg` 456537e (includes paper/figures) | `analysis/{confirm,scorecard,secondary}.py` and figures, plus tests | `docs/architecture/04-evaluation.md`, `05-experiments.md` |
| `paper/drafts-r2` 22d70de | none in `src/`, `configs/` or `tests/`. It adds Python scripts under `docs/paper/` and `docs/audits/scripts/` | 98 files in `docs/paper/`, `docs/audits/`, `docs/00-PROJECT.md`, `docs/architecture/{03,07,99}` |

The two-dot diff for `fix/det-capture` also lists `results/budget.csv`, `results/gpu_log_all.csv` and `results/smoke/p4.json` as deletions. That is an artifact: the branch starts at fa5182f, before 5b64eab. A real merge keeps them, and on the scratch merge `results/`, `configs/`, `prereg/` and `data/` are identical to 5b64eab.

**R2 (RISK). 05 §4.4's `code_commit` clause is protocol text with no code behind it.**

- 05:419-423 and prereg:2093-2097 (A08) say a mid-grid training-code bug fix is filed as an amendment, and that "the preflight accepts a new `code_commit` only for a run config that carries the amendment number."
- No preflight check implements that (see O2). So nothing *mechanically* blocks P5.
- *Protocol-wise*, the clause covers training-code bug fixes whose affected runs are re-executed. The user ruled `fix/det-capture` to be "an evidence fix, not a §4.4 amendment: no run's computation changes, and a CPU before/after bitwise check is part of the fix", "merged after P4 and before the P5 smoke" (gate-ledger.md:1535-1542).
- 06 Flag 28 on the branch (06-engineering.md:1971-1983 there) records that check. Every tensor of `init.pt`, `primary.pt` and `ckpt/{best,last,prev}.pt` of `p1-forda-b1-jepa-s0` was bitwise identical before and after the fix. The only differences were `gpu_s` and `identity/code_commit`.
- The other three branches change analysis code and docs, which P5's runs never import (O11). They are not training code.
- **Action:** Entry 17 must say this, naming the merge commit and P5's start commit.
- *Cost if wrong:* a reader of 05:419-423 sees a new `code_commit` with no amendment and no ledger line. That costs credibility, not results.

### Q2 — P5's queue and configs

**O3 (OK).**

- `configs/queues/p5a.csv` (162 rows), 135 `configs/runs/p5-*.yaml` (adult, helena and jannis × b1, b2, b3) and `configs/runs/MANIFEST-p5.sha256` exist.
- All three were generated in commit **c88f9a7** (2026-11-20, "g3: grid frozen at L0-A …"). Both `p5a.csv` and `MANIFEST-p5.sha256` are certified by `MANIFEST-v1.1` under tag `prereg-v1.1` (on 245cfd7).
- **No `configs/derived/p5-*` exist yet, by design.** P5's own `lrsel` and `cap` rows write them mid-phase (`runner/sweep.py`). PF07b checks each one against its `results/derived.csv` row (`preflight.py` docstring lines 35-41). The smoke is exempt (R-T21b).
- The merges touch no file under `configs/` and none of the generator code (`runner/{genset,resolve,plan,grid}.py`). So nothing needs regenerating, and MANIFEST-p5 still verifies on the merged tree.
- **Nothing records or verifies a generating commit.**
  - Configs carry `run.amendment`.
  - The manifests pin bytes.
  - `derived.csv` records `written_by` (the lrsel row id) and an `inputs_sha256`, never a commit.
  - Only `budget.csv` and `meta.json` record a commit per attempt, and nothing compares those.

### Q3 — The determinism fix at P5 runtime

**O5 (OK). It changes what is recorded, not what is computed.**

- `train/loop.py` on the branch (lines 205-228, 364-386) adds the three attention-kernel message patterns. It routes them to `determinism_warning` events with `warning_kind: attention_kernel`, where before they went to `child.log`.
- It sets no torch flag and picks no SDPA backend.
- torch emits the message once per process (`TORCH_WARN_ONCE`), so the `"always"` filter adds no per-step cost.
- At grid time, nothing reads `determinism_warning` events. A search of `src/` and `tools/` on the merged tree finds readers only in `runner/smoke.py` and `tools/smoke.py`. `eval.stage.DeterminismFailure` is about pooled-feature hashes, not warnings.
- So the fix cannot block or alter a P5 row. In P5's records, the attention message moves from `child.log` to `events.jsonl`. 99 ADJ-5 on `paper/drafts-r2` asks for a 06 §6.2 sentence saying so after the merge.

**The P5 smoke must run after the merge.** Four sources require it:

- the Entry 16 ruling ("merged after P4 and before the P5 smoke");
- 06:734, smoke "after any change to `train/`";
- 06:739-741, "the exact commit that will run it";
- 99 §10.6 on the branch: "The P5 smoke is the new step's first CUDA run."

**The smoke's expectations change** (`runner/smoke.py` docstring on the branch):

1. **A new pass condition:** `sdpa_bitwise.passed`. It needs exit 0, at least one shape, an empty `not_ok`, device `cuda`, phase p5 alone, ≥ 10 repeats, no batch override and every shape at its real batch. The 2026-11-21 CUDA run found all 34 grid attention shapes, P5's included, bitwise identical (gate-ledger.md Entry 16), so **expect a pass**.
2. **Non-zero `attention_kernel` counts** in the shapes with attention: Arm P on b1, b2 and b3, and Arm S on b1. P2–P4 reported "0 determinism warnings" because the capture was blind, not because nothing warned. Any `other` message still fails a shape.
3. **New record keys:** `determinism_warnings.{attention_kernel, other}`, `determinism_gpu.determinism_warning_kinds` and `sdpa_bitwise`. `tools/gate_block.py` reads only `results/smoke/{phase}.json`'s pass state (line 24), so it is unaffected.
4. **Extra cost:** at most about 1.5 GPU-min (≤ 0.025 GPU-h), charged to `reserve/phase-smoke` with `cuda_gpu_s` 0. The measured peak was 1.74 GiB (06 Flag 28, "Cost").

**R4 (RISK).**

- The package version of the check (`runner/sdpa_check.py`) has never run on CUDA. The 2026-11-21 run used the verbatim script in `results/determinism/2026-11-21-sdpa-cuda/`. A harness bug would fail the smoke.
- The smoke refuses an existing `runs/smoke/p5-<commit12>/…/sdpa-bitwise/`. So a retry needs a new commit, or the old directory moved aside. The P2 precedent was attempt 1 at 5fd93b2, then a fix, then attempt 2 at 8578bfd.
- Mitigation: recommendation 9.

### Q4 — Thermal and power

**What the sidecar logs.**

- It logs `temperature.gpu`, `utilization.gpu`, `power.draw`, `clocks.sm`, the raw `clocks_event_reasons.active` bitmask, the SW and HW *thermal* slowdown flags, `memory.used` and `ac_online` (`monitor/gpu_log.py:36-58`).
- It does not log `enforced.power.limit`, `pstate`, `clocks.mem` or the `sw_power_cap` flag.

**Does it detect the EC clamp? No.** The evidence, from `results/gpu_log_all.csv` (engineering columns only, about 8,400 samples; "busy" means utilization ≥ 50 %):

| Condition (busy samples) | Mask | Power draw | SM clock |
|---|---|---|---|
| Clamp, 2026-11-30 08:57–10:26Z, row `p4-sc35-b2-jepa-s0-lrA`, AC on | `0x24` = SW power cap + SW thermal | mean **19.7 W**, max 20.1 W (532 samples) | mean 1539 MHz |
| Normal P4 running, 2026-11-30, AC on | `0x20` (SW thermal only) | mean 27.8 W | mean 1025 MHz |
| Normal at the 35 W limit (e.g. 11-21) | `0x04` | mean 33.9 W (442 samples) | about 1315 MHz |
| On battery, 2026-11-30 10:4x and 11:5x | `0x24` | mean 28.9 W (90 samples) | about 1148 MHz |

- Samples at 10:00–10:25Z read `0x24` and 19.9 W, every one. At 10:32:44Z, after the relaunch, they read `0x04` at 34.97 W.
- The controller's `scratchpad/gpu-cooling.log` shows the cause directly: `P5, 810 MHz, 20.00 W limit` at 10:23:24Z. The limit returned to 35 W at 10:30:37Z (entry17-incident-draft.md:104).

Why the sidecar misses it:

- **The HW thermal flag was 0 in every sample.** The SW thermal flag is set in **92 %** of busy samples (7,102 of 7,746), so it is the normal state on this laptop.
- `throttle_pct` (`gpu_log.py:151-158`) counts SW *or* HW thermal, so it sits near 90 % on every run and cannot tell a clamp from normal running.
- `cooldown_requested` (`gpu_log.py:184-201`, `COOLDOWN_SPAN_S` = 600 at :62) fires only on ≥ 600 s of **HW** thermal slowdown. It has never fired and cannot fire for this clamp. The path that would carry it is `runner/run.py:1342-1348`, then `queue.py:1496-1502`, then a 900 s idle between runs (`queue.py:2000-2007`). It is inert, and it acts only between runs, never mid-run.
- **The SM clock goes *up* during the clamp.** The bottleneck is the 810 MHz memory clock, which the sidecar does not log.
- **The SW power cap bit alone is not a clamp signal either.** It is set at the normal 35 W limit too (40, 113, 464 and 11 busy samples on 11-19 to 11-22, at 33–35 W).
- The workable signature in the existing columns is **SW power cap bit set AND power ≤ 21 W, on AC, while busy**. That gives 533 samples on 11-30, and only isolated ones before (4 on 11-20, 7 on 11-21). E17's retrospective check used the same ≤ 21 W rule (incident draft line 173).

**Does it detect battery? It records it, but nothing acts on it.**

- The sidecar reads mains power on every sample (`gpu_log.py:121-135, 250`) and writes `ac_lost`/`ac_restored` events (`:258-263`).
- No code consumes those events. A search finds only the event-name list in `utils/log.py:49`.
- PF09 checks mains power only at launch (`preflight.py:499-513`).
- So row 6 trained on battery from 38 % down to 10 % (progress.md, 11:55:44Z).

**B4 (BLOCKER). P5 has no power guard.**

- `scratchpad/p4-guard.sh` hardcodes `configs/queues/p4a.csv` (line 17), `jepa_mu.runner.run p4-` (line 20), `runs/p4a-console.log` and `runs/p4a.exit` (lines 10, 35).
- It expires after 12 h (`43200`, line 11).
- It exits, without acting, on the first console line matching a broad regex that includes `warn` (line 36).
- P5 is 162 rows. Its GPU-s-sensitive rows are the 27 Arm P finals that feed cap_S (orders 27–53), the 18 Arm S sweep points capped at cap_S/4 (63–80), and the 45 Arm S finals capped at cap_S (90–134). See §6.
- On 2026-11-30 alone there was one clamp and two mains-power losses in about 4 h.
- The throughput backstop does not close the gap. A run with 10 % of its epochs at quarter speed averages about 0.77, which passes the 0.75 halt (`runner/throughput.py:101`; progress.md "CORRECTION"), while its GPU-s is inflated about 30 %.
- The battery is worn to 32 % of its design capacity and read 15 % at 12:3xZ. The user is sharing the charger between two laptops.
- **Action:** recommendation 7.

**R10 (RISK, evidence).** Adding `enforced.power.limit`, `pstate` or `clocks.mem` to the sidecar would make the clamp visible per run. But `GPU_COLUMNS` is also the header of the shared `results/gpu_log_all.csv`, and `CsvLog` raises on any header mismatch (`utils/log.py:303-306`). A column change therefore needs a new all-runs file, such as `gpu_log_all.v2.csv`, plus updates to its readers (`monitor/weekly.py`, `tools/gate_block.py`). Until then, the gate's retrospective cap_S check should use the "power cap bit + ≤ 21 W" rule above.

### Q5 — The gate-day scoop sweep

**B1 (BLOCKER, conditional on the date).** What the protocol requires:

- 05 §5.5 item 6 (05:1160-1161): "**Scoop watch:** weekly during P2–P6 (and at every gate): re-run the q1–q8 sweep; log 'clean' or escalate the scoop trigger."
- 05:84-85: the standing triggers "are evaluated at every gate."
- 05:934-938, the G4 rule: one relevance paragraph per hit, and "the **user** rules scoop or not." A ruled scoop is the fallback trigger.

How the tool and the precedent work:

- The tool writes one sweep per UTC date and refuses a second on the same date (`tools/scoop_sweep.py:9`).
- Entry 16 reused 2026-11-21's sweep only because the gate fell on that same date.
- If the P4 gate is on 2026-12-01 or later, a fresh gate sweep is required.

What is already in hand:

- The 2026-11-30 weekly sweep is **untracked** in main (`results/scoop/2026-11-30/`, 09:41 local).
- Its triage on `paper/drafts-r2` (`docs/audits/g4/2026-11-30-weekly-triage.md`) recommends "clean", with 0 of 35 new hits relevant and 2610.02344 still at v1.
- The user's ruling on it is pending (gate page D22).
- The gate page (D4) says only that the gate "may" run its own sweep. Under 05:1160, it must.

Two further notes:

- The next weekly sweep is due by 2026-12-07, which is likely inside P5. A sweep writes only to `results/`, so it does not move HEAD, and it can run during P5.
- The laptop clock is 347 s slow (progress.md). The sweep's "UTC date" comes from that clock, so avoid running it in the first 6 minutes after 00:00Z.

### Q6 — Everything else

**B2 (BLOCKER). The merge-4 conflict.**

- Replaying the four merges in order, merges 1–3 are clean (`8daee70`, `7ac1964` and `d7dbe9f` in the scratch clone).
- Merge 4 stops with `UU docs/architecture/99-redteam-report.md`.
- At line 2108 both branches append a section after "### 10.5":
  - `fix/det-capture` adds "### 10.6 During P4: the attention kernel's determinism warning" (29 lines);
  - `paper/drafts-r2` adds "## Adjudications 2026-11-30 (paper-drafts review)" (266 lines).
- They are independent appends, so the resolution is to keep both: §10.6 first, then the Adjudications section. I checked that this leaves no conflict markers.
- The other files in merge 4 merge automatically: `docs/00-PROJECT.md`, `03-data.md`, `07-mu-estimator.md`, and the `docs/paper/*` files.

**B3 (BLOCKER). `make check` fails at its first command.** Ruff results by tree:

| Tree | `ruff check` | `ruff format --check` |
|---|---|---|
| main 5b64eab | **fails**: 27 errors in `results/determinism/2026-11-21-sdpa-cuda/*.py` | **fails**: 2 files |
| after merges 1–3 (`d7dbe9f`) | **passes** (det-capture excludes `results/determinism`) | **passes** (264 files) |
| after merge 4 (`9c53333`) | **fails**: 68 errors | **fails**: 9 files |

- All 68 errors and 9 format hits are in files that `paper/drafts-r2` adds:
  - `docs/paper/latex/build.py` (30);
  - `docs/paper/exploratory/e3/e3_redraw.py` (19), `p0_e1_reach.py`, `w1/bench_masks.py`, `w1/summarize.py`;
  - `docs/paper/branch-map-v2-evidence/{abstract_words,check_markers,enumerate_map,p0_facts}.py`;
  - for formatting, also `docs/paper/drafts/results-template.md`. Ruff 0.17.4 formats the Python code block at its line 105.
- `e3_redraw.py`'s sha256 `90580ae07c3b…` is recorded as pre-run evidence, so it must be excluded, not fixed.
- Recommendation 5 adds `"docs/paper"` to `extend-exclude`. This matches how `docs/audits/scripts` and `results/determinism` are already handled.
- `pyproject.toml` is in PF01's scope, so this is a normal commit that must land before the smoke.

**R1 (RISK). The test suite on the merged head.** I ran no tests. What is known:

- `fix/det-capture`'s full suite at 772ddce gave 2454 passed and 1 failed. That failure was `test_smoke_start_is_exempt_from_pf07b`, which read the live `configs/derived/`. X101 (f10ffff) fixed it, test-only.
- The analysis branches ran only targeted suites (206, 60 and 107 tests).
- After P4's records commit, the live repository gains 9 `configs/derived/p4-*` files and sweep records. Another test of the same "reads live state" kind could fail. The fix pattern is test-only.
- `tests/runner/test_runner_sweep.py:586` snapshots the live `configs/derived/` and `results/` trees before and after a run. So nothing may write there during `make check`: no queue, no sidecar, no scoop sweep.
- A known CPU last-bit flake (`test_sup_resume_equivalence` under load, progress.md:361) means `make check` should run alone and niced.

**R3 (RISK). Smoke commit vs queue commit.**

- 06:739-741 says the smoke must pass "on the exact commit that will run it." 06 Flag 22 (06-engineering.md:881-886 on main) notes that no code reads `results/smoke/*.json`, so this is procedure only.
- P4's smoke ran at fa5182f and its queue at 5b64eab. The diff between them is 3 files under `results/`.
- For P5, choose one of two:
  - launch at the smoke commit, leaving `results/smoke/p5.json` uncommitted until P5 ends (the P2 precedent: progress.md:431, "no commit between smoke and launch");
  - or ledger the results-only diff.

**R5 (RISK). Analysis merges vs the user's rulings.**

- `fix/analysis-prereg` implements scoring changes: A3 makes H1 stricter, A4 reorders H2's exclusion, and A1/A2 add disclosure columns.
- The gate page lists these among the batchable items the user accepts at the gate (Q2 and D-items).
- Merging before that acceptance would make the code the decision. Merge after the ruling.
- None of this affects P5's runs (O11).

**R6 (RISK). ADJ-1b is unresolved.**

- prereg:2083-2089 (A05) says each derived file's sha256 "is recorded in the ledger when written," and the preflight checks it "against its ledger record."
- As built, PF07b checks against `results/derived.csv`.
- The adjudication, on `paper/drafts-r2`, escalates this to the user. The gate page proposes a `derived.csv` mirror line in Entry 17 (D17).
- P5 will write about 90 derived files: 27 Arm P finals, 18 Arm S sweep points and 45 Arm S finals. The ruling should precede P5, so P5 follows it from the first file.

**R7 (RISK). Thermal timing.**

- `make check` is about 26 minutes of CPU, and the EC's trigger is Dell's CPU sensor at about 90 °C.
- The smoke judges VRAM, finiteness and resume, not speed, so it tolerates a clamp. P5's rows do not.
- P5's queue order mirrors P4's: sweeps, lrsel, then the Arm P finals that feed cap_S, then cap, then the Arm S sweep points, which are already GPU-s-capped (incident draft line 154).
- So the guard and the 35 W check matter from order 27 on, the first Arm P final (§6).

**R8 (RISK). Environment drift.**

- PF11's fingerprint includes the driver (`runner/env.py:156-174`).
- Today the loaded driver (`/proc/driver/nvidia/version`), the installed packages (`xbps-query`: `nvidia-595.112.07_2`, `nvidia-dkms-595.112.07_2`) and `results/env_baseline.json` all agree: 595.112.07.
- An update plus a reboot before P5 would stop the queue at PF11 and need a cohort entry, as Entry 13 did.

**R9 (RISK). P4 must be fully done.**

- A P4 row blocked after its exit 0 is resumed by restarting the queue (`queue.py` docstring, "Resuming after a post-run halt").
- A P4 queue restarted after the merges would take the merged HEAD as its start commit (`queue.py:2094`). It would then run P4's remaining `RE_EVAL`, `COMMIT_STAGED` and `GC` steps under the merged code.
- The eval code is unchanged by the merges, so the numbers would be the same, but the commit stamps would mix.
- So merge only after `runs/p4a.exit` = 0 and every row is committed.

**O4 (OK). The environment fingerprint.**

- The fingerprint fields are torch, CUDA, cuDNN, GPU name, driver, the `uv.lock` sha256, the 6 checked package versions, Python and `CPU_PROBE_THREADS` (`runner/env.py:156-174`).
- The merges touch neither `uv.lock` nor `eval/protocol.py`, and none of these fields depends on `pyproject.toml`'s ruff section.
- This answers gate page D4's first controller check: no re-record is needed.

**O6 (OK). Budget.**

- `results/budget.csv` (557 rows, through P4 row 6) charges **23.213 h** of wall time, which is the charge basis, and 17.863 h of CUDA time:
  - P1 7.968 h, P2 5.935 h, P3 5.237 h, P4 so far 4.074 h.
  - The clamped row 3 cost 1.36 h against 0.39 h for its sibling, so about 1 h was lost.
- Entry 16's projection is **67.140 h** against the 240 h working cap and the 300 h budget (`research/constraints.md:30`, gloss at the end).
- Even at *unscaled* planning rates, Entry 16's remaining items (8.787 + 26.823 + 53.645 + 26.952 + 2.950 + 0.441 h) plus the spent hours come to about 139 h.
- The SDPA check adds ≤ 0.025 GPU-h per smoke.
- Budget cannot block P5.

**O7 (OK). Disk.**

- `data/` is 12 GB, `runs/` 19 GB and `results/` 3.5 MB, about 31 GB in all.
- The watchdog warns at 50 GB, halts at 58 GB, against the 60 GB cap (`monitor/disk.py:8-12`). The filesystem has 336 GB free.
- A P2-sized smoke (18 shapes; P5 also has 18) left about 4.9 GB of `.pt` files before pruning (progress.md, "p2 × 2 (9.73 GB)"). That is still under the warn line. Prune after the pass, per the standing rule.

**O8 (OK). The lock files.**

- `results/.lock`, `budget.csv.lock`, `cell_budgets.csv.lock` and `derived.csv.lock` are 0-byte `flock` targets.
- `LockedCsv` creates them on first use (`utils/store.py:48-60`), and `results.csv` uses `results/.lock` (`analysis/results_io.py:610`).
- They have been untracked since 19–21 Nov, through the P2 and P3 records commits. `git ls-files results` lists none.
- They sit outside PF01's scope (`preflight.py:90-92`), and nothing hashes them.
- They are safe to leave. Do not delete them while any writer could run, because the lock lives on the opened file. Do not `git add -A results/`.

**O9 (OK). Main's uncommitted changes.**

- `results/budget.csv`, `results/derived.csv` and `results/gpu_log_all.csv` are modified.
- 9 `configs/derived/p4-sc35-*-jepa-s*.json` files, 3 `results/sweeps/sc35__b*__jepa.json` files, `results/scoop/2026-11-30/` and the lock files are untracked.
- These are P4's live records. None of the four branches touches these paths (on the scratch merge, `results/` and `configs/` are identical to 5b64eab), so `git merge` will not refuse.
- Commit them first anyway (recommendation 1).

**O10 (OK). Data, throughput references and PF01.**

- `data/raw` and `data/processed` hold adult, helena and jannis.
- `results/throughput_ref.csv` has all 18 P5 (cell, arm) rows. Of those, 15 use 1-epoch "shape" references, as P2–P4 did, and those phases passed with ratios from 0.87 to 1.27.
- PF01's exact `git status` over the clean scope, run read-only with `GIT_OPTIONAL_LOCKS=0`, is empty on main right now.

**O11 (OK). P5's runtime path.**

- The P5 path (train, eval stage, queue, sweep) imports `analysis.{results_io, frozen, stats, p1, g3, g3_cost, scoop}`.
- `confirm`, `scorecard`, `secondary` and `figures`, the modules the analysis branches change, are not imported there.

**O12 (OK, note). `make check` and the venv.**

- The `Makefile` runs `uv run --frozen` without `--no-sync` or `--offline` (`Makefile:4`). So uv first syncs the venv.
- Because `pyproject.toml` changes, that probably rebuilds the editable `jepa-mu` package. hatchling 1.33.0 is in the uv cache.
- PF06 checks only numpy, scipy, threadpoolctl, pyyaml, torch and scikit-learn (`env.py:63`), and PF11 never reads `jepa-mu`. So this cannot trip a preflight.
- Run it with the network available, or with `UV_OFFLINE=1`.

---

## 4. Proposal: the runner pauses a run on a clamp or off mains power (no code here)

**Goal.** Do in code what `scratchpad/p4-guard.sh` does by hand:

- stop the trainer within about 20 s of a clamp or a mains-power loss;
- discard the GPU-s it measured since its last checkpoint;
- resume on its own once mains power is back and the limit is back to 35 W.

**Why stopping is enough to protect cap_S.**

- On resume the trainer restores `gpu_s` from the checkpoint (`train/loop.py:669`). It then retrains every epoch since that checkpoint at full power.
- The clamped GPU-s therefore never enters `primary_gpu_s`, which cap_S is built from (`sweep.py:666-692`), nor an Arm S run's GPU-s budget.
- What remains exposed: a checkpoint written inside the 2-sample detection window carries at most about 20 s of clamped time, and a partial clamp above the floor goes unseen.

**The smallest change, in four parts.**

1. **Read the power state without CUDA.** Add `power_state()` to `runner/env.py`. It returns `(ac_online, enforced_limit_w)` from `monitor.gpu_log.read_ac_online()` (`gpu_log.py:121-135`) and `env.nvidia_query(("enforced.power.limit",))` (`env.py:127-150`, NVML only, injectable runner). It creates no CUDA context, so PF10 is unaffected.
2. **Watch it in the queue's supervise loop.**
   - In `Queue.supervise` (`queue.py:1314-1331`), next to `watch_disk` (`:1294-1303`), call a new `watch_power(row, run_dir)` on each poll, at most every 10 s.
   - It trips on mains power off (1 sample, because a worn battery drains fast), or on `enforced_limit_w < POWER_FLOOR_W` (proposed 30 W, between the 35 W normal and the 20 W clamp) in **2 consecutive** samples.
   - On a trip it writes a `power_stop` event with the reason, the limit and the mains state. It then calls `kill_group(proc.pid, grace_s=self.term_grace_s, …)` exactly as `hang_kill` does (`:1305-1312`): SIGTERM, 30 s grace, SIGKILL.
   - The same goes into `watch_adopted` (`:1333-1362`) for an adopted child.
3. **Do not count the stop as an attempt.** `classify_exit` (`queue.py:467-492`) gains a `power` input and returns `("power", False)`, like `suspend`. Otherwise four clamps inside one 10-minute checkpoint interval would mark a run `failed` and block its cell's dependents. The external guard's stops count today as crashes (progress.md, guard ruling).
4. **Resume on its own.**
   - Add **PF12**: the enforced GPU power limit is at least `POWER_FLOOR_W`, using the same injectable `nvidia-smi` runner as PF10 (`preflight.py:516-528`).
   - Add it to `CHECKS` (`:559-573`) and to `TRANSIENT_PREFLIGHT` (`queue.py:251`) together with PF09.
   - The queue then re-checks every 300 s and relaunches by itself when mains power and 35 W are both back.
   - Optionally, require the limit to be at 35 W for N consecutive checks. The EC returned to 35 W only once the CPU sensor had cooled to 54 °C (incident draft line 104).

**Why this is in the queue, not the sidecar.** The sidecar is a passive logger whose CSV header is shared across all runs (R10), and it cannot kill its parent's process group cleanly. The queue already owns process groups, attempt accounting and the transient re-check loop.

**Protocol change or evidence fix? An evidence fix (an environment control), not a §4.4 amendment, but it needs the user's ruling and a ledger entry.**

- **It changes no run's computation.**
  - A stopped and resumed run reproduces the uninterrupted run's data stream, schedule and mask draws (prereg:2104-2106; 02 §8.4). The CPU resume-equivalence tests and the smoke's GPU resume test check this bitwise.
  - The queue already stops and resumes runs for suspends, hangs and reboots.
- **It restores the measurement the frozen rule presumes.**
  - cap_S matching (RD-C3; prereg §10.7's cap_S accounting) assumes GPU-s measured at the benchmarked power.
  - 05 §5.5 item 5 (05:1158-1159) already allows fixing "the environment (thermal, background load), never the protocol."
- **It is not a "training-code bug"** in the A08 sense (prereg:2093), and no completed run is affected.
- **Why the user must still rule.**
  - The queue's stop behaviour would change mid-grid. P2 and P3 ran with no guard, and their retrospective cap_S check was clean (progress.md, "Retrospective cap_S check"). P4's later rows ran under the external guard.
  - The Entry 16 precedent for X100 was the same shape: user ruling, ledgered evidence fix, paper disclosure.

**Tests it needs.** All on CPU, with injected stand-ins, in the style of the existing preflight and queue tests:

1. **supervise:**
   - mains power going 1 → 0 mid-run kills the group: a `power_stop` event is written, the cause is `power`, `counted=False`, and the no-progress streak is unchanged;
   - limits 35, 20, 35 do **not** trip (debounce);
   - limits 35, 20, 20 do trip;
   - an `NvidiaSmiError` does not kill the run and writes a `note` event (fail-open, stated and tested);
   - an adopted child is handled the same way.
2. **classify_exit:** `power` is never counted. Precedence between `suspend` and `power` is explicit, because a lid-close can produce both.
3. **finish and budget:** the killed attempt is charged with its wall time and goes to `reserve/lost` when there is no checkpoint progress. The history entry and the status state are `interrupted`.
4. **PF12:** 20 W gives one `PREFLIGHT-FAIL PF12` line, 35 W clears, a query error is reported. In the queue, PF12 together with PF09 is transient: re-checked every 300 s, then relaunched (copy the existing PF09-transient test).
5. **Integration:** a fake child that checkpoints, is power-stopped and is relaunched reaches `done`. Its `gpu_s` equals the restored checkpoint value plus the time after the resume. This exercises `loop.py:669` through the real resume path.
6. **No CUDA in the queue process:** the existing "imports stay light" pattern asserts that the power watch imports no torch.
7. **Then:** `make check` and the next phase smoke at the new commit, per 06:734-741.

**An even smaller, record-only alternative.**

- Add `enforced.power.limit`, `pstate` and `clocks.mem` to the sidecar, and a `power_clamped_s`/`on_battery_s` summary to `thermal_summary` (`run.py:912-918`).
- This pauses nothing. It only makes a clamp provable from each run's record.
- It still needs the new all-runs log file (R10).
- Worth doing together with the pause, not instead of it.

---

## 5. Answers to the gate page's two controller checks (D4)

1. *"Does the merged code change the environment fingerprint?"* **No** (O4).
2. *"Does 05 §4.4's `code_commit` clause block the P5 launch?"*
   - **Not mechanically.** No check implements it (O2).
   - **Protocol-wise**, it is satisfied for `fix/det-capture` by the Entry 16 ruling, provided Entry 17 ledgers the merge as that evidence fix (R2).
   - The appendix author's "probably concerns re-runs only" is right in substance. The clause sits in the mid-grid-bug-fix rule whose remedy is re-executing affected runs (05:419-423).

## 6. Where the evidence for P5's power exposure sits

`configs/queues/p5a.csv`, read by its `order` column:

| Orders | Rows | Kind | Power-sensitive? |
|---|---|---|---|
| 0–17 | 18 | Arm P LR-sweep points | no: epoch-bounded, so a clamp costs only time |
| 18–26 | 9 | `lrsel` (CPU) | no |
| **27–53** | **27** | **Arm P finals**, whose `primary_gpu_s` becomes cap_S | **yes** |
| 54–62 | 9 | `cap` (CPU) | no |
| **63–80** | **18** | **Arm S sweep points**, capped at cap_S/4 | **yes** |
| 81–89 | 9 | `lrsel` (CPU) | no |
| **90–134** | **45** | **Arm S finals**, capped at cap_S | **yes** |
| 135–161 | 27 | Arm R (eval-only) | no |

A guard must therefore be live **from order 27 at the latest**. From that row on, 90 of the remaining 135 rows are GPU-s-sensitive.

## 7. What I did not verify

- **No pytest, on any tree** (R1). Whether `make check`'s third command passes on the merged head is unknown.
- **No `mu.verify --hash-only` run.** PF05 is inferred from byte-identical closure files (O1).
- **No GPU work and no `nvidia-smi`.** Clamp facts come from the committed and live `gpu_log_all.csv` and the controller's `gpu-cooling.log`.
- That `uv run` rebuilds the editable package after a `pyproject.toml` change is from uv's documented cache-key behaviour, not observed (O12).

## 8. Process disclosures

- I ran the **system** `python3` once, by mistake, as a no-op (`python3 -c "print(1)" >/dev/null`, in front of a `jq` call). It read and wrote nothing.
- `ruff` was run as the venv's binary (`/home/mamut/all/programming/JEPA-RESEARCH/.venv/bin/ruff`, with `nice -n 19` and `--no-cache`) on the scratch clone and its worktrees only. Nothing was written to the main checkout.
- Every write was in the scratch clone, plus this memo. That covers 4 merge commits and 3 worktrees under `…/scratchpad/c4/`.
- While checking the fields of `results/sweeps/sc35__b1__jepa.json`, I saw P4 LR-sweep validation counts, which are LR-selection data. None is quoted here or used.
- I made no network calls.
