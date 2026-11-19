# Phase 2 review: what you decide before P1

**What this is.** Phase 2 built the training and evaluation stack and generated the P1 configs.
It ran on the CPU only and spent **0 GPU-h**. Nothing runs on the GPU until you have been
through this page. Each item states the question, the recommended answer and what each answer
costs. Where a recommendation is a ruling someone else made, it says whose. *Why this page
exists:* every ruling below was made while you were away, so none of them is your decision
yet. A pre-registered study only stays honest if the person who owns it sees each such choice
and its price before the data that could tempt a change exists.

## The short version

| When | Items | Your time | What it unblocks |
|---|---|---|---|
| **Before P1** | 1–3: confirm or reject readings of frozen text | ≈ 40 min of reading | an amendment-0 entry only if you reject one |
| **Before P1** | 4–7: lid, package holds, clock, how the queue starts | ≈ 10 min to decide, ≈ 5 min of root commands | the P1 baseline and the queue's launch command |
| **Before P1** | 8: TensorBoard is dropped | 2 min | nothing; it is already the default |
| **Before P1** | 9: read the kernel log for the one CPU divergence | ≈ 2 min, one root command | nothing, unless it shows a hardware error |
| Before P2, not P1 | 10: three evaluation rules to pre-declare | ≈ 15 min | the Phase-3 plan |
| Optional | 11: implementation-time rulings with a cost if wrong | ≈ 10 min skim | nothing unless you overturn one |
| Optional, before P1 if you want a safety net | 12: the micro-batch fallback is manual | ≈ 5 min to read | nothing; it says what an out-of-memory run would cost |
| After this page | the P1 smoke, then the P1 queue (list below) | smoke ≈ 0.5–2 GPU-h (estimate, unmeasured), charged to `reserve/phase-smoke`; P1 ≈ 15.6 GPU-h est. (5.2%); P1 + smoke ≈ 16–18 GPU-h ≈ 5.4–5.9% of 300 | G2 |

The default for items 1–3 is **confirm**. A rejection is not a problem: it becomes a dated
entry in `prereg/amendment-0-g1-confirmations.md` (tag `prereg-v1.0.1`) before any GPU run.
It is honest because no benefit data exists yet, so the only thing a rejection can be informed
by is P0's μ values (prereg §16.4 lead).

**After this page, in order** (`docs/00-PROJECT.md` §3 has the same list). Run every command
from the repository root. The prefix `uv run --frozen --offline --no-sync python -I` is the one
the queue uses for its own children: `--no-sync` stops uv from "repairing" the venv, so nothing
can quietly fix what the preflight is about to check.

1. **Amendment-0, only if you rejected something in items 1–3.** It is written with you and
   tagged `prereg-v1.0.1`, before any GPU run.
2. **The package hold and the clock, if you chose them (items 5 and 6):**
   `sudo xbps-pkgdb -m hold nvidia linux6.18 linux`, and chronyd allowed to settle. Both come
   before the baseline, because the baseline records the driver and kernel.
3. **Record the environment baseline:**
   `uv run --frozen --offline --no-sync python -I tools/env_baseline.py --record`.
   It writes `results/env_baseline.json`, which the preflight (PF11) compares against at every
   launch. Until it exists, every GPU launch is refused, the smoke included.
4. **The P1 smoke, the first time the code touches the GPU.** First note the GPU's idle
   temperature (you need it for step 5): `nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader`.
   Then:
   `uv run --frozen --offline --no-sync python -I tools/smoke.py --phase p1 --device cuda --i-confirm-gpu`.
   - *Prerequisites, which the real preflight checks:* the laptop is on AC power (PF09);
     nothing else is using the GPU (PF10); and there are no modified, untracked or ignored
     files in `src/`, `tools/`, `tests/`, `prereg/`, `configs/` (whose `configs/runs/` is
     hash-checked instead, PF07), `pyproject.toml`, `uv.lock`, `.python-version` or
     `Makefile` (PF01). If one fails, the smoke prints the `PREFLIGHT-FAIL` line that names the
     check, creates nothing, and exits 3.
   - *Its exit status:* 0 passed; 1 ran and failed (`results/smoke/p1.json` names every failed
     shape); 2 a usage error or a refusal before anything was launched (for example, an
     existing run directory, see the re-run note below); 3 the preflight refused; 4 the
     preflight crashed or timed out instead of answering (nothing created; read the printed
     traceback, the baseline advice does not apply).
   - *What it does:* for each of P1's 50 model shapes it runs about 50 training steps through
     the real run entry point and the real preflight, kills the run as soon as its first
     checkpoint exists, and checks that the restart resumes and finishes with finite numbers
     and peak memory within 3.3 GiB. Then one short process fits one probe per shape, and
     the GPU version of the bitwise resume test runs. The result is `results/smoke/p1.json`;
     its time is charged to `reserve/phase-smoke`. The why of each piece is in
     `docs/architecture/06-engineering.md` §7.2.
   - *How long:* **≈ 0.5–2 GPU-h** (estimate, unmeasured: 50 shapes × ~50 steps + a resume
     replay + per-child start-up, then the probes and the GPU determinism test), charged to
     `reserve/phase-smoke`. P1 + smoke ≈ 16–18 GPU-h ≈ 5.4–5.9% of the 300 GPU-h budget.
   - *Failures that would be findings, not bugs:* the runs allow an operation that has no
     deterministic CUDA kernel, with a warning (06 §6.2). The smoke counts those warnings for
     every shape (`determinism_warnings` in `results/smoke/p1.json`, with the messages), and
     **any warning on any shape fails the smoke**; the GPU determinism test can also fail for
     the same reason. Either way the message names the op, and it comes back to you as a
     question about the study, not as a smoke bug to patch: **accept the residue** with a
     dated ledger entry (that shape's resumes are then not bit-identical), or **replace the
     op**. *Why so strict:* the GPU bitwise test covers only two FordA Arm P configs, so for the
     other shapes these warnings are the only determinism evidence before real runs depend on
     resuming exactly. *Cost if too strict:* you rule once on a harmless warning.
   - *Same commit:* the smoke must pass on the commit that runs P1, so commit nothing between
     the smoke and the queue, or while the queue runs (it stops before its next launch when
     `HEAD` moves). A note in `results/` or `docs/` can be written and committed afterwards;
     those paths are outside the preflight's clean-tree check.
   - *Re-running after a failed smoke on the same commit:* move its run directories away
     first, `mv runs/smoke/p1-<commit12> runs/smoke/p1-<commit12>.failed-1` (any other place
     works too), because the smoke refuses to reuse an existing run directory: a leftover
     checkpoint would turn the kill-and-resume into a replay. The new run **overwrites**
     `results/smoke/p1.json`, so copy that file first if you want to keep the failed result.
5. **Let the GPU cool before the queue.** Start the queue only once
   `nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader` reads within 2 °C of the idle
   value from step 4 (≈ 15–30 min is a guess, not a measurement). *Why:* the queue's first row
   is the thermal re-bench, which must start on a cold GPU; a warm start makes its "cold"
   window warm, biasing D = late/cold toward "no throttling", and D sizes the tabular epoch
   caps. No code enforces this; it is on you.
6. **The P1 queue** (item 7 decides how it is started; item 4 decides `--lid`):
   `uv run --frozen --offline --no-sync python -I tools/runqueue.py --queue configs/queues/p1a.csv --lid inhibit`
   (while the first row runs, in a second terminal: `elogind-inhibit --list`, item 4's check
   that the lid inhibitor was granted).
   Watch it with `uv run --frozen --offline --no-sync python -I tools/status.py --queue configs/queues/p1a.csv`.

P1 is ≈ **15.6 GPU-h** estimated (the ~10.4 GPU-h of timing runs, smoke pair and re-bench plus
the ≈ 5.2 GPU-h timing pass), which is 5.2% of the 300 GPU-h budget; with the smoke, P1 + smoke
≈ 16–18 GPU-h ≈ 5.4–5.9%. Peak VRAM is projected at ≤ 1.82 GiB of the 3.3 GiB usable. These
are estimates, not measurements.

**What the CPU rehearsal showed** (Task 15b, on the CPU, in a scratch directory, nothing written
under `runs/` or `results/`). Four real P1 rows (the smoke pair, one timing run and one shape
run) went through the real queue, the real `runner.run` children and real data, with their
horizons cut to 2 epochs (the shape run to 5 steps). All 4 finished `done`. The queue process
(a scratch driver around the real queue code) was SIGKILLed mid-epoch and restarted, and the restarted queue **adopted** the child that was
still training instead of launching a second trainer. The smoke run's mediator snapshots
landed on exactly the planned steps. The G2 verdict code ran end to end on the two real run
directories; its answer means nothing at 2 epochs, and it correctly said "not finished". The
budget ledger got one row per attempt, four in all, with the killed queue's attempt charged
once. *Not covered:* the preflight (bypassed, because PF11 cannot pass before you record the
baseline) and a kill of the *child* through the queue (the queue's tests cover it, and the
smoke kills and resumes one child per shape, outside the queue).

---

## 1. The G1 confirmations: prereg §16.4 items 1–18 (unchanged, still pending)

**Question.** Do you confirm the 18 readings, pins and rulings that were frozen at G1 without
your review? The full text is `prereg/preregistration.md` §16.4. Nothing in Phase 2 changed
any of them.

**Recommended answer: confirm all 18.** Each was written and visible in the repository before
the tag, and each is labelled with its kind. In plain words:

| # | What it decides | Kind |
|---|---|---|
| 1 | "Equivalent knobs on μ" means knobs on the training dynamics; only mask ratio and predictor scale move the count this study files (A57) | executor reading |
| 2 | The theory's init-time boundary is confirmed on tabular data only; for images it is null, so "the published boundary" is the tabular one plus the smoke pair (A58) | executor reading |
| 3 | Three budget clarifications: when a "10-minute" checkpoint happens, what evaluation row 13 costs, what the LR sweep costs (A60–A62a) | executor reading |
| 4 | "Fallback at any OOM: b128" is a micro-batch of 128 inside the batch of 256, with LR unchanged (A21) | executor reading |
| 5 | "≥ 60 h true reserve" is superseded by 240 h minus the all-in projection, ≈ 38 h (A63) | executor reading |
| 6 | The tabular time-cap divides by the projected epoch time; the retrieval audit runs on the primary checkpoint and reports MRR against a permutation null (R-b, A43) | executor reading |
| 7 | The H2 scope gloss: **moot**, it became your G1-checklist decision | nothing to decide |
| 8 | The degradation ladder's old "switch SC to the subsample" step is removed, and steps 2–3 are re-costed (A06) | executor pin |
| 9 | The 25 h sweep test is made once; every amendment needs your written approval; the VRAM envelope is measured peak memory ≤ 3.3 GiB (A04, A07, A12) | executor pin |
| 10 | A censored Arm S pilot counts at 100% of its cap; a refused amendment applies the next option; P1 is counted once in budget test (i); a swapped-in tabular alternate gets a timing pass (R-c, R-e, R-f, R-g) | executor reading |
| 11 | The evaluation spec's readings: H1's pass and fail clauses cannot both hold, the per-domain CIs, the `analysis_id` table, two corner cases, and the tag of a second amendment-0 | executor reading |
| 12 | If a tabular slot must be dropped, drop the most expensive one, ties by name order | executor pin |
| 13 | The other closure-register pins. **Read A15 here**: the plateau rule's exact warmup clause, "e ≥ W_ep + patience", which can move a stop epoch (and see item 2 below, R5) | executor pin |
| 14 | The outcome-blind trigger for excluding an H2 domain, and R-a: a domain with an undefined full-data Spearman is dropped for both μ and that control (it fires: control C4 is constant in audio) | controller ruling |
| 15 | A full-data undefined Spearman for H1 or H4 is "undefined", meeting neither clause; made after P0's outputs were read | controller ruling |
| 16 | The validation draws use d = the draw index 0…7, and `results/cells.csv` is sorted by `cell_id` (R-d) | controller ruling |
| 17 | P1's shape pass (40 short runs, ≈ 1.8 GPU-h) and the 8 Arm S plateau pilots (≈ 2.2 GPU-h), and A14's ≥ 40-minute late window for the re-bench | controller ruling |
| 18 | A66: two stale references in the gate ledger's header are corrected in Entry 6, not edited, because the ledger is append-only | controller ruling |

**Cost.** Confirming costs nothing. Rejecting one costs one amendment-0 entry and tag, written
with your approval, before the first GPU run. Items 14 and 15 are the ones whose rejection would
change how a verdict is read.

## 2. Three Phase-2 readings of frozen prereg text: R5, R6, R9

These are the plan's rulings marked "[R→user]": each reads a sentence of the frozen prereg
where the code had to pick one meaning.

**R5. When the plateau rule may first stop a run.** The rule waits until warmup is over
(prereg §10.7, A15). Warmup is W optimizer steps, and an epoch has `spe` steps, so W is not
always a whole number of epochs. *Reading:* W_ep = ceil(W / spe), the first epoch boundary at
or after warmup ends.
- *Recommended:* **confirm.** For the time-series, AudioMNIST, SpeechCommands and anchor caps it
  gives whole numbers (15, 5, 4 and 10 epochs), so nothing is rounded. Only a tabular time-cap above 60 epochs that is not
  a multiple of 20 has a fractional W_ep, for example cap 70 at 137 steps per epoch (480
  warmup steps = 3.5 epochs, read as 4).
- *Cost if rejected:* such a tabular run's stop epoch moves by at most 1; an amendment-0
  entry. Details: `docs/architecture/02-training.md` §1.6.

**R6. What "4 workers" means.** The prereg says "4 workers" (§10.7, A20) and that masks are
drawn in the main process. *Reading:* 4 persistent data-loader workers that only gather
pre-tokenized rows by index; the shuffle order and the masks stay in the main process.
- *Recommended:* **confirm.** A test shows that the batches are identical whatever the number
  of workers, so this is a speed choice, not a science choice.
- *Cost if rejected:* speed only, plus an amendment-0 entry. Details: 02 §1.3.

**R9. What a resume does to the logs.** The prereg says snapshots "are appended to the run's
log and never recomputed" (§10.5). A resumed run replays the epochs after its last checkpoint,
so their log lines would appear twice. *Reading:* on resume, `train_log.csv` and
`mediators.jsonl` are cut back to the checkpoint and then appended; `events.jsonl`, the
incident log, is never cut. "Never recomputed" is read as "never recomputed post hoc, from
saved weights". The replayed lines are the same computation, run again from the same state.
- *Recommended:* **confirm.** Without the cut, every resumed run would carry duplicate lines,
  and every reader would need a rule to pick one.
- *Cost if rejected:* a log-format amendment (keep everything and mark the replayed lines).
  Details: 02 §8.4 invariant 5.

## 3. Two measurement-only additions to P1: R16

You fixed P1's contents at closure question Q7. Phase 2 added two things.

1. **`p1-cifar100-b3-jepa-s0-shape`**, a shape run (≈ 2 min, an estimate) for the anchor's
   third backbone. *Why:* otherwise B3 is never timed before P6.
2. **An eval-timing pass on the two smoke runs' weights:** extract features for train and val,
   then run the 9 linear probe fits on CPU (train, scored on val), keeping only the seconds.
   *Why:* otherwise evaluation (row 13) enters the G3 budget at its planning value, unmeasured.

- *Recommended:* **keep both.** They change no protocol, produce no endpoint and read no test
  split.
- *Cost:* minutes of GPU. If you drop them, delete their queue rows
  (`p1-cifar100-b3-jepa-s0-shape`, and `p1-evaltiming`, the bench row right after the smoke
  pair that runs `tools/eval_timing.py` once both smoke runs are done); B3 and evaluation then
  enter G3 at planning values. Details: `docs/architecture/05-experiments.md` P1.

## 4. Lid close during runs (digest 06 D08)

**The fact.** On this laptop, closing the lid suspends it **even while the queue holds a sleep
inhibitor**, because elogind's default is `LidSwitchIgnoreInhibited=yes`. Only a
`handle-lid-switch` inhibitor stops it. So the queue refuses to start until you say which you
want: `tools/runqueue.py … --lid inhibit` or `--lid allow`.

- *Recommended:* **`--lid inhibit`.** The lid does nothing while the queue runs.
  - *Cost:* the laptop keeps running with the lid closed. Look at the temperatures in
    `gpu_log.csv` the first time you do this.
  - *Not yet verified:* that your session is allowed to take that inhibitor; polkit decides,
    and it was not tried because trying takes the lock. The first P1 action runs the queue
    once and checks `elogind-inhibit --list`. If it is refused, use `--lid allow` or keep
    the lid open.
- *Alternative:* `--lid allow`. Each lid close suspends the laptop; the run resumes after wake,
  and the suspend is never counted against its retries.
  - *Cost:* each close loses up to one checkpoint interval of work (about 10 minutes plus the
    rest of an epoch), charged to the budget as lost GPU time.

Either way, do not use `zzz` / `ZZZ` while the queue runs: they suspend past every inhibitor.
Details: `docs/architecture/06-engineering.md` §8.2.

## 5. Hold the driver and kernel during the grid (digest 06 D14)

**The fact.** Void is rolling-release: an `xbps-install -Su` can change the NVIDIA driver or
the kernel mid-grid. Both already changed on 2026-11-12, after the 2026-11-08 benchmark, and no
hold is set.

- *Recommended:* **hold them for P1–P6**, before the P1 baseline is recorded:
  `sudo xbps-pkgdb -m hold nvidia linux6.18 linux`. Undo it with `-m unhold`.
  - *Cost:* no driver or kernel updates, security fixes included, for the weeks of the run
    window.
- *Without a hold:* nothing silent can happen. A changed driver changes the environment
  fingerprint, and the preflight (PF11) then blocks the queue until a dated ledger entry
  records the new "cohort" and the baseline is re-recorded.
  - *Cost:* a mid-grid update splits the runs into two software environments, which the paper
    must disclose. That is the thing the hold avoids.

Details: 06 §8.2 and §1.3.

## 6. The clock (digest 06 K2)

**The fact.** No NTP daemon is installed (no chrony, ntpd or openntpd), and at G1 the clock was
measured ≈ 328 s behind GitHub's (gate-ledger Entry 6). Supervision does not care: heartbeats,
hang detection and suspend detection use clocks that a time correction cannot move. The UTC
timestamps in logs and the ledger, which are part of the evidence trail, do care.

- *Recommended:* **enable chronyd before P1**: install `chrony`, enable its runit service
  (root), let it settle, then record the P1 baseline.
  - *Cost:* ≈ 5 min, and a new system service, which your global rules say only you may start.
  - *Why:* every later timestamp is then true UTC, without a correction table.
- *Alternative:* **leave the clock alone and record the measured offset at each gate**, the way
  Entry 6 did against GitHub's server time.
  - *Cost:* ≈ 1 min per gate. Timestamps stay skewed, and the drift between two measurements is
    unknown.

## 7. How the queue starts

- *Recommended:* **start it by hand**, in a terminal or tmux:
  `uv run --frozen --offline --no-sync python -I tools/runqueue.py --queue configs/queues/p1a.csv --lid …`.
  - *Why:* all state lives in `status.json` files, so a restart after a reboot or a crash
    continues exactly where things stood.
  - *Cost:* if the laptop reboots at night, the GPU idles until you restart the queue.
- *Alternative:* **a runit service.** runit has no per-user service directory, so it needs root
  and a service directory under `/etc/sv`, with the `--lid` choice fixed inside it. It is also
  a background service, which your rules leave to you.
  - *Cost:* some root setup and a test (a rough guess: a quarter of an hour); in return it
    restarts the queue unattended.

Details: 06 §8.1.

## 8. TensorBoard is dropped (plan ruling R2)

**The fact.** TensorBoard is not in `uv.lock`, and since G1 the lock is one of the files the
freeze certifies. Adding a package would fail the launch preflight (PF05) until an amendment.
No analysis ever read TensorBoard, so the window onto running jobs is `tools/status.py`, a
one-line-per-run table read from `status.json` and `train_log.csv`. `research/constraints.md`
line 60 says tracking "stays local (CSV/JSON logs + TensorBoard); no hosted tracking services".

- *Recommended:* **confirm the drop**, reading line 60 as allowing TensorBoard, not requiring
  it; its binding part, "local, no hosted services", still holds.
  - *Cost:* no live loss curves. A curve can be drawn from the CSV logs at any time.
- *If you want TensorBoard:* an amendment that re-locks with `tensorboard` added, then a new P1
  baseline.
  - *Cost:* an amendment session (a rough guess: under an hour), and one more dependency to
    keep stable over the grid.

Details: 06 §1.2 and §4.

## 9. Read the kernel log for the one CPU divergence (≈ 2 min)

**The fact.** Once, during a full test run on 2026-11-19, two identical CPU training processes
produced results that differed in the last bit. The machine was heavily loaded, and `/tmp`,
which lives in RAM here, was 92 % full. It never happened again: 96 fresh processes and 20 of
20 repeats of the test were identical. The debugging found one way it can happen (when MKL, the
CPU maths library, fails to get a work buffer, it silently computes a matrix product with
different rounding), but not what triggered it. The other candidate is a transient hardware
fault under full load. Telling them apart needs the kernel log, which only root can read.

- *What to run:* `sudo dmesg -T | grep -iE "mce|edac|hardware error|out of memory|oom|allocation"`,
  and look at **2026-11-19 03:27–03:34 UTC**, which is **04:27–04:34** in local time (UTC+1;
  `dmesg -T` prints local time). Two caveats: `-T` times can drift after a suspend, so look a
  little around the window; and if the laptop has rebooted since, that log is gone and the
  check cannot tell you anything.
- *Recommended:*
  - **If it shows hardware errors** (`mce`, `edac`, `hardware error` lines in the window):
    **stop and investigate before P1.** A CPU or memory fault would threaten every run, not
    only bitwise equality.
  - **If it shows nothing, or only out-of-memory lines:** **proceed.** Out-of-memory lines
    would fit the mechanism found. Either way the bitwise resume test was kept exactly as it
    was, so a recurrence is caught again, and the P1 smoke checks the GPU's own determinism.
- *Cost:* ≈ 2 min. *What it means for the study:* GPU training uses a different library path
  (cuBLAS); the CPU parts of evaluation (the linear probes) share the CPU path, so a rerun of
  a probe fit could, rarely, differ in its last digits. That matters for "a rerun gives the
  same bytes", not for any conclusion. *Mitigation:* keep `/tmp` well below full during long
  CPU work.

Details: `docs/architecture/06-engineering.md` §7.1; the full debugging report is
`docs/superpowers/ledgers/2026-11-19-phase2-debug-determinism.md`.

## 10. Three evaluation rules to pre-declare before P2 (not needed for P1)

These come from the Phase-2 evaluation digest (`docs/superpowers/phase2-prep/digests/04-evaluation.md`
§4). Nothing in P1 reads them. G2 is already covered, because a smoke run that diverges does
not "finish 75 epochs", so G2 fails as frozen. They must be declared before P2's data exists,
which is why they are listed now.

- **G1: the retrieval audit misses an exactly collapsed encoder.** If every embedding is
  identical, ties are broken by index, so the permutation null equals the observed MRR, and
  "observed MRR **below** the null's 99.9th percentile" is false. The collapse is not flagged.
  This was verified on synthetic data.
  - *Recommended:* keep the frozen strict `<`, and report beside the flag an exploratory,
    labelled diagnostic, `null_degenerate = (null.max() == null.min())`.
  - *Cost:* none for any verdict, because the flag is interpretation-only and flagged cells
    stay in. Changing the comparator to `≤` would need amendment-0.
- **G6: a run that diverges before epoch 5.** It has no epoch-5 snapshot, so its realized
  unstable count is undefined.
  - *Recommended:* file NaN for the count, compute the slope over the finite distinct points if
    there are at least 2 (with the count logged), and pre-declare how a cell's 3-seed mean
    treats a NaN seed.
  - *Cost:* one paragraph now; without it, a post-hoc choice later.
- **G15: a cell with missing runs, outside H2.** H2 already says an incomplete cell is "not
  resolvable"; H1, H3, H4 and H5 say nothing.
  - *Recommended:* compute d from the available runs if there are at least 2 Arm P and 2 Arm S
    runs, and disclose it. Otherwise the cell is undefined and dropped from that domain's
    Spearman, also disclosed.
  - *Cost:* the same as G6.

## 11. Implementation-time rulings you may want to overturn

The controller made these while building Phase 2, and each was checked by that task's review.
They change no hypothesis, threshold or μ value. The line numbers refer to the Phase-2 ledger,
`.superpowers/sdd/2026-11-19-phase2-train-stack/progress.md`. That file is a local working file,
excluded from git, and append-only; the controller's closing step copies it to
`docs/superpowers/ledgers/2026-11-19-phase2-train-stack.md` (ledger :151), as Phase 1 did, so
these line numbers resolve in a clone.

| Ruling | Why | Cost if wrong | Ledger |
|---|---|---|---|
| The test suite hides the GPU (`CUDA_VISIBLE_DEVICES=""`), instead of patching a private torch check | a CPU `AdamW.step()` creates a CUDA context when a GPU is visible | none | :62 |
| Pinned memory only for a CUDA target | pinning creates a CUDA context, even in a CPU run | none | :60 |
| Loader workers use the default `fork` start | copy-on-write sharing of ≈ 348 MB of SC tokens across 4 workers | switch to `forkserver` later | :86 |
| A damaged `last.pt` is never rotated over `prev.pt`; the reader reports `loaded_from` | the review reproduced the loss of the only good copy | one key name | :79 |
| The preflight's hash check runs `--no-sync` and is evaluated last | a check must never repair what it checks | none | :89 |
| PF01 counts ignored files (except `__pycache__/`, `*.pyc`) and hidden index entries | an ignored `src/` file still runs | a launch refused for an ignored file | :89 |
| cuDNN's version is read from package metadata | asking torch creates a CUDA context in the queue process | one field's format | :74 |
| A `MANIFEST-p1` rewrite never re-hashes the other phase's configs | re-hashing would bless an edited file | none | :76 |
| The log row is written before the checkpoint, and the stop-time durations go in the `stop` event | a crash between them loses only the row, which the resume rewrites | a one-epoch shift in a timing, which a median ignores | :113, :118 |
| `mediators.jsonl` is never rewritten; a final or primary role on an existing step is an appended copy | append-only logs | none | :136 |
| G2 gates on exactly the frozen statistic; a slope point count ≠ 21 is a note, never a fail | the frozen text names no point condition | your ruling later, if a snapshot is missing | :114 |
| The queue holds signals (catches them and replays them) between a launch and its record; each run holds a lock file, taken first; the child records its own exit code | the review reproduced two trainers on one run directory; a blocked signal mask would have been inherited by the trainer, which would then ignore the queue's hang kill | see the next row | :122, :129, :141, :142 |
| Accepted race: if the queue is SIGKILLed between a launch and its record and you restart it within the child's 1–2 s startup, it can launch a second child. The lock still allows only one trainer, but if the first child wins, the queue writes `blocked` into that run's `status.json` while the child is alive, halts, and never charges that run's GPU time | it needs a SIGKILL plus a restart within seconds | a halted queue, a `status.json` to correct by hand, a missing budget row; if it ever matters, the fix is to adopt the lock's holder | :153, :214 |
| The re-bench is charged under the next free attempt number; a setup failure charges nothing | a fixed attempt number could drop a GPU-hour from the ledger | none | :65 |
| `max_resumes`: 1 for timing and shape runs, 3 for the smoke pair and pilots, 0 for the re-bench | a crash that recurs on a re-run makes a slot infeasible (A12); a re-bench cannot resume cold | a slot marked failed one retry early | :68, :123 |
| The slow two-process resume test stays in `make check` | it is the resume guarantee the project's rules require | ≈ 2 min per check | :133 |
| Parked for Phase 3: the LR sweep's "probe seed 0 only" needs an entry point `run_protocol` lacks | nothing in P1 sweeps | none for P1 | :71 |
| Arm S stops at its config's `max_epochs`; a config with a compute cap must set it to 3 × the P cap, or it is refused | the P1 pilots' ceiling is their P cap (prereg :2259), so the code cannot compute 3 × itself | Phase 3's config generator must write the value | :160 |
| A non-finite logit makes Arm S's validation accuracy NaN, so the run stops `diverged` | otherwise a broken network got a finite, meaningless accuracy | none | :164 |
| The run-wide peak VRAM is carried in the checkpoint | P1 picks each micro-batch from it; a restarted run under-reported it | one checkpoint key | :181 |
| Corrupt processed data stops the queue (exit 3) instead of being retried | it fails the same way on every retry | one fewer retry | :183 |
| A test-only preflight skip: CPU only, outside `runs/`, never passed by the queue, marked in the run's files | the end-to-end tests cannot pass the real preflight | none | :170, :180 |
| `--smoke-steps` cuts a run's horizon in memory, only under `runs/smoke/` | the smoke must pass the real preflight on the committed configs | one flag to remove | :176 |
| The smoke's GPU determinism test runs one trainer at a time, and its probes run in one short-lived child | four CUDA trainers would not fit in 4 GB; a CUDA context in the smoke process would make every later launch fail PF10 | a few more GPU minutes | :203 |
| The bitwise resume test is kept unchanged after the one CPU divergence (item 9) | loosening it would hide a recurrence | a rare CPU nondeterminism stays undiagnosed until it recurs | :195 |

Where each lives in the specs: `docs/architecture/02-training.md` Flags 15–20,
`05-experiments.md` Flags 18–21, `06-engineering.md` Flags 16–23, and the adjudications in
`99-redteam-report.md` §7.

## 12. The micro-batch fallback is manual (optional; ≈ 5 min to read)

**The fact.** All 51 P1 configs train with micro-batch 256, the whole batch in one pass. The
prereg's fallback for running out of GPU memory (A21) is gradient accumulation: the 256-sample
batch is split into micro-batches of 128 (or 64), the learning rate unchanged, and the
micro-batch is fixed per (cell, arm) at G3 from P1's measurements. Peak memory is projected at
≤ 1.82 GiB against the 3.3 GiB envelope, so an out-of-memory error is unlikely. But nothing
steps down automatically. A P1 row that runs out of memory exits 5, the queue retries it once
with the same config (`max_resumes` 1), and a second out-of-memory exit marks it `failed`.
Running it at 128 then takes about an hour of work, because nothing for it exists today: a
micro-batch suffix in the run-id grammar (`runner/plan.py`, 05 §2.3), a generator flag, a
regenerated and committed `configs/runs/MANIFEST-p1.sha256` (PF07 checks it), and a queue row.

- *Recommended:* **accept the manual path** (controller ruling, ledger :217).
  - *Cost:* if a P1 row runs out of memory twice, P1 pauses for about an hour while the
    fallback is set up with you. The projections say this should not happen.
- *Alternative:* **script the fallback before P1** (the suffix, the flag, the manifest update
  and a queue row that depends on the failed one).
  - *Cost:* about the same hour now, plus its review, for a case that is projected not to
    occur.

Details: `docs/architecture/99-redteam-report.md` §7 item 33.
