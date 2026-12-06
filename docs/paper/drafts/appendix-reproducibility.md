# Draft — Appendix D: compute, environment, determinism and incidents

**Status.** Assembled at M7 on 2026-12-06 from the pre-result draft (`6c99ac8`), for the
outcome the scorecard printed (headline B6, with B7, B3 and B5). The appendix states engineering
facts only, so no sentence of it depends on the framing. Its placeholders were filled from gate
ledger Entries 22 and 23 (P7, the fourth push, the final scorecard, D26's 0.3040 GPU-h and the
study total of 77.366 GPU-h), `results/budget.csv` at `6c99ac8` (the longest run), the runs' own
records under `runs/` (`meta.json`: the kernel; `events.jsonl`: the CPU-stage and CPU-row wall
times, the 60 % alerts and the cool-down requests; `gpu_log.csv`: P5's hardware slowdown) and,
for the xie2026jepa locator, the methods task's full-text read of 2026-12-06. Two placeholders
remain, both for the release at submission (D13, not yet ruled): its URL and tag (§D.7, step 1)
and its place and form ("What we release").

*M7 fix round* (2026-12-06, task M7-FIX, after the two whole-paper reviews `review-M7-A.md` and
`review-M7-B.md`; the controller's rulings, recorded in Appendix A.4.7 and gate ledger Entry 24).
§D.1's largest peak VRAM was P1's 1.832 GiB, stale since P6. It is now 1.846 GiB, in the P6
anchor finals `p6-cifar100-b3-jepa-s0` and `-s1` (`peak_vram_bytes` = 1,982,353,408 in each
`train_summary.json`, the largest of the 521 under `runs/`), and the smoke list runs through P6
(`results/smoke/p2.json` to `p6.json`; review A, A-C1). The gate-sequence diagram (§D.0) printed
at 3.8 pt; it is laid out as two rows, with every node's text kept, and re-rendered (DIAG's
concern 1).

*Earlier revisions.* Drafted 2026-11-30, during phase P4 (SpeechCommands). The grid finishes at P6, and
P7 re-evaluates it. A second revision the same day applies referee review r2 (`review-r2.md`,
items X6, X7, X9–X11 and O13). A third revision, on 2026-12-03 after the P6 gate, fills the
incident record through P6 (§D.4.4, and every incident count that depends on it) from ledger
Entries 17–21. A fourth, the same day, fills from the same entries the engineering placeholders
they can supply: the gate dates (§D.0), the driver, kernel and clock (§D.1.4), the spend and projections
(§D.2.3), the capture fix's merge and smokes (§D.3.5), the disk (§D.5) and the thermal and
throughput tables (§D.6). A fifth and a sixth apply an independent fact-check of the third and
fourth, in §D.0, §D.2 and §D.4–§D.6. The review itself is kept outside the repository; its
findings and the changes are listed in
`docs/paper/drafts/reports/2026-12-03-disclosures-r4-report.md` ("Round 3" and "Round 5"). Every
number below is one of three kinds, and each says which:

1. **Measured.** Read from the gate ledger (`results/gate-ledger.md`, cited as "Entry N"), from
   the committed budget ledger `results/budget.csv` at commit `5b64eab` (one row quoted in
   §D.2.2 at `e9f3519`), from the queue
   consoles, or from the determinism record `results/determinism/2026-11-21-sdpa-cuda/`.
2. **A design constant** of the frozen specification. These are cited by spec section: 02 is
   training, 05 experiments and 06 engineering.
3. **A placeholder**, `[[TBD: …]]`. Since M7 only the release (D13) is one.

This appendix states engineering facts only. It contains no benefit, correlation or sign
result. Those live in the scorecard (§5), which is computed once, after P7.

**Sources.** 06 §1, §4–§8 (engineering); 02 §1.2, §1.6, §2.2, §7, §8 (training); 05 §5.5–§5.6
(the phase gate and the degradation ladder); `research/constraints.md` (hardware); ledger
Entries 6–23; and, where the ledger carries no total, the runs' own records under `runs/`.

---

## D.0 The order of events

The order of events is what makes the pre-registration meaningful. Two things were frozen and
received by an external server before any grid run started: the μ predictions (G1), and then
the grid itself (G3, amendment 1). Each grid phase then starts only after a smoke test passes
on the exact commit that will run it, and ends at a gate that checks completeness, variance,
budget, throughput and the literature before the next phase may start.

```mermaid
flowchart TB
    accTitle: The gate sequence of the study
    accDescr: P0 computes mu on the CPU and G1 freezes it, received by GitHub on 2026-11-18. The P1 pilot on the GPU feeds G2, which passed, and G3, which froze the grid at level L0-A. G4 found no scoop, and amendment 1 was received by GitHub on 2026-11-20 before any grid run. The environment baseline was re-recorded as cohort 2. Each grid phase P2 to P6 runs a smoke test, then the queue, then a phase gate. P2 to P6 ran this way, then the P7 evaluation sweep, then the scorecard, computed once.

    subgraph gates[" "]
        direction LR
        P0["P0: μ on CPU<br/>0 GPU-h"] --> G1["G1: μ freeze<br/>prereg-v1<br/>received 2026-11-18 19:28Z"]
        G1 --> P1["P1 pilot<br/>timings, smoke pair,<br/>thermal<br/>re-bench"]
        P1 --> G2["G2: pass"] --> G3["G3: grid<br/>at L0-A"] --> G4["G4: no scoop"]
    end
    subgraph grid[" "]
        direction LR
        A1["amendment 1<br/>prereg-v1.1<br/>received 2026-11-20 19:50Z"]
        A1 --> C2["env baseline,<br/>cohort 2"]
        C2 --> PH["for each of P2…P6:<br/>smoke on the exact commit<br/>→ queue → phase gate"]
        PH --> P7["P7: final evaluation<br/>sweep and audits"]
        P7 --> SC["scorecard, computed once"]
    end
    gates --> grid
```

P2 to P6 passed their gates: P2 and P3 at Entries 15 and 16, P4 on 2026-12-01 (Entry 17), P5
on 2026-12-02 (Entry 19) and P6 on 2026-12-03 (Entry 21). The investigator ruled at each gate.
Both of the P6 gate's merges landed in `main` before P7: `p6-run` as `728799e` and
`fix/diamond-export` as `8e96935`. P7 ran on 2026-12-03 at `02175a0` on `main`; its one CPU row
ended with exit 0 at 10:55:07Z (Entry 22). The scorecard was then computed once, the same day,
at `6c99ac8` (Entry 22).

---

## D.1 Hardware and software

### D.1.1 The machine

Every number in the paper comes from one consumer laptop, and nothing else was rented or
borrowed. We give the hardware in full because, at this scale, the hardware is part of the
measurement (§D.3.1).

| Resource | Value | How it constrains the study |
|---|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (GA107, Ampere, compute capability 8.6) | bf16 tensor cores. A short bench measured 11.35 TFLOPS bf16 matmul, before any thermal throttling (constraints) |
| VRAM | 4 GB, 3.68 GiB visible to torch | the study works inside a **3.3 GiB** envelope, which every smoke checks |
| CPU, RAM | 20 cores; 31 GB RAM; **no swap** | the linear and kNN probe fits run on the CPU (§D.2.2). Without swap, memory pressure kills processes instead of slowing them (§D.4.4, incident 1) |
| Disk | a project cap of 60 GB on `data/` + `runs/` + `results/` | §D.5 |
| Power | mains only. The launch preflight refuses to start a run on battery (PF09) | §D.4 |
| OS | Void Linux, runit as init, elogind for logins and power keys, kernel 6.18.63_1 | no systemd, so no user services. The queue is a detached user process (§D.4.3) |

The largest peak VRAM of any run is **1.846 GiB**, in the P6 anchor finals
`p6-cifar100-b3-jepa-s0` and `-s1` (`peak_vram_bytes` in each run's `train_summary.json`); the
largest in the P1 pilot was 1.832 GiB (Entry 8). The phase smokes measured 0.17–1.01 GiB per
shape for P2, 0.55–1.64 GiB for P3 and for P4, 0.18–1.47 GiB for P5 and 1.02–1.82 GiB for P6
(Entries 14, 15, 18 and 20; `results/smoke/p2.json` to `p6.json`). Every grid cell therefore
trains at the binding batch of 256 with no gradient accumulation: the micro-batch is 256 in every
(cell, arm) pair (Entry 10).

### D.1.2 The pinned software stack

| Layer | Pinned value | Why it is pinned |
|---|---|---|
| Python | 3.12.12 (`.python-version` fixes 3.12) | interpreter drift changes hash seeds, pickle formats and stdlib behaviour |
| torch | **2.15.0+cu132** (CUDA 13.2), with torchaudio 2.11.1 and torchvision 0.29.2 from the same CUDA index | the numerical stack is part of the measurement (§D.3) |
| cuDNN | 9.26.0.51 (the locked `nvidia-cudnn-cu13` wheel) | |
| Scientific libraries | numpy 2.3.5, scipy 1.17.1, pandas 3.0.6, scikit-learn 1.9.1, aeon 1.6.0, pyyaml 6.0.3, threadpoolctl 3.8.0 | `uv.lock` is the reproduction contract |
| NVIDIA driver | 595.112.07, recorded and not managed | §D.1.4 |
| Lock file | `uv.lock`, sha256 prefix `34a206935d75…` (Entry 13) | |

The environment is materialised only with `uv sync --frozen`, which installs exactly the lock
and never re-resolves it. Nothing in the stack was upgraded during the study window, security
releases included (06 §1.2).

Two further guarantees tie the stack to the pre-registration:

- **The lock file is certified.** `uv.lock` is one of the 124 files hashed into the gate-1
  manifest `prereg/MANIFEST-v1.sha256` (Entry 6). Adding or upgrading any package would
  therefore fail every launch preflight until a pre-registration amendment approved it.
- **What is installed must match the lock.** The manifest certifies the lock's bytes, not
  what sits in `.venv`. The preflight check PF06 compares the installed versions of torch,
  numpy, scipy, scikit-learn, pyyaml and threadpoolctl with `uv.lock`, and refuses on any
  difference.

### D.1.3 The environment fingerprint and the two cohorts

Every run records an **environment fingerprint**: the first 12 hex digits of sha256 over a
canonical JSON object. The object holds the torch version, its CUDA version, the cuDNN version,
the GPU name, the driver version, sha256(`uv.lock`), the six checked package versions, the
Python version and the pinned CPU probe-thread count (06 §1.3).

The kernel, the hostname and the boot id are recorded in each run's `meta.json` but are kept
**outside** the hash. They change without changing any number.

**How it is checked.** `tools/env_baseline.py --record` wrote a baseline once, before the first
GPU run. It refuses to overwrite that baseline unless given a written reason (`--replace
"<reason>"`). Every launch then compares the live fingerprint against the baseline (preflight
PF11). A mismatch blocks the queue until a dated ledger entry records a new cohort. The rule is
that rows with different fingerprints are never pooled silently (06 §1.3).

**The fingerprint changed once, on purpose.** Phase 3 pinned the CPU probe stage to 4 threads,
because the probe fits' result bits depend on the thread count, and that count is a fingerprint
field. The study therefore has two cohorts (Entry 13):

| Cohort | Fingerprint | Recorded (UTC) | Runs |
|---|---|---|---|
| 1 | `8d6376bccf12` | 2026-11-19T19:56:59Z | P1 (the pilot) and its smoke |
| 2 | `b53193c155ca` | 2026-11-20T19:26:25Z | every run from P2 on |

The only field that differs is `cpu_probe_threads`, which was `None` in cohort 1 and is 4 in
cohort 2. The GPU training environment is identical in both cohorts. P1's runs are pilots, so no
grid result spans the boundary.

The fingerprint was re-checked by hand before each relaunch after an unplanned shutdown (§D.4.4,
incidents 2 and 3), and it still matched `b53193c155ca` both times.

### D.1.4 What is not pinned, and how we compensate

- **The driver and the kernel.** Void Linux is a rolling release. The package hold that would
  freeze the driver and kernel needs root, and it was not set (Entry 7, item 5). The fingerprint
  is the guard instead: a driver change would block the queue at the next launch (PF11). A
  kernel change would not change the fingerprint, by design.
  - Both read 595.112.07 and 6.18.63_1 at P4's relaunch after incident 3 (§D.4.4; Entry 17).
  - *The driver through P6.* The fingerprint, which includes the driver version, still matched
    the baseline before the P5 and P6 smokes (Entries 18, 20). After that, each queue launch
    and relaunch would have refused a changed driver (PF11), and all of them went ahead.
  - *The kernel through P6.* No later gate entry reads the kernel. At the P4 gate the
    investigator ruled out any system package update until P6 ended (D23, Entry 17). The runs'
    own records show that none happened: every attempt of P2–P6 records kernel 6.18.63_1 in its
    run's `meta.json` (§D.1.3), the last P6 run (`p6-cifar100-b3-jepa-s2`, ended
    2026-12-03T07:11:34Z) included, and every one of those runs records driver 595.112.07.
- **The wall clock.** No NTP daemon runs on this laptop. We measured the clock offset against
  GitHub's `Date` header at the gates instead. The local clock read **320–329 s behind**
  between 2026-11-18 and 2026-11-20 (Entries 6–9, 14). The later readings show it drifting:
  - 347 s on 2026-11-30, and 340 s and then 353 s on 2026-12-01 (Entries 17, 18);
  - 354 s on 2026-12-02 (Entry 19);
  - 355 s and then 363 s on 2026-12-03 (Entries 20, 21).

  At the P4 gate the investigator closed the time-sync daemon as "not done, disclosed" and kept
  the measurement at each gate instead (D23, Entry 17).

  - Supervision does not depend on the wall clock. Heartbeats, hang detection and suspend
    detection use `CLOCK_MONOTONIC` and `CLOCK_BOOTTIME` (06 §8.1).
  - The external timestamps of the freeze come from GitHub's server, not the laptop:
    - the `prereg-v1` freeze commit was received at **2026-11-18T19:28:02Z** (Entry 6);
    - amendment 1, the grid freeze `prereg-v1.1`, was received at **2026-11-20T19:50:30Z**
      (Entry 14), before any grid run started.

### D.1.5 The launch preflight

Every launch runs the same checks twice: in the queue process and again in the run's own child
process (06 §7.3). All checks run, without short-circuiting, so one launch reports everything
that is wrong. Any failure prints one `PREFLIGHT-FAIL <check> <detail>` line and refuses the
launch.

| Check | What it establishes |
|---|---|
| PF01 | the code, configs, lock and prereg trees are clean. Ignored files count as dirt, except bytecode |
| PF02 | `HEAD` is the commit the queue started on, so a commit during a phase halts the queue |
| PF03 | `prereg-v1` is an annotated tag, an ancestor of `HEAD`, and peels to the freeze commit |
| PF04, PF04b | the manifest named in the newest `prereg-v1[.n]` tag, and the pre-registration document itself, hash to the values in that tag's message |
| PF05 | the gate-1 hash check (`jepa_mu.mu.verify --hash-only`) passes in a clean `env -i` subprocess |
| PF06 | the installed packages equal `uv.lock`, and the interpreter is the project venv |
| PF07, PF07b | the run's config, and its derived layer (an LR or a compute cap written mid-grid), match their committed hashes |
| PF08 | the disk watchdog is not at halt (§D.5) |
| PF09 | the laptop is on mains power |
| PF10 | no process holds the GPU |
| PF11 | the environment fingerprint equals the recorded baseline (§D.1.3) |

The checks split into two kinds, and the queue treats them differently:

- **Integrity failures stop the queue for a human:** PF01–PF07 and PF11. They are facts about
  the code, the data or the environment, and retrying cannot fix them.
- **Transient failures are re-checked every 300 s:** PF08, PF09 and PF10. Disk space, mains
  power and a busy GPU can clear on their own.

---

## D.2 The compute budget and how it is accounted

### D.2.1 The budget

The budget is 300 GPU-hours, with a working cap of 240 h that keeps a 20 % margin for failed
runs and debugging (constraints). Three tests apply it at different times:

- **At gate 3** (G3, before any grid run), the projected training matrix had to be ≤ 180 h, and
  the all-in projection ≤ 240 h. "All-in" means the matrix plus the LR sweeps and the
  fixed-horizon continuations.
- **At every later phase gate**, a projection above 240 h triggers the pre-registered
  degradation ladder (05 §5.6). The ladder's four cuts are fixed in advance and never touch
  seeds, arms, domains, mediator logging or the retrieval audit.
- **If the projection still exceeds 240 h after the full ladder**, the grid finishes provided
  the projection is ≤ 300 h, and the breach of the working cap is disclosed. Above 300 h the
  grid stops and the investigator rules.

### D.2.2 The accounting unit, and what is charged

The ledger charges **wall time per attempt**. An attempt is one process start of one run.
`wall_s` is the attempt's `CLOCK_MONOTONIC` lifetime, so time spent suspended is excluded while
work later lost to a crash is included. One exception: an attempt found dead at the next queue
start is charged only up to its last write (incident 7 below). The rationale is that "spent"
means GPU time that is gone, whether or not it produced a result (06 §8.1; closure register D22).

A second meter, `cuda_gpu_s`, accumulates the CUDA-event time bracketing each training step:
forward, backward, the optimizer step and the EMA update. That meter drives the compute
matching between the arms (02 §2.2), not the budget. At `5b64eab` the ledger holds 550 attempt
rows:

- **19.220 h** of charged wall time;
- **14.168 h** of CUDA-event time.

The gap is the work that happens outside the training-step bracket: validation, mediator
snapshots, checkpoint I/O, process start-up and the GPU evaluation stage.

**What is charged:**

- every attempt of every GPU run, failed and interrupted ones included;
- every child of every phase smoke, the smoke's probe child, and its GPU determinism test;
- the thermal re-bench, which charges itself;
- each final's GPU evaluation stage (feature extraction, audit views, attentive probes), which
  goes to the final's own budget row;
- an attempt that ends without a new checkpoint, under `reserve/lost`. Through P4 no attempt
  did: each interrupted grid or pilot attempt had written a checkpoint first. In P5 one did: the
  guard stop of §D.4.4, incident 7, killed an LR-sweep attempt before its first checkpoint, and
  the queue logged it as `lost` (Entry 18). The P5 gate's budget shows 0.002 h under
  `reserve/lost` (Entry 19). That is this attempt, charged 7.1 s of wall time, up to its last
  write, so the rest of its 48 s is uncharged. Its row in `results/budget.csv` (at `e9f3519`)
  notes "found dead at queue start; wall_s up to its last write".

**What is not charged, and why:**

| Not charged | Why | Size |
|---|---|---|
| The μ pipeline (P0) | CPU only, float64, single-threaded | 0 GPU-h. `predict` took 16 min 4 s of CPU, and the full bitwise `verify` 15–18 min (Entry 6) |
| The CPU evaluation stage (linear and kNN probe fits) | it runs in a separate CPU process with the GPU hidden. A CPU step must not hold the GPU slot | **1.677 h** (6,035 s) over 365 stages in P2–P6, summed from the `re_eval` notes in the runs' `events.jsonl` |
| CPU queue rows (`p*-lrsel-*`, `p*-cap-*`, `p7-reeval`) | LR selection, compute-cap computation and the final re-evaluation are CPU-only. Their wall time goes to `status.json` and a `note` event, never to the GPU ledger | **22.7 s** over 73 rows: 48 `lrsel` rows, 24 `cap` rows and `p7-reeval` (8.0 s), summed from their `uncharged_row` notes |
| Queue downtime, inter-run cooldowns, suspends | no attempt is alive, so nothing is metered | §D.4.4 lists the downtime |
| CPU rehearsals | a CPU queue refuses to start against the real ledger, and needs a scratch one (06 §8.1) | 0 GPU-h |
| **The attention-determinism diagnostic** (§D.3.5) | run by hand outside the queue, on 2026-11-21 from 21:52:55Z to 21:54:20Z | **85 s of GPU time (≈ 0.024 h), uncharged, disclosed here and in Entry 16** |
| The pre-study GPU bench | it ran on 2026-11-08 and sized the plan, before the budget ledger existed | small, not part of the 300 h |

### D.2.3 Measured spend by category and phase

The category table below, and the phase table's P1–P3 rows and P4 smoke cell, give the charged
wall hours at `5b64eab`, the commit that recorded the P4 smoke, computed read-only from
`results/budget.csv`. The phase table's P4–P6 rows come from the gate entries (Entries 17, 19,
21), as explained under it. The categories are the rows of the pre-registered compute matrix
(experiment-design §6), plus named reserves.

| Category | What it holds | Hours |
|---|---|---|
| `row1/timing`, `row1/shape`, `row1/s-pilot`, `row1/eval` | P1 timing runs, shape pass, Arm S plateau pilots, eval-timing pass | 2.000, 0.271, 1.887, 0.036 |
| `row2/smoke-pair` | the G2 μ-collapse smoke pair | 1.923 |
| `row3/rebench` | the 1 h thermal re-bench | 1.002 |
| `row4/ts-p`, `row5/ts-s` | time-series finals, Arm P and Arm S | 3.485, 1.078 |
| `row6/au-p`, `row7/au-s` | AudioMNIST finals, Arm P and Arm S | 3.016, 1.159 |
| `row13/eval` | Arm R, the random-initialisation floor (evaluation only) | 0.093 |
| `reserve/tuning` | the LR sweep points | 2.083 |
| `reserve/phase-smoke` | the phase smokes, P1–P4 | 1.186 |
| `reserve/lost` | attempts that ended without a new checkpoint | 0.000 |
| **Total** | | **19.220 h of 300 (6.4 %)** |

| Phase | Charged hours | of which phase smoke |
|---|---|---|
| P1, the pilot (G2 inputs) | 7.968 | 0.848 (two attempts, §D.3.4) |
| P2, time series | 5.935 | 0.196 (two attempts, §D.3.4) |
| P3, AudioMNIST | 5.237 | 0.062 |
| P4, SpeechCommands | 18.577 | 0.080 |
| P5, tabular | 32.261 | 0.135 |
| P6, the CIFAR-100 anchor | 7.084 | 0.070 (both smokes, the failed one included, §D.3.4) |
| P7, the final evaluation sweep | 0: one uncharged CPU row, run on 2026-12-03 (Entry 22) | — |
| **Grid total through P6** | **77.062 h of 300 (25.7 %)** | |
| D26's GPU re-measurement for exploratory analysis E5, after the scorecard | 0.3040 (Entry 23; not in `results/budget.csv`) | — |
| **Study total** | **77.366 h of 300 (25.8 %)** | |

**How the P4–P6 rows are computed.** The ledger reports the cumulative spend at each phase gate:
37.717 h at P4, 69.978 h at P5 and 77.062 h at P6 (Entries 17, 19, 21). Each phase's hours are
the difference from the previous total, so they include that phase's smoke; the smoke column is
the same difference taken on `reserve/phase-smoke` (1.186, 1.321 and 1.391 h). The ledger rounds
each category to 0.001 h, so P6's categories, `row12/anchor` 7.015 h (its GPU evaluation stages
included) plus 0.070 h of smoke, sum to 0.001 h more than the difference. P5's hours include the
0.002 h of `reserve/lost` (§D.2.2).

**P6 against its plan.** The six anchor trainers' own GPU-seconds totalled 20,134
(5.59 GPU-h), against about 30 h planned (05 §5, "P6 — anchor"). Seeds 1 and 2 of each shape
stopped on the plateau rule at epoch 30, and only seed 0 ran to the 200-epoch horizon (Entries
20, 21).

**The final total.** One GPU run was charged after P6: D26's re-measurement of reading G for
exploratory analysis E5, 1,094.32 GPU-s = 0.3040 GPU-h of the 2 GPU-h that D26 allowed (Entry
23). It is recorded in Entry 23, not in `results/budget.csv`, whose categories have no
exploratory row (Entry 23, controller ruling 2). Amendment 2's held-out runs did not run: their
trigger needs H1, H2 and H5 to pass with the mediator chain held in every domain, and H1 was
falsified (amendment 2 §4; Entry 23). The study's total is therefore 77.062 + 0.3040 = **77.366 GPU-h of
the 300 GPU-h budget (25.8 %)**.

**Projection against the plan.** G3 priced every run at its epoch cap, so its projection was
deliberately conservative (the investigator's decision, closure Q7):

- G3 projected 131.441 h for the matrix and 153.911 h all-in, at level L0-A, the undegraded
  grid (Entry 10).
- The phase gates re-project with measured rates. They projected 59.912 h after P2,
  67.140 h after P3 (Entries 15 and 16), 72.626 h after P4, 77.380 h after P5 and 77.062 h after
  P6 (Entries 17, 19, 21). At the P6 gate nothing planned remained, so the projection equals the
  spend (Entry 21).
- The difference arises because most runs stop at a plateau well before their caps. The
  measured-to-planned rate ratios at the P3 gate ranged from 0.178 to 0.737 across the
  remaining-work classes.
- No gate through P6 activated the degradation ladder: every projection was below 240 h, so the
  budget item read "no action" each time (Entries 17, 19, 21). The 77.062 h spent by the P6
  gate is 32.1 % of the 240 h working cap and 25.7 % of the 300 h budget.
- Nothing planned remained after P6, and the only later charge is D26's 0.3040 h. The final
  total, 77.366 h, is 32.2 % of the 240 h working cap and 25.8 % of the 300 h budget.

---

## D.3 Determinism and reproducibility

### D.3.1 What we claim, and what we do not

The determinism scope is fixed in the specification (06 §6) and is narrower than "anyone can
reproduce our numbers":

1. **The μ pipeline is bitwise reproducible** on this machine and BLAS build: CPU, float64,
   single-threaded, with no torch in its numerical path. At the freeze, a fresh clone from the
   GitHub remote reran the full bitwise `verify` and exited 0 (Entry 6).
2. **Training is same-machine reproducible within torch's deterministic-algorithms coverage.**
   The data order, mask draws, splits, probe sets and schedules are exact functions of the
   config, the seed rule and the step counter. A resumed run therefore consumes the identical
   stream (02 §7.2).
3. **Cross-GPU-type reproducibility is not claimed.** Identical JEPA configurations have been
   reported to move by up to 4 probe points between GPU types [arXiv:2609.32481, `xie2026jepa`,
   §4 and Appendix N]. All our numbers are single-GPU-type numbers.

### D.3.2 Seeding

Every random stream comes from one rule (02 §7.3):

`np.random.SeedSequence([20261118, cell_id, arm_id, seed_index, stream_id])`

- `cell_id` is the cell's position in `results/cells.csv`, and `arm_id` is a fixed enum
  (P1's pilot cells use 1000 + their prediction row, so they never replay a grid stream).
- There are five streams: 0 init, 1 data order, 2 masks, 3 probe (with the probe-seed index
  appended), and 4 library globals. Stream 4 seeds Python, numpy, torch and each dataloader
  worker, from a spawned child of the run's sequence.
- A sweep point reuses seed 0's streams 0–2, so the LR is the only thing that differs between
  sweep points.
- The validation masks are drawn once per dataset, from `default_rng(2000 + d)` for d = 0…7.
  Every seed and every backbone of a dataset therefore sees identical validation masks.
- **No seed is ever re-rolled.** A crashed run resumes from its checkpoint and is never
  restarted under a new seed. Picking a lucky seed is worth about one standard deviation
  [arXiv:2109.08203, `picard2021torchmanualseed3407`].

### D.3.3 Numerical flags

Every training process applies the same flags at start-up (`utils/seeding.apply_process_flags`;
02 §7.1–§7.2; 06 §6.2):

- `torch.backends.cudnn.benchmark = False`. Benchmark mode chooses kernels by timing them, and
  timing varies with thermal load.
- `torch.use_deterministic_algorithms(True, warn_only=True)`.
  - `warn_only` lets an op that has no deterministic CUDA kernel run anyway, with a warning,
    rather than crash an unattended run at hour 3.
  - The price of `warn_only` is that the warnings must actually be caught. §D.3.5 is about the
    case where they were not.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`, set in the run child before torch is imported, because
  cuBLAS reads it once, when CUDA initialises.
- TF32 is off for both matmul and cuDNN.
- **bf16 autocast** wraps the training forward pass and the loss, the EMA teacher's forward
  included. There is no GradScaler, because bf16 has fp32's exponent range.
  - The master weights, gradients, optimizer state, EMA update, normalisation and softmax
    internals all stay in fp32.
  - Feature extraction, mediator snapshots and the retrieval audit run in fp32 without
    autocast.
  - The μ pipeline and the mediator SVDs run in float64 on the CPU.
- The CPU probe stage pins OpenMP, MKL and OpenBLAS to 4 threads. That count is the
  `cpu_probe_threads` fingerprint field.

### D.3.4 The bitwise resume test

Resumability is treated as a correctness property, not a convenience: a run killed at any
instant must continue to the same result. The test is a two-process one. A run is SIGKILLed
after its epoch-2 checkpoint and resumed in a fresh `python -I` process. It is then compared
bitwise with an uninterrupted run, on every weight, every optimizer and RNG state, the stopper,
the log columns and the mediators (06 §7.1).

- **On the CPU** it runs in every `make check`.
- **On the GPU** it runs inside every phase smoke, on the real recipes of two Arm P FordA
  configurations (B1 and B2), one CUDA trainer at a time. A smoke passes only if this test
  passes.

| Smoke | Commit | GPU resume test | Note |
|---|---|---|---|
| P1 #1 | `79adaa8` | **fail** | Every weight and state matched. The test compared `peak_vram_bytes`, a per-process allocator measurement, which differs legitimately across processes. Ruled a test defect, and the test now excludes that counter (Entry 7) |
| P1 #2 | `b3429ec` | pass | 50 shapes |
| P2 #1 | `5fd93b2` | pass (55.7 s) | the smoke failed on a different defect, below |
| P2 #2 | `8578bfd` | pass (59.2 s) | 18 shapes |
| P3 | `193490a` | pass (54.5 s) | 6 shapes |
| P4 | `fa5182f` | pass (54.0 s) | 6 shapes |
| P5 | `de92d61` | pass (60.0 s) | 18 shapes; the first smoke on the fixed capture (§D.3.5; Entry 18) |
| P6 #1 | `e9f3519` | pass | the smoke failed on a different defect, below (Entry 20) |
| P6 #2 | `dd07d05` | pass (59.1 s) | 2 shapes (Entry 20) |

Three smoke failures were defects in the smoke itself, not in training. All three are
disclosed:

- **The P1 counter.** Described in the table above.
- **The P2 sweep blanks (Entry 14).** A sweep point validates only at its stopping epoch, by
  design, so its earlier log rows carry an empty validation metric. The smoke's check, written
  for P1, read those blanks as non-finite.
  - The fix (`30085f8`) was written test-first.
  - On attempt 1's own run directories, the corrected check finds no error, and the old check
    finds exactly this one error in each of the 18 shapes.
  - Attempt 1 cost 345.4 s of charged wall time and 43.6 CUDA-seconds.
- **The P6 base run (Entry 20).** The smoke builds each shape from a "base run" and cuts that
  run short with `max_steps`. It took the phase's first training row as the base run. P6 has no
  sweep rows, so its first row was seed 0's continuing final, which carries `horizon.hfix`, and
  the trainer refuses `hfix` together with `max_steps`. §D.4.4, incident 10, gives the detail
  and the fix.

### D.3.5 The attention-kernel warning: a blind check, found and resolved

This finding is reported in full, because it shows a gap in our own instrument.

**What was wrong.** With `warn_only=True` (§D.3.3), each determinism warning was supposed to be
captured into the run's `events.jsonl` as a `determinism_warning` event. The smoke would then
fail any shape that logged one (06 §6.2, §7.2). The capture, however, matched only PyTorch's
generic wording, "does not have a deterministic implementation" (`train/loop.py:209`).

The fused attention backward warns in different words: "Flash Attention defaults to a
non-deterministic algorithm…" (`attention_backward.cu:157`). This torch build also has
Memory-Efficient and cuDNN-attention variants of the message. As a result (Entry 16):

- every run logged **zero** determinism events;
- yet the raw `child.log` carries the message in 43 of 61 P1 runs, in 66 of 162 P2 runs, and in
  every P3 run with attention;
- so the smokes' "0 determinism warnings" result was **blind for every attention shape until
  the fix**. Entry 16 names the P2 and P3 smokes. The P1 and P4 smokes ran the same capture
  code, so the same holds for them.
- The per-run record of the non-deterministic residue that 06 §6.2 promised does not exist for
  P1–P4. It survives only in the raw `child.log` files.

**How it was found.** It was found during P3, on 2026-11-21 at 16:40Z, by reading the raw child
logs, not by any check.

**What was measured.** `results/determinism/2026-11-21-sdpa-cuda/` holds the script, a CPU
validation, a negative control, and the CUDA result and log.

- *Coverage.* The script read the grid's 366 committed run configs, selected the 294 that
  train (sweep points, finals and anchors), and enumerated their 50 distinct (dataset,
  backbone, arm) shapes. It ran the **34 shapes that contain
  attention**, every domain and backbone and both arms where the network has attention. The 16
  Arm S shapes of the convolutional and mixer families have no attention call and were skipped.
- *Fidelity.* Each shape was built with the training code's own builders, seeds, flags and
  bf16 autocast, at the real micro-batch of 256 and, for Arm P, the run's real first mask draw.
- *The test.* One training step's forward and backward, repeated 10 times in one process. The
  loss, the teacher targets and every parameter gradient were hashed after each repeat.
- *The result.* **All 34 shapes gave one digest over all 10 repeats.**
  - The profiler shows the flash forward and `flash_attn_backward` kernels in every shape, so
    the warned-about kernel is the one that ran.
  - Each distinct attention call signature was also bitwise stable when tested on its own.
  - A negative control, which injects noise of relative size 10⁻⁶, is detected, so the test is
    not vacuous.
  - The CPU validation (3 repeats) also passed on all 34 shapes.
- *Why it holds.* The longest sequence anywhere in the grid is 64 tokens, which fits in one key
  block. The flash backward therefore has no cross-block atomic-add reduction whose order could
  vary.
- *The cost.* 85 s of GPU time, uncharged (§D.2.2).

**The resolution** (the investigator's ruling, Entry 16):

- P4 runs the unchanged code, with the same kernels as P1–P3.
- A fix was built in a separate worktree during P4:
  - the capture recognises all three attention-kernel messages;
  - the smoke runs the bitwise test above on the phase's own shapes, and fails only if a shape
    is not reproducible;
  - any other determinism message still fails the smoke.
- The fix is merged after P4 and before the P5 smoke. It is recorded as an evidence fix, not a
  pre-registration amendment, because no run's computation changes. A CPU before-and-after
  bitwise check is part of the fix; Appendix A.4.5 describes it.

**What happened next** (Entries 17, 18 and 20):

- *The scope, corrected.* The P4 gate extended the blind spot to the P1 and P4 smokes, which ran
  the same capture code. For P1–P4 the per-run record of the warning exists only in each run's
  raw `child.log`; from the fix on, it goes to `events.jsonl` (Entry 17).
- *The merge.* `fix/det-capture` was merged into `main` as `7b8b244` on 2026-12-01, the first of
  the four merges after the P4 gate and before the P5 smoke. A docs commit (`a2ad23f`) then
  wrote into 06 §6.2 where the record lives: `child.log` for P1–P4, and `events.jsonl`, with
  `warning_kind: attention_kernel`, from P5 on (Entry 18).
- *The P5 smoke* (`de92d61`), the fixed capture's first CUDA run. Every shape with attention
  recorded exactly one determinism warning, of the attention-kernel kind. The supervised B2 and
  B3 shapes, which have no attention, recorded none. The GPU determinism check
  (`determinism_gpu`) passed, with 6 attention-kernel warnings and 0 others. The new bitwise
  test ran the phase's 12 attention shapes, of 18, and every one was bitwise identical
  (Entry 18).
- *The P6 smokes.* Smoke #1 (`e9f3519`) failed on the harness defect of §D.3.4, but its GPU
  resume-determinism and bitwise checks passed. Smoke #2 (`dd07d05`) recorded one
  attention-kernel warning per shape; `determinism_gpu` passed, and the bitwise test found 2 of
  2 shapes identical (Entry 20).

**What this evidence does and does not establish.** It establishes that the warned-about kernel
produced identical bits, repeat after repeat, at every attention shape the study trains. It does
not establish the following:

- **Bitwise identity across processes** for 32 of the 34 attention shapes. The cross-process
  GPU resume test covers only the two FordA Arm P recipes, B1 and B2. Both contain attention,
  through their transformer predictors, and both passed in every smoke.
- **Determinism of a whole training run** beyond one step.
- **Ops whose warnings use some third wording**, which the old capture would also have missed.

§7 (threat I5) carries the residual risk; threat I6 covers how the fix was classified.

### D.3.6 One unreproduced CPU divergence

Once, during a `make check` under heavy load, two fresh and identical CPU training processes
differed in the last bit of an epoch-1 loss. No checkpoint, kill or resume was involved (06
§7.1).

- *What the debugging found.* It never recurred: 96 fresh processes, and 20 of 20 full test
  runs at load averages of 18–45, were all bit-identical. The one mechanism found is MKL's
  SGEMM, which silently changes its rounding path when an internal buffer allocation fails.
  The trigger was not shown.
- *Why GPU training is unaffected.* GPU training runs on cuBLAS, a separate path.
- *Where it does apply.* The CPU probe fits use the same SGEMM path. A probe fit rerun could, in
  principle and rarely, differ in its last bits. That matters for a byte-for-byte rerun check,
  not for any decision.
- *What we decided.* The bitwise test was kept with no tolerance, so a recurrence would be
  caught rather than hidden.

---

## D.4 Checkpoint and resume

### D.4.1 What a checkpoint holds, and when it is written

One versioned file holds everything a run needs to continue (02 §8.2):

- **identity:** the config hash, the gate-1 manifest hash and the schema version;
- **weights:** the online encoder, the predictor or head, and the fp32 EMA teacher;
- **optimizer and schedule:** the AdamW state, the step and epoch counters, and the stopper's
  best value, best epoch and patience;
- **meters:** the CUDA-event GPU-seconds and the run-wide peak VRAM;
- **every RNG state:** Python, numpy, torch CPU and CUDA, and the run's data-order and mask
  generators;
- **the mediator-snapshot cursor.**

**When it is written.** Checkpoints land on epoch boundaries only, at the first boundary at
least 600 s after the previous checkpoint, plus forced checkpoints at the plateau decision and at
the stop.

- *Why epoch boundaries only.* An epoch boundary is a clean RNG cut. A mid-epoch resume would
  need dataloader fast-forward machinery, and that machinery's bugs are the silent,
  non-deterministic kind.
- *What it costs.* A crash loses at most one checkpoint interval plus one epoch. The longest
  measured epoch of a grid run is about 100 s (99.96 s; amendment 1, Entry 10).

**How it is written.** The checkpoint goes to `ckpt/.tmp.pt`, which is fsynced and then
atomically renamed to `ckpt/last.pt`, after which the directory is fsynced. Three safeguards
protect the copy on disk:

- The previous `last.pt` becomes `prev.pt` only if it passes a zip and CRC check, so a damaged
  file can never push the only good copy out.
- The reader tries `last.pt`, then `prev.pt`, and never the temporary file. It records which
  file it loaded (`loaded_from`).
- A changed identity (exit 4), or two damaged files (exit 6), stop the queue for a human.
  Nothing is deleted, because the evidence must survive.

**The resume contract** (02 §8.4):

- the data and mask streams replay exactly;
- schedules are functions of the step counter only;
- the stopping state is restored, so a crash can never reset patience;
- the logs are cut back to the checkpoint and then appended, so every epoch and every snapshot
  appears exactly once;
- the event log is **never** cut, because it is the record of what happened, the crash and the
  resume included.

### D.4.2 The queue and a row's lifecycle

One queue process (`tools/runqueue.py`) runs one phase's rows strictly in their frozen order,
one run at a time. Its rules (06 §8.1):

- **The supervisor.** The training child touches `status.json` every 60 s from its main
  thread. A heartbeat older than 5 min with a live child counts as a hang: the child gets
  SIGTERM, then SIGKILL, and the attempt counts.
- **Suspends.** A suspend is detected as growth in BOOTTIME − MONOTONIC and is never counted
  against a run.
- **Retries.** At most three consecutive counted failures *without checkpoint progress* are
  allowed, so a long run that crashes but keeps checkpointing is never failed.
- **Backoff.** The wait before relaunch k is min(30·2^(k−1), 600) s.
- **Reboots.** A restarted queue reconciles every row against its `status.json`, its process
  identity (pid, start time, boot id) and its run lock. A row whose child died with the machine
  becomes `interrupted` with cause `reboot`, and it resumes from `ckpt/last.pt`.
- **Sleep and lid.** While the queue runs, an `elogind-inhibit` lock blocks sleep, idle and,
  with `--lid inhibit`, the lid switch. The lock does **not** block a power-key press or a
  desktop shutdown.

```mermaid
stateDiagram-v2
    accTitle: A queue row's lifecycle, with the study's real interruptions
    accDescr: A queued row is preflighted and launched. A failed check blocks it. An integrity failure waits for a human, while a disk, power or busy-GPU failure is re-checked every 300 seconds. A running row checkpoints at epoch boundaries. A crash, an out-of-memory kill, a hang or a reboot makes it interrupted, and after a backoff it resumes from last.pt. In this study that happened five times through P6: one out-of-memory kill, two shutdowns and two stops by the power guard. Four runs resumed from their checkpoint, and one, stopped before its first checkpoint, trained again from step 0. A finished training run passes through evaluating to done, then has its rows committed and its checkpoints collected.

    [*] --> queued
    queued --> preflight
    preflight --> blocked: a check fails
    blocked --> preflight: a human fixes an integrity failure (PF01-07, PF11), or disk / AC / GPU clears on the 300 s re-check
    preflight --> running: all checks pass
    running --> running: checkpoint at an epoch boundary (>= 600 s since the last)
    running --> interrupted: crash, OOM kill, hang, reboot
    interrupted --> running: backoff, resume from ckpt/last.pt
    interrupted --> failed: > 3 counted failures with no new checkpoint
    running --> evaluating: training stopped (plateau, cap, diverged)
    evaluating --> done: GPU evaluation stage written
    done --> gc: CPU probe rows committed, checkpoints collected
    gc --> [*]

    note right of interrupted
        P1: OOM kill, 2026-11-20 03:03Z
        P2: power-off, 2026-11-20 21:29Z
        P4: AC lost + shutdown, 2026-11-22 00:35Z
        P4: guard stop (AC lost), 2026-11-30 19:33Z
        P5: guard stop (power clamp), 2026-12-01 11:35Z
    end note
```

### D.4.3 Why outages cost calendar time, not GPU time

The queue is a detached user process, started by hand, and nothing restarts it. The laptop has
no systemd, a runit service would need root, and the investigator's standing rule allows no
background services or timers unless asked (06 §8.1; Entry 7, item 7). A shutdown therefore
leaves the GPU idle until someone notices and relaunches the queue.

The reconciliation then makes the outage almost free in GPU terms. The checkpoint caps the lost
work at one interval, and the reboot is detected and absorbed, so a run is never failed by it.
What the outage does cost is calendar time. Since the P4 outage (§D.4.4, incident 3), the
operator checks the queue's liveness at the start of every working session: whether the process
is alive, whether an exit marker exists, and whether the machine has rebooted since the last
console line. This is a procedure, not code.

### D.4.4 The interruptions, measured

The table lists every incident through P6: each interruption of a running row, and each event
that stopped, slowed or delayed the queue without interrupting a row. The last row records that
P6 had none.

| # | Phase and row | When (UTC) | Cause | Last checkpoint | Re-executed work | Idle time |
|---|---|---|---|---|---|---|
| 1 | P1, `p1-sc35-b1-sup-s0` (an Arm S plateau pilot) | 2026-11-20 03:03:11Z | the kernel OOM killer (exit 137). The operator had run four parallel CPU test loops beside the queue, which took available memory from ≈ 17 GB to 5.8 GB on a machine with no swap (Entry 8) | epoch 17 | about one epoch, ≈ 1 GPU-min. The partial epoch-18 log row was dropped | 30 s backoff |
| 2 | P2, `p2-elecdev-b3-jepa-s0` (row 39, a seed-0 final at epoch 216 of 300) | 2026-11-20 21:29:34Z | an orderly power-off, which the investigator confirmed as theirs (Entries 14 and 15). No `ac_lost` event, so the machine was on mains | epoch 60, step 1860, its only checkpoint because the 600 s interval had not come round again | epochs 61–216 and 31 mediator snapshots, ≈ 9 min | ≈ 13.0 h: back at 10:25:34Z on 2026-11-21, relaunched at 10:27:24Z |
| 3 | P4, `p4-sc35-b1-jepa-s0-lrB` (row 2 of 54, a sweep point) | 2026-11-22: `ac_lost` at 00:35:46.030Z, an orderly `system down` at 00:35:53Z | external power dropped, then an orderly shutdown 7 s later. **What initiated the shutdown is not established** | epoch 7, step 2317, the interval save at 00:26:42Z | epochs 8–13 and one mediator snapshot, ≈ 9 min of wall time (≈ 8 min of CUDA-event time by the run's meters: 482.15 GPU-s, 0.134 GPU-h, Entry 17) | **200.07 h**: relaunched 2026-11-30 08:39:46Z. Seven boots came in between, with 80.83 h of machine-up time and the GPU idle |
| 4 | P4, `p4-sc35-b2-jepa-s0-lrA` (row 3 of 54, a sweep point; the ledger's P4 Incident 2) | 2026-11-30: the power limit fell at 08:57:34Z, during row 2; the queue halted at 10:26:53Z | an **EC thermal clamp**: the laptop's embedded controller cut the GPU's enforced power limit from 35 W to 20 W, most likely triggered by its CPU sensor at about 90 °C (the data cannot separate it from the skin sensor). The row trained at about a quarter of its reference throughput (ratio 0.2455), so the 75 % check halted the queue once the row ended (§D.6) | none needed: the row had finished | none. A sweep point trains a fixed 20 epochs at any speed, so its result is unaffected. The slow running cost ≈ 0.95 GPU-h of extra charge | 4 min 49 s: the limit returned to 35 W at 10:30:37Z, and the queue was relaunched at 10:31:42Z |
| 5 | P4, `p4-sc35-b2-jepa-s0-lrB` and `p4-sc35-b3-jepa-s0-lrB` (rows 4 and 6, sweep points; P4 Incident 3) | 2026-11-30: `ac_lost` at 10:44:04Z and at 11:55:22Z | **mains power lost twice**, mid-row. Both rows trained on, on battery, because PF09 is checked only at launch: row 4 for ≈ 673 s of its 1,397 s, row 6 for at least 230 s and possibly until about 12:18Z (the record does not settle it) | — (neither row stopped) | none. Both finished (`epoch_cap`) at throughput ratio 0.874. Sweep points never feed the compute cap | 20 min 12 s: row 5's preflight failed PF09 and re-checked every 300 s until mains power returned |
| 6 | P4, `p4-sc35-b3-jepa-s0` (queue order 15, an **Arm P final**; P4 Incident 4) | 2026-11-30 19:33:15Z | **mains power lost**, with the battery at 96 %. The power guard (below) saw it within one 10 s sample and stopped the queue and the trainer, and both exited cleanly. This was the guard's only action in P4 | epoch 36, at 19:29:54Z | the on-mains epoch 37 and the partial epoch 38, discarded on resume, so neither is in the cap_S input. About 84.5 GPU-s stay charged to the run's budget row without being in its `gpu_s` | 30 min 10 s: relaunched at 20:03:25Z, once mains power and a 35 W limit had held for 60 s |
| 7 | P5, `p5-helena-b1-jepa-s0-lrA` (an LR-sweep point) | 2026-12-01 11:35:22Z | an **EC clamp** to 20 W again, at a row boundary, just after the previous row's CPU stage. The guard saw it in two consecutive samples and stopped the queue | none: killed after 48 s, before its first checkpoint | the 48 s, of which 7.1 s, up to the attempt's last write, is charged (§D.2.2). The queue logged the attempt as `lost`, and attempt 2 trained the row again from step 0 (11:39:54Z to 11:59:42Z) | ≈ 4 min: relaunched at 11:39:20Z, once mains power and a 35 W limit had held for 60 s |
| 8 | P5, `p5-helena-b1-sup-s1` (an **Arm S final**) | 2026-12-02, halt at 16:28:20Z | the **driver's software thermal slowdown**, a different mechanism from the EC clamp: the limit stayed at 35 W and mains power stayed on, but the SM clock was held at 712 MHz for most of the run. The row finished (`compute_cap`, 30 epochs) at ratio 0.7368, so the 75 % check halted the queue | none needed: the row had finished | none. The row stands as run (05 §5 item 5). Under the GPU-second cap, the slower clock bought it fewer epochs (§7, threat I1) | ≈ 6.5 min: a cool-down (CPU sensor below 60 °C and GPU below 55 °C for 60 s), then a relaunch at 16:34:45Z |
| 9 | P5, `p5-helena-b1-sup-s3` (an Arm S final) | 2026-12-02, halt at 17:00:57Z | the same software slowdown: 712 MHz in 64 of 71 busy samples, at 35 W and on mains; ratio 0.6814 (`compute_cap`, 28 epochs). Seed 2, launched straight after the cool-down, had passed the throughput check at 0.866; the next row throttled below the halt line once the CPU sensor was back near 93 °C | none needed: the row had finished | none. The row stands as run, as in incident 8 | 1 h 7.6 min: the queue was **held** for the investigator, who **raised the laptop's rear** for airflow, on the same 75 W supply. Relaunched at 18:08:36Z after a cool-down |
| 10 | the P6 smoke #1, at `e9f3519` (no grid row) | 2026-12-02 23:08Z | a **smoke-harness defect**: the smoke's choice of base run met `horizon.hfix` with a `max_steps` cut (§D.3.4). Both shapes crashed with the trainer's `ValueError`, while the GPU resume and attention bitwise checks passed. The real P6 rows carry no `max_steps`, and no test had covered a phase without sweep rows | — | none. A failed smoke cannot be re-run at the same commit, so the fix went on a new branch, `p6-run`: `7c3e732` (regression tests, red before the fix and green after), `584cf34` and `dd07d05`. `7c3e732` was reviewed. `make check` failed once, at `584cf34` (3 tests in `test_monitor_weekly.py`), and `dd07d05` fixed that. `make check` then passed, and smoke #2 passed at `dd07d05`. The training code and every P6 config were untouched. The failed record is kept | no queue was idle, but P6's launch slipped by about an hour: it launched at 00:07:07Z, after smoke #1 at 23:08Z |
| — | P6, all 6 rows (the CIFAR-100 anchor) | 2026-12-03, 00:07:07Z to 07:12:38Z | **none.** All 6 rows finished on attempt 1, with 0 relaunches, 0 throughput halts and 0 guard stops. No thermal event: 0 busy samples at ≤ 21 W (no clamp), 0 samples off mains, 0 % software and hardware slowdown, and the GPU at most 75 °C | — | none | none |

Sources: incident 1, Entry 8; incident 2, Entries 14–15; incidents 3–6, Entry 17 (its P4
Incidents 1–4); incidents 7–9, Entries 18–19; incident 10 and the P6 row, Entries 20–21. As in
the ledger, every time is a laptop-clock reading. The laptop was measured at 340–363 s slow
between 2026-11-30 and 2026-12-03 (Entries 17–21; §D.1.4); an offset applies only at its
measurement time (Entry 17).

Incidents 1–3 and 6 interrupted attempts that had written a checkpoint first, so each was
charged to its own row and none to `reserve/lost`. Incident 7's attempt had not, and the queue
logged it as `lost` (§D.2.2). Incidents 4, 5, 8 and 9 interrupted no attempt: each row ran to
its end, slowly or on battery, and the queue stopped or waited only at a row boundary.

**The power guard (from P4).** After incidents 4 and 5, the operator armed a watchdog beside
every grid queue. It is a script in the operator's workspace, outside the repository.

- Every 10 s it reads the GPU's enforced power limit, whether the laptop is on mains power, and
  the battery level.
- It stops the queue on purpose if mains power is lost, or if the limit reads 25 W or less in
  two readings in a row. The generalised version, `grid-guard.sh`, armed on the P4, P5 and P6
  queues, adds a weak-supply stop (Entries 17, 18, 20). It sends
  SIGTERM to the queue, then to the trainer's process group, and force-kills whatever is still
  alive after 30 s.
- The trainer then resumes from its last epoch checkpoint, which restores the GPU-seconds meter.
  So the GPU-seconds of the partial epoch in which the guard stopped a run do not enter the
  run's `gpu_s`. A clamp shorter than two readings, or a limit between 26 and 34 W, does not
  trigger it; the gates' scans found 0–3 busy samples at ≤ 21 W per final (Entries 17, 19).
- *Why:* cap_S is set by the Arm P finals' own GPU-seconds, and Arm S trains against it, so both
  must be measured on an unclamped GPU on mains power (Entry 17).
- *What it cannot see:* it reads the power limit, mains and the battery, not the clock. The
  software slowdown of incidents 8 and 9 left the limit at 35 W, so the throughput check caught
  it instead.

**How the recoveries went.** In incidents 2 and 3:

- The operator checked before the relaunch that the fingerprint still matched, that every
  record file ended on a complete line, that `ckpt/last.pt` passed a zip integrity test, and
  that the old queue's lock and process were gone.
- The relaunch used the same command on the same commit: `8578bfd` for P2, and `5b64eab` for P4,
  whose difference from the smoke commit `fa5182f` is confined to `results/`.
- The queue logged `reboot counted=True -> interrupted`, waited its 30 s backoff, and the trainer
  logged a `resume` event with `loaded_from: last` and the dropped log epochs.
- No finished row was touched.

In incidents 6–9, the relaunch waited until mains power and a 35 W limit had held for 60 s, and
after a heat halt also for a cool-down (CPU sensor below 60 °C and GPU below 55 °C, for 60 s).
Each relaunch ran on the phase's own commit: `5b64eab` for P4 and `3583f69` for P5. After
incident 9 the investigator ruled that any further heat halt in P5 gets a cool-down and a
relaunch, with no hold (Entry 18). The P5 gate kept that rule, the raised rear and the guard for
P6 (Entry 19, D28).

**The physical fix, and what followed.** Over P5, heat cost 1 h 18 min of queue time: one EC
clamp (incident 7) and two software-slowdown halts (incidents 8 and 9), all before the rear was
raised (Entry 19, D28). After the raise, the remaining 57 P5 rows ran with no halt and no guard
stop. The 26 trained rows among them ran at 1.023–1.054 of their references, and every Arm S
final from `helena-b1-sup-s4` on showed 0 % software slowdown in its busy samples (Entry 18).
P6 then ran for 7 h 05 min with no thermal event (Entries 20–21).

**What is not verified.** None of the four resumed runs (incidents 1–3 and 6) was re-run
uninterrupted for comparison. That they equal an uninterrupted run rests on the resume test
(§D.3.4), which certifies the path they took, not these runs themselves.

**The ledger's bill.** The re-executed GPU work of all incidents is minutes. The one larger GPU
cost came from running slowly, not from re-running: P4's clamped sweep row was charged
≈ 0.95 GPU-h more than it would have been at nominal speed (incident 4). Summed over the idle
column, the calendar cost is about 215 h, almost all of it from incident 3. The sum leaves out
incident 10's hour, by which P6's launch slipped while no queue was idle; including it makes
about 216 h. P5 also stopped once
on purpose, for a planned shutdown of about two hours by the investigator: 2 h 29 min of queue
time, with no lost row and no counted attempt (Entry 18). That stop is not an incident, so it is
in neither the table nor the sum.

---

## D.5 Storage and the pruning policy

**The limits.** The project caps `data/` + `runs/` + `results/` at 60 GB (constraints). A
watchdog sums the three trees the way `du` does, warns above 50 GB and halts launches above
58 GB (06 §8.3, as built). The processed data take about 12 GB.

**Why pruning was needed.** Before any rule existed, the measured per-run checkpoint sizes
projected the grid to ≈ 62 GB, which is above the halt line (06 §8.3, Flag 25).

**The rules.** Each one deletes a file class that nothing reads afterwards:

| Rule | What is deleted | What is kept | Authority |
|---|---|---|---|
| Finished runs | `ckpt/prev.pt` | everything else | spec (06 §8.3) |
| Pilot checkpoints after G3 | `ckpt/last.pt` of every finished P1 run | weights files, P1's `ckpt/best.pt` | spec |
| **Collected grid runs** (finals, anchors, Arm R) | the pooled feature arrays, and `ckpt/last.pt`, `ckpt/best.pt`, `ckpt/prev.pt` | `init.pt`, `primary.pt`, `hfix.pt`, all logs and records | **the investigator's decision, 2026-11-20** (Entry 9). It replaces the original "keep `last.pt` + `best.pt`" |
| Sweep points | never collected | `ckpt/last.pt` and the feature cache | — |
| Phase smokes | the `.pt` files, once the smoke has passed and its record is committed | logs, configs and records | **the investigator's decision, 2026-11-21** (Entry 15) |

**The deletions so far:**

- the 446 smoke checkpoints of the two P1 smokes, **22.229 GB** (Entry 9);
- 13 `prev.pt` files, 1.66 GB (Entry 9);
- the 184 checkpoints of the two P2 smoke attempts, **9.73 GB** (Entry 15);
- the P3 smoke's 38 checkpoints, 2.16 GB (Entry 15);
- the P4 smoke's checkpoints, under the same standing rule (Entry 16); no entry records their
  size;
- the P5 smoke's 74 checkpoints, 3.5 GB (Entry 18);
- the passing P6 smoke's 28 checkpoints, 1.9 GB (Entry 20);
- the failed P6 smoke's 20 checkpoints, 1.4 GB, at the P6 gate (Entry 21). The standing rule
  covers only passing smokes, so these waited for the investigator's ruling, which was to
  prune them (Entries 20, 21).

As of 2026-11-30 no `.pt` file remained under `runs/smoke/`, and each later smoke's checkpoints
were pruned as listed.

**The projections at the gates:**

| Gate | Usage now | Projected end of grid | Verdict |
|---|---|---|---|
| P2 (Entry 15) | 36.0 GB | 52.050 GB, then ≈ 42.3 GB after the smoke prunes | above the 50 GB warn line before the prunes, below it after |
| P3 (Entry 16) | 29.5 GB | 42.461 GB | within the warn line |
| P4 (Entry 17) | 33.523 GB | 43.418 GB | within the warn line |
| P5 (Entry 19) | 44.975 GB | 45.610 GB | within the warn line |
| P6 (Entry 21) | 47.025 GB | 47.025 GB, nothing remaining; it includes the failed P6 smoke's 1.4 GB, pruned at the gate | within the warn line |

**What the pruning costs a reader:**

- *What remains possible.* Every primary, fixed-horizon and initial weights file is kept. Any
  endpoint can be re-extracted from `primary.pt` or `hfix.pt` and re-probed, and every log and
  record stays.
- *What becomes impossible.* A collected run's training cannot be continued past its stop,
  because its optimizer state is gone. No pre-registered step needs that.
- *How to retrain instead.* Retraining a run means rerunning it from its seeds (§D.3.2), which
  replays the same data and mask streams.

---

## D.6 Thermal throttling

**Why it matters.** Laptop GPUs throttle on multi-hour loads. A throttling machine burns budget
faster than the plan assumes. It also lengthens the CUDA-event time of each training step, and
that time is what Arm S's compute cap reads (§7, threat I1). The study therefore measures throttling instead of assuming it, through
four instruments:

1. **A cold-versus-late re-bench.** It was run once, as P1's first row, from a 49 °C cold start
   (Entry 8). The thermal discount is D = late ÷ cold throughput = **0.906**:
   - cold: 1355.43 img/s at an SM clock of 1222 MHz;
   - late: 1227.91 img/s, over 349 windows of 10 s;
   - D ≥ 0.85, so the rule that would hand a low D to the investigator did not fire.
2. **A GPU-log sidecar on every CUDA run.** It samples temperature, clocks, power, the throttle
   reasons and mains power every 10 s (06 §5.2). Over the P1 queue window, 2026-11-19T21:02:27Z
   to 2026-11-20T04:24:10Z:
   - the GPU sat in *software* thermal slowdown (reason `0x20`) in 2,417 of 2,556 samples
     (94.6 %), and in 347 of 361 during the re-bench hour alone;
   - it never entered *hardware* slowdown;
   - it peaked at 84 °C (76 °C in the re-bench hour), on mains throughout.

   These figures correct Entry 8's, whose counts and peak do not reproduce from the logs Entry 17
   checked. The correction raises the slowdown share and leaves the reading unchanged (Entry 17,
   erratum 9).

   Every timing-run reference, and so every planning number, was therefore measured in the
   throttled regime most of the grid ran in. The 1-epoch shape-run references were measured
   cold instead, so a long run's throughput ratio against them comes out lower (Entry 17). The
   thermal regime changed on purpose once, late in P5, when the laptop's rear was raised; the
   last 26 trained P5 rows and all of P6 ran with no software slowdown (§D.4.4, incident 9;
   Entries 18, 19, 21).
3. **A clock derate in the weekly thermal summaries.** The derate is the median busy SM clock
   divided by the re-bench's cold clock. It is a clock ratio, so it differs from D, which is a
   throughput ratio.

   | Summary | Window (UTC) | Median / p95 temperature | Derate |
   |---|---|---|---|
   | at the P2 gate (Entry 15) | 2026-11-14T14:51Z to 2026-11-21T14:51Z | 75 / 75 °C | 0.9574 |
   | at the P3 gate (Entry 16) | 2026-11-14T21:54Z to 2026-11-21T21:54Z | 75 / 75 °C | 0.9697 |
   | at the P4 gate (Entry 17) | 2026-11-24T03:54Z to 2026-12-01T03:54Z | 75 / 75 °C | 0.8895 |
   | at the P5 gate (Entry 19) | 2026-11-25T22:28Z to 2026-12-02T22:28Z | 74 / 75 °C | 0.9509 |
   | at the P6 gate (Entry 21) | 2026-11-26T07:15Z to 2026-12-03T07:15Z | 74 / 75 °C | 0.9755 |

   The windows are the seven days before each gate's summary, so consecutive windows overlap
   (P2 with P3, and P4 with P5 and P6), and P4 work between the P3 and P4 windows falls in none
   of them (Entry 17). They are not an independent weekly series. Why the derate moved:
   - *P4, lower.* Mostly the workload mix: the SpeechCommands shapes run at lower SM clocks than
     the time-series and AudioMNIST shapes at the same thermal and power point, as their P1
     pilots already did. Partly the sweep row clamped to 20 W (§D.4.4, incident 4; Entry 17).
   - *P5, back up.* The tabular shapes run at higher clocks, and after the laptop's rear was
     raised the last Arm S finals ran with no software slowdown (Entry 19).
   - *P6, higher still.* All six anchor runs ran with no software or hardware slowdown (Entry 21).

   None of them shows slowdown eating into the reserve: every gate's projection stayed within
   240 h (§D.2.3).
4. **Throughput checks.** There are two, and they act differently:
   - *The 60 % alert.* An in-loop alert logs an event if a run's img/s stays below 60 % of its
     pilot rate for more than 30 min. It never stops anything.
   - *The 75 % halt.* After every grid run, the queue compares the run's mean training
     throughput with its pilot rate, and halts the queue if the ratio is below 0.75 (05 §5.5
     item 5; 02 §8.7).

   | Phase | Checks | Minimum ratio | Median | Maximum | Halts / alerts |
   |---|---|---|---|---|---|
   | P2 | 108 | **0.979** | 1.233 | 1.810 | 0 / 0 |
   | P3 | 36 | **0.903** | 0.996 | 1.040 | 0 / 0 |
   | P4 | 36 | **0.2455** (the halted row); 0.871 over the other 35 | 0.907 (the other 35) | 1.033 | 1 / 1 |
   | P5 | 108 | **0.681** | 0.953 | 1.062 | 2 / 0 |
   | P6 | 6 | **1.028** | 1.030 | 1.119 | 0 / 0 |

   A ratio above 1 means the run trained faster than its pilot reference. The halt is
   one-sided, so only the minimum matters for it.
   - *P2.* Entry 15 printed the median as 1.231, the lower of the two middle values. The median
     of the 108 ratios is 1.233 (Entry 17, erratum 8).
   - *P4.* The halted row was an LR-sweep point under the EC power clamp (§D.4.4, incident 4).
     Its trainer had already raised the 60 % alert. The two rows that ran partly on battery
     (incident 5) passed at 0.874 (Entry 17).
   - *P5.* Both halts were helena-b1 Arm S finals under the driver's software slowdown, at 0.7368
     and 0.6814 (incidents 8 and 9). The 26 trained rows after the laptop's rear was raised ran
     at 1.023–1.054 (Entries 18, 19).
   - *P6.* All six checks passed, with no thermal event (Entries 20, 21).
   - Entries 17–21 do not count the 60 % alerts of P4–P6, so those counts are the
     `throughput_alert` events in the runs' `events.jsonl`: one in P4, the halted row's (which
     Entry 17 records), and none in P5 or P6. The same files hold one throughput check per
     trained row, 36, 108 and 6, as in the table. Arm R, cap and LR-selection rows have no
     throughput check, so the counts are of trained rows.

**The cooldown rule.** If hardware slowdown persists for more than 10 min, the queue inserts a
15-min idle gap between runs, never inside one. A pause inside a run would distort the GPU-seconds
the compute matching reads. As of 2026-11-30 the rule had never fired, in agreement with the
absence of hardware slowdown. P6 also ran with 0 % hardware slowdown (Entry 21). Entries 18
and 19 name only software slowdown for P5, and the runs' records agree: none of the 11,556
GPU-log samples of P5's 135 GPU runs shows hardware thermal slowdown (`gpu_log.csv`), and no
P2–P6 run logged a cool-down request (`events.jsonl`). The cool-downs in P5 are a
different mechanism: the investigator's ruling that each heat halt gets a cool-down (CPU below
60 °C and GPU below 55 °C for 60 s) and then a relaunch, with no hold (Entries 18, 19; §D.4.4).
The P6 smokes and launch likewise started only after a cool-down (Entries 19, 20).

**The P4 relaunch.** The GPU read 49 °C idle at the relaunch.

---

## D.7 What a reader needs to re-run the study

**Hardware.** You need an NVIDIA GPU with at least 4 GB and bf16 support, 31 GB of RAM or more
(keep more than 10 GB free during training), about 60 GB of disk, and Linux with either
`elogind-inhibit` or `systemd-inhibit`. The queue refuses to start without one of them. Bitwise
agreement is claimed only on this machine: for the μ pipeline, and for training within torch's
deterministic-algorithms coverage as the resume tests exercise it (§D.3.1, §D.3.4). We have not
tested whether it holds on another card of the same type. Elsewhere, expect statistical agreement at best, and
expect Arm S to stop at different epochs, because its cap is measured GPU time (§7, threat I1).

**The steps.** Run every Python command as
`uv run --frozen --offline --no-sync python -I …` from the repository root.

1. **Get the code at a frozen tag.** Clone the release
   `[[TBD: release URL and tag, set at submission (D13, not yet ruled)]]`. The
   freeze tags are `prereg-v1` (μ and the predictions) and `prereg-v1.1` (the grid). Then check
   `sha256sum -c prereg/MANIFEST-v1.1.sha256`. Its 138 lines must all read OK.
2. **Build the environment.** Run `uv sync --frozen`. It installs Python 3.12 and
   torch 2.15.0+cu132 from the CUDA 13.2 index.
3. **Get the data.** Run `-m jepa_mu.data.registry fetch --all`, then `verify --all`. This is
   the only step that needs the network. It checks every dataset against its committed manifest
   in `data/manifests/` and takes about 12 GB.
4. **Reproduce μ.** Run `-m jepa_mu.mu.verify`. It reproduces every filed prediction byte for
   byte, in about 16–18 min of CPU.
5. **Record your environment.** Run `tools/env_baseline.py --record`. On your machine the
   fingerprint will differ from ours. That is expected, and it is recorded rather than hidden.
6. **Train, one phase at a time.**
   - `tools/smoke.py --phase pN --device cuda --i-confirm-gpu`. A phase may start only after its
     smoke has passed on the same commit.
   - Then `tools/runqueue.py --queue configs/queues/pNa.csv --lid inhibit`.
   - Use the committed configs and queues. Do **not** regenerate them: the tabular epoch caps
     and the micro-batches were fixed at G3 from this laptop's measurements, and PF07 refuses a
     regenerated config.
   - Commit nothing while a queue runs, because PF02 halts the queue when `HEAD` moves.
7. **Watch and gate.** `tools/status.py` prints one line per row. `tools/gate_block.py` renders
   each phase gate's checklist from the records.

**The expected cost.** 77.062 h of charged wall time through P6, and 77.366 h with D26's
re-measurement after it (§D.2.3). No single run exceeds 3.105 h: the longest,
`p6-cifar100-b3-jepa-s0`, charged 11,176 s in one attempt (`results/budget.csv`). The calendar
time at our rate was 12 days 15 h, from P2's queue launch on 2026-11-20 at 19:45:24Z (Entry 14)
to the end of P7's row on 2026-12-03 at 10:55:07Z (Entry 22), both by the laptop's clock,
including the outages in §D.4.4.

**What we release.** `[[TBD: the release's place and form, set at submission (D13, not yet
ruled)]]`:

- the code at the freeze tags;
- the frozen pre-registration with its manifests and GitHub receipts;
- `results/` with the budget, the GPU logs, every run's records and the gate ledger;
- every run directory's logs and kept weights;
- the determinism record (§D.3.5).

---

## Why it's written this way

*A note for the reader of this draft (the investigator), not for the paper.*

- **It is an audit trail, not a brochure.** A pre-registered study's credibility rests on a
  reader being able to check that nothing moved after the data that could have moved it. So
  every engineering number here points to the ledger entry or file it came from. Where no
  record exists (the P4 smoke's checkpoint bytes), the text says so instead of guessing.
- **Failures are listed beside successes, on purpose.** The blind determinism check, the three
  smoke defects, the OOM kill the operator caused, and the 200-hour idle outage all
  appear. A reproducibility appendix that lists only what went right reads as advertising.
  Disclosing the failures shows what the safeguards caught, and it is how we earn trust at
  this scale.
- **Every claim is paired with its scope.** "Bitwise on this machine" is a different claim from
  "reproducible anywhere". §D.3.1 states the narrow version and says plainly what is not
  claimed. §D.3.5 ends with what the evidence does not establish, because a reviewer will ask.
- **GPU time and calendar time are kept apart.** The interruptions cost minutes of GPU and days
  of wall clock. Conflating the two would either inflate the budget or hide the operational
  lesson, namely that nothing relaunches a dead queue.
- **Each mechanism comes with its reason.** Examples are epoch-boundary checkpoints, the atomic
  rename and the fingerprint outside the hash. Each "because" is there so that a reader who
  wants to re-implement a part knows which details carry weight and which are incidental.
