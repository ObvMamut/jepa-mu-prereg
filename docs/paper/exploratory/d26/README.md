# D26: the GPU re-measurement of Arm P's mask-draw share (E5, reading G)

> **Exploratory (pre-declared 2026-11-30); never a verdict.** The analysis is
> `docs/paper/exploratory-plan.md` §6b, with its D26 note (2026-12-03, written before any
> result). The script measures timing only. It reads no benefit, verdict or accuracy value, and
> it moves no verdict.

## Why this exists

Arm S's compute cap, `cap_S`, is Arm P's GPU-seconds. Arm P draws its masks **on the host,
inside** the bracket that charges those seconds. So part of `cap_S` is CPU time that Arm S never
spends. E5 asks whether Arm S would stop earlier, or select another checkpoint, if `cap_S` were
reduced by that share. It replays Arm S's frozen stop rule with `cap_S × (1 − f_cell)`.

E5's first run used W1's share (`../w1/`): the mask draw timed **on the CPU alone**, divided by a
**reference** step time from `results/throughput_ref.csv`. Under reading P that run flagged
cells (`readings.P.d26_flags_cells = true`). The flag fires D26, the user's pre-approved GPU
re-measurement: "at most 2 GPU-h, after P6, from the reserve".

This script measures both terms of the share **in the same step of Arm P's real training run on
the GPU**. Its output, `fractions_remeasured.csv`, is E5's reading G:

```
e5.py ... --fractions-remeasured <out>/fractions_remeasured.csv
```

## What one step's share is

```mermaid
sequenceDiagram
    participant L as loop.py (_epoch)
    participant M as GpuSecondsMeter
    participant J as JepaArm.train_step
    participant G as GPU stream
    L->>M: meter.start() (loop.py:786): start event
    M->>G: record start
    L->>J: train_step(values, y, k) (loop.py:788)
    J->>J: mask_indices(spec, rng_mask, n) (jepa.py:238), host, timed: (a) mask_ms
    Note over J,G: D26 records an event here (CUDA only): mask_exposed_ms
    J->>G: forward, backward, optimizer, EMA
    L->>M: meter.stop() (loop.py:794): end event
    M->>G: record end
    Note over M,G: (b) step_ms = start.elapsed_time(end), the pair the trainer sums (loop.py:807)
```

- **(a) `mask_ms`** is the wall time of the very `mask_indices` call that `JepaArm.train_step`
  makes (`src/jepa_mu/train/jepa.py:238`).
  - Python looks the name up at call time in `jepa_mu.train.jepa`'s globals. It was bound there
    by `from jepa_mu.train.data import … mask_indices` (`jepa.py:84`).
  - The script replaces exactly that attribute with a `functools.wraps` wrapper, and restores
    it afterwards, also on an exception.
  - The wrapper calls the original with the same arguments and returns its result untouched.
    It reads `time.perf_counter_ns` around the call, and `time.thread_time_ns` as W1 did.
  - Validation masks come from `data.py`'s own `mask_indices` (`build_val_masks`), so they are
    never counted.
  - Nothing else in `jepa.py` calls the name. The script checks that there is exactly one draw
    per bracket, and refuses the cell otherwise.
- **(b) `step_ms`** is the step's time inside the bracket the trainer charges, measured the way
  the trainer measures it.
  - `_Training._epoch` brackets each optimizer step: `meter.start()`, `arm.train_step(...)`,
    `meter.stop()` (`src/jepa_mu/train/loop.py:786-794`).
  - `GpuSecondsMeter` (`src/jepa_mu/train/checkpoint.py:396-451`) records one pair of CUDA
    events per bracket. `epoch_total()` synchronizes once per epoch, sums `elapsed_time` over the
    pairs, and forgets them (`loop.py:807`).
  - The loop looks the class up at `loop.py:620`, where the script swaps in a subclass. Every
    method of the subclass is the base's. Its `stop()` calls `super().stop()`, then keeps a
    reference to the pair just appended.
  - Each step's value is therefore the `elapsed_time` of **the very events the trainer sums**.
    A check per cell proves they partition the charge: their sum equals the run's own `gpu_s` to
    a relative tolerance of 1e-9. A cell that fails the check is refused.
- **The share** is `100 × mask_ms / step_ms`, **per step**. Each cell's `median`, `mean` and
  `p90` are those statistics over its measured steps, the warm-up excluded. W1's own functions
  compute them: `statistics.median`, `statistics.fmean`, and the nearest-rank p90 of
  `w1/bench_masks.py`.
  - The share's statistic is taken over the paired per-step shares, not as a ratio of two
    statistics.
  - `cap_S_inflation_pct` is W1's `100 × mask / (step − mask)`, per step, then the same
    statistic.

### Why the share can overstate the inflation, and the diagnostic that shows by how much

The start event is timestamped when the GPU **reaches** it in the stream. If the previous step's
optimizer and EMA kernels are still running at `meter.start()`, the host draws the masks while
they run, and only the draw's **exposed** part lengthens the bracket. The share, as the brief
defines it, counts the whole draw. It is therefore an upper bound on the draw's real
contribution to `cap_S`.

On CUDA the script records one extra event right after the draw. **`mask_exposed_ms`** is the
time from the bracket's start event to that event, so `mask_exposed_ms ≤ mask_ms` up to host
launch latency. The gap between them is the overlap that W1's summary could only assume (4 ms,
`w1/summarize.py`). E5 does not read `mask_exposed_ms`; it is a diagnostic beyond the brief,
written to `steps_raw.csv` and summarised per cell in `env.json`.

## How a cell is run (faithfulness)

```mermaid
flowchart LR
    P["parent: checks, plan, budget, ledger"] -->|"fresh process per cell (runner.queue's child_env)"| C["child: set_process_env, then torch"]
    C --> R["read_frozen_config + derived LR (the real P seed-0 final)"]
    R --> H["cut the horizon in memory: max_steps = W+N, hfix off, plateau_stop off"]
    H --> T["runner.run.train_arm: load_train_data, JepaArm, run_training (temp run dir; sidecar on)"]
    T --> O["out/cells/(cell).json: one record per step"]
    O --> P
```

- **The cell's real final.** For each of the 24 grid cells the run is its Arm P seed-0 final,
  `{phase}-{dataset}-{bb}-jepa-s0`, the phase from `runner.grid.cell_phase`.
  - It is read through the runner's own reader (`runner.sweep.read_frozen_config`), with the
    derived LR merged.
  - The script checks the run's arm, kind, seed, cell and batch.
  - Before anything runs, the committed config and derived file are compared byte for byte
    with the final's run-directory copies (`runs/<id>/config.yaml`, `derived.json`), as E5's
    `check_run_copies` does: a difference is refused (exit 2). All 24 were identical on
    2026-12-03.
  - It is trained through the runner's own step 7, `runner.run.train_arm`. That builds the data
    (`load_train_data`), `JepaArm`, the identity, and `train.loop.run_training`.
  - So the model, optimizer, data path, mask spec, micro-batch 256, bf16 autocast, determinism
    flags, loader (4 persistent workers, pinned memory) and seed key are all the final's own.
- **One fresh process per cell**, as the queue launches each grid run. This is also required:
  the loop refuses to fork its loader workers once CUDA is initialized (`loop.py:646`).
  - The child's environment is `runner.queue.child_env`'s (`TZ=UTC`,
    `CUBLAS_WORKSPACE_CONFIG=:4096:8`, the start commit), plus the caller's
    `CUDA_VISIBLE_DEVICES`.
  - The child calls `runner.run.set_process_env` before torch loads. It makes no CUDA call
    before `run_training`.
- **The GPU sidecar** (`runner.run.gpu_sidecar`, i.e. `monitor.gpu_log`) runs beside each cell
  as in a real run. Its thermal summary (`runner.run.thermal_summary`) goes into `env.json`.
- **The launch preconditions of a real final** are checked before **each** cell with the
  runner's own code, not a copy of it: `runner.preflight.CHECKS` (`preflight.py:559`) entries
  PF09 `_pf09_ac_power` (`:499`, on AC power), PF10 `_pf10_gpu_idle` (`:516`, no compute
  process on the GPU: another job, or a trainer left by a killed run) and PF11
  `_pf11_fingerprint` (`:532`, the env fingerprint equals `results/env_baseline.json`: driver,
  torch, CUDA, cuDNN, packages), with the context `runner.run.preflight_context` builds
  (`run.py:681`), reported with `_fail_line` (`preflight.py:594`). Every final passed them at
  its start. A failure launches nothing, is logged as a `launch_refused` ledger row, and stops
  the run with exit 5. The parent never touches the CUDA driver itself (it asks a throwaway
  process whether CUDA is visible), so PF10 can never see it.
- **One run per `--out`.** The parent holds `<out>/.lock` for its whole life
  (`runner.run.try_exclusive_lock`, `run.py:563`) and passes the lock's open file to each
  cell's process. A second parent refuses (exit 2) while either is alive, so a pilot still
  running, or a cell orphaned by a killed parent, can never have a second trainer started
  beside it.
- **Signals.** SIGTERM and SIGHUP stop the parent cleanly: the running cell's process group is
  killed, its attempt is closed in the ledger (`cause: interrupted`), and the lock is released.
  A SIGHUP the launcher set to be ignored (`nohup`) stays ignored.
- **Nothing is written under `results/`, `runs/`, `configs/`, `src/`, `prereg/` or
  `data/`.** The run directory is a `tempfile.TemporaryDirectory`, the sidecar's all-runs log
  included, and it is deleted when the cell ends. `--out` is refused if it is the repository
  root, if it lies in `results/`, `runs/`, `configs/`, `src/`, `prereg/`, `data/` or W1's
  directory, or if it holds files but no `budget.jsonl` (it is then not an earlier D26 output:
  E5's `out/`, say, whose `digest.txt` it would overwrite).

## Every difference from a real run, and its expected effect on the share

| # | Difference | Inside the bracket? | Expected effect on the share |
|---|---|---|---|
| 1 | **Horizon:** the first `W + N` = 220 steps from a fresh init, not the whole run. With seed 0, these are the same init, data order, masks and LR (`loop.py:547`: the schedule comes from `schedule_epochs`, unchanged) as the real final's first 220 steps. | yes | **None expected.** Step compute depends on tensor shapes, not on weight values or the LR. The draw depends only on the frozen mask spec and the generator. |
| 2 | **Stop rule:** `max_steps = 220`, `hfix = False`, `plateau_stop = False`, in memory. The loop requires `hfix` off with `max_steps`, and the plateau stop could end a tiny-`spe` cell early. | no: decided after the epoch's last bracket (`_stop_reason`, `loop.py:886`) | **None.** These decide only *when* the run stops. |
| 3 | **No cadence snapshots.** A `max_steps` run takes only its final snapshot (R12, `loop.py:555-557`). A real final snapshots after step 0, at each quarter-epoch up to epoch 5, then every 5 epochs. Each snapshot synchronizes, so the next step starts on an idle GPU, and its draw cannot hide behind the previous step's tail. | the snapshot no; its effect on the next bracket yes | **Up, if at all, and small.** On a drained step the whole draw adds to the bracket, so that step's `step_ms` is longer and its share lower. Missing those steps raises the measured share a little. They are a small minority of a real run (about 20 + epochs/5 steps out of thousands), and the median barely moves. Validation drains the GPU the same way, and it is **kept**, once per epoch as in a real run, so `epoch_first` steps are measured. |
| 4 | **Warm-up excluded:** the first `W` = 20 steps carry one-time costs (lazy CUDA module loading, cuBLAS/cuDNN handles and workspaces, the caching allocator's growth). | yes, in both runs | **None on the median.** In a real run these are 20 of thousands of steps. They are recorded in `steps_raw.csv` (`measured = False`). |
| 5 | **Run directory in a temp dir** (tmpfs here), not `runs/` on disk. Checkpoints (`min_interval_s` 600) are not reached inside a cell, except the stop's. | no | **None.** Log and checkpoint writes happen between brackets. |
| 6 | **No queue:** no heartbeat writer (`beat` is a no-op; the loop calls it after `meter.stop()`), no `meta.json`, and of the runner's preflight only the launch checks (PF01-PF08 check the tree, the tag, the manifests and the disk; the configs are compared with the finals' own copies instead). The child runs as `sys.executable -I remeasure.py`, the same venv interpreter, rather than through `uv run`. | no | **None, given the preconditions now enforced:** before each cell, PF09 (AC power), PF10 (no other compute process on the GPU) and PF11 (driver, torch, CUDA, packages = the baseline), as for every final, and the `--out` lock against a second trainer. The queue added no concurrent CPU work during a final; other host load during the finals is **unrecorded**. Here the load average and available memory are logged at each cell's start and end (`host` in the ledger and `env.json`). |
| 7 | **Instrumentation cost.** Per step, the wrapper adds two `perf_counter_ns`, two `thread_time_ns`, one `sched_getcpu`, a list append and, on CUDA, one event record; the meter subclass adds one list append. | yes | **Down, by under 0.01 % of the share.** These take a few µs; the getcpu and the extra event fall after the timed draw but inside the bracket, while steps take ≥ 50 ms. |
| 8 | **Thermal state.** The real finals ran throttled: 65-100 % of their busy samples had a thermal slowdown, at a busy median of 74-75 °C and SM clocks of 1057-1402 MHz (each final's `gpu_log.csv`). On this laptop the CPU and the GPU share cooling and power (the EC clamps near 90 °C). The cells run back to back in `results/cells.csv` order (alphabetical by dataset, b1-b3), so later cells run hotter. | yes | **Net direction unknown.** GPU side **up**: a cooler GPU clocks higher and shortens a GPU-bound bracket while the draw is unchanged. CPU side **down**: a cooler CPU package draws the masks faster (W1's P/E readings show how sensitive the draw is to core speed), and host-bound steps shorten too. Which side wins is not known in advance. It is read per cell from the pre-declared conditions comparison (next section), which is disclosed and never used to adjust, drop or re-run a cell. |
| 9 | **Core placement and host load.** The draw is host code, and its time depends on the core (W1's P and E readings) and the load. The real runs did not record their core. | yes | **Either way.** The main thread's core is sampled after every draw (`cpu`, `core_class`); `env.json` counts steps by core class, and the parent warns when any measured step drew on an E-core. `mask_cpu_over_wall_median` (the draw's thread CPU time over its wall time) falls below 1 when the draw was preempted. Keep the machine otherwise idle while it runs. |
| 10 | **Code version.** The finals ran at `8578bfd` (p2), `75e3b2e` (p3), `5b64eab` (p4) and `3583f69` (p5). Since then, the only change under `train/`, `models/`, `data/`, `utils/`, `runner/run.py`, `monitor/` and `uv.lock` is `loop.py`'s determinism-warning routing (X100, `926c039`): `run_training` now passes the fused-attention backward's warn-only message through an `"always"` filter and a regex in `route()` (`loop.py:365-389`) on every step, where p2-p4 let Python's default filter suppress it after the first time. p5's commit already had it. | yes | **None:** torch emits this warning once per process (one per process in all 15 p2-p4 finals' logs), in step 0, which falls inside D26's warm-up (re-review N1). Each final's `code_commit` and driver (its `meta.json`) are in `env.json`; all 24 finals ran on driver 595.112.07, which PF11 pins. |

What is **not** different: the arm, the config (byte-identical to the final's own copy), the
seed, the data, the micro-batch, the dtype, the determinism flags, the loader, the per-epoch
validation, the sidecar, the throughput guard (alert-only, `loop.py:98-107`), the launch checks
PF09-PF11, the environment fingerprint, and the bracket itself.

## How reading G is read (pre-declared 2026-12-03, before any GPU run)

The rule is the controller's ruling of 2026-12-03 on review I1. It is fixed here before the
script has run on the GPU, so that no choice is made after the values are seen.

1. **Reading G uses every cell as measured:** its `median` row of `fractions_remeasured.csv`.
   No cell is dropped, re-run or re-weighted because of the conditions below.
2. **Per cell, three things are reported side by side,** in `env.json`
   (`cells.<cell>.conditions`) and as columns of `summary.csv` (one row per cell, in the order
   the cells ran):
   - **step ratio** = the measured **mean** bracket over the measured steps / the real final's
     `gpu_s / steps` (`runs/<id>/train_summary.json`). Mean against mean, since the final's
     figure is a mean.
   - **clock ratio** = the measured busy median SM clock / the real final's busy median SM
     clock. "Busy" means utilization ≥ 50 % (`monitor.gpu_log.is_busy`), and both medians come
     from `monitor.gpu_log.summarize`:
     - the measured one over the cell's own sidecar `gpu_log.csv`;
     - the final's over the samples of its `runs/<id>/gpu_log.csv` up to its
       `train_summary.json` `end_utc`, i.e. its training without the GPU stage after it.

     For all 24 finals this recomputation equals the final's own `train_summary.json`
     `thermal.median_sm_clock_mhz` and `n_busy` (checked 2026-12-03). Both are kept in
     `env.json` (`final.busy`, `final.summary_thermal`).
   - **the GPU temperature:** the cell's busy median (sidecar), its start and end readings
     (idle: see "What env.json's GPU readings are"), and the final's busy median.
3. **The ratios are disclosed beside reading G** wherever reading G is reported.
4. **A cell is re-run only on a mechanical failure:** a refused sum check, a crash, or a failed
   launch check. A different value is never a reason.
   - The script enforces what it can. A cell with an accepted attempt in `budget.jsonl` is never
     measured again; even if its record is deleted, a re-run refuses (exit 2).
   - `env.json` lists every attempt per cell.

**Limits of the comparison, stated beforehand:**
- A cell's stepping lasts 12-57 s, and the sidecar samples every 10 s. A cell therefore has
  only a few busy samples (`n_busy`), and its busy clock is coarse.
- The finals' figures average over whole runs, while a cell sees its first 220 steps.
- The cell order and start times are in `summary.csv` (`order`, `start_utc`).

### What env.json's GPU readings are

- **`gpu_start` and `gpu_end`** are sampled by the parent just before a cell's process starts
  and just after it exits. Their SM clock and power are therefore **idle** values: only the
  temperature says something.
- **The busy readings** come from the sidecar's own log of the cell, as for a real run:
  - `busy` gives `n_busy`, `median_sm_clock_mhz`, `throttle_pct` and `median_temperature_c`;
  - `thermal` is `runner.run.thermal_summary` of the same rows.

## Defaults, and why

- **`--warmup 20`** covers the one-time costs of a fresh process (row 4) with margin. On this
  GPU they settle within the first few steps. 20 steps cost 1-5 s per cell.
- **`--steps 200`** is W1's own count (`N_CALLS = 200`), so both readings rest on 200 draws per
  cell.
  - For a median of 200 per-step shares, the distribution-free 95 % interval runs from the 86th
    to the 115th order statistic. That pins the median well inside the per-step spread.
  - The cost stays small: 220 steps take 12-57 s at the real finals' mean brackets (54-258 ms).
- **`--max-gpu-h 2.0`** is D26's approved ceiling.

## The budget guard

- **What is charged** is the wall time of each cell's process, from launch to exit. That covers
  start-up, data loading, validation and teardown, so it bounds the GPU's occupancy from above.
  The trainer's own bracketed seconds, which lie inside the charge, are reported beside it.
- **Before a cell starts**, its estimate and the kill's reserve are added to the running total:
  `60 s + 220 × Arm P's reference step × 1.5`, plus 30.5 s (the SIGTERM grace and one poll).
  If that would pass `--max-gpu-h`, the cell and every remaining cell are refused, and the run
  exits 4.
- **A running cell** is killed 30.5 s before the cap, so that its grace ends inside it: the cap
  holds strictly. It is also killed at 10 min (a hang). The kill goes to its whole process
  group: the child, its loader workers and its sidecar. A cell killed at the cap exits 4,
  not 3.
- **`<out>/budget.jsonl`** logs every attempt: one `start` row before launch, one `end` row
  after exit.
  - A re-run with the same `--out` **resumes**. It skips the cells already measured and charges
    every earlier attempt.
  - An attempt whose parent died is charged its child's own wall time if the child finished,
    else its estimate.
  - A re-run with other settings (steps, warm-up, root, data root, dry run) is refused.
- **The project's ledgers.** `env.json` `budget.charged_gpu_h` goes into the project's budget
  ledger and the gate ledger **by hand**: the script writes nothing under `results/`, and the
  plan says reading G's GPU-hours "come from the ledger".

**Expected GPU time for all 24 cells:**

| Estimate | GPU-min |
|---|---|
| Stepping: 220 steps × each cell's real-final mean bracket, summed over the 24 cells | 12.1 |
| Per-cell overhead (start-up, CUDA init, data load, validation, stop phase), 24 × 20-60 s | 8-24 |
| **Expected total** | **≈ 20-36** |
| Guard's upper estimate (the sum of what it checks before each cell) | 43.1 |
| Cap | 120 |

The slowest cell, `sc35__b3`, is about 57 s of stepping plus its overhead: under 2 min.

## Outputs (`--out`)

| File | What |
|---|---|
| `fractions_remeasured.csv` | W1's schema, its 9 columns in W1's order. Each cell has three `stat` rows, `median`, `mean` and `p90`; E5 reads only `median` and tolerates the others. `step_P_ms` is the measured bracketed step. `step_S_ms` is W1's own (Arm S's reference step from `throughput_ref.csv`). `p_source` is `d26_gpu_bracket`. E5 accepts it only with all 24 cells (it exits 2 on a missing cell). |
| `steps_raw.csv` | One row per step, the warm-up included and flagged. Columns: `cell_id, run_id, device, k, epoch, epoch_first, measured, mask_ms, mask_cpu_ms, step_ms, share_pct, cap_S_inflation_pct, mask_exposed_ms, cpu, core_class`. |
| `summary.csv` | One row per measured cell, in the order the cells ran: the median share (reading G's value), the ratio of sums `100 × Σmask / Σstep`, the median exposed share, and the pre-declared conditions (step ratio, clock ratio, temperatures, `n_busy`), with the attempt count and start time. |
| `env.json` | The setup: argv, the script's sha256, the commit and whether the tracked tree was clean, the torch, CUDA and cuDNN versions, the GPU name and driver (`nvidia-smi` through NVML), the CPU model and core classes, the launch checks, the settings, the budget totals, `notes` (how to read the readings), and `plan` (each cell's run id, its run-copy check, and its real final's facts). Per cell: its config and derived files with their sha256, the settings and the changed fields, the outcome, the idle start and end GPU readings, the busy conditions and thermal summary, the conditions, the core counts, the host's load, the launch checks, every attempt, the medians and means, and the bias diagnostics (`share_ratio_of_sums_pct`, the quantity that scales `cap_S`; `exposed_share_median_pct`, the slack of the share's upper bound; `mask_cpu_over_wall_median`). **Do not check the share file by recomputing it from its columns:** its median share is the median of per-step ratios, not `100 × mask_ms / step_P_ms` of its row. |
| `digest.txt` | The sha256 of every file above, plus `cells/*.json` and `budget.jsonl`. |
| `cells/<cell>.json` | The child's raw record: every step. |
| `logs/<cell>.log` | The child's output. |
| `.lock` | The run lock. It holds the last parent's pid and need not be committed. |

`--cpu-dry-run` (tests only) runs the same parent/child path on the CPU, at 1 + 2 steps by
default. It can never feed E5:
- its share file is `fractions_remeasured.DRY_RUN.csv`, with a leading `dry_run` column;
- its `stat` values are `dry_run_median` and so on, so E5 finds no `median` row and reads
  nothing.

## Running it (the controller)

From the main checkout after the merge, with the machine otherwise idle (no queue and no tests
running), on AC power, and with the laptop's rear raised (the thermal clamp).

**Run it detached**, in its own session, with its output redirected. The run takes 20-40 min,
longer than a foreground tool call or a terminal can be trusted to stay open:

```
cd /home/mamut/all/programming/JEPA-RESEARCH
setsid -f env CUDA_VISIBLE_DEVICES=0 uv run --frozen --offline --no-sync python -I \
    docs/paper/exploratory/d26/remeasure.py \
    --root /home/mamut/all/programming/JEPA-RESEARCH \
    --out docs/paper/exploratory/d26/out \
    > docs/paper/exploratory/d26/remeasure.log 2>&1 < /dev/null
```

- **While it runs:** the parent's pid is in `docs/paper/exploratory/d26/out/.lock`, and
  `flock -n docs/paper/exploratory/d26/out/.lock true` fails (exit 1) for as long as the
  parent, or a cell process it started, is alive. Watch it that way, not with `pgrep -f`.
- **To stop it:** send SIGTERM to that pid, after checking with the `flock -n` test above that the run is still alive (a dead parent's pid may have been reused). The running cell is killed and its attempt closed.
- **A PF11 failure** (the environment fingerprint differs from the baseline) needs a decision, not a retry: the driver or torch changed under the study.
- **Re-run only after the previous parent has exited.** The lock refuses a second one anyway.
- **An optional pilot** (≈ 2 min) uses the same `--out` with `--cells sc35__b3`. The ledger
  counts it, and the full run then skips the cell.
- **If the run is interrupted,** or stopped by a failed launch check after the cause is fixed,
  run the same command again: finished cells are kept and charged, and only unmeasured cells
  are measured.
- **Exit codes:**
  - 0: all requested cells were measured.
  - 2: a usage refusal, before anything runs. The causes are:
    - CUDA hidden without `--cpu-dry-run`;
    - a bad `--out`;
    - a cell outside the 24, or without its config;
    - a final whose run-directory copies differ from the committed config;
    - a missing throughput reference;
    - an `--out` held by another run, measured with other settings, or whose ledger shows a
      cell already measured.
  - 3: a cell failed; see `logs/<cell>.log`.
  - 4: the budget guard stopped the run.
  - 5: a launch check (PF09, PF10 or PF11) failed before a cell. Nothing was launched; the
    lines are on stderr and in the ledger.

  Whatever was measured is written in every case but 2.
- **Then:**
  - enter `env.json` `budget.charged_gpu_h` into the budget and gate ledgers;
  - commit `out/` under `docs/paper/exploratory/d26/`;
  - run E5 with `--fractions-remeasured docs/paper/exploratory/d26/out/fractions_remeasured.csv`,
    disclosing `summary.csv`'s ratios beside reading G.

## Tests

`tests/exploratory/test_d26.py` runs on the CPU. It covers:
- the share arithmetic and W1's statistics;
- the file's W1 header and stat rows, read back through **E5's own `read_fractions`**, imported
  from `e5.py` by path, on a synthetic 24-cell file;
- that a dry-run file is one E5 never accepts;
- that the wrapper is transparent: the same masks and the same RNG stream, and the real loop
  trains the same weights, logs the same rows and gives the same outcome. The brackets sum to
  the trainer's `gpu_s`;
- the CUDA bookkeeping, with fake events;
- the GPU-reading parser;
- the budget guard (with the kill's reserve), the ledger, the kill at the limit, and a cell
  killed at the cap giving exit 4;
- the child's refusals: a bracket off by 1 ms, a lost record, a stop other than max_steps, a
  draw as long as its step;
- the `--out` lock (a second run refuses; the child inherits the lock);
- the launch checks, through the runner's own PF09, PF10 and PF11 with faked sysfs and
  `nvidia-smi`: each failure stops the run before launching anything, and passing checks are
  recorded;
- SIGHUP and SIGTERM stopping the parent cleanly, a SIGHUP ignored under `nohup`, and the
  running cell's process group killed;
- the conditions against a fake final's run directory, the bias diagnostics, the run-copy
  check, and the rule that a measured cell is never measured again;
- every refusal;
- a two-cell CPU dry run over fake data, including resume.

On the CPU nothing exercises the real CUDA events, the sidecar's `nvidia-smi` sampling, or the
GPU's timing itself. Those are the controller's run.
