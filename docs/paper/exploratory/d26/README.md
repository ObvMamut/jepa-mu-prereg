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
- **Nothing is written under `results/`, `runs/`, `configs/` or `prereg/`.** The run directory
  is a `tempfile.TemporaryDirectory`, the sidecar's all-runs log included, and it is deleted
  when the cell ends. `--out` is refused if it is the repository root, or lies in `results/`,
  `runs/`, `configs/` or W1's directory.

## Every difference from a real run, and its expected effect on the share

| # | Difference | Inside the bracket? | Expected effect on the share |
|---|---|---|---|
| 1 | **Horizon:** the first `W + N` = 220 steps from a fresh init, not the whole run. With seed 0, these are the same init, data order, masks and LR (`loop.py:547`: the schedule comes from `schedule_epochs`, unchanged) as the real final's first 220 steps. | yes | **None expected.** Step compute depends on tensor shapes, not on weight values or the LR. The draw depends only on the frozen mask spec and the generator. |
| 2 | **Stop rule:** `max_steps = 220`, `hfix = False`, `plateau_stop = False`, in memory. The loop requires `hfix` off with `max_steps`, and the plateau stop could end a tiny-`spe` cell early. | no: decided after the epoch's last bracket (`_stop_reason`, `loop.py:886`) | **None.** These decide only *when* the run stops. |
| 3 | **No cadence snapshots.** A `max_steps` run takes only its final snapshot (R12, `loop.py:555-557`). A real final snapshots after step 0, at each quarter-epoch up to epoch 5, then every 5 epochs. Each snapshot synchronizes, so the next step starts on an idle GPU, and its draw cannot hide behind the previous step's tail. | the snapshot no; its effect on the next bracket yes | **Up, if at all, and small.** On a drained step the whole draw adds to the bracket, so that step's `step_ms` is longer and its share lower. Missing those steps raises the measured share a little. They are a small minority of a real run (about 20 + epochs/5 steps out of thousands), and the median barely moves. Validation drains the GPU the same way, and it is **kept**, once per epoch as in a real run, so `epoch_first` steps are measured. |
| 4 | **Warm-up excluded:** the first `W` = 20 steps carry one-time costs (lazy CUDA module loading, cuBLAS/cuDNN handles and workspaces, the caching allocator's growth). | yes, in both runs | **None on the median.** In a real run these are 20 of thousands of steps. They are recorded in `steps_raw.csv` (`measured = False`). |
| 5 | **Run directory in a temp dir** (tmpfs here), not `runs/` on disk. Checkpoints (`min_interval_s` 600) are not reached inside a cell, except the stop's. | no | **None.** Log and checkpoint writes happen between brackets. |
| 6 | **No queue:** no heartbeat writer (`beat` is a no-op; the loop calls it after `meter.stop()`), no preflight, no `meta.json`. The child runs as `sys.executable -I remeasure.py`, the same venv interpreter, rather than through `uv run`. | no | **None.** In the real grid the queue ran its CPU stages synchronously *between* GPU runs, so the host was otherwise idle during a run, as it is here if nothing else runs. |
| 7 | **Instrumentation cost.** Per step, the wrapper adds two `perf_counter_ns`, two `thread_time_ns`, one `sched_getcpu`, a list append and, on CUDA, one event record; the meter subclass adds one list append. | yes | **Down, by under 0.01 % of the share.** These take a few µs; the getcpu and the extra event fall after the timed draw but inside the bracket, while steps take ≥ 50 ms. |
| 8 | **Thermal state.** The real finals ran throttled: in their sidecar summaries, 65-100 % of busy samples had a thermal slowdown, with a median SM clock of 1057-1402 MHz. A cell that starts cooler clocks higher. | yes | **Up.** A faster GPU shortens a GPU-bound step, while the host draw is unchanged. The re-measured share would then overstate the real runs' share, i.e. lean toward a larger E5 effect. `env.json` records each cell's GPU temperature, SM clock and power at start and end, the sidecar's thermal summary, and the real final's mean bracket (`final_mean_bracket_ms`, its `gpu_s / steps`) beside the measured median bracket, so the size of the gap is visible. |
| 9 | **Core placement and host load.** The draw is host code, and its time depends on the core (W1's P and E readings) and the load. The real runs did not record their core. | yes | **Either way.** The main thread's core is sampled after every draw (`cpu`, `core_class`); `env.json` counts steps by core class, and the parent warns when any measured step drew on an E-core. Keep the machine otherwise idle while it runs. |

What is **not** different: the arm, the config, the seed, the data, the micro-batch, the dtype,
the determinism flags, the loader, the per-epoch validation, the sidecar, the throughput guard
(alert-only, `loop.py:98-107`) and the bracket itself.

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
- **Before a cell starts**, its estimate is added to the running total:
  `60 s + 220 × Arm P's reference step × 1.5`. If that would pass `--max-gpu-h`, the cell and
  every remaining cell are refused, and the run exits 4.
- **A running cell** is killed at the cap, and at 10 min (a hang). The kill goes to its whole
  process group: the child, its loader workers and its sidecar.
- **`<out>/budget.jsonl`** logs every attempt: one `start` row before launch, one `end` row
  after exit.
  - A re-run with the same `--out` **resumes**. It skips the cells already measured and charges
    every earlier attempt.
  - An attempt whose parent died is charged its child's own wall time if the child finished,
    else its estimate.
  - A re-run with other settings (steps, warm-up, root, data root, dry run) is refused.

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
| `env.json` | The setup: argv, the script's sha256, the commit and whether the tracked tree was clean, the torch, CUDA and cuDNN versions, the GPU name and driver (`nvidia-smi` through NVML), the CPU model and core classes, the settings, the budget totals, and per cell its config and derived files with their sha256, the settings and the changed fields, the outcome, the thermal readings, the core counts and the medians. |
| `digest.txt` | The sha256 of every file above, plus `cells/*.json` and `budget.jsonl`. |
| `cells/<cell>.json` | The child's raw record: every step. |
| `logs/<cell>.log` | The child's output. |

`--cpu-dry-run` (tests only) runs the same parent/child path on the CPU, at 1 + 2 steps by
default. It can never feed E5:
- its share file is `fractions_remeasured.DRY_RUN.csv`, with a leading `dry_run` column;
- its `stat` values are `dry_run_median` and so on, so E5 finds no `median` row and reads
  nothing.

## Running it (the controller)

From the main checkout after the merge, with the machine otherwise idle (no queue and no tests
running) and the laptop's rear raised (the thermal clamp):

```
CUDA_VISIBLE_DEVICES=0 uv run --frozen --offline --no-sync python -I \
    docs/paper/exploratory/d26/remeasure.py \
    --root /home/mamut/all/programming/JEPA-RESEARCH \
    --out docs/paper/exploratory/d26/out
```

- **An optional pilot** (≈ 2 min) uses the same `--out` with `--cells sc35__b3`. The ledger
  counts it, and the full run then skips the cell.
- **If the run is interrupted**, run the same command again: finished cells are kept and
  charged.
- **Exit codes:**
  - 0: all requested cells were measured.
  - 2: a usage refusal, before anything runs. The causes are: CUDA hidden without
    `--cpu-dry-run`; a bad `--out`; a cell outside the 24 or without its config; a missing
    throughput reference; an `--out` measured with other settings.
  - 3: a cell failed; see `logs/<cell>.log`.
  - 4: the budget guard stopped the run.

  Whatever was measured is written in every case but 2.
- **Then** commit `out/` under `docs/paper/exploratory/d26/` and run E5 with
  `--fractions-remeasured docs/paper/exploratory/d26/out/fractions_remeasured.csv`.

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
- the budget guard, the ledger and the kill at the limit;
- every refusal;
- a two-cell CPU dry run over fake data, including resume.

On the CPU nothing exercises the real CUDA events, the sidecar's `nvidia-smi` sampling, or the
GPU's timing itself. Those are the controller's run.
