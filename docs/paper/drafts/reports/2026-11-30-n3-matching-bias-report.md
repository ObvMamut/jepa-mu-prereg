# W1: N3, the GPU-seconds bracket, and how much it over-allocates Arm S

**Status: DONE_WITH_CONCERNS.** Code read at main `5b64eab` (read-only). The CPU micro-benchmark ran
2026-11-30 ~11:00Z. No result data was read: not `runs/*`, `results/results.csv`, `results/interim/`,
`results/derived.csv` or `results/cell_budgets.csv`.

## Headline

- **N3 is real, and it is larger than "a few milliseconds".** Arm P draws its masks on the host,
  inside the GPU-seconds bracket. The bracket is a pair of CUDA events, and CUDA events count the GPU
  sitting idle. Arm P's per-step **sync before its optimizer step** means the mask draw cannot
  overlap the previous step's forward or backward pass. It can overlap only the leftover
  optimizer + EMA work that is still running on the GPU.
- **Bound, with the trainer's main thread on a P-core (the likely placement) and no overlap:** mask
  time is at most **7.6 % of Arm P's per-step time**, in the worst geometry (SC35 b2; 8.2 % at the
  p90). That inflates cap_S by up to **8.2 %** (8.9 % at the p90). By domain:
  - time series and audio (FordA, ElecDev, PenDigits, AudioMNIST, SC35): 4.2–7.6 %;
  - tabular (Adult, Helena, Jannis): ≤ 1.5 %;
  - the CIFAR-100 anchor: 2.6 %. The anchor has no Arm S, so this is budget only and does not touch
    matching.
- **Overlap is partial at most.** The draw can hide behind the previous step's optimizer + EMA work
  on the GPU. I estimate that work at about 2–4 ms; this is not measured. With full overlap, the
  time-series and audio worst cases fall to roughly 4.5–5.3 %, and tabular falls to about 0.
- **Unresolved stress case:** the same sampler pinned to an E-core is **3.3–3.6× slower**. That
  would mean up to 27 % (FordA b2). Whether production ever runs the main thread on an E-core is
  unknown. It costs nothing to check (see below).
- **Direction:** the bias always favours Arm S, so the benefit Δ = P − S is biased downward.
- **Recommendation:** a **disclosure with the stated bound**, plus a **log-only post-hoc check
  that needs no GPU and changes no protocol** (§5). A GPU measurement is needed only if that check
  finds Arm S primaries that would move.

---

## 1. What the pre-registration and specs define

**Prereg** (`prereg/preregistration.md:2024–2032`):

> **cap_S(cell)** = the mean over Arm P's 3 seeds of (pretrain GPU-seconds at the plateau stop
> + the GPU-seconds of the 9 probe fits of the primary checkpoint when probes run on the GPU,
> and 0 when they run on the CPU, as linear probes do) (A26). The unit is accumulated
> CUDA-event GPU-seconds bracketing forward, backward, optimizer step and EMA update;
> validation, snapshots, extraction and checkpoint writes are outside the bracket. *Why not
> wall clock:* this laptop sleeps. The cap is checked at epoch boundaries, and S stops at the
> boundary whose cumulative GPU-s is nearest cap_S […]

**Prereg A20** (`prereg/preregistration.md:1971`). This pin puts the mask draw in the main process:

> Each optimizer step's masks are drawn **in the main process** by one call per step,
> `sample(spec, rng_mask, 256)` (`simulate_multiblock_batch` for the anchor), before any
> micro-batch split, from the run's mask stream; workers never draw masks.

**Amendment 1, RD-C3** (`prereg/amendment-1-g3-grid-freeze.md:256–262`). It changes only *which*
GPU-s value each P seed contributes, not the bracket:

> Its GPU-seconds at its primary stop decision: e_p if the plateau fired, the cap epoch if
> `epoch_cap`, the divergence epoch if `diverged` (`primary_gpu_s` in the summary; for seeds 1
> and 2 it equals `RunOutcome.gpu_s`). The mean is still over 3 seeds.

No other part of amendment 1 redefines the GPU-s unit; I searched it for "GPU-s", "bracket" and
"CUDA-event".

**02-training §2.2** (`docs/architecture/02-training.md:444–458`):

> **Accounting unit: accumulated CUDA-event GPU-seconds**, measured as the sum of elapsed-time
> events bracketing each training step (plus probe-fit steps), persisted in every checkpoint. […]
> The event bracket encloses forward, backward, optimizer step and the EMA update. Validation,
> snapshots, extraction and checkpoint writes are outside it.

The "as built" paragraph there (`02-training.md:491–503`) restates RD-C3, `primary_gpu_s` and the
probe term of 0.

**06-engineering** (`docs/architecture/06-engineering.md:575–579`):

> GPU-seconds are the trainer's own accumulated CUDA-event time bracketing each step (canonical
> definition: `02-training.md` §2.2 — red-team harmonization 2026-11-09 […])

**The design intent: mask sampling was meant to be outside the bracket.**
- Red-team ruling 20 (`docs/architecture/99-redteam-report.md:76`) chose the event bracket
  *because* it "excludes dataloader/logging stalls that *differ between arms* (JEPA's mask sampling
  vs supervised loading)".
- 05 §5.4 (`docs/architecture/05-experiments.md:1097–1101`) repeats "excludes dataloader/logging
  stalls that differ between arms".
- The premise of that ruling was that mask sampling happens on the loader side, outside the
  bracket. A20 then pinned the draw to the main process, once per step. The code put that draw
  inside `train_step`, and the bracket wraps `train_step`. **This is the root cause of N3.** No
  spec text records that the premise stopped holding.

## 2. What the code measures

### 2.1 The mechanism: CUDA events, which count idle time

`GpuSecondsMeter` is in `src/jepa_mu/train/checkpoint.py:396–451`.
- `start()` and `stop()` each record a `torch.cuda.Event(enable_timing=True)` on the current stream
  (`:419–437`). `epoch_total()` synchronizes once on the last end event and sums `elapsed_time`
  (`:440–448`).
- The docstring (`:399–406`) states the semantics exactly. A pair measures the stream's elapsed
  time, "*including* any time the GPU sits idle inside the bracket (waiting for the host to enqueue
  work […])". It adds: "Data waits are excluded only if the caller places the bracket to exclude
  them: `start()` after the batch is ready".
- So the unit is **stream elapsed time**, not wall clock with a sync and not GPU-busy time.

### 2.2 What is inside the timed window

The loop is `src/jepa_mu/train/loop.py:756–782`:

| Line | Work | In the bracket? |
|---|---|---|
| 759 | `next(it)`: data loading, 4 persistent pinned workers (`configs/base.yaml:32–34`, `train/data.py:462`) | **no** |
| 760–761 | `lr_at`, `set_lr` | no |
| 762 | `meter.start()` | (start event) |
| 764 | `arm.train_step(values, y, k)`: everything below | **yes** |
| 770 | `meter.stop()` | (end event) |
| 775–780 | heartbeat; cadence snapshot | no |
| 783–784 | `epoch_total()`, `gpu_s += …`; logged as `gpu_s_epoch` / `gpu_s_cum` at `:827–828` | — |

What runs inside Arm P's `train_step` (`src/jepa_mu/train/jepa.py:236–263`), in order:
1. **`:238` mask draw**: `mask_indices(self.data.mask_spec, self.rng_mask, n)`, with n = 256. This
   is host-only numpy and Python (`train/data.py:296–317` → `data/masks.py`), followed by
   `np.nonzero` and `torch.from_numpy` into index tensors (`data.py:285–293`).
2. **`:240` H2D copies.** `values` comes from pinned memory (an async DMA). The index tensors come
   from pageable memory, 24–128 KB per step, which means a small host-staged copy.
3. **`:243–244`** the teacher forward. **`:246–253`** the micro-batch forward and backward passes
   (micro_batch = 256 for all 366 grid configs, so there is one micro-batch).
4. **`:254` `float(total)`: a host↔GPU sync.**
5. **`:257` `clip_grad_norm_` and `float(norm)`: a second sync.**
6. **`:260–262`** `optimizer.step()` (foreach AdamW, no sync), `zero_grad`, and the EMA
   `teacher.update` (`models/ema.py:52–62`, `torch._foreach_lerp_`). These are enqueued
   asynchronously.

So yes, the bracket contains:
- the mask draw (Arm P only);
- the H2D copies (both arms);
- the forward and backward passes, the clip and the optimizer step (both arms);
- the EMA update (Arm P only);
- the idle gaps around both syncs (both arms).

Data loading is outside the bracket.

### 2.3 Where and when Arm P's masks are sampled

**In the main thread, inside the step, at the very start of `train_step`**, before any GPU work for
that step is enqueued (`jepa.py:238`). It is one call per optimizer step, from the run's stream-2
generator (`jepa.py:212`), as A20 requires. Masks are not drawn in a DataLoader worker
(`data.py:63–64`: "the permutation and the masks are drawn in the main process") and are not
precomputed.

### 2.4 Overlap or serialisation?

**Serialised, except for a short tail.**
- In step k−1, the syncs at `:254` and `:257` make the host wait until the GPU has finished all
  forward and backward work. After the last sync, only the optimizer step and the EMA update
  (`:260–262`) are enqueued.
- The host then runs `meter.stop`, the heartbeat, `next(it)`, `lr_at` and `meter.start`, and draws
  step k's masks.
- No kernel of step k can be enqueued until `mask_indices` returns, because the encoder needs the
  indices. The GPU is therefore idle during the draw once step k−1's optimizer + EMA tail has
  drained.
- Step k's start event is time-stamped when the stream reaches it, which is after that tail. So
  the in-bracket idle time attributable to masks is about **max(0, M − R)**, where:
  - M is the host time of the mask draw;
  - R is the part of the optimizer + EMA tail still pending on the GPU when the draw starts.

How big R can be is an estimate, not a measurement:
- With foreach AdamW, the optimizer reads and writes about 80 B per trainable parameter.
- Arm P trains 4.2–6.1 M parameters (encoder + predictor; `docs/architecture/01-model.md:327, 329,
  347, 349, 358, 360`).
- The EMA lerp adds about 12 B per encoder parameter.
- At about 150 GB/s effective, that is roughly 2–4 ms for the whole tail. The host also spends
  part of that time launching the optimizer and getting the next batch, so R ≤ the tail.
- **Consequence:** tabular masks (about 1 ms) may be mostly hidden. Time-series and audio masks
  (4–13 ms) cannot be. There is no true pipelining against forward or backward work.
- After a cadence snapshot and at the first step of every epoch, the tail has already drained, so
  R = 0 for those steps.

### 2.5 Arm S's window

Arm S's `train_step` is in `src/jepa_mu/train/supervised.py:255–279`. It does:
- the H2D copy of `values` and `y` (both pinned);
- the forward and backward passes and cross-entropy;
- the same two syncs: `float(total)` at `:271` and `float(norm)` at `:274`;
- the optimizer step.

There are no masks, no teacher and no EMA. Its first GPU work is enqueued immediately after
`meter.start()`, so S's bracket has **no host-only gap at its start**.

- **Shared by both arms and inside the prereg's own definition:**
  - the idle gaps after the two syncs;
  - the kernel-launch gaps.

  A CUDA-event bracket spanning forward → optimizer step (→ EMA) cannot exclude these, because they
  sit *between* the operations the prereg lists.
  - I disagree with the N3 note on this point. It lists the two syncs as extra to the definition. I
    read them as part of it. The arms differ in kernel count (P has the teacher, the predictor and
    gathers), but that difference is Arm P's GPU-s under the prereg's own definition.
- **Shared, but outside the literal definition:** the H2D copy of the input batch. It is the same
  bytes per step in both arms. Because S usually takes more steps per GPU-second, a shared per-step
  cost slightly *penalises* S. This second-order effect runs opposite to N3 and is sub-millisecond
  (an async pinned DMA). I did not measure it.
- **Asymmetric and outside the definition:** the mask draw, which is about 99 % of the asymmetric
  part, plus the index-tensor H2D copy (24–128 KB per step, microseconds). **This is the bias.**

## 3. How big: CPU micro-benchmark

**Method.** The script is `w1/bench_masks.py`. It calls exactly what `JepaArm.train_step` calls,
`mask_indices(MASK_SPECS[slug], rng, 256)`:
- n = 256 is the batch. The draw is one call per step, before the micro-batch split (A20), so the
  micro-batch size does not enter. All 366 grid configs have micro_batch 256.
- 5 warm-up calls, then **200 timed calls per geometry**, recording `perf_counter` wall time and
  `thread_time` CPU time.
- `CUDA_VISIBLE_DEVICES=`, `nice -n 19`, OMP/OPENBLAS/MKL = 1, `torch.set_num_threads(1)`. The
  script asserts that CUDA was never initialised.
- Pytest count was 0 before each run, and MemAvailable was 22 GB.
- The machine is an i7-12700H, governor `powersave`, with P-cores capped at 2.3 GHz and E-cores at
  1.7 GHz. CPU temperature was 48–54 °C. Software: Python 3.12.12, torch 2.15.0+cu132, numpy 2.3.5.
- There were three runs:
  - unpinned (it landed on a P-core: same numbers as the next run);
  - pinned with `taskset -c 2` (a P-core);
  - pinned with `taskset -c 14` (an E-core).
- Each run took about 11–30 s of single-core CPU.

**Denominator.** Taken only from `results/throughput_ref.csv`: step_P = 256 / img_per_s for
(slot, backbone, `jepa`, 256).
- That rate is images / `t_train_s`. It is **wall time** and includes `next(it)`
  (`loop.py:758–771`, `runner/throughput.py:23–28`). GPU-s per step is therefore slightly *below*
  step_P, so these shares are slightly understated.
- The b1 rows are steady-state timing medians. The b2 and b3 rows are single shape-run epochs.

### 3.1 Per-geometry mask cost (unpinned, which matches the P-core run)

| Geometry | Mask kind | T | Wall median (ms) | Wall p90 (ms) | CPU median (ms) | Index bytes/step |
|---|---|---|---|---|---|---|
| FordA | ts_span | 31 | 9.98 | 10.40 | 9.95 | 62 KB |
| ElecDev | ts_span | 12 | 4.26 | 4.51 | 4.25 | 24 KB |
| PenDigits | ts_span (2 ch) | 16 | 3.76 | 3.98 | 3.76 | 32 KB |
| AudioMNIST | spec_block | 64 | 12.99 | 14.08 | 12.95 | 128 KB |
| SC35 | spec_block | 64 | 13.03 | 13.98 | 13.00 | 128 KB |
| Adult | tab_subset | 14 | 0.87 | 0.88 | 0.87 | 28 KB |
| Helena | tab_subset | 27 | 1.02 | 1.02 | 1.01 | 54 KB |
| Jannis | tab_subset | 54 | 1.30 | 1.31 | 1.30 | 108 KB |
| CIFAR-100 (anchor) | multiblock | 64 | 5.53 | 5.65 | 5.52 | 120 KB |

Wall time ≈ CPU time throughout, so there was no contention. On an E-core
(`w1/bench_masks_ecore.csv`) every geometry is 3.3–3.6× slower, for example SC35 at 43.0 ms and
FordA at 36.2 ms.

### 3.2 Share of Arm P's step, per (slot, backbone)

`share` = M / step_P. `cap_S +` = M / (step_P − M) is the over-allocation of cap_S relative to a
mask-free bracket.

| Slot | bb | step_P (ms) | step_S (ms) | Source | Share, median | Share, p90 | cap_S +, median |
|---|---|---|---|---|---|---|---|
| forda | b1 | 159.65 | 121.67 | timing | 6.25 % | 6.51 % | 6.67 % |
| forda | b2 | 133.71 | 102.79 | shape | 7.47 % | 7.78 % | 8.07 % |
| forda | b3 | 186.78 | 93.96 | shape | 5.34 % | 5.57 % | 5.65 % |
| elecdev | b1 | 89.06 | 61.08 | timing | 4.78 % | 5.07 % | 5.02 % |
| elecdev | b2 | 65.24 | 39.41 | shape | 6.52 % | 6.92 % | 6.98 % |
| elecdev | b3 | 86.26 | 55.69 | shape | 4.93 % | 5.23 % | 5.19 % |
| pendigits | b1 | 145.02 | 72.93 | timing | 2.60 % | 2.74 % | 2.66 % |
| pendigits | b2 | 89.41 | 60.43 | shape | 4.21 % | 4.45 % | 4.40 % |
| pendigits | b3 | 96.54 | 65.56 | shape | 3.90 % | 4.12 % | 4.06 % |
| audiomnist | b1 | 234.77 | 182.10 | timing | 5.53 % | 6.00 % | 5.86 % |
| audiomnist | b2 | 173.62 | 92.45 | shape | 7.48 % | 8.11 % | 8.09 % |
| audiomnist | b3 | 235.42 | 125.29 | shape | 5.52 % | 5.98 % | 5.84 % |
| sc35 | b1 | 238.51 | 179.67 | timing | 5.46 % | 5.86 % | 5.78 % |
| sc35 | b2 | 171.22 | 90.50 | shape | 7.61 % | 8.16 % | 8.24 % |
| sc35 | b3 | 236.88 | 125.67 | shape | 5.50 % | 5.90 % | 5.82 % |
| adult | b1 | 84.06 | 62.41 | timing | 1.03 % | 1.04 % | 1.05 % |
| adult | b2 | 57.22 | 33.20 | shape | 1.52 % | 1.53 % | 1.54 % |
| adult | b3 | 84.94 | 49.63 | shape | 1.02 % | 1.03 % | 1.03 % |
| helena | b1 | 120.88 | 91.13 | timing | 0.84 % | 0.85 % | 0.85 % |
| helena | b2 | 87.67 | 51.74 | shape | 1.16 % | 1.17 % | 1.17 % |
| helena | b3 | 121.35 | 68.42 | shape | 0.84 % | 0.84 % | 0.84 % |
| jannis | b1 | 203.01 | 159.74 | timing | 0.64 % | 0.65 % | 0.65 % |
| jannis | b2 | 163.16 | 91.50 | shape | 0.80 % | 0.80 % | 0.81 % |
| jannis | b3 | 215.07 | 116.93 | shape | 0.61 % | 0.61 % | 0.61 % |
| cifar100 | b1 | 213.21 | — | timing | 2.60 % | 2.65 % | 2.66 % |
| cifar100 | b3 | 259.38 | — | shape | 2.13 % | 2.18 % | 2.18 % |

### 3.3 The bound per domain (worst backbone)

The columns are:
- **Upper:** zero overlap, P-core.
- **Lower est.:** the most overlap the optimizer + EMA tail could allow, taken as 4 ms (an
  estimate). The true value for P-core placement lies between the lower estimate and the upper
  bound.
- **E-core:** a stress case, the same arithmetic with E-core mask times.

| Domain | M median (ms) | Worst bb | Share of P step, upper (p90) | cap_S over-allocation, upper | Lower est. | E-core stress share |
|---|---|---|---|---|---|---|
| FordA | 9.98 | b2 | 7.47 % (7.78 %) | 8.07 % | 4.5 % | 27.1 % |
| ElecDev | 4.26 | b2 | 6.52 % (6.92 %) | 6.98 % | 0.4 % | 24.4 % |
| PenDigits | 3.76 | b2 | 4.21 % (4.45 %) | 4.40 % | 0 % | 15.3 % |
| AudioMNIST | 12.99 | b2 | 7.48 % (8.11 %) | 8.09 % | 5.2 % | 25.1 % |
| SC35 | 13.03 | b2 | 7.61 % (8.16 %) | 8.24 % | 5.3 % | 25.1 % |
| Adult | 0.87 | b2 | 1.52 % (1.53 %) | 1.54 % | 0 % | 5.5 % |
| Helena | 1.02 | b2 | 1.16 % (1.17 %) | 1.17 % | 0 % | 3.8 % |
| Jannis | 1.30 | b2 | 0.80 % (0.80 %) | 0.81 % | 0 % | 2.3 % |
| CIFAR-100 (no Arm S) | 5.53 | b1 | 2.60 % (2.65 %) | n/a: budget only | 0.7 % | 7.3 % |

b2 is always the worst backbone because it has the shortest Arm P step. The bias is constant per
step, so it is a constant fraction of each P seed's GPU-s, whatever epoch that seed stopped at.
cap_S is therefore inflated by about the same fraction.

For scale: the nearest-boundary stop rule already lets S's realised GPU-s miss cap_S by up to half
an epoch, a relative error of 1/(2·E_S). A 7–8 % over-allocation is larger than that slop whenever
an S run spans more than about 6 epochs. So the bias cannot be dismissed as within the protocol's
own granularity for time series and audio.

## 4. What the bias does to Δ

The bias weakly favours Arm S in every channel below, so Δ is biased downward. More GPU-s can only
add later candidate checkpoints, and S's primary is the best validation checkpoint.

1. **S finals stopped by `compute_cap`** may stop up to ≈ ε·E_S epochs later, where ε is the
   cap_S over-allocation fraction (the cap_S column in §3.3) and E_S is the S run's length in epochs.
2. **Plateau-stopped S finals** are affected only if the corrected, lower cap would have bound
   before their plateau.
3. **S sweep points** truncate at the first boundary ≥ cap_S/4 (`train/stopping.py:158–167`), so
   the LR selection may have been read 1–2 epochs late.
4. The **budget-censored flag** can change.
5. **Δ_fix** uses the same S primaries as Δ, so it inherits channels 1 and 2.

**The key fact for a cheap check.** Nothing in Arm S's training reads cap_S except the stop test:
- `compute_cap_gpu_s` is read only at `loop.py:874` (the stop decision) and at
  `supervised.py:198, 318–324` (config validation and summary fields);
- the LR schedule runs over the P epoch cap, not the realised stop;
- the data order and the plateau rule are cap-independent.

So a lower cap would only have **truncated the same trajectory**. Channels 1, 2 and 4 can be
decided *exactly* from each S final's own `train_log.csv` (`gpu_s_cum` per epoch, `best_epoch`).
That needs no GPU and no re-run.

Channel 3 can be decided only for "unchanged / changed truncation epoch". A sweep validates only at
its stop (`loop.py:786–791`), so the val top-1 at a counterfactual earlier epoch is not logged.

## 5. Recommendation

**Disclosure with the stated bound, plus a log-only post-hoc check. No protocol change. No GPU
measurement unless the check fails.**

1. **Disclose in §4.3.3 of the Methods (replacing [Open item N3]).** The GPU-s bracket includes
   Arm P's host-side mask draw (A20 puts it in the main process, per step), and CUDA events count
   the GPU idle time it causes. By a CPU micro-benchmark of the sampler, against the G3 pilot step
   times, this inflates cap_S by:
   - ≤ 8.2 % (time series and audio, worst backbone);
   - ≤ 1.5 % (tabular);
   - 0 for the anchor, which has no Arm S.

   The bias favours Arm S, so Δ is conservative for Arm P. Also correct the red-team ruling 20
   rationale ("excludes … JEPA's mask sampling"): with A20 it no longer holds.
2. **Run the post-hoc check after P6** (or per phase). It is CPU-only and reads only logs that the
   grid already writes. For every S final, using the cell's f from §3.2:
   - recompute the stop with cap_S' = cap_S·(1 − f), using `compute_cap_stop`
     (`train/stopping.py:116–125`) on the logged `gpu_s_cum`;
   - report how many S primaries would change, meaning `best_epoch` > the counterfactual stop;
   - report how many sweep truncation epochs would move.

   Run it twice:
   - **at the P-core upper f**;
   - **at the E-core stress f**.

   If no primary moves even at the stress f, N3 is closed for Δ. Otherwise:
   - list the affected cells;
   - give the val top-1 at both stop points as a proxy (the counterfactual checkpoint is not
     retained, so its probe cannot be computed).

   This is an analysis-script task for the controller. It needs no rule change and is not a
   prereg deviation; it is a sensitivity report.
3. **Settle the core placement for free.** During any running Arm P child, sample
   `ps -L -o tid,psr,pcpu -p <child pid>` a few dozen times. CPUs 0–11 are P-core threads and
   12–19 are E-cores. If the busy main thread stays on 0–11, the P-core bound is the bound.
4. **GPU measurement: only if step 2 flags cells, and only when the GPU is free (after P6).**
   - Use an instrumented scratch copy that calls `mask_indices` before `meter.start()`. That uses
     the same generator, which is consumed once per step either way.
   - Compare GPU-s per step against the standard placement over about 2 epochs per (dataset,
     backbone).
   - Estimated cost: < 2 GPU-h total (24 cells × 2 short runs, 4 GB VRAM as in production), well
     inside the reserve.

   It would replace the CPU upper bound with the measured in-bracket mask time, overlap included.

## 6. Concerns and limitations

- **The P4 queue looked idle.** From about 10:58Z to 11:06Z, the `p4a` queue runner (pid 12323,
  nice 5, up about 33 min) had **no child process**. I did not investigate: `runs/` is off-limits
  to this task. It may be a between-runs cooldown gap, but the controller should confirm the queue
  is alive (cf. the 8-day dead-queue outage).
- **The E-core stress case is large (up to 27 %) and unresolved.** See §5 step 3. The unpinned run
  matched the P-core run, which is consistent with the scheduler preferring P-cores for a busy
  thread. That is not proof for the production trainer at nice 5.
- **Thermal effects could raise M in production.** The benchmark CPU was cool (48–54 °C). Under P4
  load the CPU sensor approaches about 90 °C. P-cores are already capped at 2.3 GHz, but firmware
  throttling could push M somewhat higher in production.
- **Two denominator effects make the shares slightly understated:**
  - the b2 and b3 step times are single shape-run epochs, which may be slower than steady state;
  - step_P is wall time, including `next(it)`, so it is at least GPU-s per step.
- **R (the optimizer + EMA tail) is an estimate from bandwidth arithmetic, not a measurement.** The
  "lower est." column is indicative only.
- **Second-order effects were not measured:**
  - the shared H2D copy of the input batch, which slightly favours P;
  - the arms' different kernel-launch gaps, which are inside the prereg's definition anyway.
- **Procedural slip, no effect:** during a config grep I accidentally ran the *system* `python3`
  with an empty heredoc script. Nothing executed and nothing was written. All benchmark Python used
  the project venv, as instructed.

## Files

All files are in the scratchpad `w1/` folder; nothing was written anywhere else.
- `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/w1/bench_masks.py`: the benchmark.
- `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/w1/summarize.py`: the per-domain table.
- `/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/w1/bench_masks.csv`, `bench_fractions.csv`: the unpinned run.
- `bench_masks_pcore.csv`, `bench_fractions_pcore.csv`, `bench_masks_ecore.csv`, `bench_fractions_ecore.csv` in the same folder: the pinned runs.
- `bench_stdout*.txt` and `summary_table.md` in the same folder.
