# Debug report: load-dependent nondeterminism in `test_resume_equivalence_two_processes`

**Status: BLOCKED.** The divergence did not reproduce naturally. I tried 96 fresh training
processes (§2.1) and 20 full runs of the real test under load (§2.2, 80 more children). Without a natural reproduction I could not find the first
diverging op of the real failure, so there is no proven root cause, no fix and no regression test.
Nothing was committed.

Two new facts came out of the investigation:

1. The only recorded failure ran while the RAM-backed `/tmp` was 92 % full, and the run just
   before it died of `ENOSPC` (§1).
2. MKL SGEMM silently changes its output bits when one of its internal work-buffer allocations
   fails, and `MKL_CBWR` does not prevent it (§2.3). One injected failure in a b1 run reproduces
   the original failure's epoch-1 `train_loss` digit for digit (§4). That match is weak
   evidence, though: any one-ulp change of a step 1–3 loss gives the same value.

The trigger for that mechanism is very unlikely here, though. In the kernel's overcommit mode 0,
`malloc` can fail only for a single request larger than RAM plus swap. The children have no
memory rlimits and are nowhere near the mapping-count limit (§4). So the allocation-failure
fallback stays a demonstrated mechanism without a demonstrated trigger. The root cause is still
open, between a rare nondeterminism the probes are too small to see and a transient hardware
fault under load. Neither can be tested further without root access or exclusive use of the
machine.

- Worktree: `/home/mamut/all/programming/JEPA-RESEARCH/.claude/worktrees/agent-ab4e34de25ba80a8c`
- Branch: `worktree-agent-ab4e34de25ba80a8c`, fast-forwarded to `worktree-agent-a1c9bde5da5a9bf33`
  (HEAD `5686da7`). The tree is clean apart from this report, which is git-ignored.
- All processes ran CPU-only with `CUDA_VISIBLE_DEVICES=""`. Nothing initialised CUDA.

---

## 1. The one recorded failure: what it shows

The failure comes from the implementer session `agent-a1c9bde5da5a9bf33`, Task 14b. Its make-check
outputs are still in `scratchpad/task-14b/fix1/`:

| make check | wall (UTC) | result |
|---|---|---|
| `make_check.txt` | 03:19–03:26 | `2 failed`: both resume tests, `OSError: [Errno 28] No space left on device` |
| `make_check2.txt` | 03:27–03:34 | `1 failed, 1411 passed`: `p1-forda-b1-jepa-s0:primary.pt.encoder.embed.pos` (the bitwise failure) |
| (df right after) | 03:34:49 | `tmpfs 16G 15G 1.4G 92% /tmp` |
| `make_check3.txt` | 03:39–03:47 | `1412 passed` |

The basetemp of the failure (`/tmp/pytest-of-mamut/pytest-574`) has since been rotated away by
pytest. The implementer recorded these epoch-1 values from it before it went:

| | ref | res (written by the to-be-killed process) |
|---|---|---|
| `train_loss` | `0.9540979415178299` | `0.9540979266166687` |
| `val_metric` | `0.8736668599303812` | `0.8736668498022482` |

**Where the divergence entered.** `train_loss` is `math.fsum` of the four float32 step losses
divided by 4, and both of those operations are exact. So the two sums differ by
`4 × (ref − res) = 2^-24` exactly; I checked this with `fractions.Fraction`.

The step-0 loss is `0x1.047d6p+0` (1.0175). That is in [1, 2), where the float32 spacing is
2^-23, so a change in the step-0 loss alone cannot produce a 2^-24 difference. The simplest
explanation is that one of the step 1–3 losses (each in [0.5, 1), spacing 2^-24) moved by one
ulp. In other words, the step-0 forward was almost certainly identical, and the difference
entered later: in step 0's backward, gradient clip, AdamW or EMA update, or in a later step. Both
processes were fresh `python -I` processes running the same code on the same files. Epoch 1 runs
before any checkpoint, kill or resume, so the resume logic is not involved.

I checked the implementer's tool timeline for 03:27–03:34. No file was edited while that make
check ran, so the two children did not import different code.

## 2. Reproduction attempts and hit rate

**Hit rate before: 0 hits in every attempt below. There is no "after", because no fix was made.**

### 2.1 Fresh processes, whole runs

Each child is `python -I -m jepa_mu.train.jepa --device cpu`, the real b1 and b2 recipes on the
test's fake forda split, with OMP and MKL set to 4 threads. Every run produced the same
`primary.pt` and `last.pt` digests and the same non-timing `train_log.csv` columns. The b1 digest
is `14ad0443391237e5` and the b2 digest is `000127d7d1466d7d`. Every b1 epoch-1 `train_loss` was
`0.9540979415178299`.

| set | processes | conditions |
|---|---|---|
| b1, 1 epoch | 12 | load 0, including 8 runs with fixed `PYTHONHASHSEED` (no `-I`) |
| b1, 1 epoch | 16 | 12 busy-loop burners, load ≈ 28 |
| b1, 1 epoch | 4 | `taskset` P-cores only, E-cores only, mixed P+E, all 20 CPUs |
| b1, 1 epoch | 32 | 8 trials × 4, run alongside the test loop below (load ≈ 25–30) |
| b2, 1 epoch | 4 + 20 | load 0, and 12 burners |
| b1, `MKL_VERBOSE=1` | 4 | under load; identical `NThr` histograms: 889,344 calls at `NThr:1` and 2,231 at `NThr:4` |
| mixed b1,b1,b2,b2, 2 epochs | 4 | load ≈ 70 |

### 2.2 The real test, in a loop

I ran `tests/train/test_train_resume.py::test_resume_equivalence_two_processes` under `pytest`
with the children wrapped by a stage tracer. The tracer records a bitwise digest per step of
the teacher targets, the pre-clip gradients, the norm, the loss, the post-AdamW parameters and the
EMA teacher. Its source is in Appendix A. This was a temporary one-line edit to `_launch`, which
has been reverted. **Results: 20 of 20 runs passed, 0 hits.** Each run took 143–415 s, and the
1-minute load average at the end of each run was 18.4–44.7. The load came from other agents'
runs, from my 32 extra b1 trials (§2.1) and, for runs 13–20, from 8 bounded busy loops.

With 0 hits in 20 runs, the 95 % upper bound on the per-run failure rate is 13.9 %
(`1 − 0.05^(1/20)`). So these runs rule out a common failure, not a rare one. The one recorded
failure came in a run of its own and needed conditions I could not recreate (§5).

### 2.3 Op-level probes

These used the exact b1 shapes from `MKL_VERBOSE`. "Cases" means the forward, grad-input and
grad-weight of the 19 b1 linear shapes (57 SGEMMs). The 18 op cases are SDPA, LayerNorm, GELU,
gather, sum and the clip norm, each forward and backward with the real shapes. Each result is
compared bitwise with the process's own first result.

| probe | volume | result |
|---|---|---|
| 57 GEMM cases, 8 busy loops | 2 processes × 400 iterations | 0 differ |
| 57 GEMM cases, 4 threads on 2 CPUs (P+E) | 60 iterations | 0 differ |
| 18 op cases, 8 busy loops | 2 processes × 2,000 iterations | 0 differ |
| 18 op cases, 4 threads on 2 CPUs | 300 iterations | 0 differ |
| **Straggler**: each OpenMP thread in turn pinned to a CPU shared with 3 busy loops (~¼ CPU), the others on their own CPUs | 40 rounds × 57 GEMM | 0 differ |
| Straggler, torch-native reductions (bias sum, L2 norm, LayerNorm) | 16 rounds × 114 cases | 0 differ |
| Operand placement: 16-byte steps (16 offsets) and 64-byte steps (64 offsets) | 8 shapes × fwd/gw/gx | 1 distinct result per case |
| P-cores only vs E-cores only (fresh process each) | 57 cases | identical bits |
| `MKL_DISABLE_FAST_MM=1` vs default | 57 cases | identical bits |
| `MKL_CBWR=AUTO` vs default | 57 cases | identical bits |
| MKL buffers freed before each call, `RLIMIT_AS` = VmSize + {0 … 64 MiB} | 7 × 57 | 0 differ, 0 errors (but see §5: this did not starve MKL) |
| **Allocation failure**: an `LD_PRELOAD` shim makes every Nth `mkl_serv_allocate` return NULL, with buffers freed before each call | N = 1, 2, 3, 5, 7 | **bits change silently**: 56/57 cases at N ≤ 3; 45/45 failed allocations → 45 changed outputs at N = 5; 33/33 at N = 7. No error, no NaN |
| same, with `MKL_CBWR=AUTO` | N = 1, 7 | same: 56/57 and 33/33. CNR does not cover it |

The straggler probe is the strongest negative result. Dynamic scheduling, or partial sums
combined in completion order, would show up when one thread runs four times slower. Nothing
changed.

The allocation-failure probe is the only perturbation that changed any bits. When its work-buffer
allocation fails, MKL SGEMM silently falls back to a path that rounds differently. At N = 5 and
N = 7, each failed allocation changed exactly one output. Behind its buffer pool, MKL's system
allocator here is `mm_internal_malloc`, which is plain `malloc` (I resolved the `sys_allocate`
pointer at run time). Intel's reproducibility page warns about exactly this case: results may not reproduce between a run whose allocation succeeds
and one whose allocation fails.

## 3. The suspects in the brief, one by one

| suspect | evidence | verdict |
|---|---|---|
| `MKL_DYNAMIC` (default TRUE) | `NThr` histograms identical across 4 loaded `MKL_VERBOSE` runs | no evidence |
| MKL CNR off (`MKL_CBWR` unset) | default bits identical under load, straggler, placement and core type. `AUTO` gives the same bits as default | no evidence, see §6 |
| `OMP_DYNAMIC` / thread counts | `dyn-var` is false (libgomp only consults `getloadavg` when it is true). `at::get_num_threads()` and `mkl_get_max_threads()` are both 4. No `set_num_threads` on the training path (grep: only `eval/linear_probe.py` and `data/spectro.py`) | ruled out |
| oneDNN / autocast | CPU autocast is off for these recipes. In the step, oneDNN appears only in GELU, which is elementwise | ruled out |
| `warn_only` nondeterministic ops | no `determinism_warning` events and no warnings in any child log. CPU `index_put_(accumulate=True)` takes the serial path under deterministic mode | ruled out |
| DataLoader workers / wall clock | the failure is b1, which has 0 workers. Wall clock only gates the heartbeat, the interval checkpoint (`min_interval_s=1e9` in the test) and timing columns, none of which feed the numerics | ruled out |
| `spectro.py set_num_threads(1)` | not imported on the training path | ruled out |
| str-hash or `id()` ordering | 8 fixed hash seeds were all identical. Sets on the training path are membership-only (`optim.py`) | ruled out |
| shared or racy files between the 4 children | the data root is read-only and hash-checked on load (`registry.load_arrays`). Run dirs are separate | ruled out |

## 4. Root cause

**Not established.** In a healthy process, every mechanism I could name came out deterministic
under the perturbations that should expose it: load, stragglers, placement, core type, hash
seeds and thread layout. The one perturbation that changed bits was an injected MKL allocation
failure. The remaining candidates are:

1. **A rare nondeterminism that the probes are too small to see.** It would be below about 1e-5
   per threaded MKL call, or need a condition I did not create.
2. **MKL's allocation-failure fallback, under the original memory pressure** (§1): a 16 GB
   tmpfs 92 % full on a 31.7 GB machine with no swap, plus several agents' test suites running.
   The mechanism is real and demonstrated (§2.3): a failed MKL work-buffer allocation silently
   changes SGEMM bits. A b1 step makes about 1,510 `mkl_serv_allocate` calls, so there is a
   window in every step. A single failure in one process would fit the evidence: a
   one-ulp-scale difference in a step ≥ 1, in one of two identical processes.

   I injected exactly one failure into fresh 1-epoch b1 runs (`SHIM_FAIL_AT=N`):

   | failed call | where | `train_loss` | `val_metric` |
   |---|---|---|---|
   | none (shim loaded, transparent) | | `0.9540979415178299` | `0.8736668599303812` |
   | #500 | step 0 | `0.9540979415178299` | `0.8736668607452884` |
   | #2000 | step 1 | `0.9540979415178299` | `0.8736668598139659` |
   | #5000 | step 3 | **`0.9540979266166687`** | `0.8736668571364135` |
   | original failure (res) | ? | **`0.9540979266166687`** | `0.8736668498022482` |

   A single failure in step 3 reproduces the original `train_loss` digit for digit. That value is
   what any one-ulp decrease of a step 1–3 loss gives, so the match places the original in the
   same class of event, not at the same call. The `val_metric` differs because a different GEMM
   was hit.

   **The trigger, though, is very unlikely on this machine, so I rank this candidate low.** For
   the fallback to happen on its own, `malloc` has to return NULL. MKL's `sys_allocate` is
   `mm_internal_malloc`. I disassembled it. It first tries the optional high-bandwidth allocator
   (`mkl_hbw_malloc_psize`), then falls back to plain `malloc`, and returns NULL only when the
   allocation it ends up making does. The kernel
   leaves `malloc` only three ways to fail at these sizes, and I checked each one:
   - **Overcommit refusal.** The machine runs `vm.overcommit_memory=0` (`OVERCOMMIT_GUESS`).
     In v6.18 `mm/util.c` (fetched with `gh api`, ref `v6.18`; the running kernel is 6.18.63),
     `__vm_enough_memory` refuses in that mode only when one request on its own exceeds RAM
     plus swap:
     ```c
     if (sysctl_overcommit_memory == OVERCOMMIT_GUESS) {
         if (pages > totalram_pages() + total_swap_pages)
             goto error;
         return 0;
     }
     ```
     That is about 31.7 GB here, against MKL buffers of about 20 MB per process. A full RAM-backed
     `/tmp` does not change that: under memory exhaustion the kernel reclaims or OOM-kills, and it
     does not fail the `mmap`.
   - **Address-space and data rlimits.** Both are unlimited in the test children
     (`/proc/<pid>/limits`, "Max address space" and "Max data size").
   - **The mapping-count limit.** The children have about 1,300 mappings, against
     `vm.max_map_count` = 65,530.

   So for this to be the cause, the failure would need a trigger I have not found. The exact
   `train_loss` match is not evidence for this mechanism specifically, because any one-ulp
   decrease of a step 1–3 loss gives the same value. One root-only check could settle it: a
   refusal from `__vm_enough_memory` writes "not enough memory for the allocation" to the kernel
   log, which `dmesg` cannot show me here.
3. **A transient hardware or kernel fault under all-core load.** This is consistent with a single
   one-ulp-scale event. I could not read the kernel log: `dmesg` fails with "Operation not
   permitted" because `kernel.dmesg_restrict=1`, and `journalctl` is not installed. So I can
   neither confirm nor exclude it. `/sys/devices/system/machinecheck/` exists, and a root read of
   the kernel log for MCE or EDAC lines would settle part of this.

## 5. What I could not do, and why

- **Recreate the memory pressure.** The only cgroup available is root-owned with no memory
  controller (`/sys/fs/cgroup/c2`). Filling `/tmp` or running a RAM hog would put other agents'
  processes at risk of `ENOSPC` or the OOM killer, which the brief rules out.
- **Make the allocation fail the way the system would.** The `RLIMIT_AS` probe did not bite.
  After `mkl_serv_free_buffers`, glibc reused the freed heap, and `mkl_serv_mem_stat` still
  showed 19.8 MB of MKL buffers at a headroom of 0. The `LD_PRELOAD` shim shows what MKL does
  when allocation fails. It cannot show that allocation did fail in the original run.

## 6. If you want hardening anyway (not applied: no reproduction to prove it)

Intel's *Reproducibility Conditions* page asks for a fixed thread count with `MKL_DYNAMIC` and
`OMP_DYNAMIC` set to FALSE. Its *Specifying Code Branches* page describes `MKL_CBWR=AUTO` as "CNR
mode uses the standard ISA-based dispatching model while ensuring fixed cache sizes, deterministic
reductions, and static scheduling" (fetched 2026-11-19, oneMKL 2024.2 Linux developer guide). The
project sets none of the three.

"Fixed cache sizes" matters on this hybrid i7-12700H. `mkl_serv_get_cache_size` reports
L1d/L2 = 48 KiB / 1.25 MiB for a process started on CPU 0 and 32 KiB / 2 MiB on CPU 12. For our
shapes, though, the GEMM bits do not change with core type (§2.3).

`MKL_CBWR=AUTO` gives bit-identical outputs to the current default on all 57 b1 GEMM cases, so
adopting it would not move any existing result. Where it would go:

- `runner/run.py set_process_env`, alongside `CUBLAS_WORKSPACE_CONFIG`.
- The `train.jepa` and `train.supervised` CLIs. Both import torch at module top, so the variables
  must come from the parent's environment or a torch-free entry shim.
- The test's `_launch`.
- A refusal in `seeding.apply_process_flags`, modelled on its `CUBLAS_WORKSPACE_CONFIG` check.

I did not apply this. It would be a fix without a demonstrated cause, and if it did hide the bug
we would never know. It also would not help against candidate 2: with `MKL_CBWR=AUTO` the
allocation-failure fallback still changes the bits (§2.3). MKL reports nothing when it falls
back, so if candidate 2 were the cause, the project's code could not reach it. Keeping RAM
headroom, and not letting the RAM-backed `/tmp` fill up during CPU runs, is good practice in any
case. It is your call.

**CUDA impact.** Unknown, because the cause is unknown.

- GPU training kernels are a separate path: cuBLAS, with its fixed workspace from
  `CUBLAS_WORKSPACE_CONFIG`.
- Every CPU SGEMM in production has the same exposure as this test. That covers the evaluation
  features and the linear-probe fits (CPU float32 torch, threads pinned by
  `linear_probe._threads`). Under candidate 1 or 2 they could, rarely, differ in the last bits
  between two runs. A probe fit run twice would then not be bitwise identical. That matters for
  any "rerun gives identical numbers" check, not for the science.
- Under candidate 3 (hardware fault under load), anything could be affected.

**Suggested next steps, cheapest first.**

1. **Root: read the kernel log** around 2026-11-19 03:27–03:34 UTC. Search it for MCE, EDAC or
   `machine check` lines (candidate 3), and for "not enough memory for the allocation"
   (candidate 2).
2. **Run a verifying stress test at a quiet time** to address candidate 3, for example
   `stress-ng --verify` or memtester.
3. **Run a discriminating experiment on an otherwise idle machine.**
   - Recreate the original conditions: RAM-backed `/tmp` about 15 of 16 GB full, plus a full
     `make check`.
   - Loop the resume test with two additions. The first is the Appendix A tracer. The second is
     the Appendix B shim, `LD_PRELOAD`ed with no injection. It writes
     `MKLSHIM: real mkl_serv_allocate returned NULL` to the child log whenever MKL's real
     allocation fails.
   - Read the outcome. A hit with a `MKLSHIM` line proves candidate 2. A hit without one rules it
     out, and the tracer gives the first diverging stage.

## 7. Commands run (tails)

```
# straggler probe, default MKL
$ OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -I probe_straggler.py 40 2,4,6,8 13 3
{"done": true, "threads": 4, "tids": 4, "rounds": 40, "n_cases": 57, "bad": {}, "cbwr": null, "wall_s": 167.0}
$ ... probe_straggler.py 16 2,4,6,8 13 3 native
{"done": true, "threads": 4, "tids": 4, "rounds": 16, "n_cases": 114, "bad": {}, "cbwr": null, "wall_s": 78.5}

# GEMM / op probes under 8 busy loops
A-gemm-1.json {"threads": 4, "iters": 400, "n_cases": 57, "bad": {}, "wall_s": 846.0}
A-gemm-2.json {"threads": 4, "iters": 400, "n_cases": 57, "bad": {}, "wall_s": 840.9}
A-ops-1.json  {"threads": 4, "iters": 2000, "n_cases": 18, "bad": {}, "wall_s": 1635.5}
A-ops-2.json  {"threads": 4, "iters": 2000, "n_cases": 18, "bad": {}, "wall_s": 1637.7}
B-gemm-2cpu.json {"threads": 4, "iters": 60, "n_cases": 57, "bad": {}, "wall_s": 199.0}
B-ops-2cpu.json  {"threads": 4, "iters": 300, "n_cases": 18, "bad": {}, "wall_s": 296.8}

# bits vs settings / placement
nofastmm differs in 0 of 57 []
cbwrauto differs in 0 of 57 []
P vs E differ: []
P vs unpinned differ: []
{"step_bytes": 16, "n_offsets": 16, "distinct(fwd,gw,gx)": {... all [1, 1, 1] ...}}
{"step_bytes": 64, "n_offsets": 64, "distinct(fwd,gw,gx)": {... all [1, 1, 1] ...}}

# epoch-1 arithmetic of the original failure
sum diff = 1/16777216 = 2^ 24
step0 loss 1.017538070678711

# MKL allocation-failure injection, 57 b1 GEMM cases (LD_PRELOAD shim, Appendix B)
allocfail.txt every 1 failed_allocs 210 / 210 bits_differ 56 of 57, nan 0
allocfail.txt every 2 failed_allocs 105 / 210 bits_differ 56 of 57, nan 0
allocfail.txt every 3 failed_allocs 75 / 225 bits_differ 56 of 57, nan 0
allocfail.txt every 5 failed_allocs 45 / 225 bits_differ 45 of 57, nan 0
allocfail.txt every 7 failed_allocs 33 / 231 bits_differ 33 of 57, nan 0
allocfail_cbwr.txt every 1 failed_allocs 210 / 210 bits_differ 56 of 57, nan 0   # MKL_CBWR=AUTO
allocfail_cbwr.txt every 7 failed_allocs 33 / 231 bits_differ 33 of 57, nan 0

# MKL allocations per b1 step (shim counting only)
after step 0: mkl allocs 1510
after step 1: mkl allocs 3020
after step 2: mkl allocs 4530
after step 3: mkl allocs 6040
after validate: mkl allocs 9028

# one injected failure, fresh b1 1-epoch runs
== fail at call 500: rc=0   train_loss ['0.9540979415178299'] val ['0.8736668607452884']
== fail at call 2000: rc=0  train_loss ['0.9540979415178299'] val ['0.8736668598139659']
== fail at call 5000: rc=0  train_loss ['0.9540979266166687'] val ['0.8736668571364135']
# final shim build, no injection: rc=0, 0 MKLSHIM lines
[('0.9540979415178299', '0.8736668599303812')]

# can malloc fail in the test children?
$ cat /proc/sys/vm/max_map_count /proc/sys/vm/overcommit_memory
65530
0
pid 14446 maps 1306 Max data size unlimited unlimited bytes ;Max address space unlimited unlimited bytes ;
pid 14448 maps 1332 Max data size unlimited unlimited bytes ;Max address space unlimited unlimited bytes ;
(6 more children: 1302-1331 maps, same limits)
$ gh api -H "Accept: application/vnd.github.raw" "repos/torvalds/linux/contents/mm/util.c?ref=v6.18" | awk '/^int __vm_enough_memory/,/^}/'
	if (sysctl_overcommit_memory == OVERCOMMIT_GUESS) {
		if (pages > totalram_pages() + total_swap_pages)
			goto error;
		return 0;
	}

# tests/train, fast (uv run --frozen --offline --no-sync pytest -q tests/train -m "not slow and not network and not gpu")
194 passed, 2 deselected in 858.30s (0:14:18)

# traced test loop: loop_test.sh <worktree> work/pt 20 (pytest -p no:cacheprovider, the one test id)
run 1 rc=0 wall=360s load=31.07 37.89 39.37 1 passed in 356.37s (0:05:56)
run 2 rc=0 wall=183s load=22.53 31.49 36.66 1 passed in 180.65s (0:03:00)
run 3 rc=0 wall=147s load=18.42 26.31 33.93 1 passed in 145.55s (0:02:25)
run 4 rc=0 wall=167s load=22.99 25.23 32.26 1 passed in 164.03s (0:02:44)
run 5 rc=0 wall=164s load=21.54 24.32 30.80 1 passed in 161.75s (0:02:41)
run 6 rc=0 wall=199s load=27.43 25.13 29.79 1 passed in 196.34s (0:03:16)
run 7 rc=0 wall=310s load=30.69 30.23 30.78 1 passed in 306.50s (0:05:06)
run 8 rc=0 wall=415s load=44.66 40.55 35.20 1 passed in 411.78s (0:06:51)
run 9 rc=0 wall=300s load=33.02 36.16 34.80 1 passed in 296.02s (0:04:56)
run 10 rc=0 wall=319s load=35.72 38.84 36.43 1 passed in 316.13s (0:05:16)
run 11 rc=0 wall=143s load=20.75 31.62 34.07 1 passed in 140.67s (0:02:20)
run 12 rc=0 wall=158s load=18.85 26.69 31.81 1 passed in 155.66s (0:02:35)
run 13 rc=0 wall=194s load=24.93 26.49 30.77 1 passed in 191.93s (0:03:11)
run 14 rc=0 wall=200s load=23.84 26.03 29.79 1 passed in 197.68s (0:03:17)
run 15 rc=0 wall=192s load=23.38 25.67 28.99 1 passed in 189.78s (0:03:09)
run 16 rc=0 wall=195s load=25.12 25.86 28.45 1 passed in 192.35s (0:03:12)
run 17 rc=0 wall=191s load=26.01 26.21 28.11 1 passed in 188.78s (0:03:08)
run 18 rc=0 wall=185s load=24.79 26.00 27.70 1 passed in 182.07s (0:03:02)
run 19 rc=0 wall=194s load=25.12 26.03 27.40 1 passed in 191.75s (0:03:11)
run 20 rc=0 wall=194s load=26.28 26.45 27.32 1 passed in 191.15s (0:03:11)

# extra fresh b1 trials, 8 x 4 processes alongside the loop ("load": 0 = no burners of its own)
{"trial": 7, "case": "b1", "load": 0, "differ": false, "last": ["14ad0443391237e5", "14ad0443391237e5", "14ad0443391237e5", "14ad0443391237e5"], "primary": [... same 4 ...], "train_loss": [["0.9540979415178299"] x 4], "warn_runs": [], "wall_s": 118.1}
{"summary": true, "case": "b1", "load": 0, "env": [], "unset": [], "hits": 0, "trials": 8}
```

### make check (tree restored, `UV_OFFLINE=1 UV_NO_SYNC=1`)

This was run with `CUDA_VISIBLE_DEVICES=""` on the clean tree (`git status --short` empty). The
1,412 tests include the slow `test_resume_equivalence_two_processes`.

```
$ CUDA_VISIBLE_DEVICES="" UV_OFFLINE=1 UV_NO_SYNC=1 make check
uv run --frozen ruff check . && uv run --frozen ruff format --check . && uv run --frozen pytest -q
All checks passed!
174 files already formatted
........................................................................ [  5%]
...
............................................                             [100%]
1412 passed, 1 deselected in 567.38s (0:09:27)
make rc=0
```

## Appendix A: stage tracer (drop-in for `-m jepa_mu.train.jepa`)

The tracer writes `<run-dir>.<pid>.trace`. To use it, point the test's `_launch` at this script
instead of `-m jepa_mu.train.jepa`, keeping the same argv. Then compare the ref trace with the
res traces line by line: the first differing line names the step and stage.

```python
import hashlib, os, sys
import torch


def dig(ts):
    h = hashlib.sha256()
    for t in ts:
        h.update(t.detach().reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:12]


def main():
    from jepa_mu.train import jepa

    run_dir = sys.argv[sys.argv.index("--run-dir") + 1]
    f = open(f"{run_dir}.{os.getpid()}.trace", "w")
    cur = {"k": -1}
    orig_tt = jepa.teacher_targets

    def tt(teacher, values):
        z = orig_tt(teacher, values)
        f.write(f"{cur['k']} targets {dig([z])} in={dig([values])}\n")
        return z

    jepa.teacher_targets = tt
    orig_clip = torch.nn.utils.clip_grad_norm_

    def clip(params, max_norm, *a, **kw):
        params = list(params)
        g = dig([p.grad for p in params])
        n = orig_clip(params, max_norm, *a, **kw)
        f.write(f"{cur['k']} preclip {g} norm={float(n).hex()}\n")
        return n

    torch.nn.utils.clip_grad_norm_ = clip
    orig_step = jepa.JepaArm.train_step

    def train_step(self, values, y, k):
        cur["k"] = k
        if not hasattr(self, "_traced_opt"):
            o_step = self.optimizer.step

            def opt_step(*a, **kw):
                r = o_step(*a, **kw)
                f.write(f"{cur['k']} adamw {dig(self._params)}\n")
                return r

            self.optimizer.step, self._traced_opt = opt_step, True
        out = orig_step(self, values, y, k)
        f.write(f"{k} loss={out.loss.hex()}\n{k} teacher {dig(list(self.teacher.parameters()))}\n")
        f.flush()
        return out

    jepa.JepaArm.train_step = train_step
    try:
        return jepa.main(sys.argv[1:])
    finally:
        f.close()


if __name__ == "__main__":
    raise SystemExit(main())
```

## Appendix B: MKL allocation shim

Build it with `gcc -O2 -shared -fPIC -o libmklfail.so mklfail.c -ldl`. Run with
`LD_PRELOAD=/path/libmklfail.so SHIM_LIB=<venv>/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so`.

With no `SHIM_FAIL_*` variable set it injects nothing. It is transparent: the b1 run under it
matched the canonical `train_loss` and `val_metric`. It also logs every genuine NULL.
`SHIM_FAIL_AT=N` fails exactly the Nth call, and `SHIM_FAIL_EVERY=N` fails every Nth.

```c
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>
#include <unistd.h>

typedef void *(*alloc_t)(size_t, int);
static alloc_t real_alloc;
static atomic_long n_calls, n_fail;
static long every, minsz, at;

static void init(void) {
    const char *e = getenv("SHIM_FAIL_EVERY"), *m = getenv("SHIM_MIN_BYTES");
    const char *a = getenv("SHIM_FAIL_AT"); /* fail exactly the Nth call */
    every = e ? atol(e) : 0;
    minsz = m ? atol(m) : 0;
    at = a ? atol(a) : 0;
    real_alloc = (alloc_t)dlsym(RTLD_NEXT, "mkl_serv_allocate");
    if (!real_alloc) { /* libtorch_cpu is dlopen'ed RTLD_LOCAL by python: look it up directly */
        void *lib = dlopen(getenv("SHIM_LIB"), RTLD_NOW | RTLD_NOLOAD);
        if (lib) real_alloc = (alloc_t)dlsym(lib, "mkl_serv_allocate");
    }
    if (!real_alloc) abort();
}

void *mkl_serv_allocate(size_t size, int align) {
    if (!real_alloc) init();
    long c = atomic_fetch_add(&n_calls, 1) + 1;
    if ((every > 0 && (long)size >= minsz && c % every == 0) || c == at) {
        atomic_fetch_add(&n_fail, 1);
        return NULL;
    }
    void *p = real_alloc(size, align);
    if (!p && size) { /* a genuine failure: the event candidate 2 needs */
        static const char msg[] = "MKLSHIM: real mkl_serv_allocate returned NULL\n";
        (void)!write(2, msg, sizeof msg - 1);
    }
    return p;
}

long shim_calls(void) { return atomic_load(&n_calls); }
long shim_fails(void) { return atomic_load(&n_fail); }
void shim_set_every(long e) { every = e; }
```
