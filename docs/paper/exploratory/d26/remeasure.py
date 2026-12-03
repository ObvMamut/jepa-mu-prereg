"""D26: the GPU re-measurement of Arm P's mask-draw share (exploratory E5, its reading G).

**Exploratory (pre-declared 2026-11-30); never a verdict.** The analysis is
``docs/paper/exploratory-plan.md`` §6b, with its D26 note of 2026-12-03 (written before any
result). E5's first run (``6729769``) reported ``readings.P.d26_flags_cells = true``, which fires
D26, the pre-approved re-measurement: "at most 2 GPU-h, after P6, from the reserve". This script
measures; it reads no benefit, verdict or accuracy value, and it moves no verdict.

The question
------------
Arm S's compute cap ``cap_S`` comes from Arm P's GPU-seconds, and Arm P draws its masks on the
host inside the bracket that charges them. E5 replays Arm S's stop rule with
``cap_S x (1 - f_cell)``, where ``f_cell`` is the mask draw's share of Arm P's step. W1
(``../w1/``) measured the draw on the CPU alone and divided it by a reference step time from
``results/throughput_ref.csv``. This script measures both terms **in the same step of Arm P's
real training run on the GPU**. Per optimizer step it records:

(a) ``mask_ms``: the wall time of the ``mask_indices`` call that ``JepaArm.train_step`` makes
    (``src/jepa_mu/train/jepa.py:238``). The name is looked up at run time in the module globals
    of ``jepa_mu.train.jepa``, bound there by its ``from jepa_mu.train.data import mask_indices``
    (``jepa.py:84``), so the wrapper replaces exactly that attribute and restores it afterwards.
    It times the call with ``time.perf_counter_ns`` (and the thread's CPU time with
    ``time.thread_time_ns``, as W1 did) and returns the result untouched.
(b) ``step_ms``: the step's time inside the GPU-seconds bracket the trainer charges.
    ``_Training._epoch`` brackets each step as ``meter.start()``, ``arm.train_step(values, y,
    k)``, ``meter.stop()`` (``src/jepa_mu/train/loop.py:786-794``). The meter is
    ``GpuSecondsMeter`` (``src/jepa_mu/train/checkpoint.py:396-451``). On CUDA it records a pair
    of CUDA events per bracket and sums ``elapsed_time`` over the pairs once per epoch
    (``loop.py:807``). The class is looked up at ``loop.py:620``, and the wrapper replaces it
    there with a subclass. Every method of the subclass is the trainer's own. Its ``stop()`` also
    keeps a reference to the pair it has just closed, so each step's value is the
    ``elapsed_time`` of the very events the trainer sums. A check proves they partition the
    trainer's charge: their sum equals the run's own ``gpu_s`` (relative tolerance 1e-9).

The share is ``100 x mask_ms / step_ms`` per step. Each cell's ``median``, ``mean`` and ``p90``
rows are those statistics over its measured steps, the warm-up excluded. W1's functions are used:
``statistics.median``, ``statistics.fmean``, and the nearest-rank p90 of ``w1/bench_masks.py``.

Also recorded, per step (diagnostics; E5 reads none of them):
* the CPU core the main thread was on right after the draw (libc ``sched_getcpu``), and its
  class (P-core or E-core, from ``/sys/devices/cpu_{core,atom}/cpus``);
* on CUDA, ``mask_exposed_ms``: the bracket's time from its start event to an event recorded
  right after the draw. When the previous step's optimizer and EMA kernels are still running at
  ``meter.start()``, the GPU timestamps the start event only when they finish. The draw then
  overlaps them, and only its *exposed* part lengthens the bracket. So ``mask_exposed_ms <=
  mask_ms``, and the gap between the two is the overlap that W1's summary could only assume
  (``w1/summarize.py``, 4 ms).

Faithfulness
------------
Each cell runs in a fresh process, as the queue runs each grid run (``runner.queue``). The cell's
**real final config** is read through the runner's reader (``runner.sweep.read_frozen_config``),
with its derived LR merged: the Arm P seed-0 final ``{phase}-{dataset}-{bb}-jepa-s0``. The
process then trains it through the runner's own step 7, ``runner.run.train_arm``. That builds
the data (``load_train_data``), ``JepaArm``, the identity and ``train.loop.run_training``:
* the same loader (4 persistent workers, pinned memory);
* the same seed key, hence the same masks and data order as the final's first steps;
* bf16 autocast, micro-batch 256, the determinism flags and ``CUBLAS_WORKSPACE_CONFIG``
  (``runner.run.set_process_env``);
* the GPU sidecar (``runner.run.gpu_sidecar``) and the throughput guard
  (``runner.throughput.ref_for``).
Nothing under ``src/``, ``configs/`` or ``prereg/`` changes.

Only the horizon is changed, in memory: ``horizon.max_steps = warmup + steps``,
``horizon.hfix = False`` and ``horizon.plateau_stop = False``. The loop requires the first two
together, and the third guarantees that the run reaches its step count. All three only decide
*when the run stops*, which happens outside every bracket. The run directory is a temporary
directory, so nothing is written under ``results/`` or ``runs/``. ``README.md`` lists every
difference from a real run, with its expected effect on the share.

Budget guard
------------
``--max-gpu-h`` (default 2.0) caps the **charged** time: the wall time of each cell's process,
from launch to exit. That covers start-up, data loading, validation and teardown, so it bounds
the GPU's occupancy from above. The trainer's own bracketed seconds are reported beside it.
* A cell is refused before it starts if its estimate, plus the kill's reserve
  (``KILL_RESERVE_S``: the SIGTERM grace and one poll), would push the charged total past the
  cap. The estimate is ``SETUP_ALLOWANCE_S + (warmup + steps) x Arm P's reference step x
  STEP_MARGIN``.
* A running cell is killed ``KILL_RESERVE_S`` before the cap, so the cap holds strictly, and
  at ``CELL_TIMEOUT_S`` (a hang).
* ``--out``'s ``budget.jsonl`` logs every attempt. A re-run with the same ``--out`` resumes: it
  skips the cells already done and charges every earlier attempt. An attempt whose parent died
  is charged its child's own wall time if the child finished, else its estimate. A cell whose
  attempt was accepted is never measured again.

Launch preconditions and exclusivity
------------------------------------
* The parent holds ``<out>/.lock`` (``runner.run.try_exclusive_lock``) for its whole life, and
  passes it to each cell's process, so a second parent refuses (exit 2) while either lives.
* Before each cell, the runner's own launch checks run: ``runner.preflight``'s PF09 (AC
  power), PF10 (no compute process on the GPU: another job, or an orphaned trainer) and PF11
  (the env fingerprint equals ``results/env_baseline.json``: driver, torch, CUDA, packages),
  with the context ``runner.run.preflight_context`` builds. A failure launches nothing, is
  logged in the ledger, and stops the run (exit 5). Each real final passed them at its start.
* SIGTERM and SIGHUP stop the parent cleanly: the running cell's process group is killed, its
  attempt is closed in the ledger, the lock is released. A SIGHUP the launcher ignores
  (``nohup``) stays ignored.

Outputs (into ``--out``)
------------------------
* ``fractions_remeasured.csv``: W1's schema, its 9 columns in W1's order. Each cell has three
  ``stat`` rows, ``median``, ``mean`` and ``p90``, as W1 has; E5 reads only the median.
  * ``step_P_ms`` is the measured bracketed step, not W1's reference.
  * ``step_S_ms`` is W1's own: Arm S's reference step from ``throughput_ref.csv``.
  * ``p_source`` is ``d26_gpu_bracket``.
  With all 24 cells, E5 accepts the file unchanged (``--fractions-remeasured``).
* ``steps_raw.csv``: one row per step, the warm-up included and flagged.
* ``summary.csv``: one row per measured cell, in the order the cells ran: the median share
  (reading G's value) beside the pre-declared conditions, i.e. the mean bracket over the real
  final's ``gpu_s / steps``, the busy SM clock over the final's, and the GPU temperatures
  (README, "How reading G is read").
* ``env.json``: the setup. It holds the torch, CUDA and cuDNN versions, the GPU and its driver,
  the launch checks, and per cell: the GPU temperature, SM clock and power at its start and end
  (idle readings, from the same ``nvidia-smi`` query and parser as the trainer's
  ``monitor.gpu_log``); the busy conditions from the cell's own sidecar log; the real final's
  facts (its mean bracket, busy clock and temperature, code commit and driver); the conditions;
  the bias diagnostics; the host's load; and every attempt. It also holds the cores the main
  thread ran on, the commit, the argv, the settings and the budget totals.
* ``digest.txt``: the sha256 of every output file, including ``summary.csv``,
  ``cells/*.json`` (the child's raw record per cell) and ``budget.jsonl``. ``logs/`` holds each
  child's output.

``--cpu-dry-run`` (tests only) runs the same parent/child path on the CPU at a tiny step count.
It never writes a file E5 would accept. Its share file is ``fractions_remeasured.DRY_RUN.csv``,
with a ``dry_run`` column, and its ``stat`` values are ``dry_run_median`` and so on, so E5
finds no ``median`` row and refuses it.

Exit codes: 0 done; 2 a usage refusal, before anything runs (CUDA hidden without
``--cpu-dry-run``; an ``--out`` in the repository's ``results/``, ``runs/``, ``configs/``,
``src/``, ``prereg/``, ``data/`` or W1's directory, or one that is not an earlier D26 output; a
cell outside the 24 grid cells or without its config; a final whose run-directory copies differ
from the committed config; an ``--out`` held by another run, measured with other settings, or
whose ledger shows a cell already measured); 3 a cell failed (see ``logs/<cell>.log``); 4 the
budget guard stopped the run; 5 a launch check failed before a cell. Whatever was measured is
written in every case but 2.

Run as::

    CUDA_VISIBLE_DEVICES=0 uv run --frozen --offline --no-sync python -I \\
        docs/paper/exploratory/d26/remeasure.py --root <repo> --out <dir> [--cells ...] \\
        [--steps N] [--warmup W] [--max-gpu-h 2.0]

The module's top level is free of torch, as ``runner.run``'s is: a child sets its process
environment (``CUBLAS_WORKSPACE_CONFIG``; a hidden GPU on a dry run) before torch loads.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import dataclasses
import functools
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from jepa_mu.runner.resolve import REPO_ROOT, ConfigError, derived_path
from jepa_mu.utils.hashing import sha256_file, write_sha256_manifest
from jepa_mu.utils.log import (
    JsonlLog,
    atomic_write_bytes,
    atomic_write_json,
    encode_csv_line,
    format_cell,
    utc_now,
)

LABEL = "Exploratory (pre-declared 2026-11-30); never a verdict"
PLAN = "docs/paper/exploratory-plan.md §6b, the D26 note (2026-12-03, before any result)"
SCRIPT = Path(__file__).resolve()
W1_REL = Path("docs/paper/exploratory/w1")

N_GRID_CELLS = 24  # 8 datasets x b1-b3; the cifar100 anchor has no Arm S, so no cap_S
ARM_P_SEED = 0  # the cell's seed-0 Arm P final
BATCH = 256  # train.data.BATCH (that module imports torch; the child checks the two agree)
DEFAULT_STEPS, DEFAULT_WARMUP = 200, 20
DRY_STEPS, DRY_WARMUP = 2, 1
DEFAULT_MAX_GPU_H = 2.0
SETUP_ALLOWANCE_S = 60.0  # start-up, data load, validation and teardown, per cell
STEP_MARGIN = 1.5  # the estimate's margin on the reference step
FALLBACK_STEP_MS = 500.0  # a dry run whose root has no throughput reference
CELL_TIMEOUT_S = 600.0  # a cell past 10 min is hung (expected: under 2 min)
POLL_S = 0.5
KILL_GRACE_S = 30.0  # SIGTERM, then SIGKILL (runner.run.SIDECAR_STOP_S's value)
KILL_RESERVE_S = KILL_GRACE_S + POLL_S  # a kill started this early still ends inside the cap
DRY_THREAD_VARS = {
    "OMP_NUM_THREADS": "4",
    "MKL_NUM_THREADS": "4",
}  # runner.queue.child_env's advice

W1_COLUMNS = (
    "slug", "backbone", "stat", "step_P_ms", "step_S_ms", "p_source", "mask_ms",
    "share_of_P_step_pct", "cap_S_inflation_pct",
)  # fmt: skip
STATS = ("median", "mean", "p90")
P_SOURCE, P_SOURCE_DRY = "d26_gpu_bracket", "d26_cpu_dry_run"
DRY_STAT_PREFIX = "dry_run_"
FRACTIONS, FRACTIONS_DRY = "fractions_remeasured.csv", "fractions_remeasured.DRY_RUN.csv"
STEPS_RAW, ENV_JSON, DIGEST, LEDGER = "steps_raw.csv", "env.json", "digest.txt", "budget.jsonl"
CELLS_DIR, LOGS_DIR, LOCK, SUMMARY = "cells", "logs", ".lock", "summary.csv"
OUT_FORBIDDEN = tuple(Path(d) for d in ("results", "runs", "configs", "src", "prereg", "data"))
OUT_FORBIDDEN += (W1_REL,)
EXIT_OK, EXIT_USAGE, EXIT_CELL_FAILED, EXIT_BUDGET, EXIT_LAUNCH = 0, 2, 3, 4, 5
# runner.preflight's launch checks that make a bracket comparable with the finals' (each final
# passed all of them at its start): AC power, no other compute process on the GPU, and the env
# fingerprint (driver, torch, CUDA, packages) equal to results/env_baseline.json.
LAUNCH_CHECKS = ("PF09", "PF10", "PF11")
STOP_SIGNALS = (signal.SIGTERM, signal.SIGHUP)  # both stop the parent cleanly (SystemExit)
SUMMARY_COLUMNS = (
    "order", "cell_id", "run_id", "share_median_pct", "share_ratio_of_sums_pct",
    "exposed_share_median_pct", "step_mean_ms", "final_step_mean_ms", "step_ratio",
    "busy_sm_clock_mhz", "final_busy_sm_clock_mhz", "clock_ratio", "n_busy", "final_n_busy",
    "busy_temperature_c", "final_busy_temperature_c", "gpu_temperature_start_c",
    "gpu_temperature_end_c", "attempts", "start_utc",
)  # fmt: skip
NOTES = (
    (
        "gpu_start and gpu_end are idle readings: the parent samples nvidia-smi just before a "
        "cell's process starts and just after it exits, so their SM clock and power are idle "
        "values and only the temperature says something. The busy SM clock is the sidecar's "
        "(busy.median_sm_clock_mhz and n_busy, monitor.gpu_log.summarize over the cell's own "
        "gpu_log.csv; thermal is runner.run.thermal_summary of the same rows)."
    ),
    (
        "The median row's share_of_P_step_pct is the median of the per-step shares (100 x "
        "mask_ms / step_ms of the same step). It is not 100 x mask_ms / step_P_ms of its own "
        "row, whose columns are medians taken separately: do not check the file by recomputing it."
    ),
    (
        "Reading G uses every cell as measured (README, 'How reading G is read', pre-declared "
        "2026-12-03 before any GPU run): no cell is dropped, re-run or re-weighted because of "
        "its conditions ratios, which are disclosed beside it. A cell is re-run only after a "
        "mechanical failure: a refused sum check, a crash, or a failed launch check."
    ),
    (
        "budget.charged_gpu_h is entered by hand into the project's budget and gate ledgers; "
        "this script writes nothing under results/."
    ),
)
STEP_COLUMNS = (
    "cell_id", "run_id", "device", "k", "epoch", "epoch_first", "measured", "mask_ms",
    "mask_cpu_ms", "step_ms", "share_pct", "cap_S_inflation_pct", "mask_exposed_ms", "cpu",
    "core_class",
)  # fmt: skip
CORE_CLASS_FILES = {
    "P": Path("/sys/devices/cpu_core/cpus"),
    "E": Path("/sys/devices/cpu_atom/cpus"),
}
SETTINGS_CHECKED = ("warmup", "steps", "dry_run", "root", "data_root")


class Refusal(Exception):
    """A usage refusal (exit 2), raised before anything runs."""


# --------------------------------------------------------------------------- the arithmetic


def q(xs: Sequence[float], p: float) -> float:
    """W1's quantile (``w1/bench_masks.py``): nearest rank, index ``round(p * (n - 1))``."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]


STAT_FNS: dict[str, Callable[[Sequence[float]], float]] = {
    "median": statistics.median,
    "mean": statistics.fmean,
    "p90": lambda xs: q(xs, 0.90),
}


def step_share_pct(mask_ms: float, step_ms: float) -> float:
    """``100 x mask_ms / step_ms`` of one step. The draw lies inside the bracket, so a share
    outside [0, 100) (or a non-finite input) is a broken measurement, never a value."""
    if not (math.isfinite(mask_ms) and math.isfinite(step_ms) and 0.0 <= mask_ms < step_ms):
        raise ValueError(f"mask {mask_ms!r} ms and bracketed step {step_ms!r} ms give no share "
                         f"in [0, 100)")  # fmt: skip
    return 100.0 * mask_ms / step_ms


def cap_inflation_pct(mask_ms: float, step_ms: float) -> float:
    """W1's ``cap_S_inflation_pct`` of one step: ``100 x mask / (step - mask)``."""
    step_share_pct(mask_ms, step_ms)
    return 100.0 * mask_ms / (step_ms - mask_ms)


def cell_stats(doc: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Per stat (median, mean, p90): that statistic over the measured steps (``k >= warmup``)
    of the mask time, the bracketed step, the per-step share and the per-step inflation. The
    share's statistic is taken over the paired per-step shares, not as a ratio of two
    statistics."""
    recs = [r for r in doc["records"] if r["k"] >= doc["warmup"]]
    if not recs:
        raise ValueError(f"{doc['cell_id']}: no measured step (all {len(doc['records'])} are "
                         f"warm-up)")  # fmt: skip
    m = [float(r["mask_ms"]) for r in recs]
    s = [float(r["step_ms"]) for r in recs]
    share = [step_share_pct(a, b) for a, b in zip(m, s, strict=True)]
    infl = [cap_inflation_pct(a, b) for a, b in zip(m, s, strict=True)]
    return {
        stat: {"mask_ms": f(m), "step_ms": f(s), "share_pct": f(share), "inflation_pct": f(infl)}
        for stat, f in STAT_FNS.items()
    }


def fractions_bytes(
    docs: Sequence[Mapping[str, Any]], step_s_ms: Mapping[str, float], *, dry_run: bool
) -> bytes:
    """The share file in W1's schema, three stat rows per cell in ``docs`` order. A dry run's
    file leads with a ``dry_run`` column and prefixes every stat, so it has no ``median`` row."""
    cols = ("dry_run", *W1_COLUMNS) if dry_run else W1_COLUMNS
    lines = [encode_csv_line(cols)]
    for d in docs:
        cell = d["cell_id"]
        slug, bb = cell.split("__")
        stats = cell_stats(d)
        for stat in STATS:
            x = stats[stat]
            row = {
                "dry_run": True,
                "slug": slug,
                "backbone": bb,
                "stat": DRY_STAT_PREFIX + stat if dry_run else stat,
                "step_P_ms": x["step_ms"],
                "step_S_ms": step_s_ms.get(cell, math.nan),
                "p_source": P_SOURCE_DRY if dry_run else P_SOURCE,
                "mask_ms": x["mask_ms"],
                "share_of_P_step_pct": x["share_pct"],
                "cap_S_inflation_pct": x["inflation_pct"],
            }
            lines.append(encode_csv_line([format_cell(row[c]) for c in cols]))
    return b"".join(lines)


def core_class(cpu: int | None, classes: Mapping[str, frozenset[int]]) -> str | None:
    for name, cpus in classes.items():
        if cpu is not None and cpu in cpus:
            return name
    return None


def step_rows(doc: Mapping[str, Any], classes: Mapping[str, frozenset[int]]) -> list[dict]:
    """``steps_raw.csv``'s rows for one cell: every step, the warm-up flagged unmeasured."""
    spe, warmup = doc["spe"], doc["warmup"]
    rows = []
    for r in doc["records"]:
        k, m, s = r["k"], float(r["mask_ms"]), float(r["step_ms"])
        rows.append({
            "cell_id": doc["cell_id"],
            "run_id": doc["run_id"],
            "device": doc["device"],
            "k": k,
            "epoch": k // spe + 1,
            "epoch_first": k % spe == 0,  # after a validation (or the fresh start): GPU idle
            "measured": k >= warmup,
            "mask_ms": m,
            "mask_cpu_ms": r["mask_cpu_ms"],
            "step_ms": s,
            "share_pct": step_share_pct(m, s),
            "cap_S_inflation_pct": cap_inflation_pct(m, s),
            "mask_exposed_ms": r["mask_exposed_ms"],
            "cpu": r["cpu"],
            "core_class": core_class(r["cpu"], classes),
        })  # fmt: skip
    return rows


# --------------------------------------------------------------------------- the budget


def estimate_cell_s(step_ref_ms: float, warmup: int, steps: int) -> float:
    """A cell's charged seconds, from above: set-up plus every step at the reference step time
    (``throughput_ref.csv``'s Arm P training step, W1's denominator) with a margin."""
    return SETUP_ALLOWANCE_S + (warmup + steps) * step_ref_ms / 1e3 * STEP_MARGIN


def budget_refusal(
    *, charged_s: float, estimate_s: float, cap_s: float, reserve_s: float = KILL_RESERVE_S
) -> str | None:
    """Why a cell may not start, or None. Its estimate plus the kill's reserve must fit: a cell
    is killed ``reserve_s`` before the cap, so that its SIGTERM grace ends inside it."""
    if charged_s + estimate_s + reserve_s > cap_s:
        return (f"charged {charged_s:.1f} s + this cell's estimate {estimate_s:.1f} s + the "
                f"kill's reserve {reserve_s:g} s would pass the cap of {cap_s:g} s "
                f"({cap_s / 3600:g} GPU-h)")  # fmt: skip
    return None


def host_state() -> dict[str, Any]:
    """The host's load when a cell starts or ends (review M1: the finals' is unrecorded)."""
    mem = None
    with contextlib.suppress(OSError, ValueError, IndexError):
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                mem = int(line.split()[1])
    return {"loadavg": list(os.getloadavg()), "mem_available_kib": mem}


class Ledger:
    """``budget.jsonl``: one ``start`` row before each cell's process launches (its estimate,
    its launch checks, the host's load), one ``end`` row after it exits (its charged wall time,
    exit code, cause, whether its record was accepted, the GPU and host readings), and one
    ``launch_refused`` row for a cell whose launch checks failed (nothing launched)."""

    def __init__(self, path: Path) -> None:
        self.log = JsonlLog(path)

    def rows(self) -> list[dict]:
        return self.log.rows()

    def start(self, cell_id: str, *, estimate_s: float, **fields) -> str:
        attempt = uuid.uuid4().hex[:16]
        self.log.append({"event": "start", "attempt": attempt, "cell_id": cell_id,
                         "estimate_s": float(estimate_s), "utc": utc_now(), **fields})  # fmt: skip
        return attempt

    def end(self, attempt: str, *, charged_s: float, rc: int | None, cause: str, **fields) -> None:
        self.log.append({"event": "end", "attempt": attempt, "charged_s": float(charged_s),
                         "rc": rc, "cause": cause, "utc": utc_now(), **fields})  # fmt: skip

    def launch_refused(self, cell_id: str, *, lines: Sequence[str], **fields) -> None:
        self.log.append({"event": "launch_refused", "cell_id": cell_id, "lines": list(lines),
                         "utc": utc_now(), **fields})  # fmt: skip

    def starts(self) -> dict[str, dict]:
        return {r["attempt"]: r for r in self.rows() if r["event"] == "start"}

    def ends(self) -> dict[str, dict]:
        return {r["attempt"]: r for r in self.rows() if r["event"] == "end"}

    def accepted_cells(self) -> set[str]:
        """The cells with an attempt whose record the parent accepted."""
        starts = self.starts()
        return {starts[a]["cell_id"] for a, r in self.ends().items() if r.get("accepted")}

    def attempts(self, cell_id: str) -> list[dict]:
        """Every attempt at ``cell_id``, in order: its end row's outcome (None: no end row)."""
        ends = self.ends()
        return [
            {"attempt": a, "utc": s["utc"],
             **{k: ends.get(a, {}).get(k) for k in ("rc", "cause", "charged_s", "accepted")}}
            for a, s in self.starts().items()
            if s["cell_id"] == cell_id
        ]  # fmt: skip

    def charged_s(self, cells_dir: Path) -> float:
        """Every attempt's charge: its ``end`` row's; an attempt with none (its parent died) is
        charged its child's own wall time if the child finished, else its estimate."""
        rows, ends = self.rows(), self.ends()
        total = [r["charged_s"] for r in ends.values()]
        for r in rows:
            if r["event"] != "start" or r["attempt"] in ends:
                continue
            path = cells_dir / f"{r['cell_id']}.json"
            done = json.loads(path.read_text("utf-8")) if path.is_file() else {}
            total.append(
                done["child_wall_s"] if done.get("attempt") == r["attempt"] else r["estimate_s"]
            )
        return math.fsum(total)


def kill_group(proc: subprocess.Popen) -> int:
    """SIGTERM to the process group (the child, its loader workers, its GPU sidecar), then
    SIGKILL after ``KILL_GRACE_S``; returns the exit code."""
    for sig, wait in ((signal.SIGTERM, KILL_GRACE_S), (signal.SIGKILL, None)):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        try:
            return proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue
    raise AssertionError("unreachable")


def stop_on_signal(signum: int, frame: object) -> None:
    """SIGTERM and SIGHUP: unwind as ``SystemExit(128 + signum)``, so a running cell's group is
    killed (:func:`run_limited`), its attempt is closed in the ledger and the lock released."""
    raise SystemExit(128 + signum)


def run_limited(
    argv: Sequence[str],
    env: Mapping[str, str],
    log_path: Path,
    *,
    limit_s: float,
    keep_fds: Sequence[int] = (),
) -> tuple[int, float, str]:
    """Run ``argv`` in its own session, output appended to ``log_path``; kill its group once
    ``limit_s`` has passed. Returns ``(exit code, wall seconds, "exit" | "limit")``. Any
    exception while waiting (Ctrl-C; SIGTERM or SIGHUP, which the parent turns into
    ``SystemExit``) kills the group first. ``keep_fds`` stay open in the child: the parent
    passes its ``--out`` lock, so a child left running by a killed parent still holds it."""
    t0 = time.monotonic()
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(
            list(argv),
            cwd=REPO_ROOT,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=tuple(keep_fds),
        )
    cause = "exit"
    try:
        while True:
            try:
                rc = proc.wait(timeout=POLL_S)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() - t0 >= limit_s:
                    cause, rc = "limit", kill_group(proc)
                    break
    except BaseException:
        kill_group(proc)
        raise
    return rc, time.monotonic() - t0, cause


# --------------------------------------------------------------------------- instrumentation


@dataclass(frozen=True)
class MaskCall:
    """One wrapped ``mask_indices`` call: its wall and thread-CPU nanoseconds, the core the
    thread was on right after it, and (CUDA only) an event recorded right after it."""

    wall_ns: int
    cpu_ns: int
    cpu: int | None
    event: Any


def cpu_reader() -> Callable[[], int | None]:
    """The calling thread's current core (libc ``sched_getcpu``), or a reader of None."""
    try:
        fn = ctypes.CDLL(None, use_errno=True).sched_getcpu
    except (OSError, AttributeError):
        return lambda: None
    fn.restype, fn.argtypes = ctypes.c_int, []

    def read() -> int | None:
        c = fn()
        return c if c >= 0 else None

    return read


class Instruments:
    """For one run: wrap the two objects the trainer looks up, and restore them on exit.

    * ``jepa_mu.train.jepa.mask_indices`` (``jepa.py:238``): timed, result returned untouched;
    * ``jepa_mu.train.loop.GpuSecondsMeter`` (``loop.py:620``): a subclass whose ``stop()`` also
      keeps the bracket it has just closed (on CUDA its event pair, on the CPU twin the seconds
      it added). Every base method runs unchanged.

    The loop opens one bracket per optimizer step, and ``train_step`` draws once at its top
    (A20), so the k-th call lies in the k-th bracket: :meth:`records` pairs them and refuses
    unequal counts."""

    def __init__(self, device: Any) -> None:
        import torch

        self._torch = torch
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.masks: list[MaskCall] = []
        self.brackets: list[Any] = []
        self._saved: tuple[Any, Any] | None = None

    def __enter__(self) -> Self:
        from jepa_mu.train import jepa, loop

        if self._saved is not None:
            raise RuntimeError("Instruments are not re-entrant")
        self._saved = (jepa.mask_indices, loop.GpuSecondsMeter)
        jepa.mask_indices = self._wrap(jepa.mask_indices)
        loop.GpuSecondsMeter = self._meter(loop.GpuSecondsMeter)
        return self

    def __exit__(self, *exc: object) -> None:
        from jepa_mu.train import jepa, loop

        jepa.mask_indices, loop.GpuSecondsMeter = self._saved
        self._saved = None

    def _wrap(self, fn: Callable) -> Callable:
        calls, getcpu = self.masks, cpu_reader()
        event = self._torch.cuda.Event if self.cuda else None
        thread_ns, wall_ns = time.thread_time_ns, time.perf_counter_ns

        @functools.wraps(fn)
        def mask_indices(*args: Any, **kwargs: Any) -> Any:
            c0 = thread_ns()
            w0 = wall_ns()
            out = fn(*args, **kwargs)
            w1 = wall_ns()
            c1 = thread_ns()
            ev = None
            if event is not None:  # the bracket's stream reaches it once the draw is over
                ev = event(enable_timing=True)
                ev.record()
            calls.append(MaskCall(wall_ns=w1 - w0, cpu_ns=c1 - c0, cpu=getcpu(), event=ev))
            return out

        return mask_indices

    def _meter(self, base: type) -> type:
        brackets = self.brackets

        class StepMeter(base):  # type: ignore[misc, valid-type]
            def stop(self) -> None:
                before = self._cpu_s
                super().stop()
                brackets.append(self._pairs[-1] if self._cuda else self._cpu_s - before)

        StepMeter.__name__ = StepMeter.__qualname__ = f"Recording{base.__name__}"
        return StepMeter

    def records(self) -> list[dict[str, Any]]:
        """One record per step, in order: ``k``, ``mask_ms``, ``mask_cpu_ms``, ``step_ms``,
        ``mask_exposed_ms`` (None on the CPU) and ``cpu``."""
        if len(self.masks) != len(self.brackets):
            raise RuntimeError(f"{len(self.masks)} mask calls but {len(self.brackets)} brackets: "
                               f"not one draw per bracketed step")  # fmt: skip
        if self.cuda:
            self._torch.cuda.synchronize()
        out = []
        for k, (m, b) in enumerate(zip(self.masks, self.brackets, strict=True)):
            if self.cuda:
                start, end = b
                step_ms, exposed = (
                    float(start.elapsed_time(end)),
                    float(start.elapsed_time(m.event)),
                )
            else:
                step_ms, exposed = b * 1e3, None
            out.append({"k": k, "mask_ms": m.wall_ns / 1e6, "mask_cpu_ms": m.cpu_ns / 1e6,
                        "step_ms": step_ms, "mask_exposed_ms": exposed, "cpu": m.cpu})  # fmt: skip
        return out


# --------------------------------------------------------------------------- the cells


@dataclass(frozen=True)
class Cell:
    cell_id: str
    domain: str
    run_id: str  # the cell's Arm P seed-0 final
    config: Path
    derived: Path


def grid_rows(root: Path) -> list[dict[str, str]]:
    """The 24 grid cells of ``root/results/cells.csv`` (in grid, not the anchor), in its order."""
    path = root / "results" / "cells.csv"
    if not path.is_file():
        raise Refusal(f"no {path}: the grid's cell list (G3)")
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["in_grid"] == "true" and r["role"] != "anchor"]
    if len(rows) != N_GRID_CELLS:
        raise Refusal(f"{path}: {len(rows)} grid cells, want {N_GRID_CELLS}")
    return rows


def split_cells(values: Sequence[str] | None) -> list[str]:
    return [c for v in values or () for c in v.split(",") if c]


def plan_cells(root: Path, requested: Sequence[str]) -> list[Cell]:
    """The cells to measure (all 24 if none is named), each with its final's config and derived
    file, which must exist."""
    from jepa_mu.runner.grid import cell_phase  # imports torch: callers have set their env

    rows = {r["cell_id"]: r for r in grid_rows(root)}
    cells = []
    for cid in dict.fromkeys(requested) if requested else rows:
        if cid not in rows:
            raise Refusal(f"{cid!r} is not one of the {N_GRID_CELLS} grid cells (the cifar100 "
                          f"anchor has no Arm S)")  # fmt: skip
        r = rows[cid]
        phase = cell_phase(r["domain"], r["dataset"])
        run_id = f"{phase}-{r['dataset']}-{r['backbone']}-jepa-s{ARM_P_SEED}"
        config, derived = root / "configs" / "runs" / f"{run_id}.yaml", derived_path(run_id, root)
        for path in (config, derived):
            if not path.is_file():
                raise Refusal(f"{cid}: no {path} (its Arm P seed-0 final's config)")
        cells.append(Cell(cid, r["domain"], run_id, config, derived))
    return cells


def load_cell_config(root: Path, cell: Cell) -> Any:
    """The final's config as the runner reads it (frozen layer + derived LR), checked to be the
    cell's Arm P seed-0 final at the pinned batch."""
    from jepa_mu.runner.sweep import read_frozen_config

    try:
        cfg = read_frozen_config(cell.run_id, root=root, derived=cell.derived)
    except (ConfigError, OSError) as e:
        raise Refusal(f"{cell.cell_id}: {e}") from None
    got = (cfg.arm.name, cfg.run.kind, cfg.run.seed, f"{cfg.run.dataset}__{cfg.run.backbone}")
    if got != ("jepa", "final", ARM_P_SEED, cell.cell_id) or cfg.trainer.batch != BATCH:
        raise Refusal(f"{cell.config}: {got}, batch {cfg.trainer.batch}, is not {cell.cell_id}'s "
                      f"Arm P seed-0 final at batch {BATCH}")  # fmt: skip
    return cfg


def measurement_config(cfg: Any, n_steps: int) -> Any:
    """The final's config with only the horizon cut, in memory (module docstring)."""
    horizon = dataclasses.replace(cfg.horizon, max_steps=n_steps, hfix=False, plateau_stop=False)
    return dataclasses.replace(cfg, horizon=horizon)


def settings(cfg: Any) -> dict[str, Any]:
    return {
        "seed": cfg.run.seed,
        "dataset": cfg.run.dataset,
        "pool_slug": cfg.run.pool_slug,
        "backbone": cfg.run.backbone,
        "phase": cfg.run.phase,
        "kind": cfg.run.kind,
        "cell_int": cfg.run.cell_int,
        "lr": cfg.lr,
        "batch": cfg.trainer.batch,
        "micro_batch": cfg.trainer.micro_batch,
        "autocast_dtype": cfg.precision.autocast_dtype,
        "tf32": cfg.precision.tf32,
        "num_workers": cfg.data.num_workers,
        "persistent_workers": cfg.data.persistent_workers,
        "pin_memory": cfg.data.pin_memory,
        "mediators": cfg.arm.mediators,
        "schedule_epochs": cfg.horizon.schedule_epochs,
        "max_epochs": cfg.horizon.max_epochs,
    }


def reference_steps(root: Path, cells: Sequence[Cell], cfgs: Mapping[str, Any]) -> dict:
    """``{cell: (Arm P ms, Arm S ms)}`` per training step from ``root/results/throughput_ref.csv``
    (W1's reference: ``256 / img_per_s``), None where the table has no row."""
    from jepa_mu.runner.throughput import SC_VARIANTS, THROUGHPUT_REF_REL

    path = root / THROUGHPUT_REF_REL
    table: dict[tuple, float] = {}
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["slot"], r["backbone"], r["arm"], r["micro_batch"])
                table[key] = BATCH / float(r["img_per_s"]) * 1e3
    out = {}
    for c in cells:
        cfg = cfgs[c.cell_id]
        slot = SC_VARIANTS.get(cfg.run.dataset, cfg.run.dataset)
        out[c.cell_id] = (
            table.get((slot, cfg.run.backbone, "jepa", str(cfg.trainer.micro_batch))),
            table.get((slot, cfg.run.backbone, "sup", str(BATCH))),
        )
    return out


def run_copies(root: Path, cell: Cell) -> str:
    """The final's run-directory copies of its config and derived file (``runner.run`` writes
    them at the first start and refuses a restart if either changed) against the committed
    files, as E5's ``check_run_copies``: "identical", or "absent" with no run directory. Any
    difference is a refusal: the final did not train on the config measured here."""
    from jepa_mu.runner.run import DERIVED_FILE, RUN_CONFIG

    run_dir = root / "runs" / cell.run_id
    if not run_dir.is_dir():
        return "absent"
    for name, source in ((RUN_CONFIG, cell.config), (DERIVED_FILE, cell.derived)):
        copy = run_dir / name
        if not copy.is_file():
            raise Refusal(f"{cell.cell_id}: {run_dir} has no {name}")
        if copy.read_bytes() != source.read_bytes():
            raise Refusal(f"{cell.cell_id}: {copy} differs from {source}: the final did not "
                          f"train on the config measured here")  # fmt: skip
    return "identical"


def gpu_log_rows(path: Path) -> list[dict[str, str]] | None:
    """A ``gpu_log.csv``'s rows (``monitor.gpu_log.GPU_COLUMNS`` strings), None if absent."""
    from jepa_mu.utils.log import decode_csv_lines, rows_as_dicts

    return rows_as_dicts(decode_csv_lines(path.read_bytes()), path) if path.is_file() else None


def busy_conditions(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """The busy samples' conditions (``utilization >= 50 %``, ``monitor.gpu_log.is_busy``):
    their count, median SM clock and throttled share (``monitor.gpu_log.summarize``, as each
    run's ``thermal`` block), and their median temperature."""
    from jepa_mu.monitor.gpu_log import is_busy, summarize

    s = summarize(rows)
    temps = [float(r["temperature_gpu"]) for r in rows if is_busy(r) and r["temperature_gpu"]]
    return {
        "n_busy": s["n_busy"],
        "median_sm_clock_mhz": s["median_sm_clock_mhz"],
        "throttle_pct": s["throttle_pct"],
        "median_temperature_c": statistics.median(temps) if temps else None,
    }


def final_facts(root: Path, run_id: str) -> dict[str, Any] | None:
    """The real final's timing and conditions, from its run directory (no benefit, verdict or
    accuracy value is read), or None where it has no ``train_summary.json``. Sources:

    * ``mean_bracket_ms``: ``train_summary.json`` ``gpu_s / steps``, the mean of its brackets;
    * ``busy``: :func:`busy_conditions` over ``gpu_log.csv``'s samples up to the summary's
      ``end_utc`` (its training; the GPU stage's samples come after). The summary's own
      ``thermal`` block, ``runner.run.thermal_summary`` of the same file when training ended,
      is kept beside it as ``summary_thermal``;
    * ``code_commit``, ``driver``, ``env_fingerprint``: ``meta.json``, as the runner wrote it."""
    run_dir = root / "runs" / run_id
    path = run_dir / "train_summary.json"
    if not path.is_file():
        return None
    s = json.loads(path.read_text("utf-8"))
    rows = gpu_log_rows(run_dir / "gpu_log.csv")
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text("utf-8")) if meta_path.is_file() else {}
    end = s.get("end_utc")
    return {
        "mean_bracket_ms": 1e3 * float(s["gpu_s"]) / int(s["steps"]) if s.get("steps") else None,
        "busy": None
        if rows is None or end is None
        else busy_conditions([r for r in rows if r["timestamp_utc"] <= end]),
        "summary_thermal": s.get("thermal"),
        "end_utc": end,
        "code_commit": meta.get("code_commit"),
        "driver": meta.get("driver"),
        "env_fingerprint": meta.get("env_fingerprint"),
        "sources": {
            "mean_bracket_ms": f"runs/{run_id}/train_summary.json: gpu_s / steps",
            "busy": f"runs/{run_id}/gpu_log.csv, samples up to train_summary.json end_utc; "
            "monitor.gpu_log.summarize and is_busy (utilization >= 50 %)",
            "code_commit": f"runs/{run_id}/meta.json",
        },
    }


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def conditions(
    step_mean_ms: float,
    busy: Mapping[str, Any] | None,
    final: Mapping[str, Any] | None,
    gpu_start: Mapping[str, Any] | None,
    gpu_end: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The pre-declared conditions comparison (README, 'How reading G is read'): the measured
    mean bracket over the final's ``gpu_s / steps`` (mean against mean), the measured busy SM
    clock over the final's, and the GPU temperatures. Disclosed beside reading G; never used to
    drop, re-run or re-weight a cell."""
    b, fb = busy or {}, (final or {}).get("busy") or {}
    final_step = final["mean_bracket_ms"] if final else None
    return {
        "step_mean_ms": step_mean_ms,
        "final_step_mean_ms": final_step,
        "step_ratio": _ratio(step_mean_ms, final_step),
        "busy_sm_clock_mhz": b.get("median_sm_clock_mhz"),
        "final_busy_sm_clock_mhz": fb.get("median_sm_clock_mhz"),
        "clock_ratio": _ratio(b.get("median_sm_clock_mhz"), fb.get("median_sm_clock_mhz")),
        "n_busy": b.get("n_busy"),
        "final_n_busy": fb.get("n_busy"),
        "busy_temperature_c": b.get("median_temperature_c"),
        "final_busy_temperature_c": fb.get("median_temperature_c"),
        "gpu_temperature_start_c": (gpu_start or {}).get("temperature_gpu"),
        "gpu_temperature_end_c": (gpu_end or {}).get("temperature_gpu"),
    }


def bias_diagnostics(doc: Mapping[str, Any]) -> dict[str, float | None]:
    """Over the measured steps (review M5): the ratio of sums ``100 x sum(mask) / sum(step)``,
    which is what scales ``cap_S`` (a sum of brackets); the median exposed share
    ``100 x mask_exposed_ms / step_ms``, the slack of the share's upper bound (CUDA only); and
    the median ``mask_cpu_ms / mask_ms``, below 1 when the draw was preempted."""
    recs = [r for r in doc["records"] if r["k"] >= doc["warmup"]]
    exposed = [100.0 * r["mask_exposed_ms"] / r["step_ms"] for r in recs
               if r.get("mask_exposed_ms") is not None]  # fmt: skip
    cpu = [r["mask_cpu_ms"] / r["mask_ms"] for r in recs
           if r.get("mask_cpu_ms") is not None and r["mask_ms"] > 0]  # fmt: skip
    return {
        "share_ratio_of_sums_pct": 100.0
        * math.fsum(r["mask_ms"] for r in recs)
        / math.fsum(r["step_ms"] for r in recs),
        "exposed_share_median_pct": statistics.median(exposed) if exposed else None,
        "mask_cpu_over_wall_median": statistics.median(cpu) if cpu else None,
    }


# --------------------------------------------------------------------------- one cell (child)


def _no_beat(fields: Mapping[str, Any]) -> None:
    """The queue's heartbeat writer stands here (it writes ``status.json`` once a minute)."""


def check_run(run_id: str, outcome: Any, records: Sequence[Mapping[str, Any]], n: int) -> None:
    """Refuse a cell whose records are not one per bracketed step of a run that stopped by
    max_steps after ``n`` steps, whose brackets do not sum to the trainer's own charge
    (``outcome.gpu_s``, relative 1e-9), or that has a step without a share in [0, 100)."""
    o = outcome
    if (o.stopped_by, o.steps, len(records)) != ("max_steps", n, n):
        raise RuntimeError(f"{run_id}: stopped by {o.stopped_by} after {o.steps} steps with "
                           f"{len(records)} records, not by max_steps after {n}")  # fmt: skip
    bracket_s = math.fsum(r["step_ms"] for r in records) / 1e3
    if not math.isclose(bracket_s, o.gpu_s, rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError(f"{run_id}: the per-step brackets sum to {bracket_s!r} s, the "
                           f"trainer charged {o.gpu_s!r} s")  # fmt: skip
    for r in records:
        step_share_pct(r["mask_ms"], r["step_ms"])


def run_child(args: argparse.Namespace) -> int:
    """Measure one cell in this fresh process and write ``--out/cells/<cell>.json``."""
    t0 = time.monotonic()
    dry = args.cpu_dry_run
    from jepa_mu.runner.run import set_process_env

    set_process_env("cpu" if dry else "cuda")  # before torch loads (runner.run, step 2)
    import torch

    from jepa_mu.runner import throughput
    from jepa_mu.runner.queue import QUEUE_COMMIT_ENV
    from jepa_mu.runner.run import GPU_LOG, gpu_sidecar, thermal_summary, train_arm
    from jepa_mu.train.data import BATCH as TRAIN_BATCH

    if TRAIN_BATCH != BATCH:
        raise RuntimeError(f"train.data.BATCH is {TRAIN_BATCH}, this script assumes {BATCH}")
    # No CUDA call before run_training (loop.py:646, its loader workers fork first); the parent
    # has checked that CUDA is visible.
    device = torch.device("cpu" if dry else "cuda")
    root, out, data_root = args.root.resolve(), args.out.resolve(), args.data_root.resolve()
    (cell,) = plan_cells(root, [args.child])
    cfg0 = load_cell_config(root, cell)
    n = args.warmup + args.steps
    cfg = measurement_config(cfg0, n)
    ref = throughput.ref_for(
        cfg, device_type=device.type, table=root / throughput.THROUGHPUT_REF_REL
    )
    commit = os.environ.get(QUEUE_COMMIT_ENV, "")
    start_utc = utc_now()
    with tempfile.TemporaryDirectory(prefix="d26-") as tmp:
        run_dir = Path(tmp) / "runs" / cfg.run.run_id
        run_dir.mkdir(parents=True)
        with gpu_sidecar(run_dir, cfg.run.run_id, device, repo_root=Path(tmp)):
            with Instruments(device) as ins:
                trained = train_arm(cfg, run_dir, config_path=cell.config, data_root=data_root,
                                    device=device, beat=_no_beat, code_commit=commit, fresh=True,
                                    derived=cell.derived, throughput_ref=ref)  # fmt: skip
            records = ins.records()
        cuda = device.type == "cuda"
        thermal = thermal_summary(run_dir) if cuda else None
        rows = gpu_log_rows(run_dir / GPU_LOG) if cuda else None
        busy = busy_conditions(rows) if rows is not None else None
    o = trained.outcome
    check_run(cell.run_id, o, records, n)
    doc = {
        "analysis": "D26",
        "label": LABEL,
        "cell_id": cell.cell_id,
        "run_id": cell.run_id,
        "domain": cell.domain,
        "attempt": args.attempt,
        "dry_run": dry,
        "device": device.type,
        "warmup": args.warmup,
        "steps": args.steps,
        "root": str(root),
        "data_root": str(data_root),
        "config": str(cell.config),
        "config_sha256": sha256_file(cell.config),
        "derived": str(cell.derived),
        "derived_sha256": sha256_file(cell.derived),
        "settings": settings(cfg0),
        "changed": {
            f"horizon.{k}": [getattr(cfg0.horizon, k), getattr(cfg.horizon, k)]
            for k in ("max_steps", "hfix", "plateau_stop")
        },
        "spe": trained.spe,
        "outcome": {
            "stopped_by": o.stopped_by,
            "steps": o.steps,
            "epochs_trained": o.epochs_trained,
            "gpu_s": o.gpu_s,
        },
        "throughput_ref_img_per_s": ref,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_threads": torch.get_num_threads(),
        "thermal": thermal,
        "busy": busy,
        "cpu_reader": cpu_reader()() is not None,
        "commit": commit,
        "start_utc": start_utc,
        "end_utc": utc_now(),
        "child_wall_s": time.monotonic() - t0,
        "records": records,
    }
    atomic_write_json(out / CELLS_DIR / f"{cell.cell_id}.json", doc)
    st = cell_stats(doc)["median"]
    print(f"d26 child: {cell.cell_id}: median share {st['share_pct']:.3f} % (mask "
          f"{st['mask_ms']:.3f} ms, step {st['step_ms']:.2f} ms); {n} steps, trainer gpu_s "
          f"{o.gpu_s:.3f}", flush=True)  # fmt: skip
    return EXIT_OK


# --------------------------------------------------------------------------- the parent


def out_refusal(out: Path, root: Path) -> str | None:
    """Why ``--out`` is refused: it is a repository root (``--root`` or the code tree) or lies
    in one's ``results/``, ``runs/``, ``configs/``, ``src/``, ``prereg/``, ``data/`` or W1
    directory; it is not a directory; or it holds files but no ``budget.jsonl``, so it is not an
    earlier D26 output (E5's ``out/``, say, whose ``digest.txt`` this would overwrite)."""
    for base in dict.fromkeys((root, REPO_ROOT)):
        if out == base or any(out == base / d or (base / d) in out.parents for d in OUT_FORBIDDEN):
            return (f"--out {out} is the repository or lies in its "
                    f"{', '.join(map(str, OUT_FORBIDDEN))}")  # fmt: skip
    if out.exists() and not out.is_dir():
        return f"--out {out} exists and is not a directory"
    if out.is_dir() and any(out.iterdir()) and not (out / LEDGER).is_file():
        return f"--out {out} is not empty and not an earlier D26 output (no {LEDGER})"
    return None


def cuda_available() -> bool:
    """Whether CUDA is visible, asked of a throwaway process: the parent itself never touches
    the CUDA driver, so PF10 (no compute process on the GPU) can never see it."""
    probe = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
    r = subprocess.run([sys.executable, "-I", "-c", probe], stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=300, check=False)  # fmt: skip
    return r.returncode == 0


def launch_context(run_id: str) -> Any:
    """The launch preflight's context for ``run_id``, built by the runner itself
    (``runner.run.preflight_context``, run.py:681). Its sysfs root and ``nvidia-smi`` runner
    are the injectable effects the tests replace."""
    from jepa_mu.runner.run import preflight_context

    return preflight_context(run_id, REPO_ROOT)


def launch_checks(run_id: str) -> dict[str, Any]:
    """``runner.preflight``'s own PF09 (``_pf09_ac_power``, preflight.py:499), PF10
    (``_pf10_gpu_idle``, :516) and PF11 (``_pf11_fingerprint``, :532), taken from its
    ``CHECKS`` table (:559) and reported with its ``_fail_line`` (:594), as each real final
    passed them at its start. ``lines`` is empty when all three pass."""
    from jepa_mu.runner.preflight import CHECKS, _fail_line

    ctx = launch_context(run_id)
    lines = [_fail_line(pf, detail) for pf in LAUNCH_CHECKS for detail in CHECKS[pf](ctx)]
    return {"checks": list(LAUNCH_CHECKS), "lines": lines}


def gpu_sample() -> dict[str, Any]:
    """One sample of the trainer's sidecar query (``monitor.gpu_log``'s fields and parser,
    ``nvidia-smi`` through NVML: no CUDA context), or the error."""
    from jepa_mu.monitor.gpu_log import GPU_FIELDS, parse_sample, read_ac_online
    from jepa_mu.runner.env import NvidiaSmiError, nvidia_query

    try:
        values = nvidia_query(GPU_FIELDS)
        return parse_sample(", ".join(values[f] for f in GPU_FIELDS), read_ac_online())
    except (NvidiaSmiError, ValueError) as e:
        return {"error": str(e)}


def gpu_identity() -> dict[str, Any]:
    from jepa_mu.runner.env import GPU_FIELDS, NvidiaSmiError, nvidia_query

    try:
        return nvidia_query(GPU_FIELDS)
    except NvidiaSmiError as e:
        return {"error": str(e)}


def parse_cpu_list(text: str) -> frozenset[int]:
    """``0-11,14`` -> {0, ..., 11, 14} (the kernel's cpulist format)."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if part:
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
    return frozenset(cpus)


def core_classes() -> dict[str, frozenset[int]]:
    """``{"P": performance cores, "E": efficiency cores}`` of a hybrid CPU; {} elsewhere."""
    out = {}
    for name, path in CORE_CLASS_FILES.items():
        with contextlib.suppress(OSError, ValueError):
            out[name] = parse_cpu_list(path.read_text())
    return out


def _git(args: Sequence[str]) -> str | None:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True,
                       timeout=60, check=False)  # fmt: skip
    return r.stdout if r.returncode == 0 else None


def cpu_model() -> str | None:
    with contextlib.suppress(OSError):
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return None


def child_environment(commit: str, *, dry: bool) -> dict[str, str]:
    """The queue's minimal child environment (``runner.queue.child_env``). A dry run hides the
    GPU and caps the BLAS threads; a GPU run keeps the caller's ``CUDA_VISIBLE_DEVICES``."""
    from jepa_mu.runner.queue import child_env

    env = child_env(commit, device="cpu" if dry else None)
    if dry:
        env.update(DRY_THREAD_VARS)
    elif "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    return env


def read_docs(out: Path, universe: Sequence[str], want: Mapping[str, Any]) -> dict[str, dict]:
    """The cells already measured into ``out``; refused when one was measured with other
    settings, or is not a grid cell."""
    docs = {}
    for path in sorted((out / CELLS_DIR).glob("*.json")):
        d = json.loads(path.read_text("utf-8"))
        cid = d.get("cell_id")
        if cid != path.stem or cid not in universe:
            raise Refusal(f"{path} is not a grid cell's record")
        if diff := {k: d.get(k) for k in SETTINGS_CHECKED if d.get(k) != want[k]}:
            raise Refusal(f"{path} was measured with other settings {diff} (now "
                          f"{ {k: want[k] for k in diff} }); use a new --out")  # fmt: skip
        docs[cid] = d
    return docs


def cell_summary(
    doc: Mapping[str, Any],
    ledger_rows: Mapping[str, Any],
    refs: tuple[float | None, float | None],
    final: Mapping[str, Any] | None,
    classes: Mapping[str, frozenset[int]],
) -> dict[str, Any]:
    """``env.json``'s entry for one measured cell. ``ledger_rows`` holds the accepted attempt's
    ``start`` and ``end`` rows (``end`` None if the parent died before writing it) and every
    attempt at the cell."""
    measured = [r for r in step_rows(doc, classes) if r["measured"]]
    by_class: dict[str, int] = {}
    by_core: dict[str, int] = {}
    for r in measured:
        by_class[r["core_class"] or "unknown"] = by_class.get(r["core_class"] or "unknown", 0) + 1
        by_core[str(r["cpu"])] = by_core.get(str(r["cpu"]), 0) + 1
    exposed = [r["mask_exposed_ms"] for r in measured if r["mask_exposed_ms"] is not None]
    start, end = ledger_rows["start"] or {}, ledger_rows["end"]
    stats = cell_stats(doc)
    keys = ("run_id", "attempt", "domain", "config", "config_sha256", "derived_sha256",
            "settings", "changed", "spe", "outcome", "device", "device_name", "torch_threads",
            "thermal", "busy", "throughput_ref_img_per_s", "commit", "start_utc", "end_utc",
            "child_wall_s")  # fmt: skip
    gpu_start = end.get("gpu_start") if end else None
    gpu_end = end.get("gpu_end") if end else None
    return {
        **{k: doc.get(k) for k in keys},
        "charged_s": end["charged_s"] if end else doc["child_wall_s"],
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "launch_checks": start.get("launch_checks"),
        "host_start": start.get("host"),
        "host_end": end.get("host") if end else None,
        "attempts": ledger_rows["attempts"],
        "cpu": {"reader": doc.get("cpu_reader"), "by_class": by_class, "by_core": by_core},
        "medians": stats["median"],
        "means": stats["mean"],
        "mask_exposed_ms_median": statistics.median(exposed) if exposed else None,
        **bias_diagnostics(doc),
        "w1_step_P_ms": refs[0],
        "final": final,
        "conditions": conditions(
            stats["mean"]["step_ms"], doc.get("busy"), final, gpu_start, gpu_end
        ),
    }


def summary_rows(cells: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``summary.csv``: one row per measured cell in the order the cells ran, reading G's value
    with the pre-declared conditions beside it (README, 'How reading G is read')."""
    ordered = sorted(cells.items(), key=lambda kv: kv[1]["start_utc"])
    rows = []
    for i, (cid, c) in enumerate(ordered, 1):
        k = c["conditions"]
        rows.append({
            "order": i, "cell_id": cid, "run_id": c["run_id"],
            "share_median_pct": c["medians"]["share_pct"],
            "share_ratio_of_sums_pct": c["share_ratio_of_sums_pct"],
            "exposed_share_median_pct": c["exposed_share_median_pct"],
            **{col: k[col] for col in SUMMARY_COLUMNS if col in k},
            "attempts": len(c["attempts"]), "start_utc": c["start_utc"],
        })  # fmt: skip
    return rows


def write_outputs(out: Path, ctx: Mapping[str, Any]) -> str:
    """``steps_raw.csv``, the share file, ``summary.csv``, ``env.json`` and ``digest.txt`` from
    every cell measured into ``out``; returns ``digest.txt``'s sha256."""
    universe, docs, classes, dry = ctx["universe"], ctx["docs"], ctx["classes"], ctx["dry_run"]
    ordered = [docs[c] for c in universe if c in docs]
    lines = [encode_csv_line(STEP_COLUMNS)]
    for d in ordered:
        lines += [encode_csv_line([format_cell(r[c]) for c in STEP_COLUMNS])
                  for r in step_rows(d, classes)]  # fmt: skip
    atomic_write_bytes(out / STEPS_RAW, b"".join(lines))
    refs = ctx["refs"]
    step_s = {c: refs[c][1] for c in refs if refs[c][1] is not None}
    frac = out / (FRACTIONS_DRY if dry else FRACTIONS)
    atomic_write_bytes(frac, fractions_bytes(ordered, step_s, dry_run=dry))
    ledger, plan = ctx["ledger"], ctx["plan"]
    starts, ends = ledger.starts(), ledger.ends()
    cells = {}
    for d in ordered:
        cid = d["cell_id"]
        rows = {"start": starts.get(d["attempt"]), "end": ends.get(d["attempt"]),
                "attempts": ledger.attempts(cid)}  # fmt: skip
        final = plan[cid]["final"] if cid in plan else None
        cells[cid] = cell_summary(d, rows, refs.get(cid, (None, None)), final, classes)
    summary = [encode_csv_line(SUMMARY_COLUMNS)]
    summary += [encode_csv_line([format_cell(r[c]) for c in SUMMARY_COLUMNS])
                for r in summary_rows(cells)]  # fmt: skip
    atomic_write_bytes(out / SUMMARY, b"".join(summary))
    charged = ledger.charged_s(out / CELLS_DIR)

    def one(key: str) -> Any:
        values = sorted({json.dumps(d.get(key)) for d in ordered})
        return json.loads(values[0]) if len(values) == 1 else [json.loads(v) for v in values]

    env = {
        "analysis": "D26: the GPU re-measurement of Arm P's mask-draw share (E5 reading G)",
        "label": LABEL,
        "plan_doc": PLAN,
        "notes": list(NOTES),
        "dry_run": dry,
        "argv": ctx["argv"],
        "script_sha256": sha256_file(SCRIPT),
        "commit": ctx["commit"],
        "tracked_tree_clean": ctx["tree_clean"],
        "code_tree": str(REPO_ROOT),
        "root": str(ctx["root"]),
        "data_root": str(ctx["data_root"]),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "steps": ctx["steps"],
        "warmup": ctx["warmup"],
        "torch": one("torch") if ordered else None,
        "cuda": one("cuda") if ordered else None,
        "cudnn": one("cudnn") if ordered else None,
        "device_name": one("device_name") if ordered else None,
        "gpu": ctx["gpu"],
        "cpu_model": cpu_model(),
        "core_classes": {k: sorted(v) for k, v in classes.items()},
        "launch_checks": None
        if dry
        else {
            "checks": list(LAUNCH_CHECKS),
            "how": "runner.preflight.CHECKS (preflight.py:559): _pf09_ac_power (:499), "
            "_pf10_gpu_idle (:516), _pf11_fingerprint (:532), with runner.run.preflight_context "
            "(run.py:681), before every cell; a failure launches nothing and stops the run",
        },
        "budget": {
            "max_gpu_h": ctx["max_gpu_h"],
            "charged_gpu_s": charged,
            "charged_gpu_h": charged / 3600.0,
            "trainer_bracket_gpu_s": math.fsum(d["outcome"]["gpu_s"] for d in ordered),
            "attempts": len(starts),
            "what": "charged = each cell process's wall time, launch to exit, over every attempt "
            "into this --out (budget.jsonl); the trainer's own bracketed GPU-seconds are inside "
            "it. Enter charged_gpu_h into the project's budget and gate ledgers by hand.",
        },
        "requested": ctx["requested"],
        "order": [r["cell_id"] for r in summary_rows(cells)],
        "refused": ctx["refused"],
        "failed": ctx["failed"],
        "launch_check_failed": ctx["launch_check_failed"],
        "not_started": [c for c in ctx["requested"] if c not in docs],
        "complete": not ctx["refused"]
        and ctx["failed"] is None
        and ctx["launch_check_failed"] is None
        and all(c in docs for c in ctx["requested"]),
        "files": {
            "fractions": frac.name,
            "steps_raw": STEPS_RAW,
            "summary": SUMMARY,
            "cells": f"{CELLS_DIR}/*.json",
            "ledger": LEDGER,
            "logs": f"{LOGS_DIR}/*.log",
        },
        "plan": plan,
        "cells": cells,
    }
    atomic_write_json(out / ENV_JSON, env)
    files = [out / STEPS_RAW, frac, out / SUMMARY, out / ENV_JSON,
             *(out / CELLS_DIR / f"{c}.json" for c in cells)]  # fmt: skip
    if (out / LEDGER).is_file():
        files.append(out / LEDGER)
    return write_sha256_manifest(files, root=out, out=out / DIGEST)


def install_stop_signals() -> dict[int, Any]:
    """SIGTERM and SIGHUP raise ``SystemExit`` (:func:`stop_on_signal`); returns the previous
    handlers. A SIGHUP the launcher set to be ignored (``nohup``) stays ignored: it asked for
    the run to survive a hangup, and the child runs in its own session anyway."""
    previous = {s: signal.getsignal(s) for s in STOP_SIGNALS}
    for s in STOP_SIGNALS:
        if not (s == signal.SIGHUP and previous[s] == signal.SIG_IGN):
            signal.signal(s, stop_on_signal)
    return previous


def restore_signals(previous: Mapping[int, Any]) -> None:
    for s, handler in previous.items():
        signal.signal(s, signal.SIG_DFL if handler is None else handler)


def plan_run(root: Path, args: argparse.Namespace, dry: bool) -> dict[str, Any]:
    """Everything decided before ``--out`` is touched: the cells, their configs and reference
    steps, and their finals' run-directory copies and facts. Raises :class:`Refusal`."""
    universe = [r["cell_id"] for r in grid_rows(root)]
    cells = plan_cells(root, split_cells(args.cells))
    cfgs = {c.cell_id: load_cell_config(root, c) for c in cells}
    refs = reference_steps(root, cells, cfgs)
    if not dry and (missing := [c for c, (p, _) in refs.items() if p is None]):
        raise Refusal(f"{root / 'results/throughput_ref.csv'} has no Arm P row for {missing}")
    plan = {
        c.cell_id: {"run_id": c.run_id, "run_copies": run_copies(root, c),
                    "final": final_facts(root, c.run_id)}
        for c in cells
    }  # fmt: skip
    return {"universe": universe, "cells": cells, "refs": refs, "plan": plan}


def run_parent(args: argparse.Namespace, argv_record: list[str]) -> int:
    dry = args.cpu_dry_run
    steps = args.steps if args.steps is not None else (DRY_STEPS if dry else DEFAULT_STEPS)
    warmup = args.warmup if args.warmup is not None else (DRY_WARMUP if dry else DEFAULT_WARMUP)
    if steps < 1 or warmup < 0 or not (math.isfinite(args.max_gpu_h) and args.max_gpu_h > 0):
        print("d26: usage: --steps >= 1, --warmup >= 0, --max-gpu-h > 0", file=sys.stderr)
        return EXIT_USAGE
    if not dry and not cuda_available():
        print(f"d26: usage: CUDA is hidden or absent (CUDA_VISIBLE_DEVICES="
              f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); the measurement needs the GPU, and "
              f"--cpu-dry-run is for tests only; refused", file=sys.stderr)  # fmt: skip
        return EXIT_USAGE
    from jepa_mu.data.registry import DEFAULT_DATA_ROOT
    from jepa_mu.runner.run import try_exclusive_lock

    root, out = args.root.resolve(), args.out.resolve()
    data_root = (args.data_root or DEFAULT_DATA_ROOT).resolve()
    if (refusal := out_refusal(out, root)) is not None:
        print(f"d26: usage: {refusal}; refused", file=sys.stderr)
        return EXIT_USAGE
    try:
        planned = plan_run(root, args, dry)
    except Refusal as e:
        print(f"d26: usage: {e}; refused", file=sys.stderr)
        return EXIT_USAGE
    for sub in (CELLS_DIR, LOGS_DIR):
        (out / sub).mkdir(parents=True, exist_ok=True)
    (out / LEDGER).touch()  # marks the directory as a D26 output from its first use
    lock_fd = try_exclusive_lock(out / LOCK)  # runner.run's (run.py:563), held for life
    if lock_fd is None:
        holder = (out / LOCK).read_text(errors="replace").strip() or "?"
        print(f"d26: usage: {out / LOCK} is held (pid {holder}): another remeasure.py, or a cell "
              f"process it started, still runs into this --out; wait until it has exited; "
              f"refused", file=sys.stderr)  # fmt: skip
        return EXIT_USAGE
    try:
        return run_locked(args, argv_record, planned, root, out, data_root, steps, warmup,
                          lock_fd)  # fmt: skip
    finally:
        os.close(lock_fd)


def run_locked(
    args: argparse.Namespace,
    argv_record: list[str],
    planned: Mapping[str, Any],
    root: Path,
    out: Path,
    data_root: Path,
    steps: int,
    warmup: int,
    lock_fd: int,
) -> int:
    """The measurement, under the ``--out`` lock."""
    dry = args.cpu_dry_run
    universe, cells, refs = planned["universe"], planned["cells"], planned["refs"]
    ledger, cap_s = Ledger(out / LEDGER), args.max_gpu_h * 3600.0
    want = {"warmup": warmup, "steps": steps, "dry_run": dry, "root": str(root),
            "data_root": str(data_root)}  # fmt: skip
    try:
        docs = read_docs(out, universe, want)
        if again := sorted(ledger.accepted_cells() & {c.cell_id for c in cells} - set(docs)):
            raise Refusal(f"{again} already measured (an accepted attempt in {LEDGER}) but the "
                          f"record is gone; D26 re-runs a cell only after a mechanical failure; "
                          f"restore {CELLS_DIR}/<cell>.json or use a new --out")  # fmt: skip
    except Refusal as e:
        print(f"d26: usage: {e}; refused", file=sys.stderr)
        return EXIT_USAGE
    commit = (_git(["rev-parse", "HEAD"]) or "").strip()
    status = _git(["status", "--porcelain", "--untracked-files=no"])
    classes = core_classes()
    refused: list[str] = []
    failed: str | None = None
    launch_failed: dict[str, Any] | None = None
    code = EXIT_OK
    previous = install_stop_signals()
    try:
        for i, cell in enumerate(cells):
            if cell.cell_id in docs:
                continue
            left = [c.cell_id for c in cells[i:] if c.cell_id not in docs]
            charged = ledger.charged_s(out / CELLS_DIR)
            ref_ms = refs[cell.cell_id][0]
            est = estimate_cell_s(ref_ms if ref_ms is not None else FALLBACK_STEP_MS, warmup, steps)
            if (why := budget_refusal(charged_s=charged, estimate_s=est, cap_s=cap_s)) is not None:
                refused = left
                print(f"d26: budget: {cell.cell_id} refused: {why}; not started: {refused}",
                      file=sys.stderr)  # fmt: skip
                code = EXIT_BUDGET
                break
            checks = None if dry else launch_checks(cell.run_id)
            if checks is not None and checks["lines"]:
                ledger.launch_refused(cell.cell_id, lines=checks["lines"], host=host_state())
                launch_failed = {"cell_id": cell.cell_id, "lines": checks["lines"]}
                head = (f"d26: launch check failed before {cell.cell_id}; nothing launched; "
                        f"not started: {left}")  # fmt: skip
                print("\n".join([head, *checks["lines"]]), file=sys.stderr)
                code = EXIT_LAUNCH
                break
            limit = min(CELL_TIMEOUT_S, cap_s - charged - KILL_RESERVE_S)
            print(f"d26: {cell.cell_id} ({cell.run_id}): starting; estimate {est:.0f} s, charged "
                  f"so far {charged:.0f} s of {cap_s:g} s", flush=True)  # fmt: skip
            attempt = ledger.start(cell.cell_id, estimate_s=est, launch_checks=checks,
                                   host=host_state())  # fmt: skip
            g0 = None if dry else gpu_sample()
            argv = [sys.executable, "-I", str(SCRIPT), "--child", cell.cell_id, "--attempt",
                    attempt, "--root", str(root), "--out", str(out), "--data-root",
                    str(data_root), "--steps", str(steps), "--warmup", str(warmup),
                    *(["--cpu-dry-run"] if dry else [])]  # fmt: skip
            log = out / LOGS_DIR / f"{cell.cell_id}.log"
            t0 = time.monotonic()
            try:
                rc, wall, cause = run_limited(argv, child_environment(commit, dry=dry), log,
                                              limit_s=limit, keep_fds=(lock_fd,))  # fmt: skip
            except BaseException:
                ledger.end(attempt, charged_s=time.monotonic() - t0, rc=None, cause="interrupted",
                           accepted=False, host=host_state())  # fmt: skip
                raise
            path = out / CELLS_DIR / f"{cell.cell_id}.json"
            doc = json.loads(path.read_text("utf-8")) if path.is_file() else {}
            accepted = rc == 0 and doc.get("attempt") == attempt
            ledger.end(attempt, charged_s=wall, rc=rc, cause=cause, accepted=accepted,
                       gpu_start=g0, gpu_end=None if dry else gpu_sample(),
                       host=host_state())  # fmt: skip
            if not accepted:
                if cause == "limit" and limit < CELL_TIMEOUT_S:
                    refused = left
                    print(f"d26: budget: {cell.cell_id} killed at the cap after {wall:.0f} s; "
                          f"not measured: {refused}", file=sys.stderr)  # fmt: skip
                    code = EXIT_BUDGET
                else:
                    failed = cell.cell_id
                    print(f"d26: {cell.cell_id} failed (exit {rc}, {cause}, {wall:.0f} s); see "
                          f"{log}", file=sys.stderr)  # fmt: skip
                    code = EXIT_CELL_FAILED
                break
            docs[cell.cell_id] = doc
            st = cell_stats(doc)["median"]
            print(f"d26: {cell.cell_id}: median share {st['share_pct']:.3f} % (mask "
                  f"{st['mask_ms']:.3f} ms of a {st['step_ms']:.2f} ms bracket); {wall:.0f} s "
                  f"charged", flush=True)  # fmt: skip
    finally:
        restore_signals(previous)
    ctx = {
        "universe": universe, "docs": docs, "classes": classes, "dry_run": dry, "refs": refs,
        "ledger": ledger, "plan": planned["plan"], "root": root, "data_root": data_root,
        "argv": argv_record, "commit": commit,
        "tree_clean": None if status is None else status == "",
        "steps": steps, "warmup": warmup, "gpu": None if dry else gpu_identity(),
        "max_gpu_h": args.max_gpu_h, "requested": [c.cell_id for c in cells],
        "refused": refused, "failed": failed, "launch_check_failed": launch_failed,
    }  # fmt: skip
    digest = write_outputs(out, ctx)
    report(out, docs, ledger, classes, args.max_gpu_h)
    print(f"d26: wrote {FRACTIONS_DRY if dry else FRACTIONS}, {STEPS_RAW}, {SUMMARY}, {ENV_JSON}; "
          f"digest.txt sha256 {digest}")  # fmt: skip
    return code


def report(
    out: Path,
    docs: Mapping[str, Any],
    ledger: Ledger,
    classes: Mapping[str, frozenset[int]],
    max_gpu_h: float,
) -> None:
    """The closing lines: the conditions table (``summary.csv``), the E-core warning, the
    charged total."""
    env = json.loads((out / ENV_JSON).read_text("utf-8"))

    def f(x: Any, spec: str) -> str:
        return "-" if x is None or x == "" else format(x, spec)

    print("d26: cell             share%  step/final  clock/final  T start/busy/end C")
    for r in summary_rows(env["cells"]):
        print(f"d26: {r['cell_id']:16s} {f(r['share_median_pct'], '6.3f')}  "
              f"{f(r['step_ratio'], '10.3f')}  {f(r['clock_ratio'], '11.3f')}  "
              f"{f(r['gpu_temperature_start_c'], 'g')}/{f(r['busy_temperature_c'], 'g')}/"
              f"{f(r['gpu_temperature_end_c'], 'g')}")  # fmt: skip
    e_steps = sum(
        1
        for d in docs.values()
        for r in step_rows(d, classes)
        if r["measured"] and r["core_class"] == "E"
    )
    if e_steps:
        print(f"d26: warning: {e_steps} measured steps drew their masks on an E-core")
    charged = ledger.charged_s(out / CELLS_DIR)
    bracket = math.fsum(d["outcome"]["gpu_s"] for d in docs.values())
    print(f"d26: {len(docs)} of {N_GRID_CELLS} grid cells measured into {out}; charged "
          f"{charged:.1f} GPU-s ({charged / 3600:.3f} GPU-h) of the {max_gpu_h:g} GPU-h cap; "
          f"the trainer's own bracketed seconds inside it: {bracket:.1f} s")  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="remeasure.py",
        description="D26: Arm P's mask-draw share of its GPU-seconds bracket, re-measured on the "
        "GPU per grid cell (E5's reading G). " + LABEL + ".",
    )
    ap.add_argument("--root", type=Path, required=True, help="the repository root (read only)")
    ap.add_argument("--out", type=Path, required=True, help="the output directory (resumable)")
    ap.add_argument(
        "--cells", nargs="+", default=None, help="grid cells to measure (default: all 24)"
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help=f"measured steps per cell (default {DEFAULT_STEPS}; dry run {DRY_STEPS})",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=None,
        help=f"unmeasured first steps (default {DEFAULT_WARMUP}; dry run {DRY_WARMUP})",
    )
    ap.add_argument(
        "--max-gpu-h",
        type=float,
        default=DEFAULT_MAX_GPU_H,
        help="the cap on the charged time over this --out",
    )
    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="processed data (default: the code tree's data/, as runner.run)",
    )
    ap.add_argument(
        "--cpu-dry-run",
        action="store_true",
        help="tests only: the same path on the CPU; writes no file E5 accepts",
    )
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--attempt", default=None, help=argparse.SUPPRESS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.child is not None:
        return run_child(args)
    return run_parent(args, list(sys.argv) if argv is None else [str(SCRIPT), *argv])


if __name__ == "__main__":
    raise SystemExit(main())
