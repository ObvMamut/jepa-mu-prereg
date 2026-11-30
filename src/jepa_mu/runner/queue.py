"""The supervising, crash-tolerant run queue (06 §8.1-§8.2; digest 06 §1.6-§1.7, D07, D08, D10,
D20, D22; rulings R17, R18).

What it does
------------
:func:`run_queue` consumes a queue file (``configs/queues/*.csv``) strictly in its frozen order,
one run at a time. For each row it runs the launch preflight, starts the child in its own process
group, watches its heartbeat, and when the child ends decides what the exit means: done, retry
after a backoff, give up (``failed``), or stop the whole queue for a human (``blocked``). Every
attempt is charged to the GPU-hour budget ledger (``results/budget.csv``).

All state lives in files (06:654-656): each run's ``status.json`` (schema and single-writer
handoff in :mod:`jepa_mu.runner.run`) and the queue's launch record ``runs/.queue-current.json``.
So the queue process itself may crash, be killed, or the laptop may reboot: a restarted queue
*reconciles* (:func:`reconcile`, the D10 table) and carries on exactly.

The rules, and why
------------------
* **One queue** (``flock`` on ``runs/.queue.lock``): two supervisors would launch two trainers.
* **One trainer per run.** A launch is followed by the launch record; ``SIGINT``/``SIGTERM``/
  ``SIGHUP`` are held from just before the launch until the record is on disk, so stopping the
  queue can never leave a live child that no file names. ``SIGKILL`` cannot be held: against it
  (and against a run started by hand) the child holds ``runs/<id>/.run.lock`` for its whole life,
  and the queue treats a held lock as a live child: it adopts it, or halts when it cannot tell
  whose it is, and never launches beside it.
* **Strict order** (06:708-709): the next run is the first row in file order that is runnable and
  whose ``depends_on`` rows are all done (D11). A failed row blocks only its dependents (05:945).
* **Process groups.** The launcher must start each child with ``start_new_session=True``: the
  child is then the leader of its own group, ``uv run`` and the python under it and the GPU
  sidecar all share it, and ``killpg`` hits exactly them (never the queue). The queue checks this
  after every launch.
* **Hangs** (06:1096-1098): heartbeat age is measured on ``CLOCK_MONOTONIC``, which stops during a
  suspend, so only a real hang ages it. Age > ``hang_s`` (300 s) -> ``SIGTERM`` to the group, 30 s
  grace, ``SIGKILL``; cause ``hang``, counted.
* **Suspends** (D07): ``BOOTTIME - MONOTONIC`` grows by the time spent suspended. Growth > 5 s
  during the child's life -> cause ``suspend``, not an attempt, even when the wake killed the
  child or hung its CUDA call.
* **Attempts** (D20): ``counted_attempts`` counts consecutive counted interruptions *without
  checkpoint progress*; a new checkpoint resets it to 0. When it exceeds the row's
  ``max_resumes`` the run is ``failed`` (with the default 3: the 4th no-progress failure).
  Backoff before relaunch k: ``min(30 * 2**(k-1), 600)`` s.
* **Exit codes** (R17): 0 done; 2/3/4/6 blocked and the queue exits nonzero (a refusal is a fact
  about the code, the data or the environment, and retrying cannot fix it); 5 OOM, counted; any
  other code or signal a crash, counted. What the child *recorded* (``exit_code``, or state
  ``done``) wins over how its process ended: an adopted child has no exit code to read, and a run
  that finished but then crashed in teardown is done. Disagreements are logged as ``note``
  events.
* **Writes after the writer is gone.** Once the child has exited, whatever is left of its process
  group is ``SIGKILL``\\ ed before the queue writes ``status.json``.
* **Preflight** before every launch, in the queue process. Integrity failures (PF01-PF07, PF11)
  block the row and stop the queue. Transient ones (PF08 disk halt, PF09 off AC, PF10 GPU busy)
  block the row and re-check every 300 s: "the GPU should never be idle while the queue is
  non-empty" (06:702-705), and nothing a human must judge has changed.
* **Between runs**: a ``cooldown_requested`` run (the sidecar saw 10 min of hardware thermal
  slowdown) is followed by 900 s of idle; the queue refuses to launch if ``HEAD`` moved since it
  started (the code would change mid-queue).
* **Budget** (D22): ``wall_s`` is the attempt's ``CLOCK_MONOTONIC`` lifetime (suspend excluded,
  lost work included), ``cuda_gpu_s`` the child's CUDA-event seconds. An attempt that ended
  without a new checkpoint lost its work and is charged to ``reserve/lost``. A child that charges
  itself (the thermal re-bench tool) is not charged twice. A GPU stage runs inside the train
  child, so the attempt's ``wall_s`` already pays for it and nothing is added to ``cuda_gpu_s``
  (R5).

Phase 3 (plan Task 22)
----------------------
* **Uncharged rows** (X1, R10). The ``lrsel``, ``cap`` and ``p7-reeval`` bench rows run on the
  CPU (:data:`BENCH_PATTERNS`, ``charged=False``). They launch with the GPU hidden whatever the
  queue's ``--device``, and their attempts never reach ``budget.csv``: the wall time goes into
  ``status.json`` and a ``note`` event (``what=uncharged_row``). The category ``uncharged`` is
  accepted on these rows only. Their attempt numbers come from their own history, since the
  ledger holds none of them. Each bench row is hung after its command's ``timeout_s``:
  ``p7-reeval`` gets :data:`P7_REEVAL_TIMEOUT_S`, the others :data:`BENCH_TIMEOUT_S`.
* **Evaluation actions** (R6, R9). After a train row's exit 0, and at startup for every row in
  queue order, the queue runs the row's actions synchronously before the next launch, as its
  :func:`rows_state` says. ``RE_EVAL`` is the CPU stage, ``nice -n 10 PYTHON -I -m jepa_mu.eval.stage
  cpu RUN_DIR`` with the queue's own interpreter. It runs in the queue's own process group, so a
  signal to the whole group (``killpg``, a hangup of the queue's terminal) takes it along. A
  ``kill -9`` of the queue's pid alone, or the kernel's OOM killer, leaves it running as an
  orphan. That is safe: the orphan holds the run lock, so a restarted queue defers the row until
  the stage ends, then commits its staged rows (R-T22a). ``COMMIT_STAGED``
  is ``results_io.commit_staged``. ``GC`` is ``cache_gc.gc_run``, done only on runs that have
  expected rows (final, anchor, rand). It deletes the pooled feature arrays and the training
  checkpoints ``ckpt/last.pt``, ``best.pt`` and ``prev.pt``, since nothing reads ``ckpt/`` after
  ``gc`` (user decision 2026-11-20, user page §9.6). ``init.pt``, ``primary.pt`` and ``hfix.pt``
  stay. A sweep point is never collected and keeps its ``ckpt/last.pt`` and feature cache. Each
  action runs at most once per pass. A failure (a ``GC`` refusal included) blocks the
  row (cause ``re_eval``, ``commit_staged`` or ``gc``) and halts the queue. A stage still running
  after :data:`STAGE_TIMEOUT_S` gets ``SIGTERM``, then ``SIGKILL``, and is such a failure. A run
  lock still held (an orphan stage of a queue whose pid alone died) defers the row: it is not
  blocked and does not halt, and the queue retries it before every launch. Its dependents wait,
  because :func:`next_runnable` needs a dependency's rows committed (or a sweep point's record).
  Once nothing else can launch and a deferral is :data:`STAGE_TIMEOUT_S` old, that row is
  blocked (cause ``re_eval``, the holder's pid named) and the queue halts. A grid run relaunched
  with uncommitted rows first has its ``rows.csv`` set aside (renamed, never committed): those
  rows came from an attempt that never got to done.
* **Throughput** (C section 6 item 12, A10). After a CUDA grid train run's exit 0,
  ``throughput.throughput_verdict`` compares the run with G3's reference rate. Below 75 % the row
  is blocked with cause ``throughput`` and the queue halts. A table that cannot answer halts the
  same way. The verdict is kept on the attempt's history entry, so it is acted on once.
* **Resuming after a post-run halt.** A row blocked after its exit 0 (the four causes above) is
  never relaunched, since its training is done. Restarting the queue is the human's go-ahead:
  the row goes back to ``done`` (a ``note`` with ``what=unblocked``), and the queue retries its
  remaining actions. **Any** restart is the go-ahead, a reboot recovery included, so a
  throughput halt is overridden by restarting: its verdict is never asked again.
* **``--root``** (R21). ``results_root`` holds ``configs/`` (the frozen grid configs) and
  ``results/`` (``results.csv``, ``throughput_ref.csv``). It is passed as ``--root`` to every
  train child, CPU row and stage. ``None`` means the repository, and then no ``--root`` is passed
  at all, so a P1 argv is Phase 2's byte for byte.

Not here: ``depends_on`` tokens such as ``lr:{cell}:{arm}`` (dependencies are run ids, R11).
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from jepa_mu.analysis import results_io
from jepa_mu.eval import cache_gc
from jepa_mu.eval.protocol import CPU_PROBE_THREADS
from jepa_mu.monitor import disk
from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner import budget, throughput
from jepa_mu.runner import run as status_contract
from jepa_mu.runner.plan import RUN_ID_RE
from jepa_mu.runner.preflight import PreflightContext, preflight
from jepa_mu.runner.resolve import ANCHOR_PHASE, CELL_PHASES, RunConfig
from jepa_mu.runner.run import (
    EXIT_CKPT,
    EXIT_IDENTITY,
    EXIT_OOM,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    F_ATTEMPTS,
    F_BOOT_ID,
    F_CAUSE,
    F_CKPT_STEP,
    F_CKPT_STEP_MAX,
    F_COOLDOWN,
    F_COUNTED,
    F_CUDA_GPU_S,
    F_EPOCH,
    F_EXIT_CAUSE,
    F_EXIT_CODE,
    F_HISTORY,
    F_IMG_PER_S,
    F_LAUNCH_MONO,
    F_LAUNCH_UTC,
    F_MONO,
    F_PGID,
    F_PID,
    F_PID_STARTTIME,
    F_STATE,
    F_SUSP_OFFSET_START,
    RUN_LOCK_FILE,
    SUMMARY_FILE,
    RunLocked,
    StatusError,
    acquire_run_lock,
    current_boot_id,
    pid_alive,
    pid_starttime,
    read_status,
    run_lock_held,
    run_lock_holder,
    suspend_offset,
    try_exclusive_lock,
    write_status,
)
from jepa_mu.runner.sweep import POINT_FILE, read_frozen_config
from jepa_mu.utils.log import (
    atomic_write_json,
    decode_csv_lines,
    event,
    fsync_dir,
    jsonable,
    rows_as_dicts,
    utc_now,
)
from jepa_mu.utils.store import DuplicateKeyError, LockedCsv

# The lifecycle enum belongs to the status.json contract (runner.run); the queue re-exports it.
STATES = status_contract.STATES

QUEUE_COLUMNS = ("order", "run_id", "kind", "depends_on", "max_resumes", "budget_category")
KINDS = ("train", "bench")

RUNNABLE_STATES = frozenset({"queued", "preflight", "blocked", "interrupted"})
DONE_STATES = frozenset({"done", "gc"})

# Pinned and PROPOSED values of 06 §8.1 / digest 06 §1.6 (seconds).
HANG_S = 300.0
POLL_S = 10.0
TERM_GRACE_S = 30.0
REPREFLIGHT_S = 300.0
COOLDOWN_S = 900.0
SUSPEND_THRESHOLD_S = 5.0
BACKOFF_BASE_S = 30.0
BACKOFF_MAX_S = 600.0
DISK_CHECK_S = 600.0  # monitor.disk: "the queue's main loop calls check every 600 s"
# A bench child writes no heartbeat (tools/thermal_rebench.py runs a frozen 3600 s); it is
# supervised by a wall-clock ceiling of 1.5x that duration instead (BenchCommand.timeout_s).
BENCH_TIMEOUT_S = 5400.0
# p7-reeval re-runs the CPU stage over the P7 runs: 1.5x the plan's 7 h upper CPU-stage total
# (R-T22b).
P7_REEVAL_TIMEOUT_S = 1.5 * 7 * 3600.0
# One run's CPU stage, and how long a held run lock may defer a row while nothing else can launch
# (R-T22a). The plan's 1.6-7 h CPU-stage total over ~296 checkpoints is about 20-85 s a checkpoint,
# and a run has at most 2, so 5400 s is a ~30x margin. Re-pin it from P2's measured re_eval wall_s
# (the note events) before P3.
STAGE_TIMEOUT_S = 5400.0

# run_queue return codes
QUEUE_OK = 0  # every row done
QUEUE_HALT = 1  # stopped for a human: a refusal, an integrity preflight failure, HEAD moved, ...
QUEUE_USAGE = 2  # the queue file is unreadable or invalid
QUEUE_LOCKED = 3  # another queue holds runs/.queue.lock
QUEUE_INCOMPLETE = 4  # nothing runnable is left, but some rows failed (or depend on a failed row)

# reconcile() actions (the D10 table)
ADOPT = "adopt"
HANG_KILL = "hang_kill"
RESUME = "resume"
RESTART = "restart"
ATTEMPT_RULE = "attempt_rule"
PREFLIGHT = "preflight"
COMMIT_STAGED = "commit_staged"
RE_EVAL = "re_eval"
GC = "gc"
ORPHAN = "orphan"
LOCKED = "locked"  # a process the queue cannot account for holds the run lock: halt, write nothing
SKIP = "skip"

LOCK_NAME = ".queue.lock"
RECORD_NAME = ".queue-current.json"
CHILD_LOG = "child.log"
LOST_CATEGORY = "reserve/lost"
TRANSIENT_PREFLIGHT = frozenset({"PF08", "PF09", "PF10"})
QUEUE_COMMIT_ENV = "JEPA_MU_QUEUE_COMMIT"  # the start commit, for the child's PF02
DEFERRED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)  # held from launch to record

# R17 refusals: exit code -> cause. Never counted as attempts; the row is blocked for a human.
_REFUSALS = {
    EXIT_USAGE: "usage",
    EXIT_PREFLIGHT: "preflight",
    EXIT_IDENTITY: "identity",
    EXIT_CKPT: "ckpt_corrupt",
}
BLOCKING_CAUSES = frozenset(_REFUSALS.values())

UV_RUN = ("uv", "run", "--frozen", "--offline", "--no-sync")
# The operational flags child_command can pass, in the order it passes them.
OPERATIONAL_FLAGS = ("--device", "--data-root", "--runs-root", "--budget", "--root")
# runner.run's flags; its --root (R21) is Task 21's to add, and it is passed only when set.
TRAIN_FLAGS = frozenset({"--device", "--data-root", "--runs-root", "--root"})

# Phase 3: the evaluation actions (module docstring).
STAGE_LOG = "stage.log"  # runs/{run_id}/stage.log: the CPU stage's stdout and stderr, appended
STAGE_NICE = 10  # the CPU stage yields the CPU to the trainer feeding the GPU (R6)
STAGE_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
RESULTS_REL = Path("results/results.csv")  # under the --root (R21)
GRID_PHASES = (*CELL_PHASES, ANCHOR_PHASE)  # the phases whose train rows have rows_state
ROW_KINDS = ("final", "anchor", "rand")  # the grid kinds that commit rows, and are collected
# A row blocked by one of these causes ended its attempt done: a restart resumes it (module
# docstring), it is never relaunched.
POST_RUN_CAUSES = frozenset({"throughput", RE_EVAL, COMMIT_STAGED, GC})


@dataclass(frozen=True)
class BenchCommand:
    """A bench row's tool: its argv after ``UV_RUN``, and the operational flags it accepts. Only
    those are forwarded: a tool given a flag it does not define would exit 2 (usage).

    ``charged=False`` marks a CPU-only row (X1, R10). It launches with the GPU hidden and
    ``finish`` never charges it. It is the only kind of row that may carry the category
    ``uncharged``. ``timeout_s`` is the wall-clock ceiling after which the row is hung (a bench
    child writes no heartbeat)."""

    argv: tuple[str, ...]
    flags: frozenset[str]
    charged: bool = True
    timeout_s: float = BENCH_TIMEOUT_S


# The re-bench charges its own attempt (row3/rebench), so it takes the ledger path; the
# eval-timing pass (R16) does not charge, so finish() charges it like any other attempt.
BENCH_COMMANDS = {
    "p1-rebench": BenchCommand(
        ("python", "-I", "tools/thermal_rebench.py", "--i-confirm-gpu"), frozenset({"--budget"})
    ),
    "p1-evaltiming": BenchCommand(
        ("python", "-I", "tools/eval_timing.py", "--i-confirm-gpu"),
        frozenset({"--device", "--data-root", "--runs-root"}),
    ),
}

_CPU_FLAGS = frozenset({"--root", "--runs-root"})
_SWEEP_CLI = ("python", "-I", "-m", "jepa_mu.runner.sweep")
# The grid's CPU rows (D G-12, R11), found by pattern after BENCH_COMMANDS: (pattern, the command
# of a match). The phases are the cell phases p2-p5 exactly: P6 has no sweep and no cap (anchors
# only). All three run on the CPU, uncharged, and take --root and --runs-root.
BENCH_PATTERNS: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], BenchCommand]], ...] = (
    (
        re.compile(r"^p[2-5]-lrsel-([a-z0-9]+)-(b[123])-(jepa|sup)$"),
        lambda m: BenchCommand((*_SWEEP_CLI, "lrsel", m[0]), _CPU_FLAGS, charged=False),
    ),
    (
        re.compile(r"^p[2-5]-cap-([a-z0-9]+)-(b[123])$"),
        lambda m: BenchCommand((*_SWEEP_CLI, "cap", m[0]), _CPU_FLAGS, charged=False),
    ),
    (
        re.compile(r"^p7-reeval$"),
        lambda m: BenchCommand(
            ("python", "-I", "-m", "jepa_mu.eval.stage", "reeval", "--phase", "p7"),
            _CPU_FLAGS,
            charged=False,
            timeout_s=P7_REEVAL_TIMEOUT_S,
        ),
    ),
)

_INT_RE = re.compile(r"\d+")
_BENCH_ID_RE = re.compile(r"p[0-7](?:-[a-z0-9]+)+")


def bench_command(run_id: str) -> BenchCommand | None:
    """The command of bench row ``run_id``: the P1 dictionary first, then the first of
    :data:`BENCH_PATTERNS` that matches it whole; ``None`` for an unknown id."""
    if run_id in BENCH_COMMANDS:
        return BENCH_COMMANDS[run_id]
    for pattern, make in BENCH_PATTERNS:
        if (m := pattern.fullmatch(run_id)) is not None:
            return make(m)
    return None


def is_uncharged(row: QueueRow) -> bool:
    """A CPU-only row: a bench row whose command has ``charged=False`` (X1, R10)."""
    cmd = bench_command(row.run_id) if row.kind == "bench" else None
    return cmd is not None and not cmd.charged


# --------------------------------------------------------------------------- the queue file


@dataclass(frozen=True)
class QueueRow:
    order: int
    run_id: str
    kind: Literal["train", "bench"]
    depends_on: tuple[str, ...]
    max_resumes: int
    budget_category: str


def read_queue(path: Path) -> list[QueueRow]:
    """Parse and validate a queue file; ``ValueError`` names the first bad line.

    Checked before anything runs, so a typo fails now and not after hours on the GPU: the header
    is exactly :data:`QUEUE_COLUMNS`; ``order`` strictly increases down the file; run ids are
    unique (train rows: the 05 §2.3 grammar; bench rows: a ``p{phase}-...`` slug that
    :func:`bench_command` knows); ``kind`` is ``train`` or ``bench``; ``max_resumes`` is an
    integer >= 0; ``budget_category`` is a ledger category, or ``uncharged`` on a CPU-only bench
    row only (R10); ``depends_on`` is a ``;``-separated list of run ids of *earlier* rows (a
    dependency on a later row could never run under the strict order). The ``max_resumes``
    values of 06 section 8.1 are the queue writer's (Task 23); the committed P1 queue predates them."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        table = list(csv.reader(f))
    if not table or tuple(table[0]) != QUEUE_COLUMNS:
        found = tuple(table[0]) if table else None
        raise ValueError(f"{path}: header {found} != {QUEUE_COLUMNS}")
    rows: list[QueueRow] = []
    seen: set[str] = set()
    for lineno, cells in enumerate(table[1:], start=2):
        where = f"{path}:{lineno}"
        if len(cells) != len(QUEUE_COLUMNS):
            raise ValueError(f"{where}: {len(cells)} cells, expected {len(QUEUE_COLUMNS)}")
        d = dict(zip(QUEUE_COLUMNS, cells, strict=True))
        for name in ("order", "max_resumes"):
            if not _INT_RE.fullmatch(d[name]):
                raise ValueError(f"{where}: {name} {d[name]!r} is not an integer >= 0")
        order, run_id, kind = int(d["order"]), d["run_id"], d["kind"]
        if rows and order <= rows[-1].order:
            raise ValueError(
                f"{where}: order {order} does not increase (previous {rows[-1].order})"
            )
        if kind not in KINDS:
            raise ValueError(f"{where}: kind {kind!r} is not one of {KINDS}")
        id_re = RUN_ID_RE if kind == "train" else _BENCH_ID_RE
        if not id_re.fullmatch(run_id):
            raise ValueError(f"{where}: {run_id!r} is not a valid {kind} run id")
        if run_id in seen:
            raise ValueError(f"{where}: duplicate run_id {run_id}")
        if kind == "bench" and bench_command(run_id) is None:
            raise ValueError(
                f"{where}: no command known for bench row {run_id!r} (BENCH_COMMANDS, BENCH_PATTERNS)"
            )
        if d["budget_category"] == budget.UNCHARGED:
            if kind != "bench" or bench_command(run_id).charged:
                raise ValueError(
                    f"{where}: budget category {budget.UNCHARGED!r} is for the CPU-only bench rows "
                    f"(lrsel, cap, p7-reeval; R10), and {run_id} is charged"
                )
        elif d["budget_category"] not in budget.CATEGORIES:
            raise ValueError(
                f"{where}: budget category {d['budget_category']!r} is not one of "
                f"{sorted(budget.CATEGORIES)}"
            )
        deps = tuple(s.strip() for s in d["depends_on"].split(";")) if d["depends_on"] else ()
        for dep in deps:
            if ":" in dep:
                raise ValueError(f"{where}: dependency token {dep!r}: lr:/cap: tokens are Phase 3")
            if dep not in seen:
                raise ValueError(f"{where}: depends on {dep!r}, which is not an earlier row")
        max_resumes, category = int(d["max_resumes"]), d["budget_category"]
        rows.append(QueueRow(order, run_id, kind, deps, max_resumes, category))
        seen.add(run_id)
    return rows


def next_runnable(
    rows: Sequence[QueueRow],
    states: Mapping[str, str],
    rows_state_of: Callable[[str], str] | None = None,
) -> QueueRow | None:
    """The first row in frozen order that is runnable (``queued``, ``preflight``, ``blocked``,
    ``interrupted``; a run with no status is ``queued``) and whose dependencies are all done.

    With ``rows_state_of`` (run id -> :func:`rows_state`), a dependency must also have its
    evaluation finished. A final, anchor or rand run must have its rows ``committed``, and a sweep
    point its point record. A dependency that expects nothing (``none``: P1, bench rows) keeps
    Phase 2's rule, done alone.

    A row whose dependency failed is skipped, never reordered: it simply never becomes runnable,
    while rows that do not depend on the failure keep their places."""

    def ready(dep: str) -> bool:
        if states.get(dep, "queued") not in DONE_STATES:
            return False
        return rows_state_of is None or rows_state_of(dep) in ("none", "committed")

    for row in sorted(rows, key=lambda r: r.order):
        if states.get(row.run_id, "queued") not in RUNNABLE_STATES:
            continue
        if all(ready(dep) for dep in row.depends_on):
            return row
    return None


# --------------------------------------------------------------------------- exit semantics


def classify_exit(
    rc: int | None, *, susp_delta_s: float, boot_changed: bool, hung: bool = False
) -> tuple[str, bool]:
    """``(cause, counted)`` for one ended attempt. ``rc`` is the exit code (negative: killed by
    that signal; ``None``: unknown, the child died while no queue watched it); ``susp_delta_s``
    is the growth of ``BOOTTIME - MONOTONIC`` over the child's life; ``hung``: the queue killed it
    for a stale heartbeat.

    In priority order: a suspend (> 5 s) explains a hang, so a hung-and-suspended child is
    ``suspend`` (a wake can hang a CUDA call instead of raising); ``0`` is ``ok``; the R17 refusals
    are never counted; a reboot is counted (digest 06 §1.6); then ``suspend``; ``5`` is ``oom``;
    anything else a ``crash``."""
    suspended = susp_delta_s > SUSPEND_THRESHOLD_S
    if hung:
        return ("suspend", False) if suspended else ("hang", True)
    if rc == 0:
        return "ok", False
    if rc in _REFUSALS:
        return _REFUSALS[rc], False
    if boot_changed:
        return "reboot", True
    if suspended:
        return "suspend", False
    if rc == EXIT_OOM:
        return "oom", True
    return "crash", True


def backoff_s(k: int) -> float:
    """Seconds to wait before relaunch ``k`` (1-based): ``min(30 * 2**(k-1), 600)``."""
    if k < 1:
        raise ValueError(f"relaunch number must be >= 1, got {k}")
    return float(min(BACKOFF_BASE_S * 2 ** (k - 1), BACKOFF_MAX_S))


# --------------------------------------------------------------------------- reconciliation


def unfinished_launch(st: Mapping[str, Any]) -> bool:
    """The status names an attempt (the queue's launch write) that has no history entry yet: the
    queue that launched it died before finishing it."""
    attempt = st.get(F_ATTEMPTS)
    history = st.get(F_HISTORY) or []
    return isinstance(attempt, int) and not any(h.get("attempt") == attempt for h in history)


def recorded_rc(st: Mapping[str, Any]) -> int | None:
    """What the child recorded about its own exit: ``0`` for state ``done``, else its
    ``exit_code``, else ``None`` (it recorded nothing)."""
    if st.get(F_STATE) == "done":
        return 0
    code = st.get(F_EXIT_CODE)
    return code if isinstance(code, int) and not isinstance(code, bool) else None


def _rows_state_phase2(run_dir: Path) -> str:
    """Phase-2 reading of a run's evaluation rows: P1 expects none (D24), so only a staged
    ``rows.csv`` (which nothing writes yet) says anything."""
    return "staged" if (Path(run_dir) / "rows.csv").is_file() else "none"


def grid_config(row: QueueRow, *, root: Path) -> RunConfig | None:
    """The frozen config of a grid train row (``root/configs/runs``, R21), or ``None`` for a row
    with none to read (a bench row, a P0/P1 run). A missing or bad config is ``ConfigError``."""
    if row.kind != "train" or row.run_id.split("-", 1)[0] not in GRID_PHASES:
        return None
    return read_frozen_config(row.run_id, root=root)


def _staged_ids(path: Path) -> set[str] | None:
    """The ``row_id`` cells of a staged ``rows.csv``; ``None`` when it cannot be read (then it
    counts as staged, and ``COMMIT_STAGED`` names the fault)."""
    try:
        return {r["row_id"] for r in rows_as_dicts(decode_csv_lines(path.read_bytes()), path)}
    except (ValueError, KeyError):  # UnicodeDecodeError is a ValueError
        return None


def rows_state(run_dir: Path, row: QueueRow, *, root: Path) -> str:
    """R9: ``"staged" | "missing" | "committed" | "none"``, the state of a run's evaluation output.

    * ``none``: nothing is expected. This covers a bench row, a P0/P1 run, and a grid kind
      without rows. Nothing is read.
    * A sweep point (C G-9): ``committed`` once its point record (``sweep.POINT_FILE``) exists,
      else ``missing``. It never has rows.
    * A final, anchor or rand run is ``staged`` while ``rows.csv`` holds a row that
      ``results.csv`` lacks (an unreadable ``rows.csv`` counts as staged). Otherwise it is
      ``missing`` while ``results_io.missing_rows`` finds an expected slot unfilled, else
      ``committed``. Seed 0's diverged continuation (I2, RD-C2) is read from its
      ``train_summary.json``, so its 6 empty hfix rows complete it.

    ``root`` holds ``configs/`` and ``results/`` (R21). A bad config, ``results.csv`` or summary
    raises (``ValueError``, ``KeyError``, ``OSError``): the caller halts for a human."""
    cfg = grid_config(row, root=root)
    if cfg is None:
        return "none"
    run_dir = Path(run_dir)
    if cfg.run.kind == "sweep":
        return "committed" if (run_dir / POINT_FILE).is_file() else "missing"
    if cfg.run.kind not in ROW_KINDS:
        return "none"
    results = results_io.read_results(Path(root) / RESULTS_REL)
    staged = run_dir / results_io.STAGED
    if staged.is_file():
        ids = _staged_ids(staged)
        if ids is None or not ids <= {r["row_id"] for r in results}:
            return "staged"
    diverged = False
    if cfg.horizon.hfix:  # only then is the summary read (results_io.hfix_diverged)
        summary = json.loads((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
        diverged = results_io.hfix_diverged(cfg, summary)
    expected = results_io.expected_rows(
        row.run_id,
        kind=cfg.run.kind,
        hfix=cfg.horizon.hfix,
        hfix_diverged=diverged,
        attentive=cfg.attentive,  # RD-C6: ladder item 2's bit
    )
    return "missing" if results_io.missing_rows(results, expected) else "committed"


def make_rows_state(rows: Mapping[str, QueueRow], *, root: Path) -> Callable[[Path], str]:
    """:func:`rows_state` bound to the queue's rows (run id -> row) and root: the
    ``reconcile(rows_state=)`` seam, ``Callable[[Path], str]`` (R9)."""

    def state(run_dir: Path) -> str:
        return rows_state(run_dir, rows[Path(run_dir).name], root=root)

    return state


def post_run_blocked(st: Mapping[str, Any]) -> bool:
    """The status is of a row blocked after its attempt ended done (:data:`POST_RUN_CAUSES`)."""
    return st.get(F_STATE) == "blocked" and st.get(F_CAUSE) in POST_RUN_CAUSES


def reconcile(
    run_dir: Path,
    *,
    pid_alive: Callable[[int, int], bool],
    now_mono: float,
    boot_id: str | None = None,
    hang_s: float = HANG_S,
    rows_state: Callable[[Path], str] = _rows_state_phase2,
    lock_held: Callable[[Path], bool] = run_lock_held,
) -> str:
    """The startup action for one run directory: digest 06 §1.6's D10 table, one action per row,
    with 05 D10's checkpoint split. Pure: it reads ``status.json``, asks ``pid_alive`` and
    ``lock_held`` and looks at which checkpoint files exist, and changes nothing
    (``ckpt/.tmp.pt`` is never deleted).

    "Alive" means the status pid is alive in this boot **or** the run lock is held (the child
    holds ``.run.lock`` for its whole life, see :mod:`jepa_mu.runner.run`). Two rows extend the
    digest's table. A ``preflight`` status whose ``attempts`` has no history entry is the launch
    write of a queue that died before it could finish that attempt: with the lock held, its
    child lives (it may not have written status yet), so it is adopted like a running one. Any
    other state that would lead to a launch, with the lock held, is :data:`LOCKED`: someone the
    queue cannot account for (a run started by hand) is the run's writer, so the queue halts and
    writes nothing.

    ======================  ====================================  ==========================
    state                   process / files                       action
    ======================  ====================================  ==========================
    running / evaluating    alive, same boot, beat age <= hang_s  :data:`ADOPT`
    running / evaluating    alive, beat age > hang_s              :data:`HANG_KILL`
    preflight, unfinished   lock held (beat age as above)         :data:`ADOPT` /
    launch                                                        :data:`HANG_KILL`
    evaluating              dead, staged ``rows.csv``             :data:`RE_EVAL` (re-run)
    running / evaluating    dead (or boot changed), ``last.pt``   :data:`RESUME`
                            or ``prev.pt`` present
    running / evaluating    dead, neither (``.tmp.pt`` is never   :data:`RESTART` (step 0,
                            loaded)                               same seed)
    interrupted / queued /  lock held                             :data:`LOCKED` (human)
    preflight / blocked
    interrupted             -                                     :data:`ATTEMPT_RULE`
    queued/preflight/       -                                     :data:`PREFLIGHT`
    blocked
    done                    staged rows not all committed         :data:`COMMIT_STAGED`
    done                    expected rows missing                 :data:`RE_EVAL`
    done                    rows committed, or none expected      :data:`GC` (eligible)
    failed / gc             -                                     :data:`SKIP`
    (no status.json)        run directory exists, lock held       :data:`LOCKED` (human)
    (no status.json)        run directory exists                  :data:`ORPHAN` (human)
    (no status.json)        no run directory                      :data:`PREFLIGHT`
    ======================  ====================================  ==========================

    ``rows_state(run_dir)`` returns ``"staged" | "missing" | "committed" | "none"``
    (:func:`rows_state`; the default seam is Phase 2's, which only sees a ``rows.csv``). A
    dead ``evaluating`` child with staged rows is ``RE_EVAL``: it may have staged before its
    GPU work or sidecars finished, so those rows are re-made, never committed. A row blocked
    after its attempt ended done (:func:`post_run_blocked`) reads as ``done``: its training
    is over, and only its post-run actions remain. A P1 row expects no rows (``none``), so it
    reconciles exactly as in Phase 2, and ``GC`` does nothing to it. ``GC`` on a final, anchor or
    rand run deletes its pooled arrays and its ``ckpt/last.pt``, ``best.pt`` and ``prev.pt`` (user
    decision §9.6). That is safe because the ``RESUME`` row reads ``ckpt/`` only for a dead
    running or evaluating run, and a ``gc`` run is :data:`SKIP`.
    A ``StatusError`` (an unreadable ``status.json``) propagates: a human must look.
    """
    run_dir = Path(run_dir)
    st = read_status(run_dir)
    if st is None:
        if not run_dir.is_dir():
            return PREFLIGHT
        return LOCKED if lock_held(run_dir) else ORPHAN
    state = "done" if post_run_blocked(st) else st[F_STATE]
    launch_pending = state == "preflight" and unfinished_launch(st)
    if state in ("running", "evaluating") or launch_pending:
        boot = current_boot_id() if boot_id is None else boot_id
        pid, start = st.get(F_PID), st.get(F_PID_STARTTIME)
        alive = (
            st.get(F_BOOT_ID) == boot
            and isinstance(pid, int)
            and isinstance(start, int)
            and pid_alive(pid, start)
        ) or lock_held(run_dir)
        if alive:
            mono = st.get(F_MONO)
            age = now_mono - float(mono) if isinstance(mono, int | float) else math.inf
            return ADOPT if age <= hang_s else HANG_KILL
    if state in ("interrupted", "queued", "preflight", "blocked"):
        if lock_held(run_dir):
            return LOCKED
        return ATTEMPT_RULE if state == "interrupted" else PREFLIGHT
    if state in ("running", "evaluating"):  # and dead
        if state == "evaluating" and rows_state(run_dir) == "staged":
            return RE_EVAL
        ckpt = run_dir / "ckpt"
        has_ckpt = (ckpt / "last.pt").is_file() or (ckpt / "prev.pt").is_file()
        return RESUME if has_ckpt else RESTART
    if state == "done":
        return {"staged": COMMIT_STAGED, "missing": RE_EVAL}.get(rows_state(run_dir), GC)
    return SKIP  # failed (a human decides), gc (finished and collected)


# --------------------------------------------------------------------------- process groups


def group_alive(pgid: int) -> bool:
    """Some live process is still in process group ``pgid``. A zombie does not count: it runs no
    code and writes nothing, but ``killpg(pgid, 0)`` alone would see it until its parent reaps
    it, so a hit is confirmed against field 5 (the group) of ``/proc/<pid>/stat``."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    for proc_dir in Path("/proc").iterdir():
        if not proc_dir.name.isdigit():
            continue
        try:
            data = (proc_dir / "stat").read_text(encoding="ascii", errors="replace")
        except OSError:  # gone meanwhile
            continue
        rest = data[data.rindex(")") + 2 :].split()  # rest[0] is field 3 (state), rest[2] field 5
        if rest[0] not in ("Z", "X") and int(rest[2]) == pgid:
            return True
    return False


def kill_group(pgid: int, *, grace_s: float, alive: Callable[[], bool]) -> bool:
    """``SIGTERM`` the group, wait up to ``grace_s`` for ``alive()`` to turn false, then
    ``SIGKILL`` the group (also sweeping stragglers once the leader is gone). Returns True when
    the child was still alive at the end of the grace period."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    t_end = time.monotonic() + grace_s
    while alive() and time.monotonic() < t_end:
        time.sleep(0.05)
    still = alive()
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return still


def empty_group(pgid: int, *, grace_s: float) -> bool:
    """``SIGKILL`` whatever is left in group ``pgid`` (a sidecar, a grandchild) and wait up to
    ``grace_s`` until the group is gone (reparented zombies are reaped by init). True when it is.
    A ``SIGKILL``\\ ed process never runs user code again, so after this no writer of the run is
    left to race the queue's ``status.json`` write."""
    if not group_alive(pgid):
        return True
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    t_end = time.monotonic() + grace_s
    while group_alive(pgid):
        if time.monotonic() >= t_end:
            return False
        time.sleep(0.02)
    return True


@contextlib.contextmanager
def signals_deferred() -> Iterator[None]:
    """Hold ``SIGINT``, ``SIGTERM`` and ``SIGHUP`` while the block runs; deliver them after it.

    It wraps launch -> launch record. A queue stopped in between would leave a live child that no
    file names, and a restarted queue would start a second trainer beside it.

    The signals are caught and replayed, not blocked with ``pthread_sigmask``: a blocked mask is
    inherited by the child across fork and exec (verified: ``SigBlk 0x4003``), so the trainer would
    ignore the queue's own ``SIGTERM`` for its whole life, whereas a caught signal reverts to its
    default in the child at exec. A signal ignored here (``nohup``) stays ignored. Python runs
    signal handlers in the main thread only; elsewhere (a test thread) this does nothing. ``SIGKILL``
    cannot be held: that case is what the child's run lock is for."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    pending: list[int] = []

    def hold(signum: int, frame: object) -> None:
        pending.append(signum)

    saved = {}
    for sig in DEFERRED_SIGNALS:
        handler = signal.getsignal(sig)
        if handler not in (signal.SIG_IGN, None):
            saved[sig] = signal.signal(sig, hold)
    try:
        yield
    finally:
        # Restore all handlers before any replay: a signal arriving mid-restore waits in the kernel.
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, DEFERRED_SIGNALS)
        for sig, handler in saved.items():
            signal.signal(sig, handler)
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        for sig in dict.fromkeys(pending):
            signal.raise_signal(sig)


# --------------------------------------------------------------------------- defaults


def repo_path(path: Path | str | None, repo_root: Path) -> Path | None:
    """``path`` made absolute against the repository root, not the caller's cwd: the child runs
    with cwd = repo root, so a relative ``--runs-root`` must mean the same directory to the queue,
    to its child and to ``tools/status.py``. ``None`` stays ``None``."""
    if path is None:
        return None
    p = Path(path)
    return p if p.is_absolute() else Path(repo_root) / p


def git_head(repo_root: Path) -> str:
    """``git rev-parse HEAD`` (40 hex)."""
    r = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD rc={r.returncode}: {r.stderr.strip()}")
    return r.stdout.strip()


def default_preflight(repo_root: Path, commit: str) -> Callable[[QueueRow], list[str]]:
    """The real PF01-PF11 for a row: PF02 against the queue's start commit, PF07 against the
    phase's config manifest ``configs/runs/MANIFEST-{phase}.sha256`` (P1: ruling R19). A bench
    row has no run config, so PF07 is skipped for it."""

    def check(row: QueueRow) -> list[str]:
        phase = row.run_id.split("-", 1)[0]
        ctx = PreflightContext(
            repo_root=Path(repo_root),
            run_id=row.run_id if row.kind == "train" else None,
            expected_commit=commit,
            config_manifest=Path(f"configs/runs/MANIFEST-{phase}.sha256"),
        )
        return preflight(ctx)

    return check


def child_command(
    row: QueueRow,
    *,
    device: str | None = None,
    data_root: Path | None = None,
    runs_root: Path | None = None,
    budget_path: Path | None = None,
    results_root: Path | None = None,
) -> list[str]:
    """The child argv. Train rows: ``uv run --frozen --offline --no-sync python -I -m
    jepa_mu.runner.run <run_id>`` (digest 06 §1.5) plus the operational flags given. ``--no-sync``
    because a plain ``uv run`` would first repair the venv, and the child's own preflight (PF06)
    must see the venv as it is (the Task 12 ruling for verify). Bench rows: their tool
    (:func:`bench_command`), with the operational flags its :class:`BenchCommand` accepts. Train
    rows never get ``--budget``. ``results_root`` is ``--root`` (R21): ``None`` passes nothing, so a
    P1 row's argv is Phase 2's byte for byte."""
    if row.kind == "bench":
        cmd = bench_command(row.run_id)
        if cmd is None:
            raise ValueError(f"no command known for bench row {row.run_id}")
        argv, accepted = [*UV_RUN, *cmd.argv], cmd.flags
    else:
        argv = [*UV_RUN, "python", "-I", "-m", "jepa_mu.runner.run", row.run_id]
        accepted = TRAIN_FLAGS
    given = (device, data_root, runs_root, budget_path, results_root)
    values = dict(zip(OPERATIONAL_FLAGS, given, strict=True))
    for flag in OPERATIONAL_FLAGS:
        if flag in accepted and values[flag] is not None:
            argv += [flag, str(values[flag])]
    return argv


def child_env(
    commit: str, *, device: str | None = None, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """A minimal child environment (digest 06 §1.5): ``HOME`` and ``PATH`` for ``uv``, ``TZ=UTC``,
    ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (deterministic cuBLAS; runner.run also sets and asserts
    it), and the queue's start commit. A CPU run hides the GPU (``CUDA_VISIBLE_DEVICES=""``):
    on this machine even a CPU optimizer step would otherwise create a CUDA context. No thread
    count is set, so a CPU rehearsal of the queue should add ``OMP_NUM_THREADS`` and
    ``MKL_NUM_THREADS`` to its launcher's environment (torch's one-thread-per-core default
    oversubscribes a loaded machine: 38 s/step on cifar100 b1 at load 45 in Task 15b's rehearsal,
    about 10 s/step with 4 threads)."""
    environ = os.environ if environ is None else environ
    env = {
        "HOME": environ.get("HOME", str(Path.home())),
        "PATH": environ.get("PATH", os.defpath),
        "TZ": "UTC",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        QUEUE_COMMIT_ENV: commit,
    }
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def cpu_stage_env(commit: str, *, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The CPU stage's environment: :func:`child_env` with the GPU hidden, plus the BLAS/OpenMP
    thread counts pinned to ``CPU_PROBE_THREADS`` (4). ``eval.stage cpu`` refuses any other
    probe thread count (G-A17), and fewer threads leave the cores to the trainer's data feed."""
    threads = str(CPU_PROBE_THREADS)
    return {
        **child_env(commit, device="cpu", environ=environ),
        **dict.fromkeys(STAGE_THREAD_VARS, threads),
    }


def stage_command(run_dir: Path, *, results_root: Path | None = None) -> list[str]:
    """``RE_EVAL``'s argv: ``nice -n 10`` + ``sys.executable -I -m jepa_mu.eval.stage cpu RUN_DIR``,
    plus ``--root ROOT`` when a root is given (R6, R21).

    The queue's own interpreter, not ``uv run`` (review M8): ``tools/runqueue.py`` refuses to
    start outside the repo venv (final re-review N1; PF06 checks only the preflight's and the
    train child's interpreters), and ``uv run --frozen --no-sync`` would only pass through to
    that same python. Without uv in between, ``nice`` execs the interpreter, so the stage's pid
    is Python's own and :meth:`_Queue.stop_stage`'s SIGTERM reaches it whatever uv version is
    installed (uv is not pinned by ``uv.lock``)."""
    argv = ["nice", "-n", str(STAGE_NICE), sys.executable, "-I", "-m", "jepa_mu.eval.stage"]
    argv += ["cpu", str(run_dir)]
    return argv if results_root is None else [*argv, "--root", str(results_root)]


def default_stage_launcher(
    repo_root: Path, commit: str, *, results_root: Path | None = None
) -> Callable[[Path], subprocess.Popen]:
    """Start the CPU stage of one run directory: cwd = repo root, :func:`cpu_stage_env`, stdin
    closed, stdout+stderr appended to ``RUN_DIR/stage.log``. It is started WITHOUT a new session,
    so it stays in the queue's process group. Only a signal to that whole group (``killpg``, a
    hangup of the queue's terminal) takes the stage along. A ``kill -9`` of the queue's pid
    alone, or an OOM kill, orphans it, which is safe: the orphan holds the run lock, so a
    restarted queue defers the row (R-T22a) and never runs a second writer beside it."""
    env = cpu_stage_env(commit)

    def launch(run_dir: Path) -> subprocess.Popen:
        with open(Path(run_dir) / STAGE_LOG, "ab") as log:
            return subprocess.Popen(
                stage_command(run_dir, results_root=results_root),
                cwd=repo_root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    return launch


def default_launcher(
    repo_root: Path,
    commit: str,
    *,
    device: str | None = None,
    data_root: Path | None = None,
    runs_root: Path | None = None,
    budget_path: Path | None = None,
    results_root: Path | None = None,
) -> Callable[[QueueRow], subprocess.Popen]:
    """Start a row's child with cwd = repo root, the minimal env, stdin closed, stdout+stderr
    appended to ``runs/{run_id}/child.log`` (a file, not the queue's terminal, so the child
    survives the terminal closing), in a new session (its own process group). A CPU-only row
    (:func:`is_uncharged`) gets ``child_env(device="cpu")`` whatever ``device`` is: it never sees
    the GPU (X1)."""
    runs = Path(runs_root) if runs_root is not None else Path(repo_root) / "runs"
    env = child_env(commit, device=device)
    cpu_env = child_env(commit, device="cpu")

    def launch(row: QueueRow) -> subprocess.Popen:
        argv = child_command(
            row,
            device=device,
            data_root=data_root,
            runs_root=runs_root,
            budget_path=budget_path,
            results_root=results_root,
        )
        with open(runs / row.run_id / CHILD_LOG, "ab") as log:
            return subprocess.Popen(
                argv,
                cwd=repo_root,
                env=cpu_env if is_uncharged(row) else env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    return launch


# --------------------------------------------------------------------------- the supervisor


@dataclass(frozen=True)
class _Outcome:
    state: str
    delay_s: float = 0.0
    cooldown: bool = False


def _pf_id(line: str) -> str:
    parts = line.split()
    return parts[1] if len(parts) > 1 and parts[0] == "PREFLIGHT-FAIL" else "?"


def _ledger(path: Path) -> LockedCsv:
    return LockedCsv(path, budget.BUDGET_COLUMNS, key=("run_id", "attempt"))


def _charged(path: Path, run_id: str, attempt: int) -> dict[str, str] | None:
    for r in _ledger(path).read():
        if r["run_id"] == run_id and r["attempt"] == str(attempt):
            return r
    return None


class _Halt(Exception):
    """Stop the queue for a human; the message says why."""


class _Deferred(Exception):
    """A run's lock is held (an orphan stage, say) at an evaluation action: skip the row on this
    pass, neither blocking it nor halting; the queue retries it before the next launch."""


@dataclass
class _Queue:
    rows: list[QueueRow]
    launch: Callable[[QueueRow], subprocess.Popen]
    repo_root: Path
    runs_root: Path
    budget_path: Path
    preflight_fn: Callable[[QueueRow], list[str]]
    head: Callable[[Path], str]
    sleep: Callable[[float], None]
    susp_offset: Callable[[], float]
    disk_check: Callable[[Path], DiskState]
    out: Callable[[str], None]
    hang_s: float
    poll_s: float
    term_grace_s: float
    repreflight_s: float
    cooldown_s: float
    disk_every_s: float
    bench_timeout_s: float | None  # None: each bench command's own timeout_s
    stage_timeout_s: float
    clock: Callable[[], float]  # times a held run lock's deferral (R-T22a)
    commit: str
    boot: str
    root: Path  # --root: configs/ and results/ (R21)
    stage_launch: Callable[[Path], subprocess.Popen]
    cooldown_from: Path | None = None
    _disk_level: str = "ok"
    _disk_t: float = field(default_factory=time.monotonic)
    _last_beat: dict[str, float] = field(default_factory=dict)  # run_id -> last readable mono_s
    by_id: dict[str, QueueRow] = field(init=False)
    deferred: dict[str, QueueRow] = field(default_factory=dict)  # rows whose run lock was held
    deferred_since: dict[str, float] = field(default_factory=dict)  # run_id -> first deferral
    _lock_noted: set[str] = field(default_factory=set)  # the held-lock note: once per row

    def __post_init__(self) -> None:
        self.by_id = {r.run_id: r for r in self.rows}

    # ----------------------------------------------------------------- small helpers

    def say(self, run_id: str, msg: str) -> None:
        self.out(f"QUEUE {utc_now()} {run_id} {msg}")

    def run_dir(self, row: QueueRow) -> Path:
        return self.runs_root / row.run_id

    def rows_state_of(self, row: QueueRow) -> str:
        """:func:`rows_state` of ``row``. A config, ``results.csv`` or summary it cannot read
        halts the queue: a human must look before anything depends on it."""
        try:
            return rows_state(self.run_dir(row), row, root=self.root)
        except (ValueError, KeyError, OSError) as e:  # ConfigError is a ValueError
            raise _Halt(f"{row.run_id}: its evaluation rows cannot be read ({e})") from e

    def next_attempt(self, row: QueueRow, run_dir: Path) -> int:
        """The next attempt number. For a charged row it comes from the ledger. An uncharged row
        has no ledger rows, so its number is 1 + the highest attempt in its own history."""
        if not is_uncharged(row):
            return budget.next_attempt(self.budget_path, row.run_id)
        history = (read_status(run_dir) or {}).get(F_HISTORY) or []
        done = [h["attempt"] for h in history if isinstance(h.get("attempt"), int)]
        return 1 + max(done, default=0)

    def state_of(self, row: QueueRow) -> str:
        st = read_status(self.run_dir(row))
        return "queued" if st is None else st[F_STATE]

    def states(self) -> dict[str, str]:
        return {r.run_id: self.state_of(r) for r in self.rows}

    def record_path(self) -> Path:
        return self.runs_root / RECORD_NAME

    def write_record(self, rec: Mapping[str, Any]) -> None:
        atomic_write_json(self.record_path(), rec)

    def clear_record(self) -> None:
        self.record_path().unlink(missing_ok=True)
        fsync_dir(self.runs_root)

    def read_record(self) -> dict | None:
        try:
            return json.loads(self.record_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def halt_locked(self, row: QueueRow, run_dir: Path) -> int:
        """The run lock is held by a process this queue cannot account for: it is the run's
        writer now, so the queue writes nothing into the run and stops."""
        self.say(
            row.run_id,
            f"{run_dir / RUN_LOCK_FILE} is held by pid {run_lock_holder(run_dir)}, which this queue "
            "did not launch (a run started by hand?); halting without touching the run. Wait for "
            "it to end or stop it, then restart the queue",
        )
        return QUEUE_HALT

    def halt_blocked(self, row: QueueRow) -> int:
        self.say(row.run_id, "blocked: a human must look (status.json blocked_reason); halting")
        return QUEUE_HALT

    def sweep(self, row: QueueRow, pgid: int) -> None:
        """Empty the child's group before the queue writes again (:func:`empty_group`)."""
        if not empty_group(pgid, grace_s=self.term_grace_s):
            self.say(
                row.run_id,
                f"warning: group {pgid} still has processes {self.term_grace_s:g} s after "
                "SIGKILL (stuck in the kernel?)",
            )

    def status_child_alive(self, run_dir: Path) -> bool:
        st = read_status(run_dir) or {}
        pid, start = st.get(F_PID), st.get(F_PID_STARTTIME)
        return (
            st.get(F_BOOT_ID) == self.boot
            and isinstance(pid, int)
            and isinstance(start, int)
            and pid_alive(pid, start)
        )

    def group_of(self, run_dir: Path) -> int | None:
        """The process group of the live process behind a run: its status says, else the holder
        of its run lock."""
        st = read_status(run_dir) or {}
        if isinstance(st.get(F_PGID), int):
            return st[F_PGID]
        holder = run_lock_holder(run_dir) if run_lock_held(run_dir) else None
        for pid in (st.get(F_PID), holder):
            if isinstance(pid, int):
                try:
                    return os.getpgid(pid)
                except ProcessLookupError:
                    pass
        return None

    # ----------------------------------------------------------------- one attempt

    def preflight_gate(self, row: QueueRow, run_dir: Path) -> bool:
        """True when clear to launch; False when an integrity failure stops the queue. Transient
        failures block the row and re-check every ``repreflight_s``."""
        last: list[str] | None = None
        while lines := self.preflight_fn(row):
            integrity = sorted({_pf_id(ln) for ln in lines} - TRANSIENT_PREFLIGHT)
            write_status(run_dir, state="blocked", blocked_reason=" | ".join(lines))
            if lines != last:
                event(run_dir, "preflight_fail", "queue", lines=lines, transient=not integrity)
                for ln in lines:
                    self.say(row.run_id, ln)
            if integrity:
                self.say(row.run_id, f"blocked: integrity preflight failure {integrity}; halting")
                return False
            if lines != last:
                self.say(
                    row.run_id, f"blocked (transient); re-preflight every {self.repreflight_s:g} s"
                )
            last = lines
            self.sleep(self.repreflight_s)
        return True

    def attempt(self, row: QueueRow) -> _Outcome | int:
        run_dir = self.run_dir(row)
        if run_lock_held(run_dir):
            return self.halt_locked(row, run_dir)
        if (run_dir / results_io.STAGED).is_file() and self.rows_state_of(row) == "staged":
            self.set_aside_staged(row, run_dir)  # an attempt that never got to done staged them
        run_dir.mkdir(parents=True, exist_ok=True)
        write_status(run_dir, run_id=row.run_id, state="preflight")
        if not self.preflight_gate(row, run_dir):
            return QUEUE_HALT
        if run_lock_held(run_dir):  # taken while the gate waited
            return self.halt_locked(row, run_dir)
        attempt = self.next_attempt(row, run_dir)
        susp0, mono0, start_utc = self.susp_offset(), time.monotonic(), utc_now()
        write_status(
            run_dir,
            run_id=row.run_id,
            state="preflight",
            attempts=attempt,
            cause=None,
            blocked_reason=None,
            exit_code=None,
            exit_cause=None,
            pid=None,
            pid_starttime=None,
            pgid=None,
            boot_id=self.boot,
            susp_offset_start=susp0,
            launch_mono=mono0,
            launch_utc=start_utc,
            mono_s=mono0,
            cuda_gpu_s=0.0,
            cooldown_requested=False,
        )
        event(run_dir, "attempt_start", "queue", attempt=attempt, commit=self.commit)
        self.say(row.run_id, f"launch attempt {attempt}")
        with signals_deferred():  # a stop request waits until the launch record names the child
            try:
                proc = self.launch(row)
            except (OSError, ValueError) as e:  # uv missing; a bench row with no known command
                write_status(run_dir, state="blocked", blocked_reason=f"launch failed: {e}")
                self.say(row.run_id, f"blocked: launch failed: {e}; halting")
                return QUEUE_HALT
            if not self._own_group(proc):
                proc.kill()
                proc.wait()
                reason = "the launcher must start the child with start_new_session=True"
                write_status(run_dir, state="blocked", blocked_reason=reason)
                self.say(row.run_id, f"blocked: {reason}; halting")
                return QUEUE_HALT
            self.write_record(
                {
                    "run_id": row.run_id,
                    "attempt": attempt,
                    "pgid": proc.pid,
                    "pgid_starttime": pid_starttime(proc.pid),
                    "boot_id": self.boot,
                    "launch_mono": mono0,
                    "launch_utc": start_utc,
                    "susp_offset_start": susp0,
                }
            )
        rc, hung = self.supervise(row, run_dir, proc, mono0)
        out = self.finish(
            row,
            run_dir,
            attempt=attempt,
            rc=rc,
            hung=hung,
            susp_delta_s=self.susp_offset() - susp0,
            boot_changed=False,
            wall_s=time.monotonic() - mono0,
            start_utc=start_utc,
        )
        self.clear_record()
        return out

    @staticmethod
    def _own_group(proc: subprocess.Popen) -> bool:
        try:
            return os.getpgid(proc.pid) == proc.pid
        except ProcessLookupError:
            return True  # already gone and reaped: nothing left to kill wrongly

    def hung(self, row: QueueRow, run_dir: Path, launch_mono: float) -> bool:
        """Heartbeat older than ``hang_s`` (bench rows: running longer than their command's
        ``timeout_s``, or ``bench_timeout_s`` when one is given). An unreadable ``status.json``
        does not stop the clock: it runs on from the last good beat."""
        now = time.monotonic()
        if row.kind == "bench":
            if (limit := self.bench_timeout_s) is None:
                cmd = bench_command(row.run_id)  # read_queue refused a bench row without one
                limit = BENCH_TIMEOUT_S if cmd is None else cmd.timeout_s
            return now - launch_mono > limit
        try:
            mono = (read_status(run_dir) or {}).get(F_MONO)
        except StatusError as e:
            self.say(row.run_id, f"warning: {e}; the hang clock runs on from the last good beat")
            mono = None
        if isinstance(mono, int | float):
            self._last_beat[row.run_id] = float(mono)
        return now - self._last_beat.get(row.run_id, launch_mono) > self.hang_s

    def watch_disk(self, row: QueueRow, run_dir: Path) -> None:
        now = time.monotonic()
        if now - self._disk_t < self.disk_every_s:
            return
        self._disk_t = now
        state = self.disk_check(self.repo_root)
        if state.level != self._disk_level and state.level in ("warn", "halt"):
            event(run_dir, f"disk_{state.level}", "queue", detail=state.detail)
            self.say(row.run_id, f"disk {state.level}: {state.detail} (the current run continues)")
        self._disk_level = state.level

    def hang_kill(self, row: QueueRow, run_dir: Path, pgid: int, alive: Callable[[], bool]) -> None:
        event(run_dir, "hang_kill", "queue", pgid=pgid, hang_s=self.hang_s)
        self.say(
            row.run_id,
            f"no heartbeat: SIGTERM to group {pgid}, SIGKILL after {self.term_grace_s:g} s",
        )
        if kill_group(pgid, grace_s=self.term_grace_s, alive=alive):
            self.say(row.run_id, "SIGKILL sent")

    def supervise(
        self, row: QueueRow, run_dir: Path, proc: subprocess.Popen, launch_mono: float
    ) -> tuple[int, bool]:
        """Wait for our own child: ``(returncode, hung)``. Its group is empty on return."""
        self._last_beat.pop(row.run_id, None)
        while True:
            try:
                rc, hung = proc.wait(timeout=self.poll_s), False
                break
            except subprocess.TimeoutExpired:
                pass
            if self.hung(row, run_dir, launch_mono):
                self.hang_kill(row, run_dir, proc.pid, lambda: proc.poll() is None)
                rc, hung = proc.wait(), True
                break
            self.watch_disk(row, run_dir)
        self.sweep(row, proc.pid)
        return rc, hung

    def watch_adopted(
        self,
        row: QueueRow,
        run_dir: Path,
        *,
        alive: Callable[[], bool],
        pgid: Callable[[], int | None],
        launch_mono: float,
        kill_now: bool,
    ) -> bool:
        """Watch a child some earlier queue launched (no exit code available) until nothing of it
        is left; True if it hung."""
        self._last_beat.pop(row.run_id, None)
        hung = False
        while alive():
            if kill_now or self.hung(row, run_dir, launch_mono):
                group = pgid()
                if group is None:
                    raise _Halt(f"{row.run_id}: the adopted child hangs, but its group is unknown")
                self.hang_kill(row, run_dir, group, alive)
                hung = True
                break
            self.watch_disk(row, run_dir)
            time.sleep(self.poll_s)
        group = pgid()
        if group is not None:
            self.sweep(row, group)
        if alive():
            raise _Halt(f"{row.run_id}: a process outside group {group} still holds the run")
        return hung

    def infer_rc(self, row: QueueRow, run_dir: Path, attempt: int) -> int | None:
        """Exit code of a child that ended unwatched: what it recorded (``exit_code``; state
        ``done`` is 0), else 0 when it charged itself as done (the re-bench tool), else ``None``:
        unknown, which counts as a crash."""
        rc = recorded_rc(read_status(run_dir) or {})
        if rc is not None:
            return rc
        own = _charged(self.budget_path, row.run_id, attempt)
        return 0 if own is not None and own["outcome"] == "done" else None

    def finish(
        self,
        row: QueueRow,
        run_dir: Path,
        *,
        attempt: int,
        rc: int | None,
        hung: bool,
        susp_delta_s: float,
        boot_changed: bool,
        wall_s: float,
        start_utc: str,
        note: str = "",
    ) -> _Outcome:
        """Turn one ended attempt into the run's next state; charge it; record it.

        What the child recorded about its exit wins over how its process ended (a teardown
        segfault after ``done`` is still done); a disagreement is logged as a ``note`` event.
        Idempotent per attempt (a queue that crashed between the charge and the status write
        reaches here again at its next start): the ledger and the history are each written once.
        The charge goes first, so a crash can never lose it."""
        st = read_status(run_dir) or {}
        history = list(st.get(F_HISTORY) or [])
        if any(h.get("attempt") == attempt for h in history):
            return _Outcome(st[F_STATE])
        recorded = recorded_rc(st)
        if recorded is not None and (hung or recorded != rc):
            ended = "was killed as hung" if hung else f"ended with rc={rc}"
            event(
                run_dir,
                "note",
                "queue",
                what="exit_discrepancy",
                attempt=attempt,
                process_rc=rc,
                hung=hung,
                recorded_rc=recorded,
            )
            self.say(
                row.run_id,
                f"attempt {attempt}: the child recorded exit {recorded} but its process {ended}; "
                "the child's record wins",
            )
            rc, hung = recorded, False
        cause, counted = classify_exit(
            rc, susp_delta_s=susp_delta_s, boot_changed=boot_changed, hung=hung
        )
        exit_cause = st.get(F_EXIT_CAUSE)
        why = f"exit {rc}: {cause}" + (f" ({exit_cause})" if exit_cause else "")
        end_ckpt, prior = st.get(F_CKPT_STEP), st.get(F_CKPT_STEP_MAX)
        progress = isinstance(end_ckpt, int) and (not isinstance(prior, int) or end_ckpt > prior)
        streak = 0 if progress else int(st.get(F_COUNTED) or 0) + (1 if counted else 0)
        if cause == "ok":
            state = "done"
        elif cause in BLOCKING_CAUSES:
            state = "blocked"
        elif streak > row.max_resumes:
            state = "failed"
        else:
            state = "interrupted"
        useful = state == "done" or progress
        category = row.budget_category if useful else LOST_CATEGORY
        if state in ("done", "failed"):
            outcome = state
        else:
            outcome = "interrupted" if progress else "lost"
        wall_s = max(0.0, wall_s)
        end_utc = utc_now()
        if is_uncharged(row):  # X1, R10: CPU seconds never enter the GPU-hour ledger
            event(
                run_dir, "note", "queue", what="uncharged_row", attempt=attempt, wall_s=wall_s,
                cause=cause,
            )  # fmt: skip
        elif _charged(self.budget_path, row.run_id, attempt) is None:
            budget.charge(
                self.budget_path,
                run_id=row.run_id,
                attempt=attempt,
                category=category,
                wall_s=wall_s,
                cuda_gpu_s=max(0.0, float(st.get(F_CUDA_GPU_S) or 0.0)),
                start_utc=start_utc,
                end_utc=end_utc,
                outcome=outcome,
                code_commit=self.commit,
                note=f"cause={cause} rc={rc} counted={counted}{note}",
            )
        entry = {
            "attempt": attempt,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "rc": rc,
            "cause": cause,
            "exit_cause": exit_cause,
            "counted": counted,
            "progress": progress,
            "wall_s": wall_s,
            "outcome": outcome,
            "state": state,
        }
        steps = [s for s in (end_ckpt, prior) if isinstance(s, int)]
        new_max = max(steps) if steps else None
        write_status(
            run_dir,
            state=state,
            cause=cause,
            counted_attempts=streak,
            ckpt_step_max=new_max,
            history=[*history, entry],
            blocked_reason=f"{why} (human)" if state == "blocked" else None,
        )
        event(
            run_dir, "attempt_end", "queue", **{k: v for k, v in entry.items() if k != "start_utc"}
        )
        if cause == "suspend":
            event(run_dir, "suspend_detected", "queue", attempt=attempt, susp_delta_s=susp_delta_s)
        self.say(
            row.run_id,
            f"attempt {attempt} ended {why} counted={counted} -> {state} "
            f"(no-progress streak {streak}/{row.max_resumes}, {wall_s:.0f} s, {outcome})",
        )
        delay = backoff_s(max(streak, 1)) if state == "interrupted" and counted else 0.0
        return _Outcome(state, delay, bool(st.get(F_COOLDOWN)))

    # ----------------------------------------------------------------- startup

    def after(self, row: QueueRow, out: _Outcome) -> None:
        if out.cooldown:
            self.cooldown_from = self.run_dir(row)
        if out.delay_s:
            self.say(row.run_id, f"backoff {out.delay_s:g} s before relaunch")
            self.sleep(out.delay_s)

    def reconcile_record(self, by_id: Mapping[str, QueueRow]) -> int | None:
        """Finish the attempt named by the launch record, if any: adopt its child when it still
        runs (it may be in its own preflight, before it wrote any status), else account for it.
        A record that cannot be read is a :class:`_Halt`: a human must look."""
        path = self.record_path()
        try:
            rec = self.read_record()
        except (OSError, ValueError) as e:  # json.JSONDecodeError is a ValueError
            raise _Halt(f"launch record {path} is unreadable ({e})") from e
        if rec is None:
            return None
        try:
            run_id, row = rec["run_id"], by_id.get(rec["run_id"])
            attempt, pgid = int(rec["attempt"]), int(rec["pgid"])
            launch_mono, susp0 = float(rec["launch_mono"]), float(rec["susp_offset_start"])
        except (KeyError, TypeError, ValueError) as e:
            raise _Halt(f"launch record {path} is malformed ({e!r}): {rec!r}") from e
        if row is None:
            raise _Halt(f"launch record {path} names {run_id!r}, which is not in this queue")
        run_dir = self.run_dir(row)
        start = rec.get("pgid_starttime")
        same_boot = rec.get("boot_id") == self.boot

        def alive() -> bool:  # the leader (uv), the python child in its group, or the lock holder
            if not same_boot:
                return False
            if isinstance(start, int) and pid_alive(pgid, start):
                return True
            if run_lock_held(run_dir):
                return True
            st = read_status(run_dir) or {}
            pid, pstart = st.get(F_PID), st.get(F_PID_STARTTIME)
            if not (isinstance(pid, int) and isinstance(pstart, int) and pid_alive(pid, pstart)):
                return False
            try:
                return os.getpgid(pid) == pgid
            except ProcessLookupError:
                return False

        hung = False
        if alive():
            self.say(row.run_id, f"adopting live child of attempt {attempt} (group {pgid})")
            hung = self.watch_adopted(
                row,
                run_dir,
                alive=alive,
                pgid=lambda: pgid,
                launch_mono=launch_mono,
                kill_now=False,
            )
            wall = time.monotonic() - launch_mono
            delta = self.susp_offset() - susp0
            note = " adopted"
        else:
            if run_lock_held(run_dir):  # another boot's record, and someone new holds the run
                return self.halt_locked(row, run_dir)
            st = read_status(run_dir) or {}
            mono = st.get(F_MONO)
            wall = (float(mono) if isinstance(mono, int | float) else launch_mono) - launch_mono
            delta = self.susp_offset() - susp0 if same_boot else 0.0
            note = " found dead at queue start; wall_s up to its last write"
        out = self.finish(
            row,
            run_dir,
            attempt=attempt,
            rc=self.infer_rc(row, run_dir, attempt),
            hung=hung,
            susp_delta_s=delta,
            boot_changed=not same_boot,
            wall_s=wall,
            start_utc=str(rec.get("launch_utc") or utc_now()),
            note=note,
        )
        self.clear_record()
        if out.state == "blocked":
            return self.halt_blocked(row)
        self.after(row, out)
        return None

    def reconcile_status(self, row: QueueRow, run_dir: Path, action: str) -> _Outcome:
        """The table path with no launch record: a running/evaluating child, or an unfinished
        launch whose child holds the run lock (it may not have written status yet)."""
        st = read_status(run_dir) or {}
        attempt = st.get(F_ATTEMPTS)
        attempt = attempt if isinstance(attempt, int) else self.next_attempt(row, run_dir)
        launch_mono = st.get(F_LAUNCH_MONO)
        start_utc = str(st.get(F_LAUNCH_UTC) or utc_now())
        same_boot = st.get(F_BOOT_ID) == self.boot
        s0 = st.get(F_SUSP_OFFSET_START)
        delta = self.susp_offset() - float(s0) if same_boot and isinstance(s0, int | float) else 0.0
        if action in (ADOPT, HANG_KILL):

            def alive() -> bool:
                return self.status_child_alive(run_dir) or run_lock_held(run_dir)

            base = float(launch_mono) if isinstance(launch_mono, int | float) else time.monotonic()
            who = st.get(F_PID) or run_lock_holder(run_dir)
            self.say(row.run_id, f"{action}: live child pid {who} (attempt {attempt})")
            hung = self.watch_adopted(
                row,
                run_dir,
                alive=alive,
                pgid=lambda: self.group_of(run_dir),
                launch_mono=base,
                kill_now=action == HANG_KILL,
            )
            wall, rc = time.monotonic() - base, self.infer_rc(row, run_dir, attempt)
            note = " adopted"
        else:  # RESUME / RESTART: the child is gone
            hung, rc = False, self.infer_rc(row, run_dir, attempt)
            mono = st.get(F_MONO)
            if isinstance(launch_mono, int | float) and isinstance(mono, int | float):
                wall = float(mono) - float(launch_mono)
            else:
                wall = 0.0
            note = f" found dead at queue start ({action}); wall_s up to its last write"
        return self.finish(
            row,
            run_dir,
            attempt=attempt,
            rc=rc,
            hung=hung,
            susp_delta_s=delta,
            boot_changed=not same_boot,
            wall_s=wall,
            start_utc=start_utc,
            note=note,
        )

    # ----------------------------------------------------------------- after an exit 0

    def block_after_run(
        self, row: QueueRow, run_dir: Path, cause: str, reason: str, **fields: Any
    ) -> int:
        """Block a row whose attempt ended done, and halt (:data:`POST_RUN_CAUSES`). The row is
        never relaunched; a restart of the queue is the go-ahead that resumes it."""
        write_status(
            run_dir, state="blocked", cause=cause, blocked_reason=f"{reason} (human)", **fields
        )
        self.say(
            row.run_id,
            f"blocked ({cause}): {reason}; halting. Its training is done: once a human has looked, "
            "restarting the queue retries only what is left after the run",
        )
        return QUEUE_HALT

    def unblock(self, row: QueueRow, run_dir: Path, st: Mapping[str, Any]) -> None:
        """The restart after a post-run halt is the human's go-ahead: back to ``done``, with the
        attempt's own cause, then on to the actions still open."""
        history = st.get(F_HISTORY) or []
        if not history or history[-1].get("state") != "done":
            raise _Halt(
                f"{row.run_id}: blocked ({st.get(F_CAUSE)}), but its last attempt is not done"
            )
        write_status(run_dir, state="done", cause=history[-1].get("cause"), blocked_reason=None)
        event(run_dir, "note", "queue", what="unblocked", cause=st.get(F_CAUSE))
        self.say(row.run_id, f"was blocked ({st.get(F_CAUSE)}); resuming after the restart")

    def post_run(self, row: QueueRow) -> int | None:
        """A train row whose attempt ended done: the throughput guard, then the evaluation actions,
        synchronously and before the next launch. Runs after every exit 0 and, at startup, for
        every row in queue order. ``QUEUE_HALT`` when it blocked the row; else ``None``."""
        if row.kind != "train":
            return None
        run_dir = self.run_dir(row)
        st = read_status(run_dir) or {}
        if post_run_blocked(st):
            self.unblock(row, run_dir, st)
        elif st.get(F_STATE) != "done":
            return None
        code = self.check_throughput(row, run_dir)
        return code if code is not None else self.evaluate(row, run_dir)

    def check_throughput(self, row: QueueRow, run_dir: Path) -> int | None:
        """C section 6 item 12 (A10): a CUDA grid run's mean rate against G3's reference.
        Below 75 % the row is blocked with cause ``throughput`` and the queue halts. A log,
        summary or table that cannot answer (R-T19a, R-T19b) is recorded as an ``error``
        verdict and halts the same way. It is never a queue crash.

        The verdict goes into the attempt's history entry, in the same write as the block. So it
        is acted on once: the restart after a halt (the go-ahead) finds it and does not ask
        again. A crash before that write recomputes the same verdict, because
        ``throughput_verdict`` is pure. P1 rows, CPU runs and Arm R are never checked."""
        if row.run_id.split("-", 1)[0] not in GRID_PHASES:
            return None
        st = read_status(run_dir) or {}
        history = list(st.get(F_HISTORY) or [])
        if not history or history[-1].get("state") != "done" or "throughput" in history[-1]:
            return None
        try:
            cfg = read_frozen_config(row.run_id, root=self.root)
            if cfg.run.kind not in throughput.GUARDED_KINDS:  # Arm R trains nothing (R2)
                return None
            summary = json.loads((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
            table = self.root / throughput.THROUGHPUT_REF_REL
            ref = throughput.ref_for(cfg, device_type=summary["device"], table=table)
            if ref is None:  # not CUDA
                return None
            spe = summary["spe"]
            if isinstance(spe, bool) or not isinstance(spe, int) or spe < 1:
                raise ValueError(f"{run_dir / SUMMARY_FILE}: spe {spe!r} is not a positive integer")
            ratio, halt = throughput.throughput_verdict(run_dir, ref, spe)
            verdict: dict[str, Any] = {"ratio": ratio, "ref": ref, "spe": spe, "halt": halt}
            why = f"run mean / reference = {ratio:.4f} < {throughput.HALT_FRACTION}"
        except (ValueError, KeyError, TypeError, OSError) as e:  # ConfigError is a ValueError
            verdict, halt = {"error": f"{type(e).__name__}: {e}", "halt": True}, True
            why = f"the throughput check cannot answer ({verdict['error']})"
        verdict = jsonable(verdict)  # a NaN ratio (no epoch logged) is recorded as null
        history[-1] = {**history[-1], "throughput": verdict}
        event(run_dir, "note", "queue", what="throughput", **verdict)
        if not halt:
            write_status(run_dir, history=history)
            self.say(row.run_id, f"throughput ok: {verdict}")
            return None
        return self.block_after_run(row, run_dir, "throughput", why, history=history)

    @contextlib.contextmanager
    def run_lock(self, run_dir: Path) -> Iterator[None]:
        """Hold the run lock for a write to a run with no live child; a holder is
        :class:`_Deferred` (an orphan stage, or a run started by hand)."""
        try:
            fd = acquire_run_lock(run_dir, wait_s=1.0)
        except RunLocked as e:
            raise _Deferred from e
        try:
            yield
        finally:
            os.close(fd)  # releases the flock

    def defer(self, row: QueueRow, run_dir: Path, action: str) -> None:
        if row.run_id not in self._lock_noted:
            self._lock_noted.add(row.run_id)
            holder = run_lock_holder(run_dir)
            event(run_dir, "note", "queue", what="re_eval_lock_held", action=action, holder=holder)
            self.say(
                row.run_id,
                f"{action} skipped: {run_dir / RUN_LOCK_FILE} is held by pid {holder} (an orphan "
                "stage?); its dependents wait, and it is retried before every launch",
            )
        self.deferred[row.run_id] = row
        if row.run_id not in self.deferred_since:
            self.deferred_since[row.run_id] = self.clock()

    def deferral_expired(self) -> int | None:
        """With nothing else to launch (R-T22a): the oldest deferral, once ``stage_timeout_s``
        old, blocks its row (cause ``re_eval``) and halts the queue. Never called while another
        row can launch."""
        run_id = min(self.deferred, key=lambda rid: self.deferred_since[rid])
        if self.clock() - self.deferred_since[run_id] < self.stage_timeout_s:
            return None
        row = self.deferred[run_id]
        run_dir = self.run_dir(row)
        pid = run_lock_holder(run_dir)
        reason = (
            f"run lock held by pid {pid} for > {self.stage_timeout_s:g} s with nothing else to "
            f"launch: kill {pid} or let it finish, then restart"
        )
        return self.block_after_run(row, run_dir, RE_EVAL, reason)

    def evaluate(self, row: QueueRow, run_dir: Path) -> int | None:
        """The evaluation actions of a done row, as its :func:`rows_state` says, until its rows
        are committed. ``staged`` gives ``COMMIT_STAGED``, ``missing`` gives ``RE_EVAL``, and
        ``committed`` on a final, anchor or rand run gives ``GC``. Sweeps, P1 and bench rows are
        never collected. Each action runs at most once per call; a state that one run did not
        change blocks the row (it would loop for ever). A held run lock defers the row."""
        done: set[str] = set()
        action = RE_EVAL
        try:
            while (rs := self.rows_state_of(row)) in ("staged", "missing"):
                action = COMMIT_STAGED if rs == "staged" else RE_EVAL
                if action in done:
                    return self.block_after_run(
                        row, run_dir, action, f"its rows are still {rs} after {action}"
                    )
                done.add(action)
                code = (
                    self.commit_rows(row, run_dir) if rs == "staged" else self.re_eval(row, run_dir)
                )
                if code is not None:
                    return code
            if rs == "committed" and self.collects(row):
                action = GC
                return self.collect(row, run_dir)
            return None
        except _Deferred:
            self.defer(row, run_dir, action)
            return None

    def collects(self, row: QueueRow) -> bool:
        """``GC`` applies: a final, anchor or rand run, the kinds with expected rows. A sweep
        point is never collected."""
        # Review M4 (ruling: document, no behaviour change): a sweep point keeps its feature cache
        # (P points only cache features/primary/{train,val}: 1.9-97.9 MB a point, <= 1.56 GB over
        # the grid at 2 points a cell). 06's reconcile table names it (06 §8.1, §8.3). It also
        # keeps its ckpt/last.pt: the user approved §9.6's deletion for collected runs only.
        try:
            cfg = grid_config(row, root=self.root)
        except (ValueError, OSError) as e:  # ConfigError is a ValueError
            raise _Halt(f"{row.run_id}: its config cannot be read ({e})") from e
        return cfg is not None and cfg.run.kind in ROW_KINDS

    def re_eval(self, row: QueueRow, run_dir: Path) -> int | None:
        """``RE_EVAL``: the CPU stage, started in the queue's own process group, waited for.
        The stage takes the run lock itself, so the queue only checks it first."""
        if run_lock_held(run_dir):
            raise _Deferred
        if (head := self.head(self.repo_root)) != self.commit:  # the stage is code too
            raise _Halt(f"{row.run_id}: HEAD {head} != queue start commit {self.commit}")
        self.say(row.run_id, f"{RE_EVAL}: CPU stage (nice {STAGE_NICE}, GPU hidden)")
        t0 = time.monotonic()
        try:
            proc = self.stage_launch(run_dir)
        except OSError as e:
            return self.block_after_run(row, run_dir, RE_EVAL, f"the CPU stage did not start: {e}")
        if not self._in_queue_group(proc):
            proc.kill()
            proc.wait()
            reason = (
                "the stage launcher must start the CPU stage in the queue's own process group "
                "(no new session), or a SIGKILLed queue would leave it running"
            )
            return self.block_after_run(row, run_dir, RE_EVAL, reason)
        try:
            rc, timed_out = proc.wait(timeout=self.stage_timeout_s), False
        except subprocess.TimeoutExpired:
            rc, timed_out = self.stop_stage(row, proc), True
        wall_s = time.monotonic() - t0
        event(run_dir, "note", "queue", what=RE_EVAL, rc=rc, wall_s=wall_s, timed_out=timed_out)
        log = run_dir / STAGE_LOG
        if timed_out:
            reason = (
                f"the CPU stage ran past {self.stage_timeout_s:g} s and was stopped (see {log})"
            )
            return self.block_after_run(row, run_dir, RE_EVAL, reason)
        if rc != 0:
            return self.block_after_run(
                row, run_dir, RE_EVAL, f"the CPU stage exited {rc} (see {log})"
            )
        self.say(row.run_id, f"{RE_EVAL}: CPU stage done in {wall_s:.0f} s")
        return None

    def stop_stage(self, row: QueueRow, proc: subprocess.Popen) -> int:
        """A stage past ``stage_timeout_s`` (R-T22a): ``SIGTERM``, then ``SIGKILL`` after
        ``term_grace_s``. Both go to its pid, never to a group: the stage is in the queue's own
        group. That pid is the stage's Python itself: :func:`stage_command` runs the queue's own
        interpreter under ``nice``, which execs it, with no ``uv run`` between (review M8), so
        nothing has to forward the signal. A stage that survives still holds its run lock, which
        the deferral bound (ii) then halts on. Returns its exit code."""
        self.say(
            row.run_id,
            f"{RE_EVAL}: CPU stage past {self.stage_timeout_s:g} s: SIGTERM to pid {proc.pid}, "
            f"SIGKILL after {self.term_grace_s:g} s",
        )
        proc.terminate()
        try:
            return proc.wait(timeout=self.term_grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            self.say(row.run_id, "SIGKILL sent")
            return proc.wait()

    @staticmethod
    def _in_queue_group(proc: subprocess.Popen) -> bool:
        try:
            return os.getpgid(proc.pid) == os.getpgrp()
        except ProcessLookupError:
            return True  # already gone and reaped: nothing is left running

    def commit_rows(self, row: QueueRow, run_dir: Path) -> int | None:
        """``COMMIT_STAGED``: ``results_io.commit_staged`` under the run lock."""
        with self.run_lock(run_dir):
            try:
                n = results_io.commit_staged(run_dir, self.root / RESULTS_REL)
            except (DuplicateKeyError, ValueError, OSError) as e:
                reason = f"commit_staged refused {run_dir / results_io.STAGED}: {e}"
                return self.block_after_run(row, run_dir, COMMIT_STAGED, reason)
        event(run_dir, "note", "queue", what=COMMIT_STAGED, new_rows=n)
        self.say(row.run_id, f"{COMMIT_STAGED}: {n} new rows in {self.root / RESULTS_REL}")
        return None

    def collect(self, row: QueueRow, run_dir: Path) -> int | None:
        """``GC``: ``cache_gc.gc_run`` under the run lock. The pooled arrays and the training
        checkpoints ``ckpt/{last,best,prev}.pt`` go (user decision §9.6); ``meta.json``, the audit
        files, ``init.pt``, ``primary.pt`` and ``hfix.pt`` stay; then a ``gc`` event and state
        ``gc``. A failed deletion (``OSError``) or a checkpoint the rule refuses
        (``disk.GcRefused``: a symlink, say, refused before anything is deleted) blocks the row
        with cause ``gc`` and halts."""
        with self.run_lock(run_dir):
            try:
                gone = cache_gc.gc_run(run_dir, source="queue")
            except OSError as e:
                return self.block_after_run(row, run_dir, GC, f"gc failed: {e}")
            except disk.GcRefused as e:
                return self.block_after_run(row, run_dir, GC, f"gc refused: {e}")
        self.say(row.run_id, f"{GC}: {len(gone)} files removed (cached arrays, ckpt/); state gc")
        return None

    def retry_deferred(self) -> int | None:
        """Before each launch: the rows a held run lock deferred, once more each. A row that got
        through loses its deferral time, so a later deferral is timed afresh."""
        for row in list(self.deferred.values()):
            del self.deferred[row.run_id]  # defer() puts it back if the lock is still held
            code = self.post_run(row)
            if code is not None:
                return code
            if row.run_id not in self.deferred:
                del self.deferred_since[row.run_id]
        return None

    def set_aside_staged(self, row: QueueRow, run_dir: Path) -> None:
        """Before a relaunch, the uncommitted ``rows.csv`` of an attempt that never got to done
        (a child that died or was killed after staging, whichever path finished its attempt) is
        renamed, never committed and never deleted. The stage re-makes the rows after the run's
        next exit 0."""
        attempt = (read_status(run_dir) or {}).get(F_ATTEMPTS)
        dst = run_dir / f"rows.stale-a{attempt}.csv"
        n = 2
        while dst.exists():
            dst = run_dir / f"rows.stale-a{attempt}-{n}.csv"
            n += 1
        os.replace(run_dir / results_io.STAGED, dst)
        fsync_dir(run_dir)
        event(run_dir, "note", "queue", what="stale_rows_set_aside", path=dst.name, attempt=attempt)
        self.say(row.run_id, f"the dead child's {results_io.STAGED} is set aside as {dst.name}")

    # ----------------------------------------------------------------- startup

    def startup(self) -> int | None:
        """Finish the launch record's attempt, then reconcile every row in queue order (the D10
        table), running each row's post-run actions before the next row and before any launch.
        A row whose run lock is held at an evaluation action is skipped, not halted on."""
        code = self.reconcile_record(self.by_id)
        if code is not None:
            return code
        for row in self.rows:
            run_dir = self.run_dir(row)
            action = reconcile(
                run_dir,
                pid_alive=pid_alive,
                now_mono=time.monotonic(),
                boot_id=self.boot,
                hang_s=self.hang_s,
                rows_state=lambda d, row=row: self.rows_state_of(row),
            )
            if action == LOCKED:
                return self.halt_locked(row, run_dir)
            if action == ORPHAN:
                reason = "orphan run dir: it exists but has no status.json (human)"
                write_status(run_dir, run_id=row.run_id, state="blocked", blocked_reason=reason)
                self.say(row.run_id, f"blocked: {reason}; halting")
                return QUEUE_HALT
            # RE_EVAL on a dead evaluating child: finish the attempt like any dead child's. The
            # relaunch sets its rows aside (attempt), and the stage re-runs after its exit 0.
            rerun = action == RE_EVAL and (read_status(run_dir) or {}).get(F_STATE) == "evaluating"
            if rerun or action in (ADOPT, HANG_KILL, RESUME, RESTART):
                out = self.reconcile_status(row, run_dir, action)
                if out.state == "blocked":  # a refusal: never fall through to a relaunch
                    return self.halt_blocked(row)
                self.after(row, out)
            code = self.post_run(row)
            if code is not None:
                return code
        return None

    # ----------------------------------------------------------------- main loop

    def loop(self) -> int:
        while True:
            code = self.retry_deferred()
            if code is not None:
                return code
            row = next_runnable(
                self.rows, self.states(), lambda rid: self.rows_state_of(self.by_id[rid])
            )
            if row is None:
                if not self.deferred:
                    break
                code = self.deferral_expired()
                if code is not None:
                    return code
                self.say(
                    "-",
                    f"nothing to launch while {sorted(self.deferred)} wait for their run lock; "
                    f"re-check in {self.repreflight_s:g} s",
                )
                self.sleep(self.repreflight_s)
                continue
            # Defensive: startup unblocks every such row, or halts on it.
            if post_run_blocked(read_status(self.run_dir(row)) or {}):
                raise _Halt(f"{row.run_id}: blocked after its exit 0; it is never relaunched")
            if (head := self.head(self.repo_root)) != self.commit:
                self.say(row.run_id, f"HEAD {head} != queue start commit {self.commit}; halting")
                return QUEUE_HALT
            if self.cooldown_from is not None:
                event(self.cooldown_from, "cooldown", "queue", seconds=self.cooldown_s)
                self.say(
                    row.run_id,
                    f"cooldown requested by {self.cooldown_from.name}: idle {self.cooldown_s:g} s",
                )
                self.sleep(self.cooldown_s)
                self.cooldown_from = None
            st = read_status(self.run_dir(row)) or {}
            if int(st.get(F_COUNTED) or 0) > row.max_resumes:  # defensive: finish() sets failed
                write_status(self.run_dir(row), state="failed")
                continue
            out = self.attempt(row)
            if isinstance(out, int):
                return out
            if out.state == "blocked":
                return self.halt_blocked(row)
            self.after(row, out)
            if out.state == "done":
                code = self.post_run(row)
                if code is not None:
                    return code
        states = self.states()
        left = {rid: s for rid, s in states.items() if s not in DONE_STATES}
        if left:
            self.say("-", f"nothing runnable left; not done: {left}")
            return QUEUE_INCOMPLETE
        self.say("-", "every row done")
        return QUEUE_OK


def _print(line: str) -> None:
    print(line, flush=True)


def run_queue(
    queue_csv: Path,
    *,
    launch: Callable[[QueueRow], subprocess.Popen],
    repo_root: Path,
    hang_s: float = HANG_S,
    poll_s: float = POLL_S,
    budget_path: Path = Path("results/budget.csv"),
    runs_root: Path | None = None,
    preflight_fn: Callable[[QueueRow], list[str]] | None = None,
    head: Callable[[Path], str] = git_head,
    commit: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
    susp_offset: Callable[[], float] = suspend_offset,
    disk_check: Callable[[Path], DiskState] = disk.check,
    term_grace_s: float = TERM_GRACE_S,
    repreflight_s: float = REPREFLIGHT_S,
    cooldown_s: float = COOLDOWN_S,
    disk_every_s: float = DISK_CHECK_S,
    bench_timeout_s: float | None = None,
    out: Callable[[str], None] | None = None,
    results_root: Path | None = None,
    stage_launch: Callable[[Path], subprocess.Popen] | None = None,
    stage_timeout_s: float = STAGE_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run the queue to the end; return a ``QUEUE_*`` code (see the module docstring).

    ``launch(row)`` must return a ``Popen`` started with ``start_new_session=True``.
    ``stage_launch(run_dir)`` starts the CPU stage in the queue's own process group (default:
    :func:`default_stage_launcher`).
    ``preflight_fn(row)`` returns ``PREFLIGHT-FAIL`` lines (default: :func:`default_preflight`).
    ``commit`` is the queue's start commit when the caller has already read ``HEAD`` (default:
    ``head(repo_root)`` now); every launch and stage first checks ``head(repo_root)`` against it.
    ``sleep`` is used for the long waits only (backoff, cooldown, re-preflight, a held run lock);
    supervision polls with real time. ``bench_timeout_s`` overrides every bench row's
    ``BenchCommand.timeout_s`` (``None``: each command's own). ``stage_timeout_s`` bounds the CPU
    stage's wait and a held run lock's deferral; ``clock`` times that deferral (R-T22a).
    ``results_root`` is the ``--root`` (R21), holding
    ``configs/`` and ``results/``. ``None`` reads the queue's own ``repo_root``, which in
    production is the repository. Relative ``budget_path``, ``runs_root`` and ``results_root``
    resolve against ``repo_root`` (:func:`repo_path`)."""
    repo_root = Path(repo_root)
    runs_root = repo_path(runs_root, repo_root) or repo_root / "runs"
    budget_path = repo_path(budget_path, repo_root) or repo_root / "results" / "budget.csv"
    results_root = repo_path(results_root, repo_root)
    say = out or _print
    runs_root.mkdir(parents=True, exist_ok=True)
    lock_fd = try_exclusive_lock(runs_root / LOCK_NAME)
    if lock_fd is None:
        say(f"QUEUE {utc_now()} - another queue holds {runs_root / LOCK_NAME}; not starting")
        return QUEUE_LOCKED
    try:
        try:
            rows = read_queue(queue_csv)
        except (OSError, ValueError) as e:
            say(f"QUEUE {utc_now()} - cannot use queue file: {e}")
            return QUEUE_USAGE
        budget_path.parent.mkdir(parents=True, exist_ok=True)
        commit = head(repo_root) if commit is None else commit
        q = _Queue(
            rows=rows,
            launch=launch,
            repo_root=repo_root,
            runs_root=runs_root,
            budget_path=budget_path,
            preflight_fn=preflight_fn or default_preflight(repo_root, commit),
            head=head,
            sleep=sleep,
            susp_offset=susp_offset,
            disk_check=disk_check,
            out=say,
            hang_s=hang_s,
            poll_s=poll_s,
            term_grace_s=term_grace_s,
            repreflight_s=repreflight_s,
            cooldown_s=cooldown_s,
            disk_every_s=disk_every_s,
            bench_timeout_s=bench_timeout_s,
            stage_timeout_s=stage_timeout_s,
            clock=clock,
            commit=commit,
            boot=current_boot_id(),
            root=results_root or repo_root,
            stage_launch=stage_launch
            or default_stage_launcher(repo_root, commit, results_root=results_root),
        )
        q.say("-", f"start: {len(rows)} rows from {queue_csv}, commit {commit}, pid {os.getpid()}")
        try:
            code = q.startup()
            return code if code is not None else q.loop()
        except StatusError as e:
            q.say("-", f"unreadable status ({e}); halting for a human")
            return QUEUE_HALT
        except _Halt as e:
            q.say("-", f"{e}; halting for a human")
            return QUEUE_HALT
    finally:
        os.close(lock_fd)  # closing the fd releases the flock


def run_default(
    queue_csv: Path,
    *,
    repo_root: Path,
    device: str | None = None,
    runs_root: Path | None = None,
    data_root: Path | None = None,
    budget_path: Path = Path("results/budget.csv"),
    results_root: Path | None = None,
) -> int:
    """The production entry (``tools/runqueue.py``): real launcher, stage, preflight and clocks.

    Relative paths resolve against ``repo_root`` (:func:`repo_path`), for the queue and its child
    alike. ``HEAD`` is read once, so the child's ``JEPA_MU_QUEUE_COMMIT``, the queue's PF02 and its
    HEAD-moved check all compare against the same commit. ``results_root`` (``--root``) reaches
    the launcher and the queue alike; ``None`` is the repository, and no ``--root`` is passed."""
    repo_root = Path(repo_root)
    runs = repo_path(runs_root, repo_root)
    budget_abs = repo_path(budget_path, repo_root)
    root = repo_path(results_root, repo_root)
    commit = git_head(repo_root)
    launch = default_launcher(
        repo_root,
        commit,
        device=device,
        data_root=repo_path(data_root, repo_root),
        runs_root=runs,
        budget_path=budget_abs,
        results_root=root,
    )
    return run_queue(
        queue_csv,
        launch=launch,
        repo_root=repo_root,
        runs_root=runs,
        budget_path=budget_abs,
        commit=commit,
        results_root=root,
    )


# --------------------------------------------------------------------------- status table


def _train_log_tail(path: Path) -> dict[str, str]:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    try:
        rows = rows_as_dicts(decode_csv_lines(data), path)
    except (ValueError, UnicodeDecodeError):
        return {}
    return rows[-1] if rows else {}


def _num(v: Any, fmt: str = "{:.0f}") -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "-"
    return fmt.format(x) if math.isfinite(x) else "-"


def status_lines(
    rows: Sequence[QueueRow],
    runs_root: Path,
    *,
    now_mono: float | None = None,
    boot_id: str | None = None,
) -> list[str]:
    """The human window (ruling R2): one line per row with state, attempts (ledger number) and
    the no-progress streak, live epoch, last-beat age (seconds; only while a child may be alive
    and in this boot), img/s of the last finished epoch (``train_log.csv`` tail, else the last
    beat) and the last cause."""
    now = time.monotonic() if now_mono is None else now_mono
    boot = current_boot_id() if boot_id is None else boot_id
    lines = [
        f"{'#':>3} {'run_id':<36} {'state':<11} {'att':>3} {'cnt':>3} {'epoch':>5} {'beat_s':>7} {'img/s':>8} cause"
    ]
    for row in rows:
        run_dir = Path(runs_root) / row.run_id
        try:
            st = read_status(run_dir) or {F_STATE: "queued"}
        except StatusError:
            st = {F_STATE: "UNREADABLE"}
        tail = _train_log_tail(run_dir / "train_log.csv")
        epoch = st.get(F_EPOCH) if st.get(F_EPOCH) is not None else tail.get("epoch")
        img = tail.get("img_per_s") or st.get(F_IMG_PER_S)
        live = st.get(F_STATE) in ("preflight", "running", "evaluating")
        mono = st.get(F_MONO)
        age = (
            _num(now - mono)
            if live and st.get(F_BOOT_ID) == boot and isinstance(mono, int | float)
            else "-"
        )
        lines.append(
            f"{row.order:>3} {row.run_id:<36} {st[F_STATE]:<11} {st.get(F_ATTEMPTS, 0) or 0:>3} "
            f"{st.get(F_COUNTED, 0) or 0:>3} {_num(epoch, '{:.0f}'):>5} {age:>7} {_num(img):>8} "
            f"{st.get(F_CAUSE) or '-'}"
        )
    return lines
