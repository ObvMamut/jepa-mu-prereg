"""``runner.run``: the training child of the queue (06 §8.1; digest 06 §1.5-§1.6; rulings R17, R18).

This file holds the contract between the child and the supervising queue (``runner.queue``): the
exit codes, the ``status.json`` schema and its writers, and the heartbeat. ``main()``, which runs
preflight, writes ``meta.json`` and dispatches the arm, comes in Task 14b. The module's top level
must stay free of torch and of ``train.*``: the queue imports these helpers, and the queue process
must never hold a CUDA context (it would fail its own GPU-idle preflight, PF10).

Exit codes (R17)
----------------
``0`` finished (``stopped_by=diverged`` included: a divergence is a normal stop, never retried);
``2`` usage; ``3`` preflight refused; ``4`` resume identity refused (config or manifest hash
changed); ``5`` CUDA out of memory; ``6`` checkpoint corrupt (both ``last.pt`` and ``prev.pt``).
Any other code, or death by a signal, is a crash. The queue turns 2/3/4/6 into ``blocked`` (a
human must look: retrying cannot help), 5 into ``interrupted`` with cause ``oom``, and the rest
into ``interrupted`` with cause ``crash``.

``status.json``: one file, one writer at a time
-----------------------------------------------
Each run directory has a ``status.json`` that says where the run is in its lifecycle
(:data:`STATES`). It is written whole and atomically (temp file, fsync, rename, fsync the
directory), so a reader sees the old or the new file, never half of one.

Two processes care about it: the child (it reports progress) and the queue (it decides what to do
next). Two writers doing read-modify-write on one file would lose each other's updates, so the
rule is a *handoff* (R18): **the child is the only writer while it is alive; the queue writes only
while no child is alive.** The queue writes the launch fields, starts the child, then only reads
until the child has exited. Every writer *merges* its fields into what is already there
(:func:`write_status`, :func:`beat_writer`), so the child keeps the queue's counters and the queue
keeps the child's progress.

Why these fields
----------------
* ``pid`` + ``pid_starttime``: a PID alone is not an identity, because Linux reuses PIDs. Field 22
  of ``/proc/<pid>/stat`` (start time in clock ticks since boot) is unique within a boot, so
  "alive" means *this* pid with *this* start time. ``boot_id`` makes both meaningless across a
  reboot, which is the point: after a reboot the old child is dead whatever the PID says.
* ``mono_s``: ``CLOCK_MONOTONIC`` at the last write (every :func:`write_status` and every beat
  stamps it). That clock stops while the laptop is suspended, so a two-hour suspend does not make
  the heartbeat look two hours old: the hang test ``now - mono_s > hang_s`` can only fire on a
  real hang. The queue's launch write starts the clock, so the child's first write (its start
  status) must come within ``hang_s`` (300 s) of the launch, its own preflight included.
* ``boottime_s`` and ``susp_offset_start``: ``CLOCK_BOOTTIME`` keeps counting during a suspend, so
  ``BOOTTIME - MONOTONIC`` grows by exactly the time spent suspended. The queue compares that
  offset at the child's start and end: growth above 5 s means the child lived through a suspend,
  and an interruption it caused is not counted as an attempt (D07).
* ``ckpt_step``: the global step of the newest checkpoint. The attempt counter resets whenever it
  advances (D20), so only failures that make no progress can exhaust ``max_resumes``.
* ``cuda_gpu_s``: the attempt's CUDA-event GPU seconds, for the budget ledger's cap clock.
* ``exit_code`` + ``exit_cause``: the R17 code the child is about to exit with, and one line of
  why (for a refusal, the ``PREFLIGHT-FAIL`` line). The child writes them with
  :func:`write_status` (never a beat: a beat may be rate-limited away) just before it exits; the
  queue clears them at every launch. They let a queue that did *not* start the child (it adopted
  it after its own restart, so it has no exit code to read) tell a refusal from a crash, and a
  run that finished but then died in teardown (a segfault on exit) from one that crashed: the
  child's record wins over how its process ended.

The run lock: never two trainers on one run
-------------------------------------------
``runs/<id>/.run.lock`` is held (``flock LOCK_EX``) by the child for its whole life:
:func:`acquire_run_lock` is the first thing ``main()`` does, before it writes ``status.json``, and
a child that cannot take it exits at once without writing anything. The kernel drops the lock when
the process dies, however it dies, so it is the one guard that survives a ``SIGKILL`` of the queue
(between its launch and its launch record) and a run started by hand. The queue never takes it; it
only probes (:func:`run_lock_held`) and treats a held lock as a live child.

Beats come from the training loop's main thread, never from a helper thread: a thread would keep
beating while the main thread sits in a hung CUDA call, and the hang would never be detected.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from jepa_mu.utils.log import atomic_write_json, utc_now

EXIT_OK, EXIT_USAGE, EXIT_PREFLIGHT, EXIT_IDENTITY, EXIT_OOM, EXIT_CKPT = 0, 2, 3, 4, 5, 6

# The 06 §8.1 lifecycle (digest 06 §1.6, D04): queued -> preflight -> running | blocked;
# running -> interrupted -> running ... -> failed; running -> evaluating -> done -> gc.
STATES = (
    "queued",
    "preflight",
    "blocked",
    "running",
    "interrupted",
    "evaluating",
    "done",
    "gc",
    "failed",
)
CHILD_STATES = ("running", "evaluating", "done")  # the only states a beat may set
# Forward order a beat may never undo. Queue-only states share a rank below "running": the child's
# first write moves any of them to running.
_RANK = {
    "queued": 0,
    "preflight": 0,
    "blocked": 0,
    "interrupted": 0,
    "running": 1,
    "evaluating": 2,
    "done": 3,
    "gc": 4,
    "failed": 4,
}

STATUS_FILE = "status.json"

# --- written by the queue, while no child is alive
F_RUN_ID = "run_id"
F_STATE = "state"
F_ATTEMPTS = "attempts"  # budget-ledger attempt number of the latest launch (1-based)
F_COUNTED = "counted_attempts"  # consecutive counted interruptions without checkpoint progress
F_CKPT_STEP_MAX = "ckpt_step_max"  # highest ckpt_step any earlier attempt reached
F_CAUSE = "cause"  # cause of the last attempt's end (queue.classify_exit)
F_BLOCKED_REASON = "blocked_reason"
F_HISTORY = "history"  # one dict per finished attempt
F_LAUNCH_UTC = "launch_utc"
F_LAUNCH_MONO = "launch_mono"  # CLOCK_MONOTONIC at launch (the hang clock before the 1st beat)
# --- written by the child at start (child_identity), and by the queue before a launch
F_PID = "pid"
F_PID_STARTTIME = "pid_starttime"
F_PGID = "pgid"
F_BOOT_ID = "boot_id"
F_SUSP_OFFSET_START = "susp_offset_start"
# --- stamped by every write (write_status and beats)
F_MONO = "mono_s"
F_BOOTTIME = "boottime_s"
F_LAST_BEAT_UTC = "last_beat_utc"
# --- progress, written by the child's beats
F_EPOCH = "epoch"
F_STEP = "step"
F_CKPT_STEP = "ckpt_step"
F_IMG_PER_S = "img_per_s"
F_CUDA_GPU_S = "cuda_gpu_s"
F_COOLDOWN = "cooldown_requested"  # from the sidecar's thermal summary; the queue idles 900 s
# --- written by the child just before it exits (write_status); cleared by the queue at launch
F_EXIT_CODE = "exit_code"  # the R17 code it exits with
F_EXIT_CAUSE = "exit_cause"  # one line: why

QUEUE_FIELDS = (
    F_RUN_ID,
    F_STATE,
    F_ATTEMPTS,
    F_COUNTED,
    F_CKPT_STEP_MAX,
    F_CAUSE,
    F_BLOCKED_REASON,
    F_HISTORY,
    F_LAUNCH_UTC,
    F_LAUNCH_MONO,
)
IDENTITY_FIELDS = (F_PID, F_PID_STARTTIME, F_PGID, F_BOOT_ID, F_SUSP_OFFSET_START)
STAMP_FIELDS = (F_MONO, F_BOOTTIME, F_LAST_BEAT_UTC)
BEAT_FIELDS = (F_STATE, F_EPOCH, F_STEP, F_CKPT_STEP, F_IMG_PER_S, F_CUDA_GPU_S, F_COOLDOWN)
EXIT_FIELDS = (F_EXIT_CODE, F_EXIT_CAUSE)
STATUS_FIELDS = tuple(
    dict.fromkeys((*QUEUE_FIELDS, *IDENTITY_FIELDS, *STAMP_FIELDS, *BEAT_FIELDS, *EXIT_FIELDS))
)
# A beat carrying a change of one of these is written at once, whatever the rate limit: the queue
# must see a new checkpoint (attempt reset), a state change or a cooldown request even when the
# child dies right after.
_URGENT = (F_STATE, F_CKPT_STEP, F_COOLDOWN)

_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
RUN_LOCK_FILE = ".run.lock"


class StatusError(ValueError):
    """``status.json`` is missing where it must exist, unreadable, or not a status."""


class RunLocked(RuntimeError):
    """Another live process holds the run directory's lock: a second trainer would corrupt it."""


# --------------------------------------------------------------------------- read / write


def read_status(run_dir: Path) -> dict | None:
    """The run's status, or ``None`` when ``status.json`` does not exist.

    Writes are atomic, so a file that does not parse, is not an object or has no valid ``state``
    is a real fault: :class:`StatusError`, never a silent default."""
    path = Path(run_dir) / STATUS_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        st = json.loads(text)
    except json.JSONDecodeError as e:
        raise StatusError(f"{path}: not valid JSON ({e})") from e
    if not isinstance(st, dict):
        raise StatusError(f"{path}: not a JSON object")
    if st.get(F_STATE) not in STATES:
        raise StatusError(f"{path}: state {st.get(F_STATE)!r} is not one of {STATES}")
    return st


def _check_keys(fields: Mapping[str, Any], allowed: tuple[str, ...], who: str) -> None:
    bad = sorted(set(fields) - set(allowed))
    if bad:
        raise ValueError(f"{who}: unknown or not-allowed status field(s) {bad}; allowed {allowed}")
    if F_STATE in fields and fields[F_STATE] not in STATES:
        raise ValueError(f"{who}: state {fields[F_STATE]!r} is not one of {STATES}")
    code = fields.get(F_EXIT_CODE)
    if code is not None and (not isinstance(code, int) or isinstance(code, bool)):
        raise ValueError(f"{who}: exit_code must be an int or None, got {code!r}")


def _stamp() -> dict[str, Any]:
    return {
        F_MONO: time.monotonic(),
        F_BOOTTIME: time.clock_gettime(time.CLOCK_BOOTTIME),
        F_LAST_BEAT_UTC: utc_now(),
    }


def _merge_write(run_dir: Path, cur: Mapping[str, Any], fields: Mapping[str, Any]) -> dict:
    # "nonfinite" is recomputed by jsonable on every write; a stale list must not be carried over.
    merged = {k: v for k, v in cur.items() if k != "nonfinite"}
    merged.update(fields)
    if merged.get(F_STATE) not in STATES:
        raise ValueError(f"{Path(run_dir) / STATUS_FILE}: a status needs a state, got {merged}")
    atomic_write_json(Path(run_dir) / STATUS_FILE, merged)
    return merged


def write_status(run_dir: Path, **fields: Any) -> dict:
    """Merge ``fields`` into ``run_dir/status.json`` and write it atomically; return the result.

    Only the current writer of the handoff may call this (the module docstring): the queue while
    no child is alive, the child while it is. Field names are checked against
    :data:`STATUS_FIELDS`, so a typo fails loudly instead of creating a field nobody reads.
    Every write stamps ``mono_s``, ``boottime_s`` and ``last_beat_utc`` (a value passed
    explicitly wins), so any write by the child is a sign of life for the hang clock."""
    _check_keys(fields, STATUS_FIELDS, "write_status")
    return _merge_write(run_dir, read_status(run_dir) or {}, {**_stamp(), **fields})


# --------------------------------------------------------------------------- heartbeat


def beat_writer(run_dir: Path, every_s: float) -> Callable[[Mapping[str, Any]], None]:
    """A ``beat(fields)`` callable for the training loop (06:605-607: "touches status.json every
    60 s"; ``every_s`` is the config's ``heartbeat_s``).

    * Rate-limited: at most one write per ``every_s`` of ``CLOCK_MONOTONIC``; calls in between are
      dropped (the next written beat carries newer values anyway). A change of ``state``,
      ``ckpt_step`` or ``cooldown_requested`` is written at once.
    * Each write re-reads the file and merges into it, stamping ``mono_s`` (``CLOCK_MONOTONIC``),
      ``boottime_s`` (``CLOCK_BOOTTIME``) and ``last_beat_utc``; the write is atomic.
    * Never regresses ``state``: a beat may only set :data:`CHILD_STATES`, and only forward
      (running -> evaluating -> done). Because the file is re-read, a state that
      :func:`write_status` set in between is kept by beats that carry no state.
    * Only :data:`BEAT_FIELDS` are accepted: the queue's counters and the clock stamps are not the
      child's to set. A wrong field is a ``ValueError`` (a bug to see in the CPU tests).
    * The child must have written its start status first (``write_status(state="running",
      **child_identity())``); a beat into a run directory with no status is a ``StatusError``.
    """
    if not (math.isfinite(every_s) and every_s >= 0):
        raise ValueError(f"every_s must be a finite number >= 0, got {every_s!r}")
    run_dir = Path(run_dir)
    last_t: float | None = None
    sent: dict[str, Any] = {}

    def beat(fields: Mapping[str, Any] | None = None) -> None:
        nonlocal last_t
        fields = dict(fields or {})
        _check_keys(fields, BEAT_FIELDS, "beat")
        now = time.monotonic()
        urgent = any(k in fields and (k not in sent or sent[k] != fields[k]) for k in _URGENT)
        if last_t is not None and now - last_t < every_s and not urgent:
            return
        cur = read_status(run_dir)
        if cur is None:
            raise StatusError(
                f"{run_dir / STATUS_FILE} does not exist: write_status(state='running', ...) "
                "before the first beat"
            )
        if F_STATE in fields:
            new, old = fields[F_STATE], cur[F_STATE]
            if new not in CHILD_STATES:
                raise ValueError(f"beat: state {new!r} is not a child state {CHILD_STATES}")
            if _RANK[new] < _RANK[old]:
                raise ValueError(f"beat: state may not regress from {old!r} to {new!r}")
        _merge_write(run_dir, cur, {**fields, **_stamp()})
        last_t = now
        sent.update({k: fields[k] for k in _URGENT if k in fields})

    return beat


# --------------------------------------------------------------------------- process identity


def current_boot_id() -> str:
    """This boot's random id (``/proc/sys/kernel/random/boot_id``); it changes at every boot."""
    return _BOOT_ID_PATH.read_text(encoding="ascii").strip()


def _proc_stat(pid: int) -> tuple[str, int] | None:
    """``(state, starttime)`` from ``/proc/<pid>/stat`` (fields 3 and 22), ``None`` if gone.

    The command name (field 2) is in parentheses and may itself hold spaces or ``)``, so the
    fields are counted from the *last* ``)``."""
    try:
        data = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except (FileNotFoundError, ProcessLookupError):
        return None
    rest = data[data.rindex(")") + 2 :].split()
    return rest[0], int(rest[19])  # rest[0] is field 3 (state), so field 22 is rest[19]


def pid_starttime(pid: int) -> int | None:
    """Start time of ``pid`` in clock ticks since boot (``/proc/<pid>/stat`` field 22)."""
    st = _proc_stat(pid)
    return None if st is None else st[1]


def pid_alive(pid: int, starttime: int) -> bool:
    """True iff process ``pid`` exists, is not a zombie, and started at ``starttime``: the PID
    reuse guard (there is no ``os.pidfd_open`` in this Python build, digest 06 §0)."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # exists, owned by someone else: the start time decides
    st = _proc_stat(pid)
    return st is not None and st[0] not in ("Z", "X") and st[1] == starttime


def suspend_offset() -> float:
    """``CLOCK_BOOTTIME - CLOCK_MONOTONIC`` now: the seconds this machine has spent suspended
    since boot (up to the read jitter of two clock calls, microseconds)."""
    return time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic()


def child_identity() -> dict[str, Any]:
    """The identity fields the child writes into ``status.json`` at its start."""
    pid = os.getpid()
    return {
        F_PID: pid,
        F_PID_STARTTIME: pid_starttime(pid),
        F_PGID: os.getpgrp(),
        F_BOOT_ID: current_boot_id(),
        F_SUSP_OFFSET_START: suspend_offset(),
    }


# --------------------------------------------------------------------------- the run lock


def try_exclusive_lock(path: Path) -> int | None:
    """``flock(LOCK_EX | LOCK_NB)`` on ``path`` (created if missing): the open fd, or ``None`` when
    some other open file holds a lock on it. The lock lasts until the fd is closed or the process
    dies, whatever the way. The fd is non-inheritable, so an exec'ed helper never holds it. The
    holder writes its pid into the file, for humans and for :func:`run_lock_holder`."""
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except BaseException:
        os.close(fd)
        raise
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode("ascii"))
    return fd


def acquire_run_lock(run_dir: Path, *, wait_s: float = 1.0) -> int:
    """Take ``run_dir/.run.lock`` for the rest of this process's life and return its fd (keep it
    open; the kernel releases it at exit). :class:`RunLocked` when another process holds it.

    Binding for ``main()`` (Task 14b): its first act, before it writes ``status.json``. It retries
    for ``wait_s`` because the queue's :func:`run_lock_held` probe holds a shared lock for a few
    microseconds, and that must never refuse a legitimate start."""
    path = Path(run_dir) / RUN_LOCK_FILE
    t_end = time.monotonic() + wait_s
    while (fd := try_exclusive_lock(path)) is None:
        if time.monotonic() >= t_end:
            raise RunLocked(
                f"{path} is held by pid {run_lock_holder(run_dir)}: another process is running "
                f"{Path(run_dir).name}, and a second trainer would corrupt the run"
            )
        time.sleep(0.05)
    return fd


def run_lock_held(run_dir: Path) -> bool:
    """True when some live process holds the run's lock. The probe takes a shared non-blocking
    lock on a fresh fd and drops it at once; it never creates the file."""
    try:
        fd = os.open(Path(run_dir) / RUN_LOCK_FILE, os.O_RDONLY | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)  # closing the fd drops the probe's shared lock
    return False


def run_lock_holder(run_dir: Path) -> int | None:
    """The pid written into the lock file by its last holder (meaningful while the lock is held)."""
    try:
        text = (Path(run_dir) / RUN_LOCK_FILE).read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    return int(text) if text.isdigit() else None
