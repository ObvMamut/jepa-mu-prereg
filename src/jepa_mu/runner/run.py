"""``runner.run``: the training child of the queue (06 §8.1; digest 06 §1.5-§1.6; rulings R17, R18).

This file holds the contract between the child and the supervising queue (``runner.queue``): the
exit codes, the ``status.json`` schema and its writers, and the heartbeat; and :func:`main`, the
one production entry point every training run goes through::

    python -I -m jepa_mu.runner.run <run_id> [--preflight-only] [--device cuda|cpu]
                                             [--data-root P] [--runs-root P] [--root DIR]
                                             [--smoke-steps N]

The module's top level must stay free of torch and of ``train.*``: the queue imports these
helpers, and the queue process must never hold a CUDA context (it would fail its own GPU-idle
preflight, PF10). ``main`` imports them only after it has set the process environment.

What ``main`` does, in order (and why that order)
-------------------------------------------------
1. **Take the run lock** (``runs/<id>/.run.lock``, below) before anything else. A child that
   cannot take it prints ``PREFLIGHT-FAIL RUNLOCK <detail>`` and exits 3 *without writing*: the
   holder is the run's writer.
2. **Set the process environment before torch is imported**: ``CUBLAS_WORKSPACE_CONFIG=:4096:8``
   (cuBLAS reads it when CUDA initializes, so it cannot be set later), and for ``--device cpu``
   ``CUDA_VISIBLE_DEVICES=""``: on this machine even a CPU optimizer step creates a CUDA context
   while a GPU is visible.
3. **Preflight** (``runner.preflight``, PF01-PF11, plus the child's own run-directory checks,
   RUNCFG and RUNDEV, below).
   ``PF02``'s expected commit is the queue's start commit (``JEPA_MU_QUEUE_COMMIT``) when the
   queue launched the child, else ``HEAD``. Every failure is printed, one line each; any line
   means exit 3.
4. **Start status** ``running`` with the child's identity (pid, start time, process group, boot
   id, suspend offset), right after the preflight: the queue's hang clock started at its launch
   write, so this first sign of life must land within ``hang_s`` (300 s).
5. **The run's files**: ``config.yaml`` (a copy of ``configs/runs/<id>.yaml``; the copy is what
   the run reads, 05 §3), for a kind that takes a derived layer (``resolve.required_derived``,
   R20: a P final, an S sweep point, an S final) ``derived.json`` (a copy of
   ``configs/derived/<id>.json``, merged into the config it reads; below), and ``meta.json``
   (commit, config hash (``resolve.identity_hash``: the frozen bytes, with the derived bytes
   when there is a derived file, C G-11), environment fingerprint and
   its fields, GPU and driver from ``nvidia-smi`` on CUDA only, tag, manifest hash, boot id,
   kernel, start time; one entry per process start under ``starts``, because a resumed run may
   legitimately run under a later commit, 02 §8.2).
6. **The GPU sidecar** (``monitor.gpu_log``), on CUDA only, in the child's own process group so
   the queue's ``killpg`` takes it too.
7. **Train**: ``cfg.arm.name`` picks the arm (``jepa`` -> ``JepaArm``, ``sup`` -> ``SupArm``),
   built ``fresh`` iff the run has no checkpoint, then ``train.loop.run_training`` with the
   heartbeat :func:`beat_writer` (and, for a grid kind on CUDA, the throughput reference
   ``runner.throughput.ref_for``, C G-13). Arm R (``rand``, X2) trains nothing: its child is
   eval-only, ``eval.stage.build_rand_primary`` writes its ``primary.pt``.
8. **Finish**: ``train_summary.json`` (every ``RunOutcome`` field, ``primary_path`` and
   ``hfix_path`` relative to the run directory, ``spe``, the thermal summary on CUDA, Arm S's
   ``plateau_epoch`` / ``share_of_ceiling``), then status ``evaluating``, then for a grid kind
   the GPU evaluation stage (``eval.stage.gpu_stage``, X1, below), then ``done``. The sidecar
   of step 6 runs until the stage is over.

The GPU evaluation stage (X1; plan R5, R6)
------------------------------------------
Everything of a run's evaluation that needs the GPU runs here, in the child, before ``done``:
the pooled feature caches, the audit's views and the attentive probe (``eval.stage``). So the
attempt's ``wall_s`` pays for it in the run's own budget category (R5), and nothing is added to
``cuda_gpu_s``, which stays the trainer's cap clock: the stage records its own ``wall_s`` in
``eval/gpu_stage.json``. The rest (the linear probes, kNN, the rows) is the queue's CPU stage,
``python -I -m jepa_mu.eval.stage cpu RUN_DIR`` (R6). Which runs have it: the grid kinds
(``sweep``, ``final``, ``anchor``, ``rand``) without ``--smoke-steps``
(:func:`runs_gpu_stage`); P1's kinds and every smoke-mode run have no evaluation stage, so
``evaluating`` is passed through at once.

A grid run's ``train_summary.json`` is written once and never again: a restart after it exists
(a crash in the stage) replays the stop as any restart does, keeps the file's bytes (the cap
of ``runner.sweep`` hashes the P finals' summaries), and the stage then skips each cache that
is already complete (and re-extracts the rest, which must reproduce the recorded bytes, G-A5).
A P1 run keeps Phase 2's behaviour: a restart rewrites its summary from the replayed outcome.
The stage's exits: an OOM is 5, a data integrity failure 3 (``data_integrity: ...``), and an
evaluation refusal (``eval.stage.DeterminismFailure``, ``StageRefused``) 3 (``eval_refused:
...``): a human must look, a retry would refuse again.

The derived layer and ``--root`` (plan R20, R21)
------------------------------------------------
A P final's ``lr``, an S sweep point's ``compute_cap_gpu_s`` and both for an S final are null in
the frozen config: they are decided mid-grid and written once to ``configs/derived/<id>.json``
(``runner.sweep``). At the first start the child copies that file to ``derived.json`` beside
``config.yaml`` and reads the copy merged into the config (``resolve.read_run_config(...,
derived=)``); a missing file is a usage refusal (exit 2). On a restart the copy is compared with
``configs/derived/<id>.json``: a file that changed after the run started is an identity refusal
(exit 4), because the checkpoint identity hashes the frozen bytes with the derived bytes
(``identity_hash``), so a run never continues under another LR or cap. A smoke-mode run reads
the frozen layer only: its horizon is cut in memory anyway, and the derived values do not exist
before the phase it smokes (an S sweep's cap comes after the P finals).

A phase smoke's start (``--smoke-steps``) tells the preflight so, and its PF07b is vacuous
(``PreflightContext.smoke``, R-T21b): the smoke never reads a derived file, so it must not need
one.

``--root DIR`` (default the repository) is the tree that holds ``configs/`` (the run config,
its derived file and the layers) and ``results/`` (``cells.csv``, ``throughput_ref.csv``,
``gpu_log_all.csv``), so a CPU rehearsal never writes the repository's results or its
write-once ``configs/derived/``. The code tree (the preflight's PF01-PF11, the commit, the
manifest) stays the repository's; RUNCFG compares the run's copy with ``DIR``'s config. Without
``--root`` every path is the repository's, as in Phase 2. ``--root`` with ``--device cuda`` is a
usage error (exit 2): it is the CPU rehearsal's (R21, R22), and a CUDA run's PF07 and PF07b
check the repository's configs.

Exceptions become exit codes (R17): a returned ``RunOutcome`` (``diverged`` included) is 0,
``IdentityMismatch`` 4, ``torch.OutOfMemoryError`` 5, ``CheckpointCorrupt`` 6, a config that
cannot be read or an arm with no trainer 2, and a ``data.registry.IntegrityError`` while the
data loads 3 (``data_integrity: ...``; ruling M3: corrupt processed data is a refusal for a
human, not a crash to retry). Anything else propagates: Python exits 1, a crash. On every exit
after the lock (but a refused test skip, below), the child's last act is to record
``exit_code`` and ``exit_cause`` (and its final ``cuda_gpu_s`` when known) in ``status.json``;
for a crash that happens on the way out, before the exception propagates. The success record
is the same write as state ``done``, so the two can never disagree.

The run-directory checks (RUNCFG, RUNDEV)
-----------------------------------------
PF07 proves that ``configs/runs/<id>.yaml`` is the pinned file, but a restarted run reads its
*copy* in the run directory. If the committed file changed after the run started (a regenerated
config, committed with a new manifest), PF07 passes and the checkpoint identity, which hashes
the copy, matches too: the run would resume under the old bytes while its id names the new
ones. So the child adds a preflight line of its own: ``PREFLIGHT-FAIL RUNCFG`` when an existing
copy is not byte-identical to the committed config. A human decides (keep the old run under
another name, or restore the config).

``PREFLIGHT-FAIL RUNDEV`` guards the device the same way, from ``meta.json``'s ``starts``: a
start on a device other than an earlier start's (a run trains on one device from its first
step; CPU and GPU numerics differ), and on CUDA any earlier start whose preflight was skipped
(a test run directory must never become a GPU run). A ``meta.json`` that cannot be read (torn
by a crash mid-write elsewhere, edited by hand, missing ``starts`` or a start's ``device`` /
``preflight``) is a RUNDEV refusal too (``PREFLIGHT-FAIL RUNDEV meta.json unreadable: ...``,
exit 3), never a crash: a crash would be retried, and the retry would crash again.

The test-only preflight skip
----------------------------
The real preflight cannot pass in a test (it runs ``nvidia-smi``, wants AC power, a clean tree
and a recorded baseline), so the end-to-end test needs a way past it. It is an environment
variable, ``JEPA_MU_TEST_SKIP_PREFLIGHT=cpu-only-test``, which these things keep away from
production: the queue starts every child with a minimal whitelisted environment
(``runner.queue.child_env``) that never carries it; it is honoured only with ``--device cpu``
and a run directory outside ``<repo>/runs`` (where the queue keeps the real runs), and any
other use is itself a refusal (``PREFLIGHT-FAIL TESTSKIP``, exit 3) that writes nothing beyond
the lock, so no GPU run and no run in ``runs/`` can ever skip its checks; RUNDEV keeps a
skipped run directory from later becoming a CUDA run; and a skipped run says so in
``meta.json`` (``"preflight": "skipped-test-only"``), on stderr and in ``events.jsonl``. It
skips the whole preflight, the run-directory checks included, which is what lets the test train
a shrunk copy of a committed config. In-process tests inject ``main(..., preflight_fn=...)``
instead, a parameter no command line can reach.

The smoke mode (``--smoke-steps N``)
-----------------------------------
The phase smoke (``runner.smoke``, ``tools/smoke.py``) is the first GPU contact: about 50 steps
of every model shape of a phase, through this entrypoint and the *real* preflight. The test
skip above cannot serve it (it is CPU-only and skips everything), and a shrunk config file
cannot either: PF07 and RUNCFG would refuse it, rightly. So the horizon is cut in memory:

* ``--smoke-steps N`` (1 <= N <= 200) replaces, in the config that was read, only
  ``horizon.max_steps`` with N and ``checkpoint.force_epochs`` with ``(1,)`` (so a dataset with
  fewer than N steps per epoch checkpoints mid-run, where the smoke's kill lands). The run
  directory's ``config.yaml`` stays the committed bytes, so PF07 and RUNCFG hold as for any run.
* It is a usage error (exit 2, before any file is written) unless the run directory, resolved
  with its symlinks, lies under ``<repo>/runs/smoke`` (production ``<repo>/runs/smoke/{phase}-
  {commit12}/<run_id>``) or, outside ``<repo>/runs``, under a path with the consecutive
  components ``runs/smoke`` (tests: ``<tmp>/runs/smoke/...``). So a real run directory can never
  be truncated: not ``<repo>/runs/<run_id>``, not ``<repo>/runs/<run>/runs/smoke/...``, and not a
  ``runs/smoke`` entry that is a symlink to one of them. The queue never passes the flag
  (``runner.queue.child_command`` cannot produce it; a test checks every P1 row).
* ``meta.json`` records ``"smoke_steps": N`` at the first start. A restart whose
  ``--smoke-steps`` differs from the recorded value, or is absent where one was recorded (or
  the reverse), is a usage error (exit 2) before training: the checkpoint identity hashes the
  committed file, which is the same for both horizons, so this check is what keeps one run
  directory on one horizon.

``--preflight-only`` makes the same decision a start would (:func:`child_preflight`: the checks,
or the test-only skip under its conditions, or a TESTSKIP refusal), prints it and exits 0 or 3.
It takes no lock and writes nothing, not even the run directory: an empty run directory would
make the queue halt on an "orphan" (``runner.queue.reconcile``). The phase smoke runs it once
before it creates anything, so a smoke that cannot pass the preflight stops cleanly.

Known residual (accepted, controller ruling for Task 14b): a ``SIGKILL`` of the queue while the
child is still starting its interpreter, before it has taken the run lock, leaves nothing on
disk that shows the child is alive, so a restarted queue's reconcile can launch a second child.
It can never produce two trainers: the run lock lets only one of them train. If the first child
wins the lock, the second exits 3 (``PREFLIGHT-FAIL RUNLOCK``), the queue classifies that as a
refusal, writes ``blocked`` into ``status.json`` while the first child is alive and writing it
(two writers), and halts; that run's GPU time is never charged, because the ledger row for the
attempt is the second child's. Parked, not fixed; if it ever is, treat ``RUNLOCK`` as "adopt the
holder", not as a refusal.

Exit codes (R17)
----------------
``0`` finished (``stopped_by=diverged`` included: a divergence is a normal stop, never retried);
``2`` usage; ``3`` preflight refused, or the processed data failed its integrity check while
loading (``exit_cause`` ``data_integrity: ...``); ``4`` resume identity refused (config or manifest hash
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

import argparse
import contextlib
import dataclasses
import fcntl
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jepa_mu.runner.plan import RUN_ID_RE
from jepa_mu.runner.preflight import PreflightContext, preflight
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import (
    atomic_write_bytes,
    atomic_write_json,
    complete_lines,
    decode_csv_lines,
    event,
    rows_as_dicts,
    utc_now,
)

if TYPE_CHECKING:
    import torch

    from jepa_mu.runner.resolve import RunConfig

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
    """A ``beat(fields)`` callable for the training loop (06:659-661: "touches status.json every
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


# --------------------------------------------------------------------------- the entry point

RUN_CONFIG = "config.yaml"
META_FILE = "meta.json"
SUMMARY_FILE = "train_summary.json"
GPU_LOG = "gpu_log.csv"
GPU_LOG_ALL = Path("results/gpu_log_all.csv")  # every run's sidecar rows, as the re-bench writes
DEFAULT_MANIFEST = "prereg/MANIFEST-v1.sha256"  # the gate-1 freeze manifest until an amendment
SOURCE = "runner"  # the ``source`` of the events main writes
# utils.seeding's pin. Restated here because seeding imports torch, which must come after it is
# set; main checks the two are equal once torch is in.
CUBLAS_WORKSPACE_CONFIG = ":4096:8"
TEST_SKIP_ENV, TEST_SKIP_VALUE = "JEPA_MU_TEST_SKIP_PREFLIGHT", "cpu-only-test"
PREFLIGHT_PASSED, PREFLIGHT_SKIPPED = "passed", "skipped-test-only"
TESTSKIP_REFUSED = "refused-test-skip"  # a misused skip: refused, and nothing is written
TRAINABLE_ARMS = ("jepa", "sup")  # Arm R (rand) is Phase 3 (R1)
RAND_ARM = "rand"  # X2: Arm R's child is eval-only (_Child.rand_primary): it has no trainer
DERIVED_FILE = "derived.json"  # the run directory's copy of configs/derived/<id>.json (R20)
CELLS_CSV_REL = Path("results/cells.csv")  # G3's grid positions, under a --root (R21)
EXIT_CRASH = 1  # what Python exits with on an uncaught exception
EXIT_INTERRUPTED = 130  # SIGINT (Ctrl-C) on a run started by hand: 128 + 2
REFUSAL_CODES = frozenset({EXIT_USAGE, EXIT_PREFLIGHT, EXIT_IDENTITY, EXIT_CKPT})
SIDECAR_STOP_S = 30.0
# The smoke mode (module docstring).
SMOKE_STEPS_FLAG, SMOKE_STEPS_KEY, SMOKE_STEPS_MAX = "--smoke-steps", "smoke_steps", 200
SMOKE_ROOT_PARTS = ("runs", "smoke")
SMOKE_FORCE_EPOCHS = (1,)


class MetaUnreadable(ValueError):
    """``meta.json`` exists but is not a meta file this module wrote (module docstring, RUNDEV)."""


@dataclasses.dataclass(frozen=True)
class Trained:
    """What one training call returns to :func:`main`: the loop's ``RunOutcome``, the run's
    steps per epoch, and arm-specific ``train_summary.json`` fields (Arm S's)."""

    outcome: Any  # train.loop.RunOutcome (not imported here: it imports torch)
    spe: int
    summary_extra: Mapping[str, Any] = dataclasses.field(default_factory=dict)


def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def set_process_env(device: str) -> None:
    """Step 2: what must be in the environment before torch is imported (module docstring)."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""


def preflight_context(
    run_id: str, repo_root: Path, environ: Mapping[str, str] | None = None, *, smoke: bool = False
) -> PreflightContext:
    """The launch preflight's context for ``run_id``: PF02 against the queue's start commit when
    the queue launched this process (``JEPA_MU_QUEUE_COMMIT``), else ``HEAD``; PF07 against the
    phase's config manifest ``configs/runs/MANIFEST-{phase}.sha256`` (P1: ruling R19). ``smoke``
    (a ``--smoke-steps`` start) makes PF07b vacuous: the smoke reads no derived layer (R-T21b)."""
    from jepa_mu.runner.queue import QUEUE_COMMIT_ENV, git_head

    environ = os.environ if environ is None else environ
    phase = run_id.split("-", 1)[0]
    return PreflightContext(
        repo_root=Path(repo_root),
        run_id=run_id,
        expected_commit=environ.get(QUEUE_COMMIT_ENV) or git_head(repo_root),
        config_manifest=Path(f"configs/runs/MANIFEST-{phase}.sha256"),
        smoke=smoke,
    )


def smoke_path_ok(path: Path, repo_root: Path) -> bool:
    """True iff ``--smoke-steps`` may train at ``path``, a runs root or a run directory (module
    docstring). The path is resolved with its symlinks, so a run directory that links elsewhere
    is judged where it lands. Inside ``<repo>/runs`` it must lie under ``<repo>/runs/smoke``, which
    refuses ``<repo>/runs`` itself and ``<repo>/runs/<run>/runs/smoke``. Outside the repository's
    runs it must have the consecutive components ``runs/smoke`` (a test's ``<tmp>/runs/smoke/...``)."""
    p = Path(path).resolve()
    repo_runs = (Path(repo_root) / "runs").resolve()
    if p.is_relative_to(repo_runs):
        return p.is_relative_to(repo_runs / "smoke")
    parts, n = p.parts, len(SMOKE_ROOT_PARTS)
    return any(parts[i : i + n] == SMOKE_ROOT_PARTS for i in range(len(parts) - n + 1))


def smoke_config(cfg: RunConfig, steps: int) -> RunConfig:
    """The smoke mode's in-memory horizon: ``max_steps = steps``, ``force_epochs = (1,)``; every
    other field is the committed config's."""
    return dataclasses.replace(
        cfg,
        horizon=dataclasses.replace(cfg.horizon, max_steps=steps),
        checkpoint=dataclasses.replace(cfg.checkpoint, force_epochs=SMOKE_FORCE_EPOCHS),
    )


def _smoke_steps_arg(text: str) -> int:
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
    if not 1 <= n <= SMOKE_STEPS_MAX:
        raise argparse.ArgumentTypeError(f"must be 1..{SMOKE_STEPS_MAX}, got {n}")
    return n


def read_meta(run_dir: Path) -> dict | None:
    """``meta.json``, or ``None`` when there is none (no start yet); :class:`MetaUnreadable`
    when it does not parse, is not an object, or lacks ``starts`` or a start's ``device`` /
    ``preflight`` (the keys the run-directory checks read)."""
    path = Path(run_dir) / META_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as e:
        raise MetaUnreadable(f"{path}: {e}") from e
    try:
        meta = json.loads(text)
    except json.JSONDecodeError as e:
        raise MetaUnreadable(f"{path}: not valid JSON ({e})") from e
    if not isinstance(meta, dict):
        raise MetaUnreadable(f"{path}: not a JSON object")
    starts = meta.get("starts")
    if not isinstance(starts, list):
        raise MetaUnreadable(f"{path}: no 'starts' list")
    for i, s in enumerate(starts):
        if not isinstance(s, dict) or not {"device", "preflight"} <= set(s):
            raise MetaUnreadable(f"{path}: starts[{i}] lacks 'device' or 'preflight'")
    return meta


def meta_unreadable_line(e: MetaUnreadable) -> str:
    return _one_line(f"PREFLIGHT-FAIL RUNDEV meta.json unreadable: {e}")


def run_dir_checks(
    run_dir: Path, run_id: str, repo_root: Path, device: str, *, config_root: Path | None = None
) -> list[str]:
    """The child's own preflight lines about the run directory (module docstring).

    * RUNCFG: an existing run-directory copy must still be byte-identical to the committed
      config, ``configs/runs/<id>.yaml`` under ``config_root`` (``--root``; default
      ``repo_root``). No copy yet, or no committed config (PF07 reports that): no line.
    * RUNDEV: every earlier start in ``meta.json`` ran on this device, and on CUDA none of them
      had its preflight skipped. A run is trained on one device from its first step, and a run
      directory that began as a test run never becomes a GPU run. An unreadable ``meta.json``
      is a RUNDEV line of its own."""
    run_dir = Path(run_dir)
    lines = []
    copy = run_dir / RUN_CONFIG
    source = Path(config_root or repo_root) / "configs" / "runs" / f"{run_id}.yaml"
    if copy.is_file() and source.is_file() and copy.read_bytes() != source.read_bytes():
        lines.append(
            f"PREFLIGHT-FAIL RUNCFG {copy} (sha256 {sha256_file(copy)[:12]}) differs from "
            f"configs/runs/{run_id}.yaml (sha256 {sha256_file(source)[:12]}): the committed "
            "config changed after this run started; keep the old run under another name or "
            "restore the config"
        )
    try:
        meta = read_meta(run_dir)
    except MetaUnreadable as e:
        return [*lines, meta_unreadable_line(e)]
    starts = meta["starts"] if meta is not None else []
    if other := sorted({str(s["device"]) for s in starts} - {device}):
        lines.append(
            f"PREFLIGHT-FAIL RUNDEV {run_dir} was started on {', '.join(other)}; this start is "
            f"--device {device}: a run trains on one device from its first step"
        )
    if device == "cuda" and any(s["preflight"] == PREFLIGHT_SKIPPED for s in starts):
        lines.append(
            f"PREFLIGHT-FAIL RUNDEV {run_dir} has a start whose preflight was skipped (a test "
            "run); a CUDA run must be preflighted from its first start"
        )
    return lines


def child_preflight(
    run_id: str,
    run_dir: Path,
    repo_root: Path,
    device: str,
    preflight_fn: Callable[[PreflightContext], list[str]],
    environ: Mapping[str, str] | None = None,
    *,
    config_root: Path | None = None,
    smoke: bool = False,
) -> tuple[list[str], str]:
    """``(failure lines, how)``: the launch preflight plus the run-directory checks, or the
    test-only skip. ``config_root`` is ``--root`` (RUNCFG's source; the preflight itself checks
    the code tree, ``repo_root``); ``smoke`` is a ``--smoke-steps`` start (PF07b vacuous,
    R-T21b).

    ``how`` is :data:`PREFLIGHT_PASSED` or :data:`PREFLIGHT_SKIPPED` when there is no line. The
    skip (module docstring) is honoured only as exactly ``TEST_SKIP_VALUE``, on ``--device
    cpu``, for a run directory outside ``<repo>/runs``. Any other use of the variable is itself
    a refusal (``how`` :data:`TESTSKIP_REFUSED`), so it can never quietly skip a GPU run or
    leave a skipped run where the queue keeps real ones."""
    environ = os.environ if environ is None else environ
    skip = environ.get(TEST_SKIP_ENV)
    if skip is not None:
        runs = (Path(repo_root) / "runs").resolve()
        in_runs = Path(run_dir).resolve().is_relative_to(runs)
        if skip == TEST_SKIP_VALUE and device == "cpu" and not in_runs:
            return [], PREFLIGHT_SKIPPED
        line = (
            f"PREFLIGHT-FAIL TESTSKIP {TEST_SKIP_ENV}={skip!r} is set; the test-only skip is "
            f"honoured only as {TEST_SKIP_VALUE!r} with --device cpu and a run directory "
            f"outside {runs}"
        )
        return [line], TESTSKIP_REFUSED
    lines = [
        *preflight_fn(preflight_context(run_id, repo_root, environ, smoke=smoke)),
        *run_dir_checks(run_dir, run_id, repo_root, device, config_root=config_root),
    ]
    return lines, PREFLIGHT_PASSED


def record_exit(run_dir: Path, run_id: str, code: int, cause: str, **fields: Any) -> dict:
    """The child's last act (R17): ``exit_code`` and ``exit_cause`` (plus ``fields``, e.g. the
    final state and ``cuda_gpu_s``) merged into ``status.json`` in one write.

    A run started by hand that ends before its start status (a refused preflight) has no
    ``status.json``. It gets one here, ``blocked`` for a refusal and ``interrupted`` otherwise,
    because a run directory with no status makes the queue halt on an "orphan"."""
    if read_status(run_dir) is None:
        if code in REFUSAL_CODES:
            first = {F_STATE: "blocked", F_BLOCKED_REASON: cause}
        else:
            first = {F_STATE: "interrupted"}
        fields = {F_RUN_ID: run_id, **first, **fields}
    return write_status(run_dir, exit_code=code, exit_cause=cause, **fields)


class _Beats:
    """The heartbeat handed to the loop: :func:`beat_writer`, plus a memory of the last values
    the loop sent, so an attempt that ends in a refusal or an OOM can still record its
    ``cuda_gpu_s`` (the writer may have rate-limited that beat away). It is only the last value
    the loop *forwarded*: the loop meters at epoch boundaries and throttles its own beats, so it
    can lag the attempt's metered seconds by up to one epoch's plus one heartbeat interval's
    (the cap clock only; the budget charges the queue's wall time)."""

    def __init__(self, writer: Callable[[Mapping[str, Any]], None]) -> None:
        self.writer = writer
        self.last: dict[str, Any] = {}

    def __call__(self, fields: Mapping[str, Any]) -> None:
        self.last.update(fields)
        self.writer(fields)


@contextlib.contextmanager
def gpu_sidecar(
    run_dir: Path,
    run_id: str,
    device: torch.device,
    *,
    repo_root: Path,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> Iterator[subprocess.Popen | None]:
    """Step 6: ``monitor.gpu_log`` beside a CUDA run, nothing on the CPU. It stays in the
    child's process group (no new session), so a hang kill of the group takes it too; it also
    exits by itself when its parent changes. Stopped with SIGTERM (then SIGKILL after
    :data:`SIDECAR_STOP_S`) when training ends, however it ends."""
    if device.type != "cuda":
        yield None
        return
    all_log = Path(repo_root) / GPU_LOG_ALL
    all_log.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-I", "-m", "jepa_mu.monitor.gpu_log", "--run-dir", str(run_dir),
            "--run-id", run_id, "--all-log", str(all_log)]  # fmt: skip
    proc = popen(argv, stdin=subprocess.DEVNULL)
    try:
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=SIDECAR_STOP_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def thermal_summary(run_dir: Path) -> dict:
    """``monitor.gpu_log.summarize`` over the run's ``gpu_log.csv`` (empty when there is none)."""
    from jepa_mu.monitor.gpu_log import summarize

    path = Path(run_dir) / GPU_LOG
    rows = rows_as_dicts(decode_csv_lines(path.read_bytes()), path) if path.exists() else []
    return summarize(rows)


def attempt_gpu_s(run_dir: Path, outcome: Any) -> float | None:
    """This attempt's metered seconds: the run's cumulative ``outcome.gpu_s`` minus what the
    checkpoint it resumed from had counted (the loop's ``resume`` event; one per process, and
    ``events.jsonl`` is never rewound, so the last one is this attempt's). ``None`` if a resumed
    run has no ``resume`` event, which leaves the last beat's value in ``status.json``.

    The event's ``gpu_s`` went through ``canonical_json``, i.e. 12 significant digits, so the
    outcome's is rounded the same way before the subtraction: a replayed stop, which trained
    nothing, is then exactly 0.0 rather than a 1e-12 residue of the rounding."""
    from jepa_mu.train.loop import EVENTS
    from jepa_mu.train.loop import SOURCE as TRAINER

    if not outcome.resumed:
        return float(outcome.gpu_s)
    path = Path(run_dir) / EVENTS
    rows = [json.loads(ln) for ln in complete_lines(path.read_bytes())] if path.exists() else []
    resumes = [r for r in rows if r.get("kind") == "resume" and r.get("source") == TRAINER]
    if not resumes:
        return None
    as_logged = float(json.loads(canonical_json(float(outcome.gpu_s))))
    return max(0.0, as_logged - float(resumes[-1]["gpu_s"]))


def write_meta(
    run_dir: Path,
    *,
    run_id: str,
    config_path: Path,
    device: torch.device,
    code_commit: str,
    preflight_how: str,
    fresh: bool,
    repo_root: Path,
    nvidia: Callable[[Sequence[str]], dict[str, str]] | None = None,
    smoke_steps: int | None = None,
    derived: Path | None = None,
) -> dict:
    """``meta.json`` (06 §4, digest 06 §1.5): the run's provenance at this process start.

    ``config_hash`` is the run's identity, ``resolve.identity_hash(config_path, derived)``: the
    frozen file's hash, combined with the derived file's bytes when the run has one (C G-11),
    so it is the checkpoint identity's value; without a derived file it is ``config_hash``.

    The GPU name and driver come from ``nvidia-smi`` (NVML, no CUDA context) on a CUDA run only;
    on the CPU they are ``null``, and so they are in the fingerprint's fields, which then
    describe the CPU environment (it never matches a GPU baseline, by design). The kernel, host
    and boot id are context outside the fingerprint (06 §1.3). The top level describes this
    start; ``starts`` keeps one compact record per process start, because a resumed run may
    run under a later commit (02 §8.2: only ``code_commit`` may change on resume). A smoke-mode
    run also carries ``smoke_steps`` (the caller has checked it against an earlier start's);
    any other run has no such key. An unreadable earlier file raises :class:`MetaUnreadable`."""
    from jepa_mu.runner.env import GPU_FIELDS, env_fingerprint, fingerprint_fields, nvidia_query
    from jepa_mu.runner.preflight import newest_prereg_tag, verify_manifest_arg
    from jepa_mu.runner.resolve import identity_hash

    run_dir, repo_root = Path(run_dir), Path(repo_root)
    if device.type == "cuda":
        gpu = (nvidia or nvidia_query)(GPU_FIELDS)
    else:
        gpu = dict.fromkeys(GPU_FIELDS)
    fields = fingerprint_fields(repo_root, nvidia=lambda _fields: gpu)
    manifest = verify_manifest_arg(repo_root) or DEFAULT_MANIFEST
    start = {
        "start_utc": utc_now(),
        "attempt": (read_status(run_dir) or {}).get(F_ATTEMPTS),
        "pid": os.getpid(),
        "boot_id": current_boot_id(),
        "kernel": platform.release(),
        "code_commit": code_commit,
        "env_fingerprint": env_fingerprint(fields),
        "device": device.type,
        "fresh": bool(fresh),
        "preflight": preflight_how,
    }
    path = run_dir / META_FILE
    earlier = (read_meta(run_dir) or {"starts": []})["starts"]
    meta = {
        "run_id": run_id,
        **start,
        "config_hash": identity_hash(config_path, derived),
        "env_fields": fields,
        "gpu": gpu["name"],
        "driver": gpu["driver_version"],
        "tag": newest_prereg_tag(repo_root),
        "manifest": manifest,
        "manifest_sha256": sha256_file(repo_root / manifest),
        "hostname": platform.node(),
        "starts": [*earlier, start],
    }
    if smoke_steps is not None:
        meta[SMOKE_STEPS_KEY] = smoke_steps
    atomic_write_json(path, meta)
    return meta


def config_root(root: Path | str | None) -> Path:
    """``--root`` (R21): the tree whose ``configs/`` and ``results/`` the child reads; default
    the repository root, and a relative one is relative to it (never the working directory)."""
    from jepa_mu.runner.resolve import REPO_ROOT, repo_path

    return REPO_ROOT if root is None else repo_path(root)


def runs_gpu_stage(cfg: RunConfig, smoke_steps: int | None) -> bool:
    """True iff this child runs the GPU evaluation stage before ``done`` (X1; module docstring):
    the grid kinds (``resolve.GRID_KINDS``: sweep, final, anchor, rand) outside the smoke mode.
    P1's kinds (timing, smoke, shape, s_pilot) produce no endpoints, and a ``--smoke-steps`` run
    is checked by the smoke's own probe child."""
    from jepa_mu.runner.resolve import GRID_KINDS

    return cfg.run.kind in GRID_KINDS and smoke_steps is None


def _in_run_dir(path: Any, run_dir: Path) -> Any:
    """A weights path as the summary keeps it: relative (its name) when it is in the run
    directory, which may be moved; any other value as it is (None included)."""
    if path is not None and Path(path).parent == run_dir:
        return Path(path).name
    return path


def train_arm(
    cfg: RunConfig,
    run_dir: Path,
    *,
    config_path: Path,
    data_root: Path,
    device: torch.device,
    beat: Callable[[Mapping[str, Any]], None],
    code_commit: str,
    fresh: bool,
    derived: Path | None = None,
    throughput_ref: float | None = None,
) -> Trained:
    """Step 7: build the config's arm (``fresh`` iff the run has no checkpoint) and train it.
    Arm S is imported only when it runs (``train.supervised``). The checkpoint identity's
    ``config_hash`` is ``identity_hash(config_path, derived)`` (C G-11): a checkpoint written
    under one derived value refuses to resume under another. ``throughput_ref`` is
    ``runner.throughput.ref_for``'s (None but for a grid kind on CUDA)."""
    from jepa_mu.runner.resolve import identity_hash
    from jepa_mu.train.data import load_train_data
    from jepa_mu.train.loop import make_identity, run_training

    data = load_train_data(cfg.run.pool_slug, cfg.run.dataset, data_root)
    if cfg.arm.name == "jepa":
        from jepa_mu.train.jepa import JepaArm

        arm = JepaArm(cfg, data, device=device, fresh=fresh)
    elif cfg.arm.name == "sup":
        from jepa_mu.train.supervised import SupArm

        arm = SupArm(cfg, data, device=device, fresh=fresh)
    else:
        raise ValueError(f"arm {cfg.arm.name!r} has no trainer (main refuses it, exit 2)")
    # Arm P's hash of its fixed validation masks; None for Arm S, which validates unmasked.
    identity = make_identity(
        cfg, config_path, val_masks_sha256=arm.val_masks_sha256, code_commit=code_commit
    )
    identity = dataclasses.replace(identity, config_hash=identity_hash(config_path, derived))
    outcome = run_training(cfg, run_dir, arm, data, device=device, identity=identity, beat=beat,
                           throughput_ref=throughput_ref)  # fmt: skip
    extra: dict[str, Any] = {}
    if cfg.arm.name == "sup":
        from jepa_mu.train.supervised import sup_summary_fields

        extra = dict(sup_summary_fields(outcome, cfg))
    return Trained(outcome=outcome, spe=data.spe, summary_extra=extra)


class _Child:
    """Steps 3-8 of one process's share of a run, after the lock and the environment."""

    def __init__(
        self,
        args: argparse.Namespace,
        run_dir: Path,
        *,
        preflight_fn: Callable[[PreflightContext], list[str]],
        train_fn: Callable[..., Trained],
    ) -> None:
        self.args, self.run_id, self.run_dir = args, args.run_id, run_dir
        self.smoke_steps: int | None = getattr(args, "smoke_steps", None)
        self.preflight_fn, self.train_fn = preflight_fn, train_fn
        self.beats: _Beats | None = None
        self.root_given = getattr(args, "root", None) is not None  # --root (R21)
        self.root = config_root(getattr(args, "root", None))
        self.data_root: Path | None = None  # set by train(), read by the GPU stage

    def gpu_fields(self) -> dict[str, Any]:
        """The attempt's last known ``cuda_gpu_s`` (empty when the loop never beat one)."""
        if self.beats is None or F_CUDA_GPU_S not in self.beats.last:
            return {}
        return {F_CUDA_GPU_S: self.beats.last[F_CUDA_GPU_S]}

    def run(self) -> tuple[int, str, dict[str, Any] | None]:
        """``(exit code, exit cause, final status fields)``; fields ``None``: record nothing (a
        misused test skip). A crash raises."""
        from jepa_mu.runner.resolve import REPO_ROOT

        run_id, run_dir = self.run_id, self.run_dir
        lines, how = child_preflight(run_id, run_dir, REPO_ROOT, self.args.device,
                                     self.preflight_fn, config_root=self.root,
                                     smoke=self.smoke_steps is not None)  # fmt: skip
        if how == TESTSKIP_REFUSED:
            for line in lines:
                print(line, flush=True)
            return EXIT_PREFLIGHT, lines[0], None
        if lines:
            for line in lines:
                print(line, flush=True)
            event(run_dir, "preflight_fail", SOURCE, lines=lines)
            return EXIT_PREFLIGHT, " | ".join(lines), {}
        write_status(run_dir, run_id=run_id, state="running", **child_identity())
        if how == PREFLIGHT_SKIPPED:
            print(f"runner.run: WARNING preflight skipped ({TEST_SKIP_ENV}; CPU test only)",
                  file=sys.stderr, flush=True)  # fmt: skip
            event(run_dir, "note", SOURCE, what="preflight skipped (test only)", env=TEST_SKIP_ENV)
        return self.train(REPO_ROOT, how)

    def config(self) -> tuple[RunConfig, Path, Path | None]:
        """Step 5a: ``(config, its run-directory copy, the derived copy or None)``.

        The committed config ``<root>/configs/runs/<id>.yaml`` is copied into the run directory
        at the first start (RUNCFG has checked an existing copy), and the copy is what the run
        trains on. A run whose kind and arm take a derived layer (``resolve.required_derived``)
        also copies ``<root>/configs/derived/<id>.json`` to ``derived.json`` at its first start;
        a restart compares the two files' bytes and refuses a difference (``IdentityMismatch``:
        a changed derived value is a different run, C G-11), and a missing source is a
        ``ConfigError`` (usage). The smoke mode reads the frozen layer only (its horizon is cut
        in memory; the file keeps the committed bytes), so it copies no derived file."""
        from jepa_mu.runner.resolve import ConfigError, read_run_config, required_derived
        from jepa_mu.train.checkpoint import IdentityMismatch

        copy = self.run_dir / RUN_CONFIG
        if not copy.exists():
            source = self.root / "configs" / "runs" / f"{self.run_id}.yaml"
            atomic_write_bytes(copy, source.read_bytes())
        # Without --root, exactly Phase 2's call: the defaults read plan.CELLS_CSV at call time.
        kw: dict[str, Any] = {}
        if self.root_given:
            kw = {"root": self.root / "configs", "cells_csv": self.root / CELLS_CSV_REL}
        cfg = read_run_config(copy, **kw)
        if self.smoke_steps is not None:
            return smoke_config(cfg, self.smoke_steps), copy, None
        if not required_derived(cfg):
            return cfg, copy, None
        source = self.root / "configs" / "derived" / f"{self.run_id}.json"
        derived = self.run_dir / DERIVED_FILE
        if not source.is_file():
            raise ConfigError(f"no derived file {source} (runner.sweep writes it before this run)")
        if not derived.exists():
            atomic_write_bytes(derived, source.read_bytes())
        elif derived.read_bytes() != source.read_bytes():
            raise IdentityMismatch(
                f"the derived file {source} differs from {derived}, which this run started "
                f"with: a changed derived value is a different run (C G-11)"
            )
        return read_run_config(copy, derived=derived, **kw), copy, derived

    def smoke_mismatch(self) -> str | None:
        """Step 5b: a restart must keep the first start's ``--smoke-steps`` (or its absence);
        the usage cause when it does not. :class:`MetaUnreadable` propagates."""
        meta = read_meta(self.run_dir)
        if meta is None:
            return None  # the first start: write_meta records it
        recorded = meta.get(SMOKE_STEPS_KEY)
        if recorded == self.smoke_steps:
            return None

        def say(n: int | None) -> str:
            return f"{SMOKE_STEPS_FLAG} {n}" if n is not None else f"no {SMOKE_STEPS_FLAG}"

        return (
            f"usage: this start has {say(self.smoke_steps)}, but {self.run_dir} was started "
            f"with {say(recorded)}: a run directory keeps one horizon"
        )

    def train(self, repo_root: Path, how: str) -> tuple[int, str, dict[str, Any]]:
        import torch

        from jepa_mu.data.registry import DEFAULT_DATA_ROOT, IntegrityError
        from jepa_mu.runner import throughput
        from jepa_mu.runner.queue import git_head
        from jepa_mu.runner.resolve import ConfigError, repo_path
        from jepa_mu.train.checkpoint import CheckpointCorrupt, IdentityMismatch
        from jepa_mu.train.loop import has_checkpoint
        from jepa_mu.utils.seeding import CUBLAS_WORKSPACE_CONFIG as PINNED

        if PINNED != CUBLAS_WORKSPACE_CONFIG or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != PINNED:
            raise RuntimeError(f"CUBLAS_WORKSPACE_CONFIG must be {PINNED!r} before torch loads")
        run_id, run_dir, args = self.run_id, self.run_dir, self.args
        try:
            cfg, config_path, derived = self.config()
        except IdentityMismatch as e:
            return EXIT_IDENTITY, _one_line(f"identity: {e}"), {}
        except (ConfigError, OSError) as e:
            return EXIT_USAGE, _one_line(f"usage: config: {e}"), {}
        if cfg.run.run_id != run_id:
            return EXIT_USAGE, f"usage: {config_path} is run {cfg.run.run_id}, not {run_id}", {}
        rand = cfg.arm.name == RAND_ARM  # X2: eval-only, no trainer
        if not rand and cfg.arm.name not in TRAINABLE_ARMS:
            return EXIT_USAGE, f"usage: arm {cfg.arm.name!r} has no trainer in Phase 2 (R1)", {}
        device = torch.device(args.device)
        try:  # None for P1, Arm R and the CPU, without reading the table
            ref = throughput.ref_for(cfg, device_type=device.type,
                                     table=self.root / throughput.THROUGHPUT_REF_REL)  # fmt: skip
        except (ConfigError, OSError) as e:
            return EXIT_USAGE, _one_line(f"usage: throughput_ref: {e}"), {}
        fresh = not has_checkpoint(run_dir)
        commit = git_head(repo_root)
        try:
            if mismatch := self.smoke_mismatch():
                return EXIT_USAGE, mismatch, {}
            write_meta(run_dir, run_id=run_id, config_path=config_path, device=device,
                       code_commit=commit, preflight_how=how, fresh=fresh,
                       repo_root=repo_root, smoke_steps=self.smoke_steps,
                       derived=derived)  # fmt: skip
        except MetaUnreadable as e:  # the test skip skipped run_dir_checks, which reports it
            line = meta_unreadable_line(e)
            print(line, flush=True)
            event(run_dir, "preflight_fail", SOURCE, lines=[line])
            return EXIT_PREFLIGHT, line, {}
        self.beats = _Beats(beat_writer(run_dir, cfg.heartbeat_s))
        data_root = repo_path(args.data_root) if args.data_root else DEFAULT_DATA_ROOT
        self.data_root = data_root
        # The sidecar logs the GPU until the GPU stage has ended, not only training (X1).
        with gpu_sidecar(run_dir, run_id, device, repo_root=self.root):
            try:
                if rand:
                    trained = self.rand_primary(cfg, device)
                else:
                    trained = self.train_fn(
                        cfg,
                        run_dir,
                        config_path=config_path,
                        data_root=data_root,
                        device=device,
                        beat=self.beats,
                        code_commit=commit,
                        fresh=fresh,
                        derived=derived,
                        throughput_ref=ref,
                    )
            except IdentityMismatch as e:
                return EXIT_IDENTITY, _one_line(f"identity: {e}"), self.gpu_fields()
            except CheckpointCorrupt as e:
                return EXIT_CKPT, _one_line(f"ckpt_corrupt: {e}"), self.gpu_fields()
            except IntegrityError as e:  # ruling M3: a refusal, not a crash to retry
                return EXIT_PREFLIGHT, _one_line(f"data_integrity: {e}"), self.gpu_fields()
            except torch.OutOfMemoryError as e:
                event(run_dir, "oom", SOURCE, detail=_one_line(str(e)))
                return EXIT_OOM, _one_line(f"oom: {e}"), self.gpu_fields()
            return self.finish(cfg, device, trained)

    def rand_primary(self, cfg: RunConfig, device: torch.device) -> Trained:
        """Arm R's "training" (X2): ``eval.stage.build_rand_primary`` writes ``primary.pt`` by
        the ``init_seed`` rule, and the outcome is 0 epochs, 0 steps, 0 GPU-seconds, no stop, no
        peak (R-T17b: Arm R has no training window) and Task 12's four fields None. Only the
        attempt that writes ``primary.pt`` builds it, so the ``rand_init_equal`` note is emitted
        once (Minor 8): a restart finds the file (``write_weights`` is atomic) and keeps it. The
        process flags are applied first, as every arm does: the stage's encoders need TF32 off.
        ``spe`` is the data's (``train // BATCH``, the manifest's count), though nothing trains."""
        from jepa_mu.data import registry
        from jepa_mu.eval.stage import build_rand_primary
        from jepa_mu.train.data import BATCH
        from jepa_mu.train.loop import PRIMARY_PT, RunOutcome
        from jepa_mu.utils.seeding import apply_process_flags

        apply_process_flags()
        run_dir, data_root = self.run_dir, self.data_root
        primary = run_dir / PRIMARY_PT
        if not primary.is_file():
            primary = build_rand_primary(cfg, run_dir, device=device, data_root=data_root)
        manifest = registry.read_manifest(cfg.run.dataset, data_root)
        if manifest is None:
            raise FileNotFoundError(f"{cfg.run.dataset}: no manifest under {data_root}")
        outcome = RunOutcome(stopped_by=None, epochs_trained=0, steps=0, best_epoch=None,
                             gpu_s=0.0, peak_vram_bytes=None, primary_path=primary,
                             resumed=False)  # fmt: skip
        return Trained(outcome, int(manifest["split_counts"]["train"]) // BATCH)

    def finish(
        self, cfg: RunConfig, device: torch.device, trained: Trained
    ) -> tuple[int, str, dict[str, Any]]:
        """Step 8: ``train_summary.json``, ``meta.json``'s ``end_utc``, status ``evaluating``,
        then the GPU stage for a grid run (:func:`runs_gpu_stage`); ``done`` is written with the
        exit record (:func:`record_exit`), in one write.

        A grid run's summary is written once: a restart that finds it (the loop replayed the
        stop) leaves its bytes as they are, since the queue's S-cap derivation hashes it; a P1
        summary is rewritten, as in Phase 2. ``cuda_gpu_s`` is the trainer's clock (R5): the
        stage's own time is ``eval/gpu_stage.json``'s ``wall_s``. The cooldown request reads the
        GPU log after the stage (Arm R's included, whose summary has no thermal block)."""
        out, run_dir = trained.outcome, self.run_dir
        rand = cfg.arm.name == RAND_ARM
        thermal = thermal_summary(run_dir) if device.type == "cuda" and not rand else None
        end_utc = utc_now()
        evaluates = runs_gpu_stage(cfg, self.smoke_steps)
        if not (evaluates and (run_dir / SUMMARY_FILE).is_file()):
            summary = {
                **dataclasses.asdict(out),
                "primary_path": _in_run_dir(out.primary_path, run_dir),
                "hfix_path": _in_run_dir(out.hfix_path, run_dir),
                "run_id": self.run_id,
                "kind": cfg.run.kind,
                "spe": trained.spe,
                "device": device.type,
                "end_utc": end_utc,
                "thermal": thermal,
                **trained.summary_extra,
            }
            atomic_write_json(run_dir / SUMMARY_FILE, summary)
        meta = read_meta(run_dir)  # MetaUnreadable: a crash, and the restart refuses (RUNDEV)
        if meta is None:
            raise MetaUnreadable(f"{run_dir / META_FILE}: missing at finish (this start wrote it)")
        atomic_write_json(run_dir / META_FILE, {**meta, "end_utc": end_utc})
        write_status(run_dir, state="evaluating")
        gpu_s = attempt_gpu_s(run_dir, out)
        gpu = {F_CUDA_GPU_S: gpu_s} if gpu_s is not None else self.gpu_fields()
        if evaluates and (failed := self.gpu_stage(cfg, device)) is not None:
            return (*failed, gpu)
        # Minor 6: the cooldown reads the GPU log as it stands after the stage, so a hot stage
        # (the attentive fits) counts; the summary keeps the training window's block.
        cool = thermal_summary(run_dir) if evaluates and device.type == "cuda" else thermal
        fields: dict[str, Any] = {F_STATE: "done", **gpu}
        if cool is not None and cool["cooldown_requested"]:
            fields[F_COOLDOWN] = True
            event(run_dir, "cooldown_requested", SOURCE, **cool)
        cause = "eval-only (Arm R, X2)" if rand else f"stopped_by={out.stopped_by}"
        return EXIT_OK, f"finished: {cause}", fields

    def gpu_stage(self, cfg: RunConfig, device: torch.device) -> tuple[int, str] | None:
        """``eval.stage.gpu_stage`` with the attempt's heartbeat (X1); None when it finished, else
        ``(exit code, cause)``: an OOM is 5 (the queue resumes it, and the stage skips every
        complete cache), a data integrity failure 3, and the stage's refusals 3 (``eval_refused``:
        G-A5's ``DeterminismFailure``, ``StageRefused``), which block the row."""
        import torch

        from jepa_mu.data.registry import IntegrityError
        from jepa_mu.eval import stage

        try:
            stage.gpu_stage(self.run_dir, cfg, device=device, beat=self.beats,
                            data_root=self.data_root)  # fmt: skip
        except torch.OutOfMemoryError as e:
            event(self.run_dir, "oom", SOURCE, detail=_one_line(str(e)), where="gpu_stage")
            return EXIT_OOM, _one_line(f"oom: {e}")
        except IntegrityError as e:
            return EXIT_PREFLIGHT, _one_line(f"data_integrity: {e}")
        except (stage.DeterminismFailure, stage.StageRefused) as e:
            return EXIT_PREFLIGHT, _one_line(f"eval_refused: {e}")
        return None


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -I -m jepa_mu.runner.run",
        description="Run one training run: lock, preflight, train, record (exit codes: R17).",
    )
    ap.add_argument("run_id", help="a run id (05 §2.3), e.g. p1-forda-b1-jepa-s0")
    ap.add_argument("--preflight-only", action="store_true",
                    help="run the preflight, print its lines, exit 0 or 3; writes nothing")  # fmt: skip
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--data-root", type=Path, default=None,
                    help="processed data (default <repo>/data); relative = to the repo root")  # fmt: skip
    ap.add_argument("--runs-root", type=Path, default=None,
                    help="run directories (default <repo>/runs); relative = to the repo root")  # fmt: skip
    ap.add_argument(SMOKE_STEPS_FLAG, type=_smoke_steps_arg, default=None, metavar="N",
                    help=f"phase smoke only (tools/smoke.py): stop after N (1..{SMOKE_STEPS_MAX}) "
                         "steps, checkpoint at epoch 1; needs a runs root under runs/smoke")  # fmt: skip
    ap.add_argument("--root", type=Path, default=None, metavar="DIR",
                    help="read configs/ and results/ under DIR (default the repo root; R21); "
                         "relative = to the repo root")  # fmt: skip
    return ap


def main(
    argv: Sequence[str] | None = None,
    *,
    preflight_fn: Callable[[PreflightContext], list[str]] = preflight,
    train_fn: Callable[..., Trained] | None = None,
) -> int:
    """The training child: lock, environment, preflight, train, record (module docstring).

    ``preflight_fn`` and ``train_fn`` are test seams that no command line reaches; production
    uses ``runner.preflight.preflight`` and :func:`train_arm`. A usage error from the command
    line exits 2 through argparse, before any file is touched."""
    from jepa_mu.runner.resolve import REPO_ROOT, repo_path

    ap = _parser()
    args = ap.parse_args(argv)
    if not RUN_ID_RE.fullmatch(args.run_id):
        ap.error(f"{args.run_id!r} is not a run id (05 §2.3)")
    runs_root = repo_path(args.runs_root if args.runs_root is not None else "runs")
    run_dir = runs_root / args.run_id
    if args.root is not None and args.device == "cuda":  # Minor 4: --root is the CPU rehearsal's
        ap.error(f"--root {args.root} with --device cuda: --root is the CPU rehearsal's (R21, "
                 "R22); a CUDA run reads the repository's configs/ and results/, which its "
                 "preflight (PF07, PF07b) checks")  # fmt: skip
    if args.smoke_steps is not None and not smoke_path_ok(run_dir, REPO_ROOT):
        ap.error(f"{SMOKE_STEPS_FLAG} needs a run directory under {'/'.join(SMOKE_ROOT_PARTS)} "
                 f"(inside {REPO_ROOT / 'runs'}: under {REPO_ROOT / 'runs' / 'smoke'}), got "
                 f"{run_dir} (resolved: {run_dir.resolve()})")  # fmt: skip
    if args.preflight_only:
        lines, how = child_preflight(args.run_id, run_dir, REPO_ROOT, args.device, preflight_fn,
                                     config_root=config_root(args.root),
                                     smoke=args.smoke_steps is not None)  # fmt: skip
        for line in lines:
            print(line, flush=True)
        if how == PREFLIGHT_SKIPPED:
            print(f"runner.run: WARNING preflight skipped ({TEST_SKIP_ENV}; CPU test only)",
                  file=sys.stderr, flush=True)  # fmt: skip
        return EXIT_PREFLIGHT if lines else EXIT_OK
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        acquire_run_lock(run_dir)  # never closed: the kernel drops the lock when this process ends
    except RunLocked as e:
        print(f"PREFLIGHT-FAIL RUNLOCK {e}", flush=True)
        return EXIT_PREFLIGHT  # the holder is the run's writer: write nothing
    set_process_env(args.device)
    child = _Child(args, run_dir, preflight_fn=preflight_fn, train_fn=train_fn or train_arm)
    try:
        code, cause, fields = child.run()
    except KeyboardInterrupt:
        code, cause, fields = EXIT_INTERRUPTED, "interrupted by SIGINT", child.gpu_fields()
    except BaseException as e:
        try:
            record_exit(run_dir, args.run_id, EXIT_CRASH,
                        _one_line(f"crash: {type(e).__name__}: {e}"), **child.gpu_fields())  # fmt: skip
        except (OSError, ValueError) as record_error:  # StatusError is a ValueError
            # The crash itself is what must surface; the failed record is only reported.
            print(f"runner.run: could not record the crash in {STATUS_FILE}: {record_error!r}",
                  file=sys.stderr, flush=True)  # fmt: skip
        raise
    if fields is not None:
        record_exit(run_dir, args.run_id, code, cause, **fields)
    return code


if __name__ == "__main__":
    # Run the canonical module, not this ``__main__`` copy: the queue and the trainer import
    # ``jepa_mu.runner.run`` by name, and two copies would hold two sets of classes.
    from jepa_mu.runner.run import main as _main

    raise SystemExit(_main())
