"""``runner.smoke``: the phase smoke test, a phase's first GPU contact (06:734-740; digest 06 §2.2;
plan Task 15b; rulings R1, R12, R15, R17).

What it is for
--------------
"A phase may not start until its smoke test passed on the exact commit that will run it"
(06:739-740). Before days of unattended training, every model *shape* the phase will train runs
for a few dozen steps through exactly the path the real runs take, so that a crash, a NaN, an
out-of-memory or a broken resume shows up in minutes, not at hour 30. A shape is
``(pool_slug, backbone, arm)``: the data's tokenizer and mask spec, the model family and the
training arm fix the code path and the memory footprint; seeds, LRs and horizons do not.

Before anything is created
--------------------------
The smoke first runs ``runner.run <first base run> ... --preflight-only`` once, with the shape
children's argv and environment. It writes nothing. If it refuses (PF11 before
``results/env_baseline.json`` is recorded, a dirty tree, a busy GPU), its lines are printed and
:class:`SmokePreflightRefused` is raised (``tools/smoke.py`` exits 3): no run directory, no
result file. So "PF11 refuses, record the baseline, run again" needs no clean-up in between. Only
the entrypoint's own refusal exit (``run.EXIT_PREFLIGHT``) counts as a refusal; any other exit,
or a timeout, raises :class:`SmokePreflightCrashed` (``tools/smoke.py`` exits 4), the child's
output is printed, and no baseline advice is given: the traceback is the lead.

What one shape goes through
---------------------------
1. **Child 1**: the shape's base run, launched like a queue child (``runner.queue.child_command``
   plus ``--smoke-steps N``, ``runner.queue.child_env``, its own session, output appended to the
   run's ``child.log``). It goes through ``runner.run``'s lock, the *real* preflight PF01-PF11
   and RUNCFG (the config file is the committed one; ``--smoke-steps`` cuts the horizon in
   memory only, see ``runner.run``), and trains. The smoke polls (every 50 ms) until
   ``ckpt/last.pt`` exists or the child exits, then ``SIGKILL``\\ s its process group and waits
   until the group has no live member (at most :data:`GROUP_GRACE_S`; a group still alive then
   fails the shape, and child 2 is not launched). On CUDA a dying process can still hold its
   context for a moment, and child 2's preflight would see the GPU busy (PF10).
2. **Child 2**: the same command, run to completion. It must resume: an ``events.jsonl``
   ``resume`` event with ``loaded_from``. That holds whether child 1 died mid-training (a dataset
   with fewer than N steps per epoch checkpoints at epoch 1, ``force_epochs (1,)``) or had already
   reached its stopping checkpoint (a restart from it replays only the stop). So every shape
   exercises a kill and a resume, deterministically: the kill is keyed on a file, not a timer.
3. **Checks**: child 2 exits 0 with status ``done``, it resumed, every ``train_loss`` and
   ``val_metric`` in ``train_log.csv`` is finite (a sweep base run, every P2-P5 shape's,
   validates only at its stop: its earlier ``val_metric`` are empty, C G-8) and the run stopped
   at its horizon; on CUDA the
   run-wide ``train_summary.peak_vram_bytes`` is within the envelope (below).
4. **Feature cache + 1 probe fit** (06:737; A §1 item 19), in the probe child (below), from the
   run's ``primary.pt``, on the evaluation code the grid runs for the shape's arm, on
   :data:`PROBE_ROWS` train rows. An Arm P shape: ONE ``eval.features.encode_tokens`` pass (the
   pooled features and the token sets of one forward), ONE epoch of the attentive head
   (``eval.attentive.attentive_head`` through ``eval.linear_probe.fit_heads``, on the run's
   device) on those tokens and ONE pass of ``eval.retrieval_audit.audit_views`` over the
   medprobe rows; an Arm S shape, for which the grid runs neither the attentive probe nor the
   audit (Minor 1), ONE ``encode_pooled`` pass. Then, for both, ONE linear probe fit
   (``eval.linear_probe.fit``, on the CPU, LR ``PROBE_LRS[1]``, probe seed 0) on the pooled rows,
   scored on the val split's pooled features (``encode_pooled``). It checks that the code runs
   and stays finite on the run's weights; it is not the stage's memory footprint, which extracts
   whole splits. Only finiteness and seconds are kept: no benefit numbers, and the probe never
   reads the test split (R15; ``train.data.load_train_data`` loads train and val only).
5. **The evaluation load** (grid kinds only; rulings R-T21a): the GPU stage's evaluation load is
   one call with no heartbeat inside it, so the probe child times it with
   ``eval.stage.time_eval_split_load`` (the stage's module keeps the only test-split read, R15),
   once per ``(pool_slug, dataset)``, and the shape records ``eval_load_s``. Above
   :func:`eval_load_limit_s` (R-T21c: 0.8 x (``runner.queue.HANG_S`` - the run's
   ``heartbeat_s``), 192 s at the base layer's 60 s) the shape fails: the beat writer drops beats
   closer than ``heartbeat_s``, so the status may already be that old when the load starts, and
   the queue would kill the real run as hung mid-stage. A P1 shape records null (P1 reads no
   test split).

Why this process never imports torch, and the probes run in one child
---------------------------------------------------------------------
Each child's preflight checks that the GPU is idle (PF10: ``nvidia-smi --query-compute-apps``
lists nothing). A process with a CUDA context appears in that list, and on this laptop even a
CPU optimizer step creates one while a GPU is visible (tests/conftest.py). Importing torch
imports ``torch.cuda``, so the smoke process (this module's top level, :func:`run_smoke`,
``tools/smoke.py``) imports no torch at all; ``device`` is a string. Step 4 runs in ONE
short-lived child, ``python -I -m jepa_mu.runner.smoke probe`` (:func:`probe_main`), after
every shape child and before the GPU determinism test: one dataset load per ``(pool_slug,
dataset)``, the result written to ``<runs root>/probe/result.json`` and read back here. When it
exits its context is gone, so the determinism test's own preflight-free children start on an
idle GPU. A shape whose config read, data load or probe raises in that child is recorded as
``probe crashed: <type>: <msg>`` in its ``errors`` (traceback on stderr) and fails the smoke;
the other shapes are still probed. A child that leaves no result fails every shape it had.

The GPU resume-determinism test (CUDA only)
-------------------------------------------
Digest 06 D13: "CPU variant in ``make check`` + GPU variant in the P1 smoke; both exclude timing
columns". After the shapes and the probes, a CUDA smoke runs the ``cuda`` variant of
``tests/train/test_train_resume.py`` (two processes, a kill after the epoch-2 checkpoint, a
resume, bitwise equality with an uninterrupted run; on CUDA its trainer processes run strictly
one after another, one CUDA context at a time) as
``uv run --frozen --offline --no-sync python -I -m pytest -m gpu -q <that file>``, in the
queue's minimal environment plus ``JEPA_MU_ALLOW_CUDA_TESTS=1``. Its pytest temporary directory
and log live under ``<runs root>/determinism-gpu/``. The result is
``determinism_gpu: {passed, wall_s, determinism_warnings, determinism_warning_kinds,
exit_code, log, errors}``. ``determinism_warnings`` counts the ``determinism_warning`` events
its training processes recorded (``train.loop``: an op that ran without a deterministic kernel
under ``warn_only``), and ``determinism_warning_kinds`` splits them into ``{attention_kernel,
other}`` (below). They are recorded, not judged: the test itself is the verdict on the resume.
``passed`` needs pytest exit 0 *and* a JUnit report with at least one test passed and none
skipped, failed or errored. A skipped test (no CUDA in the child) is not a pass. The smoke
passes only if it passed. Its wall time is one ledger row. On the CPU it is ``null``: the
CPU variant runs in ``make check``. It is not run when a child refused (the smoke stopped).

Determinism messages, and the SDPA bitwise check (CUDA only; Task X100)
-----------------------------------------------------------------------
Training runs with ``torch.use_deterministic_algorithms(True, warn_only=True)``: an op with no
deterministic kernel warns instead of raising, and ``train.loop`` records each distinct message
once per process as a ``determinism_warning`` event with a ``warning_kind``. There are two
classes, and the smoke treats them differently:

* ``attention_kernel``: "Flash Attention / Memory Efficient attention / cuDNN Attention
  defaults to a non-deterministic algorithm." torch emits it whenever a fused attention
  backward runs under ``warn_only``, whatever the shape. Whether the backward is actually
  non-deterministic depends on the shape: the kernel splits the keys into blocks and sums the
  blocks' gradient contributions in whatever order they finish, so with one key block (every
  sequence here has at most 64 tokens) there is no sum to reorder. The message cannot tell the
  two cases apart, so the smoke measures instead: once per CUDA smoke, after the determinism
  test, it runs the SDPA bitwise check (``runner.sdpa_check``) on the phase's shapes, as
  ``uv run --frozen --offline --no-sync python -I -B -m jepa_mu.runner.sdpa_check --device
  cuda --phase {phase} --repeats 10 --out <runs root>/sdpa-bitwise/result.json`` in the
  children's environment, its output in ``sdpa-bitwise/sdpa_check.log`` (``-B``: no bytecode
  written into ``src/``). Each shape's forward+backward is repeated on fixed inputs and every
  output and gradient hashed; one distinct hash, in that test and in the isolated attention
  test, is ``bitwise_ok``. A shape's attention-kernel messages are not an error when the check
  passed for that shape (:func:`attention_kernel_error`); they are when it found the shape not
  reproducible, has no record of it, or did not run (a CPU smoke runs no check: torch's CPU
  kernel is a different one, so on the CPU the module checks its own plumbing only). The check
  measures the grid phases' shapes only (P2-P6), so nothing could clear a message of a P1 pilot
  shape: a CUDA smoke of P1 is refused before anything starts (``SmokeRefused``; P1 is
  complete, G3 passed). The CPU rehearsal of P1 still runs, and there the message stays an
  error.
* ``other`` (the generic "does not have a deterministic implementation", or an event written
  before the classes existed): always a shape error, as before.

The check's record is ``sdpa_bitwise: {passed, shapes, not_ok, wall_s, errors, exit_code,
result, log, environment, notes}``: one compact record per checked shape (its ``bitwise_ok``,
distinct hashes, isolated attention tests, profiled SDPA op names, peak VRAM and warnings; the
full record stays in ``result``), ``not_ok`` the shapes that ran and were not reproducible,
and the measurement's torch / CUDA build, GPU, warn-only flag, enabled SDPA backends and commit
(``environment``) plus the module's notes, so the committed smoke record shows what gave the
pass. ``passed`` needs exit 0, a readable result whose shapes are a list of records, at least
one shape, no errored shape and an empty ``not_ok``, and on CUDA the conditions the clearance
rests on, read from the result rather than trusted from the argv: device ``cuda``, this phase
alone, at least 10 repeats, no batch override, every shape at its config's real batch. The
smoke passes only if it passed. On CUDA its wall time is one ledger row
(``cuda_gpu_s`` 0, as for the determinism test); on the CPU it is ``null``. It is not run when a
child refused. This changes what the smoke judges, not what any run computes: ``train.loop``
only routes warnings, and sets no flag and picks no backend.

VRAM, budget, refusals
----------------------
* VRAM: on CUDA ``peak_vram_bytes <= max(planning peak, 3.3 GiB)`` (the controller's ruling). The
  planning peaks of 01 §7 are all below the 3.3 GiB envelope of prereg §12.2 (largest: B3 Arm P,
  1.82 GiB), so the limit is the envelope for every shape. On the CPU the peak is ``null``.
* Budget: on CUDA every child attempt (killed ones included, and one cut short by an abort,
  outcome ``interrupted``) is one ledger row in
  ``results/budget.csv``, run id ``{phase}-smoke``, category ``reserve/phase-smoke``, its
  ``CLOCK_MONOTONIC`` wall time. So are the probe child, the determinism test and the SDPA
  bitwise check, with
  ``cuda_gpu_s`` 0, because nothing meters their CUDA seconds. The CPU charges nothing.
* A child that *refuses* (R17 exit 2, 3, 4 or 6) stops the smoke: the refusal is a fact about
  the code, the data or the environment, and every later shape would refuse the same way (the
  preflight-only run above catches most of these first). A crash or a failed check fails its
  shape and the smoke moves on, so one result names every broken shape.
* An exception in this process once the shapes have started, ``KeyboardInterrupt`` included,
  kills the running child's whole group (``run_attempt`` and every helper child do so on the
  way out, and wait for it to be gone), then writes the partial result with ``aborted`` set and
  ``pass`` false, then propagates. Measured shapes keep their records; the rest say ``aborted``
  or ``not run``.

Where it writes
---------------
Run directories under ``runs/smoke/{phase}-{commit12}/`` (the only place ``--smoke-steps`` may
train, ``runner.run``); an existing run directory there is refused, never reused, because a
leftover checkpoint would turn child 1 into a replay (so is an existing ``probe/``, and on CUDA
``determinism-gpu/`` and ``sdpa-bitwise/``). The result is ``results/smoke/{phase}.json``,
written atomically whether or not it passed: ``{commit, utc, device, steps, runs_root,
shapes: [...], determinism_gpu, sdpa_bitwise, aborted, pass}`` (``aborted``: null, or the
exception that cut the smoke short), one
``shapes`` entry per planned shape (``pool_slug, backbone, arm, base_run_id, finite, resumed,
killed_mid_run, peak_vram_bytes, train_wall_s, probe_s, eval_load_s, determinism_warnings,
exit_codes, errors``; ``errors`` empty = the shape passed). ``determinism_warnings`` is
``{count, messages, attention_kernel, other}``: the ``determinism_warning`` events of the
shape's ``events.jsonl`` (children 1 and 2 append to the same file), their distinct messages,
and the count of each class. Any ``other`` message is a shape error, whether or not the GPU
resume test covers the shape: a warn-only op without a deterministic CUDA kernel breaks the
bitwise resume, and the GPU test runs two P1 cases only. An ``attention_kernel`` message is
judged against the SDPA bitwise check (above). The classes are in the shape's ``SMOKE`` log
line: ``determinism_warnings={count} (attention_kernel {n}, other {m})``.
``killed_mid_run`` is true when child 1 was still running (training, or its stop phase after the
stopping checkpoint) when the kill landed, false when it had already exited; ``train_wall_s`` is
both children's wall time, startup and preflight included; ``probe_s`` is step 4 without the
shared data load; ``eval_load_s`` is step 5's seconds (null for P1). ``run_smoke`` returns what
it wrote, read back.

The shape list (:func:`smoke_shapes`)
-------------------------------------
The unique ``(pool_slug, backbone, arm)`` of the train rows of ``configs/queues/{phase}a.csv``, in
first-appearance order, without the Arm R rows (an eval-only child trains no model, so it has no
shape to smoke: R-T24e), plus, for P1, each slot's ``(slot, "b1", "sup")``, the shape of the p1b
Arm S plateau pilots (generated mid-P1, so absent from p1a), when the queue does not already
have it. For P1, once an alternate has been swapped in (D G-7b), the shapes of
``configs/queues/p1c.csv`` (``runner.p1.write_p1c``) follow, those not already listed. The base
run of a shape is its ``-shape`` run when the queue has one, else its first train row without
``horizon.hfix`` (an added S-pilot shape: its p1b run id, whose config must exist by then). Seed
0's continuing final has ``hfix``, which refuses the smoke's ``max_steps`` cut (C G-6). P2-P5
list their sweep points first, so this changes none of their base runs; P6 has no sweep rows, so
its base runs are seed 1. No smoke therefore exercises the ``hfix`` continuation itself; the
real seed-0 finals do.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

from jepa_mu.runner import budget, run, sdpa_check
from jepa_mu.runner import queue as q
from jepa_mu.runner.p1 import P1_SLOTS
from jepa_mu.runner.plan import RunId, parse_run_id
from jepa_mu.runner.resolve import (
    CONFIGS,
    REPO_ROOT,
    RunConfig,
    read_run_config,
    repo_path,
    required_derived,
)
from jepa_mu.utils.log import (
    atomic_write_json,
    complete_lines,
    decode_csv_lines,
    rows_as_dicts,
    utc_now,
)

if TYPE_CHECKING:
    import torch

    from jepa_mu.train.data import TrainData

Shape = tuple[str, str, str]  # (pool_slug, backbone, arm)

SMOKE_RUNS = Path("runs/smoke")
RESULTS = Path("results/smoke")
BUDGET = Path("results/budget.csv")
CATEGORY = "reserve/phase-smoke"
POLL_S = 0.05  # the kill poll (ruling: <= 50 ms)
CHILD_TIMEOUT_S = 1800.0  # a child that runs this long is hung: killed, the shape fails
GROUP_GRACE_S = 30.0  # after a kill, the longest wait for the group to have no live member
DETERMINISM_DIR = "determinism-gpu"  # under the smoke runs root: pytest's basetemp and log
DETERMINISM_TEST = Path("tests/train/test_train_resume.py")
ALLOW_CUDA_TESTS_ENV = "JEPA_MU_ALLOW_CUDA_TESTS"  # tests/conftest.py
DETERMINISM_TIMEOUT_S = 3600.0  # the test's own limit is 900 s; this is the outer bound
DETERMINISM_EVENT = "determinism_warning"  # utils.log EVENT_KINDS, written by train.loop
# train.loop's warning_kind of the fused-attention backward's message (restated: train.loop
# imports torch). Every other determinism message, of any class or none, is "other".
ATTENTION_KERNEL = "attention_kernel"
SDPA_DIR = "sdpa-bitwise"  # under the smoke runs root: the SDPA bitwise check's result and log
SDPA_TIMEOUT_S = 1800.0  # the measured check took 85 s for all 50 grid shapes, 34 ran (CUDA)
PREFLIGHT_ONLY_FLAG = "--preflight-only"  # runner.run
PREFLIGHT_TIMEOUT_S = 600.0  # the real preflight takes seconds (nvidia-smi, git, the venv)
PROBE_DIR = "probe"  # under the smoke runs root: the probe child's result
PROBE_RESULT = "result.json"
PROBE_TIMEOUT_S = 3600.0  # every shape's features and probe fit, in one child
DEVICES = ("cuda", "cpu")
# prereg §12.2 "The VRAM envelope" (analysis.p1.VRAM_LIMIT_GIB; restated: that module imports torch)
VRAM_ENVELOPE_GIB = 3.3
# A smoke run stops at its horizon: max_steps = N, or, where the config's max_epochs * spe < N
# (a 1-epoch shape config on a small dataset), its epoch horizon, which train.loop names
# epoch_cap for Arm P and hard_ceiling for Arm S (R11).
HORIZON_STOPS = frozenset({"max_steps", "epoch_cap", "hard_ceiling"})
PROBE_LR_INDEX, PROBE_SEED_INDEX = 1, 0  # eval.protocol: PROBE_LRS[1] = 1e-3, PROBE_SEEDS[0] = 0
PROBE_ROWS = 256  # step 4's train rows: one extraction, the attentive epoch (P), the linear fit
EVAL_LOAD_SHARE = 0.8  # step 5 (R-T21c): the share of the silent window an eval load may take


def eval_load_limit_s(heartbeat_s: float) -> float:
    """Step 5's limit (R-T21c): ``EVAL_LOAD_SHARE x (runner.queue.HANG_S - heartbeat_s)``. The
    beat writer drops beats closer than ``heartbeat_s``, so when the load starts the status may
    already be ``heartbeat_s`` old; 192 s at the base layer's 60 s."""
    return EVAL_LOAD_SHARE * (q.HANG_S - heartbeat_s)


CKPT_LAST = Path("ckpt") / "last.pt"  # train.checkpoint CKPT_DIR / LAST


class SmokeRefused(ValueError):
    """The smoke cannot start as asked; nothing was launched."""


class SmokePreflightRefused(SmokeRefused):
    """The preflight of the first base run (``runner.run ... --preflight-only``) refused, before
    the smoke created anything; ``lines`` are what it printed, ``code`` its exit code."""

    def __init__(self, message: str, *, code: int, lines: Sequence[str]) -> None:
        super().__init__(message)
        self.code, self.lines = code, list(lines)


class SmokePreflightCrashed(RuntimeError):
    """The ``--preflight-only`` child died or timed out instead of answering: it neither passed
    nor refused (a refusal exits :data:`run.EXIT_PREFLIGHT`). Nothing was created. ``code`` is its
    exit code (negative: killed by that signal, as on a timeout); ``lines`` what it printed. Not
    a :class:`SmokeRefused`: there is no baseline to record, the traceback is the lead."""

    def __init__(self, message: str, *, code: int, lines: Sequence[str]) -> None:
        super().__init__(message)
        self.code, self.lines = code, list(lines)


@dataclass(frozen=True)
class SmokeTarget:
    """One shape and its base run's queue row. ``sweep``: the base run is a sweep point (its
    frozen config's ``run.kind``), which validates only at its stop (C G-8; :func:`trained_checks`)."""

    shape: Shape
    row: q.QueueRow
    sweep: bool = False


# --------------------------------------------------------------------------- the shape list


def _config_of(run_id: str, root: Path | None = None) -> RunConfig:
    if root is None:
        cfg = read_run_config(CONFIGS / "runs" / f"{run_id}.yaml")
    else:  # another tree: its own configs, typed against its own layers and grid positions
        # (its own cells.csv path even when absent: None would mean the repository's file)
        cfg = read_run_config(
            Path(root) / CONFIGS / "runs" / f"{run_id}.yaml",
            root=Path(root) / CONFIGS,
            cells_csv=Path(root) / "results" / "cells.csv",
        )
    return cfg


def _targets_from_rows(
    phase: str, rows: Sequence[q.QueueRow], root: Path | None = None
) -> list[SmokeTarget]:
    by_shape: dict[Shape, list[q.QueueRow]] = {}
    configs: dict[str, RunConfig] = {}
    for row in rows:
        # R-T24e (plan:1369): an Arm R row trains nothing, so it is no shape (told by its id)
        if row.kind == "train" and parse_run_id(row.run_id).arm != "rand":
            cfg = configs[row.run_id] = _config_of(row.run_id, root)
            by_shape.setdefault((cfg.run.pool_slug, cfg.run.backbone, cfg.run.arm), []).append(row)
    targets = []
    for shape, members in by_shape.items():
        shaped = [r for r in members if parse_run_id(r.run_id).suffix == "shape"]
        # C G-6: horizon.hfix (seed 0's continuing final) refuses a max_steps horizon, which the
        # smoke's step cut is (run.smoke_config). P2-P5 list their sweeps first (no hfix); P6
        # has no sweep, so its first row is the hfix seed 0 and the base is the next row.
        pool = shaped or members
        steppable = [r for r in pool if not configs[r.run_id].horizon.hfix]
        if not steppable:
            raise SmokeRefused(
                f"{phase}: every candidate base row of shape {shape} "
                f"({', '.join(r.run_id for r in pool)}) has horizon.hfix, which the smoke's "
                "max_steps cut cannot train (C G-6)"
            )
        base = steppable[0]
        # R-T21b: the smoke reads the frozen layer only, which holds every value a base run of
        # derived kind {compute_cap_gpu_s} needs (the cap is optional); a null lr is not trainable
        if "lr" in (derived := required_derived(configs[base.run_id])):
            raise SmokeRefused(
                f"{phase}: shape {shape}'s base run {base.run_id} takes the derived {sorted(derived)}; "
                "a smoke reads the frozen layer only, so its base rows need at most "
                "compute_cap_gpu_s (R-T21b)"
            )
        targets.append(SmokeTarget(shape, base, configs[base.run_id].run.kind == "sweep"))
    if phase == "p1":
        for slot in P1_SLOTS:  # the p1b S-pilot shape (pool_slug = dataset for a slot's runs)
            shape = (slot, "b1", "sup")
            if shape not in by_shape:
                run_id = str(RunId("p1", slot, "b1", "sup", 0))
                row = q.QueueRow(order=-1, run_id=run_id, kind="train", depends_on=(),
                                 max_resumes=0, budget_category=CATEGORY)  # fmt: skip
                targets.append(SmokeTarget(shape, row))
    return targets


def smoke_targets(phase: str, *, root: Path | None = None) -> list[SmokeTarget]:
    """The phase's shapes with their base runs (module docstring), from the repository's queue
    file and run configs, or, when ``root`` is given, from ``root/configs/queues/{phase}a.csv``
    and ``root/configs/runs/`` (a report run on another tree counts that tree's shapes). For P1,
    the alternates' ``p1c.csv`` beside it adds its new shapes after p1a's, when it exists."""
    rel = CONFIGS / "queues" / f"{phase}a.csv"
    path = repo_path(rel) if root is None else Path(root) / rel
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no queue file for phase {phase!r}")
    targets = _targets_from_rows(phase, q.read_queue(path), root)
    alternates = path.with_name("p1c.csv")
    if phase == "p1" and alternates.is_file():
        have = {t.shape for t in targets}
        # "p1c": its own queue, so no second round of p1b S-pilot shapes
        extra = _targets_from_rows("p1c", q.read_queue(alternates), root)
        targets += [t for t in extra if t.shape not in have]
    return targets


def smoke_shapes(phase: str, *, root: Path | None = None) -> list[Shape]:
    """The unique ``(pool_slug, backbone, arm)`` the phase trains, first-appearance order."""
    return [t.shape for t in smoke_targets(phase, root=root)]


# --------------------------------------------------------------------------- children


def launch_child(argv: Sequence[str], env: Mapping[str, str], run_dir: Path) -> subprocess.Popen:
    """Start one child as ``runner.queue.default_launcher`` starts a queue child: cwd = repo root,
    stdin closed, stdout+stderr appended to the run's ``child.log``, its own session (so its
    process group is exactly ``uv``, the trainer and the trainer's loader workers)."""
    with open(Path(run_dir) / q.CHILD_LOG, "ab") as log:
        return subprocess.Popen(
            list(argv),
            cwd=REPO_ROOT,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


@dataclass(frozen=True)
class _Attempt:
    rc: int
    wall_s: float
    start_utc: str
    killed: bool  # SIGKILLed by the planned kill while it still ran
    timed_out: bool
    status: Mapping[str, Any]  # status.json after the attempt (empty if there is none)
    pgid: int
    group_gone: bool  # no live member of its process group was left on return


def _killpg(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass  # already gone


def _abandon(proc: subprocess.Popen) -> None:
    """The smoke is unwinding (an exception, Ctrl-C): kill the child's whole group, wait,
    bounded, until no member is alive, and reap the child (the caller re-raises)."""
    _killpg(proc.pid)
    q.empty_group(proc.pid, grace_s=GROUP_GRACE_S)
    try:
        proc.wait(timeout=GROUP_GRACE_S)
    except subprocess.TimeoutExpired:
        pass  # unkillable (uninterruptible sleep): the interrupt still propagates


def _wait(proc: subprocess.Popen, timeout_s: float) -> tuple[int, bool]:
    """``(exit code, timed out)``: a child still running after ``timeout_s`` has its group
    killed (its code is then ``-SIGKILL``)."""
    try:
        return proc.wait(timeout=timeout_s), False
    except subprocess.TimeoutExpired:
        _killpg(proc.pid)
        return proc.wait(), True


def _run_bounded(
    argv: Sequence[str], env: Mapping[str, str], timeout_s: float, **popen: Any
) -> tuple[int, str | None]:
    """A helper child (probe, preflight, determinism): cwd = repo root, stdin closed, its own
    session; ``(exit code, captured output if popen asked for a pipe)``. On return, or on any
    exception (Ctrl-C included), its group is gone."""
    proc = subprocess.Popen(
        list(argv), cwd=REPO_ROOT, env=dict(env), stdin=subprocess.DEVNULL,
        start_new_session=True, **popen,
    )  # fmt: skip
    try:
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _killpg(proc.pid)
            out, _ = proc.communicate()
    except BaseException:
        _abandon(proc)
        raise
    q.empty_group(proc.pid, grace_s=GROUP_GRACE_S)
    return proc.returncode, out


def run_attempt(
    argv: Sequence[str], env: Mapping[str, str], run_dir: Path, *, kill_at_checkpoint: bool
) -> _Attempt:
    """One child: with ``kill_at_checkpoint``, ``SIGKILL`` its group as soon as
    ``ckpt/last.pt`` exists (or let it exit first); else run it to completion. Either way a
    child alive after :data:`CHILD_TIMEOUT_S` is killed. Then whatever is left of the group is
    killed, and the call waits until no live member remains, for at most :data:`GROUP_GRACE_S`
    (``runner.queue.empty_group``). ``group_gone`` says whether that happened. The caller launches
    the next child only when it did, so that child never races a writer of the run, and on CUDA
    never meets a dying context in its PF10 check. Any exception here, ``KeyboardInterrupt``
    included, kills the child's group before it propagates: no trainer outlives the smoke."""
    run_dir = Path(run_dir)
    t0, start_utc = time.monotonic(), utc_now()
    proc = launch_child(argv, env, run_dir)
    deadline = t0 + CHILD_TIMEOUT_S
    killed = timed_out = False
    try:
        if kill_at_checkpoint:
            while proc.poll() is None and not (run_dir / CKPT_LAST).exists():
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                time.sleep(POLL_S)
            if proc.poll() is None:
                killed = not timed_out
                _killpg(proc.pid)
            rc = proc.wait()
        else:
            rc, timed_out = _wait(proc, CHILD_TIMEOUT_S)
    except BaseException:
        _abandon(proc)
        raise
    gone = q.empty_group(proc.pid, grace_s=GROUP_GRACE_S)
    killed = killed and rc == -signal.SIGKILL  # it may have exited on its own just before
    status = run.read_status(run_dir) or {}
    wall_s = time.monotonic() - t0
    return _Attempt(rc, wall_s, start_utc, killed, timed_out, status, proc.pid, gone)


def charge_attempt(
    budget_path: Path,
    *,
    phase: str,
    commit: str,
    run_id: str,
    child: int,
    wall_s: float,
    cuda_gpu_s: float,
    start_utc: str,
    outcome: str,
) -> None:
    """One ledger row for one CUDA child attempt (module docstring); the CPU never calls it."""
    _charge(budget_path, phase=phase, commit=commit, wall_s=wall_s, cuda_gpu_s=cuda_gpu_s,
            start_utc=start_utc, outcome=outcome, note=f"{run_id} child {child}")  # fmt: skip


def _charge(
    budget_path: Path,
    *,
    phase: str,
    commit: str,
    wall_s: float,
    cuda_gpu_s: float,
    start_utc: str,
    outcome: str,
    note: str,
) -> None:
    ledger_id = f"{phase}-smoke"
    budget.charge(
        budget_path,
        run_id=ledger_id,
        attempt=budget.next_attempt(budget_path, ledger_id),
        category=CATEGORY,
        wall_s=max(0.0, wall_s),
        cuda_gpu_s=max(0.0, cuda_gpu_s),
        start_utc=start_utc,
        end_utc=utc_now(),
        outcome=outcome,
        code_commit=commit,
        note=note,
    )


# --------------------------------------------------------------------------- GPU determinism

# (argv, env, log path) -> exit code: the seam a test replaces with a fake (never CUDA).
DeterminismRunner = Callable[[Sequence[str], Mapping[str, str], Path], int]
SdpaRunner = DeterminismRunner  # the SDPA bitwise check's child: the same seam


def determinism_command(basetemp: Path, junit: Path) -> list[str]:
    """The pytest run of the GPU resume-determinism variant (module docstring). ``--basetemp``
    puts the test's run directories where their warnings can be counted; ``--junitxml`` tells a
    skip from a pass; ``-p no:cacheprovider`` keeps pytest from writing into the repository."""
    return [
        *q.UV_RUN, "python", "-I", "-m", "pytest", "-m", "gpu", "-q", str(DETERMINISM_TEST),
        "-p", "no:cacheprovider", f"--basetemp={basetemp}", f"--junitxml={junit}",
    ]  # fmt: skip


def determinism_env(commit: str) -> dict[str, str]:
    """The queue's minimal CUDA child environment plus the opt-in of tests/conftest.py."""
    return {**q.child_env(commit, device="cuda"), ALLOW_CUDA_TESTS_ENV: "1"}


def _run_logged(argv: Sequence[str], env: Mapping[str, str], log: Path, timeout_s: float) -> int:
    """A helper child with its output appended to ``log``, at most ``timeout_s`` (a timed-out run
    returns ``-SIGKILL``)."""
    with open(log, "ab") as out:
        rc, _ = _run_bounded(argv, env, timeout_s, stdout=out, stderr=subprocess.STDOUT)
    return rc


def run_determinism_child(argv: Sequence[str], env: Mapping[str, str], log: Path) -> int:
    """The default :data:`DeterminismRunner`: a helper child with its output appended to
    ``log``, at most :data:`DETERMINISM_TIMEOUT_S` (a timed-out run returns ``-SIGKILL``)."""
    return _run_logged(argv, env, log, DETERMINISM_TIMEOUT_S)


def _junit_counts(path: Path) -> dict[str, int] | None:
    """``{tests, failures, errors, skipped}`` summed over the report's test suites, or ``None``
    when there is no readable report."""
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError):
        return None
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    keys = ("tests", "failures", "errors", "skipped")
    return {k: sum(int(s.get(k, 0)) for s in suites) for k in keys}


def determinism_events(basetemp: Path) -> list[dict]:
    """The ``determinism_warning`` events of every run directory under ``basetemp``."""
    return [
        e
        for path in sorted(Path(basetemp).rglob("events.jsonl"))
        for e in _read_events(path)
        if e.get("kind") == DETERMINISM_EVENT
    ]


def warning_kinds(events: Sequence[Mapping]) -> dict[str, int]:
    """``{attention_kernel, other}``: the ``determinism_warning`` events by class. ``other`` is
    every event whose ``warning_kind`` is not :data:`ATTENTION_KERNEL`: the generic class, or an
    event written before ``train.loop`` classified them."""
    n = sum(e.get("warning_kind") == ATTENTION_KERNEL for e in events)
    return {ATTENTION_KERNEL: n, "other": len(events) - n}


def determinism_gpu(
    root: Path, *, phase: str, commit: str, budget_path: Path, runner: DeterminismRunner
) -> dict:
    """Run the GPU resume-determinism test once (module docstring); its ledger row; the record."""
    base = Path(root) / DETERMINISM_DIR
    base.mkdir(parents=True)
    basetemp, junit, log = base / "basetemp", base / "junit.xml", base / "pytest.log"
    t0, start_utc = time.monotonic(), utc_now()
    rc = runner(determinism_command(basetemp, junit), determinism_env(commit), log)
    wall_s = time.monotonic() - t0
    errors = []
    if rc != 0:
        errors.append(f"pytest -m gpu exit {rc} (see {log})")
    counts = _junit_counts(junit)
    if counts is None:
        errors.append(f"no readable JUnit report at {junit}")
    else:
        ran = counts["tests"] - counts["skipped"] - counts["failures"] - counts["errors"]
        if counts["skipped"] or ran < 1 or counts["failures"] or counts["errors"]:
            errors.append(f"pytest -m gpu: {ran} passed of {counts['tests']} ({counts})")
    passed = not errors
    _charge(budget_path, phase=phase, commit=commit, wall_s=wall_s, cuda_gpu_s=0.0,
            start_utc=start_utc, outcome="done" if passed else "failed",
            note=f"determinism_gpu: pytest -m gpu {DETERMINISM_TEST}")  # fmt: skip
    events = determinism_events(basetemp)
    return {
        "passed": passed,
        "wall_s": wall_s,
        "determinism_warnings": len(events),
        "determinism_warning_kinds": warning_kinds(events),  # recorded; the verdict is the resume
        "exit_code": rc,
        "log": str(log),
        "errors": errors,
    }


# --------------------------------------------------------------------------- SDPA bitwise check

# The evidence the smoke keeps per checked shape (the full record stays in the check's result).
_SDPA_SHAPE_KEYS = (
    "id", "pool_slug", "backbone", "arm", "status", "bitwise_ok", "distinct_hashes", "repeats",
    "batch", "batch_is_real", "isolated_sdpa_ok", "sdpa_ops_profiled", "peak_vram_mib",
)  # fmt: skip
_SDPA_ISO_KEYS = ("q_shape", "dtype", "backend_choice", "distinct_hashes", "bitwise_ok")
# The measurement's environment the smoke keeps (review M13): which build, GPU and attention
# flags gave the result, in the committed smoke record (the check's own result is under runs/).
_SDPA_ENV_KEYS = ("torch", "torch_cuda", "gpu", "deterministic_warn_only", "sdp_enabled",
                  "git_head")  # fmt: skip


def sdpa_command(device: str, phase: str, out: Path) -> list[str]:
    """The SDPA bitwise check's child (module docstring): ``python -I -B -m
    jepa_mu.runner.sdpa_check`` on the phase's shapes. ``-B``: it writes no bytecode into
    ``src/``."""
    return [
        *q.UV_RUN, "python", "-I", "-B", "-m", sdpa_check.MODULE, "--device", device,
        "--phase", phase, "--repeats", str(sdpa_check.DEFAULT_REPEATS), "--out", str(out),
    ]  # fmt: skip


def run_sdpa_child(argv: Sequence[str], env: Mapping[str, str], log: Path) -> int:
    """The default :data:`SdpaRunner`: a helper child with its output appended to ``log``, at
    most :data:`SDPA_TIMEOUT_S` (a timed-out run returns ``-SIGKILL``)."""
    return _run_logged(argv, env, log, SDPA_TIMEOUT_S)


def _sdpa_shape(r: Mapping) -> dict:
    rec = {k: r.get(k) for k in _SDPA_SHAPE_KEYS}
    rec["isolated_sdpa"] = [
        {k: i.get(k) for k in _SDPA_ISO_KEYS} for i in r.get("isolated_sdpa") or []
    ]
    rec["warnings"] = list(r.get("warnings") or [])
    rec["error"] = str(r["error"]).strip().splitlines()[-1] if r.get("error") else None
    return rec


def _sdpa_ok(r: Mapping) -> bool:
    """A checked shape is reproducible: it ran, and both its model-level and its isolated
    attention test gave one digest."""
    return (
        r.get("status") == "ran"
        and r.get("bitwise_ok") is True
        and r.get("isolated_sdpa_ok") is True
    )


def _cuda_conditions(doc: Mapping, phase: str, shapes: Sequence[Mapping]) -> list[str]:
    """The conditions a CUDA clearance rests on, read from what the check recorded rather than
    from the argv the smoke handed it (review M2): measured on CUDA, for this phase alone, with
    at least :data:`sdpa_check.DEFAULT_REPEATS` repeats, no batch override, and every shape that
    ran at its config's real batch. One error per unmet condition."""
    errors = []
    if doc.get("device") != "cuda":
        errors.append(f"sdpa_check measured on device {doc.get('device')!r}, not 'cuda'")
    if doc.get("phases") != [phase]:
        errors.append(f"sdpa_check measured phases {doc.get('phases')!r}, not [{phase!r}]")
    repeats = doc.get("repeats")
    if not isinstance(repeats, int) or repeats < sdpa_check.DEFAULT_REPEATS:
        errors.append(
            f"sdpa_check ran {repeats!r} repeats, fewer than {sdpa_check.DEFAULT_REPEATS}"
        )
    if doc.get("batch_override") is not None:
        errors.append(f"sdpa_check ran with batch override {doc['batch_override']!r}, not the "
                      "configs' own batch")  # fmt: skip
    ran = [r for r in shapes if r["status"] == "ran"]
    if small := [r["id"] for r in ran if r["batch_is_real"] is not True]:
        errors.append(f"sdpa_check ran shapes not at the configs' real batch: {', '.join(small)}")
    return errors


def sdpa_bitwise(
    root: Path,
    *,
    phase: str,
    device: str,
    commit: str,
    budget_path: Path,
    env: Mapping[str, str],
    runner: SdpaRunner,
) -> dict:
    """Run the SDPA bitwise check once for the phase's shapes (module docstring); its ledger row
    on CUDA; the record ``{passed, shapes, not_ok, wall_s, errors, exit_code, result, log,
    environment, notes}``. ``passed`` needs exit 0, a readable result whose shapes are a list
    of records, at least one shape, no errored shape, every shape that ran reproducible in both
    tests (``not_ok`` lists those that are not), and on CUDA the measurement conditions
    (:func:`_cuda_conditions`). ``environment`` is the subset :data:`_SDPA_ENV_KEYS` of the
    check's environment, ``notes`` its notes (why per-shape warnings thin out, among them)."""
    base = Path(root) / SDPA_DIR
    base.mkdir(parents=True)
    out, log = base / "result.json", base / "sdpa_check.log"
    t0, start_utc = time.monotonic(), utc_now()
    rc = runner(sdpa_command(device, phase, out), env, log)
    wall_s = time.monotonic() - t0
    errors = []
    if rc != 0:
        errors.append(f"sdpa_check exit {rc} (see {log})")
    try:
        doc = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = None
    if not isinstance(doc, dict):
        errors.append(f"no readable result at {out}")
        doc = {}
    if doc.get("fatal_error"):
        errors.append(
            f"sdpa_check could not run: {str(doc['fatal_error']).strip().splitlines()[-1]}"
        )
    raw = doc.get("shapes") or []
    malformed = not isinstance(raw, list) or not all(isinstance(r, Mapping) for r in raw)
    if malformed:  # review M4: recorded, never a crash of this process
        errors.append(f"malformed result at {out}: shapes is not a list of records")
    shapes = [] if malformed else [_sdpa_shape(r) for r in raw]
    errors += [f"{r['id']}: {r['error']}" for r in shapes if r["status"] == "error"]
    if doc and not doc.get("fatal_error") and not shapes and not malformed:
        errors.append("sdpa_check checked no shape")
    if device == "cuda" and doc:  # the CPU plumbing test narrows the run on purpose
        errors += _cuda_conditions(doc, phase, shapes)
    not_ok = [r["id"] for r in shapes if r["status"] == "ran" and not _sdpa_ok(r)]
    passed = not errors and not not_ok
    measured_env, notes = doc.get("environment"), doc.get("notes")
    if device == "cuda":  # the CPU charges nothing
        _charge(budget_path, phase=phase, commit=commit, wall_s=wall_s, cuda_gpu_s=0.0,
                start_utc=start_utc, outcome="done" if passed else "failed",
                note=f"sdpa_bitwise: python -m {sdpa_check.MODULE} --phase {phase}")  # fmt: skip
    return {
        "passed": passed,
        "shapes": shapes,
        "not_ok": not_ok,
        "wall_s": wall_s,
        "errors": errors,
        "exit_code": rc,
        "result": str(out),
        "log": str(log),
        "environment": (
            {k: measured_env.get(k) for k in _SDPA_ENV_KEYS}
            if isinstance(measured_env, Mapping)
            else None
        ),
        "notes": list(notes) if isinstance(notes, list) else [],
    }


def attention_kernel_error(
    record: Mapping | None, shape: Shape, sdpa: Mapping | None
) -> str | None:
    """The shape error for its attention-kernel determinism messages (06 §7.2), or None: when it
    has none, or when the phase's SDPA bitwise check passed for the shape (it holds records of
    the shape, and every one of them is reproducible). ``sdpa`` None: a CPU smoke, which runs no
    check, so the messages stand unexamined and fail the shape."""
    n = (record or {}).get(ATTENTION_KERNEL, 0)
    if not n:
        return None
    head = f"determinism warnings: {n} {ATTENTION_KERNEL}"
    if sdpa is None:
        return f"{head}, and the SDPA bitwise check runs on CUDA only (not in a CPU smoke)"
    recs = [r for r in sdpa["shapes"] if (r["pool_slug"], r["backbone"], r["arm"]) == tuple(shape)]
    if not recs:
        why = "; ".join(sdpa["errors"]) or "it checked other shapes"
        return f"{head}, and the SDPA bitwise check has no record of this shape ({why})"
    if bad := [r["id"] for r in recs if not _sdpa_ok(r)]:
        return f"{head}, and the SDPA bitwise check did not pass for {', '.join(bad)}"
    return None


# --------------------------------------------------------------------------- checks


def _finite_cell(s: str) -> bool:
    try:
        return math.isfinite(float(s))
    except ValueError:
        return False  # the empty field is the log's non-finite value


def _read_rows(path: Path) -> list[dict[str, str]]:
    return rows_as_dicts(decode_csv_lines(path.read_bytes()), path) if path.is_file() else []


def _read_events(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in complete_lines(path.read_bytes())] if path.is_file() else []


def trained_checks(
    run_dir: Path, device_type: str, *, sweep: bool = False
) -> tuple[dict, list[str]]:
    """``({finite, resumed, peak_vram_bytes}, errors)`` for a shape's run directory after child
    2 (module docstring, step 3). ``finite`` covers the logged losses and the stop reason; the
    probe step adds the features' finiteness.

    Every row's ``train_loss`` must be finite. Every row's ``val_metric`` must be too, except for
    a ``sweep`` run: a sweep validates only at its stopping epoch (C G-8, 02:557), so its last
    row's ``val_metric`` must be finite and every earlier row's must be empty, as the trainer
    logs it. A sweep that validated mid-run is off-design and fails like a non-finite value."""
    run_dir, errors = Path(run_dir), []
    state = (run.read_status(run_dir) or {}).get(run.F_STATE)
    if state != "done":
        errors.append(f"status {state!r}, not 'done'")
    resumes = [
        e
        for e in _read_events(run_dir / "events.jsonl")
        if e.get("kind") == "resume" and e.get("source") == "trainer" and e.get("loaded_from")
    ]
    if not resumes:
        errors.append("no resume event with loaded_from: child 2 did not resume")
    rows = _read_rows(run_dir / "train_log.csv")
    if sweep:  # blanks before the stop, by design; the stop itself must validate
        vals_ok = bool(rows) and all(r["val_metric"] == "" for r in rows[:-1])
        vals_ok = vals_ok and _finite_cell(rows[-1]["val_metric"])
    else:
        vals_ok = all(_finite_cell(r["val_metric"]) for r in rows)
    finite = bool(rows) and vals_ok and all(_finite_cell(r["train_loss"]) for r in rows)
    if not finite:
        rule = " (a sweep: val_metric empty before its stop, finite at it)" if sweep else ""
        errors.append(
            f"train_log.csv: {len(rows)} rows, a train_loss or val_metric not finite{rule}"
        )
    summary_path = run_dir / run.SUMMARY_FILE
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    stopped_by = summary.get("stopped_by")
    if stopped_by not in HORIZON_STOPS:
        finite = False
        errors.append(f"stopped_by {stopped_by!r}, not the horizon {sorted(HORIZON_STOPS)}")
    peak = None
    if device_type == "cuda":
        peak = summary.get("peak_vram_bytes")
        limit = VRAM_ENVELOPE_GIB * 2**30
        if peak is None:
            errors.append("no peak_vram_bytes in train_summary.json on a CUDA run")
        elif peak > limit:
            errors.append(f"peak VRAM {peak / 2**30:.2f} GiB > {VRAM_ENVELOPE_GIB} GiB")
    return {"finite": finite, "resumed": bool(resumes), "peak_vram_bytes": peak}, errors


def shape_determinism(run_dir: Path) -> tuple[dict, list[str]]:
    """``({count, messages, attention_kernel, other}, errors)``: the ``determinism_warning``
    events in a shape run's ``events.jsonl`` (``train.loop`` writes ``message``,
    ``warning_kind``, ``filename``, ``lineno``; each process writes a distinct message once, and
    children 1 and 2 append to the same file, so ``count`` is per process), the distinct
    messages in order of first appearance, and the count of each class (:func:`warning_kinds`).

    Any ``other`` message is an error, with the first one: a warn-only op without a
    deterministic CUDA kernel breaks the bitwise resume, and the GPU resume test covers only
    some shapes. An attention-kernel message is not an error here: torch emits it whenever the
    fused attention backward runs under ``warn_only``, so it says nothing about the shape. The
    smoke judges it after the shapes, against the phase's SDPA bitwise check
    (:func:`attention_kernel_error`)."""
    events = [e for e in _read_events(Path(run_dir) / "events.jsonl")
              if e.get("kind") == DETERMINISM_EVENT]  # fmt: skip
    messages = [str(e.get("message")) for e in events]
    record = {
        "count": len(events),
        "messages": list(dict.fromkeys(messages)),
        **warning_kinds(events),
    }
    other = [str(e.get("message")) for e in events if e.get("warning_kind") != ATTENTION_KERNEL]
    errors = [f"determinism warnings: {len(other)} other ({other[0]})"] if other else []
    return record, errors


def probe_shape(run_dir: Path, data: TrainData, *, device: torch.device) -> dict:
    """Step 4 (module docstring): ``{finite, probe_s}`` for the run's ``primary.pt``: one
    extraction of :data:`PROBE_ROWS` train rows (Arm P: their tokens, one attentive epoch on them
    and one audit pass; Arm S: pooled only, as the grid evaluates it), then one CPU linear fit on
    the pooled rows (scored on val, the count discarded). Needs TF32 off (the encoders refuse
    otherwise). Every module is looked up when this runs."""
    import numpy as np
    import torch

    from jepa_mu.data.masks import MASK_SPECS
    from jepa_mu.eval.attentive import attentive_head
    from jepa_mu.eval.features import encode_pooled, encode_tokens
    from jepa_mu.eval.linear_probe import correct, fit, fit_heads, probe_rngs
    from jepa_mu.eval.protocol import PROBE_LRS, PROBE_SEEDS
    from jepa_mu.eval.retrieval_audit import audit_views
    from jepa_mu.models.encoders import build_encoder
    from jepa_mu.models.recipes import load_recipe
    from jepa_mu.utils.seeding import Arm

    t0 = time.perf_counter()
    cfg = read_run_config(Path(run_dir) / run.RUN_CONFIG)
    encoder = build_encoder(load_recipe(cfg.run.backbone, root=repo_path(CONFIGS / "backbones")),
                            data.spec)  # fmt: skip
    weights = torch.load(Path(run_dir) / "primary.pt", map_location="cpu", weights_only=True)
    encoder.load_state_dict(weights["encoder"], strict=True)  # the online encoder, every arm
    encoder.to(device)
    n = min(PROBE_ROWS, len(data.train.values))
    y = data.train.y[:n].numpy()
    lr = PROBE_LRS[PROBE_LR_INDEX]

    def rngs():  # fresh, identical streams per call (G10)
        return probe_rngs(cfg.run.cell_int, Arm[cfg.run.arm.upper()], cfg.run.seed,
                          PROBE_SEEDS[PROBE_SEED_INDEX])  # fmt: skip

    arrays, heads = [], []
    if cfg.run.arm == "jepa":  # the attentive probe and the audit are Arm P's (eval.stage)
        pooled, tokens = encode_tokens(encoder, data.train.values[:n], device=device)
        heads += fit_heads(attentive_head, tokens, y, data.n_classes, (lr,), rngs,
                           device=device, epochs=1).values()  # fmt: skip
        del tokens
        arrays += audit_views(encoder, data.train.values, data.medprobe_idx,
                              MASK_SPECS[cfg.run.pool_slug], device=device)  # fmt: skip
    else:
        pooled = encode_pooled(encoder, data.train.values[:n], device=device)
    head = fit(pooled, y, data.n_classes, lr, rngs())  # the CPU linear fit
    z_val = encode_pooled(encoder, data.val.values, device=device)
    correct(head, z_val, data.val.y.numpy())  # train -> val; the count is not kept
    finite = bool(
        all(np.isfinite(a).all() for a in (pooled, z_val, *arrays))
        and all(bool(torch.isfinite(p).all()) for m in (head, *heads) for p in m.parameters())
    )
    return {"finite": finite, "probe_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------- the probe child

# (argv, env) -> exit code: the probe child's seam (a test replaces it; nothing else does).
ProbeRunner = Callable[[Sequence[str], Mapping[str, str]], int]
# (argv, env) -> (exit code, its merged output): the --preflight-only child's seam.
PreflightRunner = Callable[[Sequence[str], Mapping[str, str]], tuple[int, str]]


def probe_command(
    device: str, data_root: Path | None, out: Path, run_dirs: Sequence[Path]
) -> list[str]:
    """The probe child (module docstring): ``python -I -m jepa_mu.runner.smoke probe``."""
    argv = [*q.UV_RUN, "python", "-I", "-m", "jepa_mu.runner.smoke", "probe",
            "--device", device, "--out", str(out)]  # fmt: skip
    if data_root is not None:
        argv += ["--data-root", str(data_root)]
    return [*argv, *(str(d) for d in run_dirs)]


def run_probe_child(argv: Sequence[str], env: Mapping[str, str]) -> int:
    """The default :data:`ProbeRunner`: a helper child that shares this process's stdout and
    stderr (a probe's traceback reaches the operator), at most :data:`PROBE_TIMEOUT_S`."""
    return _run_bounded(argv, env, PROBE_TIMEOUT_S)[0]


def run_preflight_child(argv: Sequence[str], env: Mapping[str, str]) -> tuple[int, str]:
    """The default :data:`PreflightRunner`: a helper child, its output captured."""
    rc, out = _run_bounded(argv, env, PREFLIGHT_TIMEOUT_S, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)  # fmt: skip
    return rc, out or ""


def _one_line(e: BaseException) -> str:
    text = " ".join(str(e).split())
    return f"{type(e).__name__}: {text}" if text else type(e).__name__


def probe_main(argv: Sequence[str]) -> int:
    """The probe child's body: step 4 for every run directory given, one data load per
    ``(pool_slug, dataset)``, the result written atomically to ``--out`` as ``{run dir:
    {finite, probe_s, eval_load_s, error}}``. A shape whose config read, data load or probe
    raises gets ``error`` (``probe crashed: <type>: <msg>``) and its traceback on stderr; the
    others go on. Exit 0 once the result is written.

    Step 5: when the group has a grid kind (``resolve.GRID_KINDS``), the stage's evaluation load
    is timed once for it by ``eval.stage.time_eval_split_load`` (R-T21a: the test split is read
    in the stage's module only, R15, and its result is dropped there), before the train load, so
    the two are never held together; that group's grid shapes record the seconds, and a P1
    shape records null (its test split is never opened)."""
    ap = argparse.ArgumentParser(prog="python -I -m jepa_mu.runner.smoke probe")
    ap.add_argument("--device", choices=DEVICES, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args(argv)

    import torch

    from jepa_mu.data.registry import DEFAULT_DATA_ROOT
    from jepa_mu.eval.stage import time_eval_split_load
    from jepa_mu.runner.resolve import GRID_KINDS
    from jepa_mu.train.data import load_train_data
    from jepa_mu.utils.seeding import apply_process_flags

    apply_process_flags()  # TF32 off (encode_pooled refuses otherwise), deterministic kernels
    device = torch.device(a.device)
    data_root = a.data_root or DEFAULT_DATA_ROOT
    results: dict[str, dict] = {}

    def crashed(run_dir: str, e: Exception) -> None:
        traceback.print_exc(file=sys.stderr)
        results[run_dir] = {"finite": None, "probe_s": None, "eval_load_s": None,
                            "error": f"probe crashed: {_one_line(e)}"}  # fmt: skip

    # The three catches below are deliberately broad: whatever one shape raises is recorded as
    # that shape's error (which fails the smoke, never hidden) and the other shapes still run.
    keyed = []
    for d in a.run_dirs:
        try:
            cfg = read_run_config(Path(d) / run.RUN_CONFIG)
            keyed.append(((cfg.run.pool_slug, cfg.run.dataset), d, cfg))
        except Exception as e:  # noqa: BLE001
            crashed(d, e)
    keyed.sort(key=lambda kd: kd[0])
    for key, group in groupby(keyed, key=lambda kd: kd[0]):
        members = [(d, cfg) for _, d, cfg in group]
        grid = [cfg for _, cfg in members if cfg.run.kind in GRID_KINDS]
        load_s = None
        try:
            if grid:  # step 5: the GPU stage's one silent call, timed in the stage's module
                load_s = time_eval_split_load(grid[0], data_root)
            data = load_train_data(*key, data_root)  # train and val only (R15)
        except Exception as e:  # noqa: BLE001
            for d, _ in members:
                crashed(d, e)
            continue
        for d, cfg in members:
            eval_load_s = load_s if cfg.run.kind in GRID_KINDS else None
            try:
                got = probe_shape(Path(d), data, device=device)
                results[d] = {**got, "eval_load_s": eval_load_s, "error": None}
            except Exception as e:  # noqa: BLE001
                crashed(d, e)
        del data
    atomic_write_json(a.out, results)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """``python -I -m jepa_mu.runner.smoke probe ...``: the probe child (:func:`probe_main`).
    The smoke itself starts from ``tools/smoke.py``."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] != "probe":
        print("usage: python -I -m jepa_mu.runner.smoke probe --device D --out PATH "
              "[--data-root DIR] RUN_DIR... (the smoke itself: tools/smoke.py)",
              file=sys.stderr)  # fmt: skip
        return run.EXIT_USAGE
    return probe_main(args[1:])


# --------------------------------------------------------------------------- the smoke


@dataclass
class _ShapeResult:
    target: SmokeTarget
    run_dir: Path
    finite: bool | None = None
    resumed: bool | None = None
    killed_mid_run: bool | None = None
    peak_vram_bytes: int | None = None
    train_wall_s: float | None = None
    probe_s: float | None = None
    eval_load_s: float | None = None  # step 5 (grid kinds); None for P1 or when never measured
    # {count, messages, attention_kernel, other}; None: never counted
    determinism_warnings: dict | None = None
    exit_codes: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    trained: bool = False  # child 2 finished cleanly and left primary.pt: the probe may run

    def record(self) -> dict:
        pool_slug, backbone, arm = self.target.shape
        return {
            "pool_slug": pool_slug,
            "backbone": backbone,
            "arm": arm,
            "base_run_id": self.target.row.run_id,
            "finite": self.finite,
            "resumed": self.resumed,
            "killed_mid_run": self.killed_mid_run,
            "peak_vram_bytes": self.peak_vram_bytes,
            "train_wall_s": self.train_wall_s,
            "probe_s": self.probe_s,
            "eval_load_s": self.eval_load_s,
            "determinism_warnings": self.determinism_warnings,
            "exit_codes": self.exit_codes,
            "errors": self.errors,
        }


def _say(msg: str) -> None:
    print(f"SMOKE {utc_now()} {msg}", flush=True)


def _plan(phase: str, shapes: Sequence[Shape] | None) -> list[SmokeTarget]:
    targets = smoke_targets(phase)
    if shapes is None:
        return targets
    by_shape = {t.shape: t for t in targets}
    picked = []
    for s in shapes:
        s = tuple(s)
        if s not in by_shape:
            raise SmokeRefused(f"{s} is not a {phase} shape (smoke_shapes({phase!r}))")
        if by_shape[s] in picked:
            raise SmokeRefused(f"{s} is given twice")
        picked.append(by_shape[s])
    if not picked:
        raise SmokeRefused("no shapes: a smoke trains at least one (its first is preflighted)")
    return picked


def _refusal(a: _Attempt) -> bool:
    return not a.killed and not a.timed_out and a.rc in run.REFUSAL_CODES


def _not_run(why: str) -> dict:
    """The ``determinism_gpu`` record of a CUDA smoke that never reached the test."""
    return {"passed": False, "wall_s": None, "determinism_warnings": None,
            "determinism_warning_kinds": None, "exit_code": None, "log": None,
            "errors": [f"not run: {why}"]}  # fmt: skip


def _sdpa_not_run(why: str) -> dict:
    """The ``sdpa_bitwise`` record of a CUDA smoke that never reached the check."""
    return {"passed": False, "shapes": [], "not_ok": [], "wall_s": None,
            "errors": [f"not run: {why}"], "exit_code": None, "result": None, "log": None,
            "environment": None, "notes": []}  # fmt: skip


def determinism_summary(record: Mapping | None) -> str:
    """A shape's determinism warnings for its summary line: ``{count} (attention_kernel {n},
    other {m})``, or ``-`` when they were never counted."""
    if record is None:
        return "-"
    return f"{record['count']} ({ATTENTION_KERNEL} {record[ATTENTION_KERNEL]}, other {record['other']})"


def _sdpa_line(sdpa: Mapping) -> str:
    ran = sum(r["status"] == "ran" for r in sdpa["shapes"])
    tail = f"not_ok {sdpa['not_ok']}" if sdpa["not_ok"] else "every shape that ran bitwise ok"
    errs = f"; errors: {'; '.join(sdpa['errors'])}" if sdpa["errors"] else ""
    return (f"sdpa_bitwise passed={sdpa['passed']} {sdpa['wall_s']:.1f} s, {ran} of "
            f"{len(sdpa['shapes'])} shapes ran, {tail}{errs}")  # fmt: skip


def _judge_attention(results: Sequence[_ShapeResult], sdpa: dict | None) -> None:
    """Each shape's attention-kernel determinism messages against the phase's SDPA bitwise
    check (:func:`attention_kernel_error`); an error is added to the shape and said."""
    for res in results:
        err = attention_kernel_error(res.determinism_warnings, res.target.shape, sdpa)
        if err is not None:
            res.errors.append(err)
            _say(f"{res.target.row.run_id}: {err}")


class _Smoke:
    def __init__(self, phase, device, steps, runs_root, data_root, env, commit) -> None:
        self.phase, self.device, self.steps = phase, device, steps
        self.runs_root, self.data_root, self.env, self.commit = runs_root, data_root, env, commit
        self.budget_path = REPO_ROOT / BUDGET

    def argv(self, row: q.QueueRow) -> list[str]:
        """A shape child's command: the queue's, plus ``--smoke-steps N``."""
        ops = {"device": self.device, "data_root": self.data_root, "runs_root": self.runs_root}
        return [*q.child_command(row, **ops), run.SMOKE_STEPS_FLAG, str(self.steps)]

    def preflight(self, target: SmokeTarget) -> None:
        """``runner.run <base run> ... --preflight-only`` with the children's argv and
        environment; it writes nothing. Its lines are printed. Exit :data:`run.EXIT_PREFLIGHT`
        raises :class:`SmokePreflightRefused`; any other non-zero exit (a crash, a timeout)
        raises :class:`SmokePreflightCrashed`; both before the smoke has created anything."""
        run_id = target.row.run_id
        _say(f"preflight: runner.run {run_id} {PREFLIGHT_ONLY_FLAG}")
        rc, text = run_preflight_child([*self.argv(target.row), PREFLIGHT_ONLY_FLAG], self.env)
        lines = text.splitlines()
        for line in lines:
            print(line, flush=True)
        if rc not in (0, run.EXIT_PREFLIGHT):  # a crash or a timeout (SIGKILL: -9), not a refusal
            raise SmokePreflightCrashed(
                f"runner.run {run_id} {PREFLIGHT_ONLY_FLAG} crashed (exit {rc}, or timed out "
                f"after {PREFLIGHT_TIMEOUT_S:g} s): it reached no verdict, and nothing was "
                "created; its output is printed above, read that first",
                code=rc,
                lines=lines,
            )
        if rc != 0:
            raise SmokePreflightRefused(
                f"runner.run {run_id} {PREFLIGHT_ONLY_FLAG} exited {rc}: the preflight refused "
                "and nothing was created; fix what it names (PF11: record the env baseline, "
                "tools/env_baseline.py), then run the smoke again",
                code=rc,
                lines=lines,
            )

    def charge(self, res: _ShapeResult, child: int, a: _Attempt) -> None:
        if self.device != "cuda":
            return  # the CPU charges nothing
        if child == 1 and a.killed:
            outcome = "interrupted"
        else:
            outcome = "done" if a.rc == 0 else "failed"
        charge_attempt(self.budget_path, phase=self.phase, commit=self.commit,
                       run_id=res.target.row.run_id, child=child, wall_s=a.wall_s,
                       cuda_gpu_s=float(a.status.get(run.F_CUDA_GPU_S) or 0.0),
                       start_utc=a.start_utc, outcome=outcome)  # fmt: skip

    def charge_probe_child(self, note: str, t0: float, start_utc: str, outcome: str) -> None:
        """One ledger row for the probe child on CUDA: its wall time, ``cuda_gpu_s`` 0 (nothing
        meters it), like the determinism test's row."""
        if self.device == "cuda":
            _charge(self.budget_path, phase=self.phase, commit=self.commit,
                    wall_s=time.monotonic() - t0, cuda_gpu_s=0.0, start_utc=start_utc,
                    outcome=outcome, note=note)  # fmt: skip

    def train(self, res: _ShapeResult) -> bool:
        """Children 1 and 2 of one shape, then the checks; False when a child refused (the
        smoke stops)."""
        argv = self.argv(res.target.row)
        res.run_dir.mkdir(parents=True)
        walls = []
        for child in (1, 2):
            t0, start_utc = time.monotonic(), utc_now()
            try:
                a = run_attempt(argv, self.env, res.run_dir, kill_at_checkpoint=child == 1)
            except BaseException:  # the child is gone (run_attempt); its GPU time was spent
                if self.device == "cuda":
                    st = run.read_status(res.run_dir) or {}
                    charge_attempt(self.budget_path, phase=self.phase, commit=self.commit,
                                   run_id=res.target.row.run_id, child=child,
                                   wall_s=time.monotonic() - t0,
                                   cuda_gpu_s=float(st.get(run.F_CUDA_GPU_S) or 0.0),
                                   start_utc=start_utc, outcome="interrupted")  # fmt: skip
                raise
            self.charge(res, child, a)
            res.exit_codes.append(a.rc)
            walls.append(a.wall_s)
            if child == 1:
                res.killed_mid_run = a.killed
            if a.timed_out:
                res.errors.append(f"child {child} timed out after {CHILD_TIMEOUT_S:g} s")
            if not a.group_gone:  # the shape fails; the next child would race the survivors
                after = "; child 2 not launched" if child == 1 else ""
                res.errors.append(
                    f"child {child}'s process group {a.pgid} still had a live member "
                    f"{GROUP_GRACE_S:g} s after SIGKILL{after}"
                )
                res.train_wall_s = sum(walls)
                return True
            if _refusal(a):
                cause = a.status.get(run.F_EXIT_CAUSE)
                res.errors.append(f"child {child} refused (exit {a.rc}): {cause}")
                res.train_wall_s = sum(walls)
                return False
            if child == 2 and a.rc != 0:
                res.errors.append(f"child 2 exit {a.rc}: {a.status.get(run.F_EXIT_CAUSE)}")
        res.train_wall_s = sum(walls)
        fields, errors = trained_checks(res.run_dir, self.device, sweep=res.target.sweep)
        res.finite, res.resumed = fields["finite"], fields["resumed"]
        res.peak_vram_bytes = fields["peak_vram_bytes"]
        res.errors += errors
        if not res.errors and not (res.run_dir / "primary.pt").is_file():
            res.errors.append("no primary.pt after child 2: nothing to probe")
        res.trained = not res.errors  # a determinism warning fails the shape but not its probe
        res.determinism_warnings, det_errors = shape_determinism(res.run_dir)
        res.errors += det_errors
        return True

    def probes(self, results: Sequence[_ShapeResult]) -> None:
        """Step 4 for every cleanly trained shape, in ONE child process (module docstring), whose
        result file is read here. A shape without a clean result in it fails."""
        todo = [r for r in results if r.trained]
        if not todo:
            return
        base = self.runs_root / PROBE_DIR
        base.mkdir()
        out = base / PROBE_RESULT
        _say(f"probes: {len(todo)} shapes in one child process")
        argv = probe_command(self.device, self.data_root, out, [r.run_dir for r in todo])
        t0, start_utc, note = time.monotonic(), utc_now(), f"probe child: {len(todo)} shapes"
        try:
            rc = run_probe_child(argv, self.env)
        except BaseException:
            self.charge_probe_child(note, t0, start_utc, "interrupted")
            raise
        self.charge_probe_child(note, t0, start_utc, "done" if rc == 0 else "failed")
        got = json.loads(out.read_text(encoding="utf-8")) if rc == 0 and out.is_file() else None
        for res in todo:
            rec = None if got is None else got.get(str(res.run_dir))
            if rec is None:
                res.errors.append(f"probe: no result (probe child exit {rc}, {out}); its "
                                  "traceback, if any, is on stderr")  # fmt: skip
            elif rec["error"] is not None:
                res.errors.append(rec["error"])
            else:
                res.probe_s, res.eval_load_s = rec["probe_s"], rec["eval_load_s"]
                if not rec["finite"]:
                    res.finite = False
                    res.errors.append("features, audit views or a probe head not finite")
                if res.eval_load_s is not None:  # a grid shape (step 5)
                    hb = _config_of(res.target.row.run_id).heartbeat_s
                    if res.eval_load_s > (limit := eval_load_limit_s(hb)):
                        res.errors.append(
                            f"eval load {res.eval_load_s:.1f} s > {limit:g} s ({EVAL_LOAD_SHARE:g} "
                            f"x (the queue's {q.HANG_S:g} s hang window - heartbeat_s {hb:g} s)): "
                            "the GPU stage's evaluation load beats only before and after, so "
                            "the queue would kill the run as hung"
                        )
            done = res.probe_s is not None
            state = f"{res.probe_s:.1f} s finite={res.finite}" if done else res.errors[-1]
            _say(f"{res.target.row.run_id} probe {state}")


def _doc(smoke: _Smoke, results: Sequence[_ShapeResult], det: dict | None, sdpa: dict | None,
         aborted: str | None) -> dict:  # fmt: skip
    clean = aborted is None and all(not r.errors for r in results)
    return {
        "commit": smoke.commit,
        "utc": utc_now(),
        "device": smoke.device,
        "steps": smoke.steps,
        "runs_root": str(smoke.runs_root),
        "shapes": [r.record() for r in results],
        "determinism_gpu": det,
        "sdpa_bitwise": sdpa,
        "aborted": aborted,
        "pass": clean and (det is None or det["passed"]) and (sdpa is None or sdpa["passed"]),
    }


def _write_result(out_path: Path, doc: dict) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, doc)
    written = json.loads(out_path.read_text(encoding="utf-8"))
    _say(f"wrote {out_path}: pass={written['pass']}")
    return written


def run_smoke(
    phase: str,
    *,
    device: str,
    steps: int = 50,
    runs_root: Path | None = None,
    data_root: Path | None = None,
    shapes: Sequence[Shape] | None = None,
    child_env_extra: Mapping[str, str] | None = None,
    out: Path | None = None,
    determinism_runner: DeterminismRunner | None = None,
    sdpa_runner: SdpaRunner | None = None,
) -> dict:
    """Run the phase smoke (module docstring); write and return ``results/smoke/{phase}.json``.

    ``device`` is ``"cuda"`` or ``"cpu"``, a string: this process never imports torch.
    ``runs_root`` defaults to ``runs/smoke/{phase}-{commit12}``, ``out`` to
    ``results/smoke/{phase}.json`` (relative paths: to the repository root). ``shapes`` (a
    non-empty subset of :func:`smoke_shapes`, in the order given), ``child_env_extra`` (merged
    over the queue's child environment), ``out``, ``determinism_runner`` (replaces
    :func:`run_determinism_child`) and ``sdpa_runner`` (replaces :func:`run_sdpa_child`; fakes
    let a CPU test drive the CUDA path) are test seams; ``tools/smoke.py`` exposes none of them.

    Raises :class:`SmokeRefused` before anything is launched when the request cannot run, and
    :class:`SmokePreflightRefused` when the first base run's preflight refuses (nothing is
    created). An exception once the shapes have started, ``KeyboardInterrupt`` included, leaves
    no child alive, writes the partial result (``aborted`` set, ``pass`` false) and propagates."""
    if device not in DEVICES:
        raise SmokeRefused(f"device must be one of {DEVICES}, got {device!r}")
    if not 1 <= steps <= run.SMOKE_STEPS_MAX:
        raise SmokeRefused(f"steps must be 1..{run.SMOKE_STEPS_MAX}, got {steps}")
    if device == "cuda" and phase not in sdpa_check.GRID_PHASES:
        # 06 §7.2: only a measured, reproducible record of a shape clears its attention-kernel
        # messages, and the SDPA check measures the grid phases' shapes only
        raise SmokeRefused(
            f"a CUDA smoke of {phase} is refused: P1 is complete (G3 passed); its pilot shapes "
            "are not in the SDPA-measured grid set "
            f"({', '.join(sdpa_check.GRID_PHASES)}), so nothing could clear their "
            "attention-kernel messages (06 §7.2). The CPU rehearsal (--device cpu) still runs"
        )
    commit = q.git_head(REPO_ROOT)
    root = repo_path(runs_root) if runs_root is not None else (
        REPO_ROOT / SMOKE_RUNS / f"{phase}-{commit[:12]}"
    )  # fmt: skip
    if not run.smoke_path_ok(root, REPO_ROOT):
        raise SmokeRefused(f"{root}: a smoke runs root must lie under runs/smoke (runner.run)")
    out_path = repo_path(out) if out is not None else REPO_ROOT / RESULTS / f"{phase}.json"
    targets = _plan(phase, shapes)
    for t in targets:
        if not repo_path(CONFIGS / "runs" / f"{t.row.run_id}.yaml").is_file():
            raise SmokeRefused(f"{t.shape}: base run {t.row.run_id} has no committed config")
        if os.path.lexists(root / t.row.run_id):  # a dangling symlink included
            raise SmokeRefused(
                f"{root / t.row.run_id} already exists (an earlier smoke at this commit?): "
                "a smoke trains fresh run directories only; move it away to re-run"
            )
    for name in (PROBE_DIR, *((DETERMINISM_DIR, SDPA_DIR) if device == "cuda" else ())):
        if os.path.lexists(root / name):
            raise SmokeRefused(f"{root / name} already exists: move it away to re-run")
    data_abs = repo_path(data_root) if data_root is not None else None
    env = {**q.child_env(commit, device=device), **(child_env_extra or {})}
    smoke = _Smoke(phase, device, steps, root, data_abs, env, commit)
    smoke.preflight(targets[0])  # nothing is created before it passes
    results = [_ShapeResult(t, root / t.row.run_id) for t in targets]
    _say(f"start: {len(targets)} {phase} shapes, {steps} steps, device {device}, "
         f"commit {commit}, runs root {root}")  # fmt: skip
    det: dict | None = None  # stays None on the CPU: the CPU variant runs in make check
    sdpa: dict | None = None  # stays None on the CPU: the CPU attention kernel differs
    judged = False  # the attention-kernel verdicts are given once, here or on abort
    current: _ShapeResult | None = None
    try:
        stopped_at = None
        for i, res in enumerate(results, start=1):
            _say(f"[{i}/{len(results)}] {res.target.shape} base run {res.target.row.run_id}")
            current = res
            if not smoke.train(res):
                stopped_at = res.target.row.run_id
                _say(f"{stopped_at}: a child refused ({res.errors[-1]}); stopping the smoke")
                break
            current = None
            state = "ok" if not res.errors else "; ".join(res.errors)
            _say(f"{res.target.row.run_id} trained {res.train_wall_s:.1f} s "
                 f"killed_mid_run={res.killed_mid_run} "
                 f"determinism_warnings={determinism_summary(res.determinism_warnings)}: {state}")  # fmt: skip
        current = None
        for res in results:
            if not res.exit_codes:
                res.errors.append(f"not run: the smoke stopped at {stopped_at} (a refusal)")
        smoke.probes(results)
        if device == "cuda":
            if stopped_at is None:
                _say(f"GPU resume-determinism test: pytest -m gpu {DETERMINISM_TEST}")
                det = determinism_gpu(root, phase=phase, commit=commit,
                                      budget_path=smoke.budget_path,
                                      runner=determinism_runner or run_determinism_child)  # fmt: skip
                kinds = det["determinism_warning_kinds"]
                _say(f"determinism_gpu passed={det['passed']} {det['wall_s']:.1f} s, "
                     f"{det['determinism_warnings']} determinism warnings "
                     f"(attention_kernel {kinds[ATTENTION_KERNEL]}, other {kinds['other']})")  # fmt: skip
                _say(f"SDPA bitwise check: python -m {sdpa_check.MODULE} --phase {phase}")
                sdpa = sdpa_bitwise(root, phase=phase, device=device, commit=commit,
                                    budget_path=smoke.budget_path, env=smoke.env,
                                    runner=sdpa_runner or run_sdpa_child)  # fmt: skip
                _say(_sdpa_line(sdpa))
            else:
                det = _not_run(f"the smoke stopped at {stopped_at} (a refusal)")
                sdpa = _sdpa_not_run(f"the smoke stopped at {stopped_at} (a refusal)")
        judged = True
        _judge_attention(results, sdpa)
    except BaseException as e:
        # No child is left alive here: run_attempt and _run_bounded kill their child's group
        # on the way out. Keep what was measured, mark what was not, write, re-raise.
        aborted = _one_line(e)
        for res in results:
            if res.errors or res.probe_s is not None:
                continue  # its verdict stands
            if res is current or res.exit_codes:
                res.errors.append(f"aborted: {aborted}")
            else:
                res.errors.append(f"not run: the smoke was aborted ({aborted})")
        if device == "cuda" and det is None:
            det = _not_run(f"the smoke was aborted ({aborted})")
        if device == "cuda" and sdpa is None:
            sdpa = _sdpa_not_run(f"the smoke was aborted ({aborted})")
        if not judged:
            _judge_attention(results, sdpa)
        _say(f"aborted ({aborted}): writing the partial result")
        _write_result(out_path, _doc(smoke, results, det, sdpa, aborted))
        raise
    return _write_result(out_path, _doc(smoke, results, det, sdpa, None))


if __name__ == "__main__":
    # Run the canonical module, not this ``__main__`` copy (as runner.run does): the probe
    # child's classes and constants are then the ones every other module imports.
    from jepa_mu.runner.smoke import main as _main

    raise SystemExit(_main())
