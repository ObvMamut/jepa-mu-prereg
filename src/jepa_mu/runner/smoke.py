"""``runner.smoke``: the phase smoke test, a phase's first GPU contact (06:533-540; digest 06 §2.2;
plan Task 15b; rulings R1, R12, R15, R17).

What it is for
--------------
"A phase may not start until its smoke test passed on the exact commit that will run it"
(06:538-540). Before days of unattended training, every model *shape* the phase will train runs
for a few dozen steps through exactly the path the real runs take, so that a crash, a NaN, an
out-of-memory or a broken resume shows up in minutes, not at hour 30. A shape is
``(pool_slug, backbone, arm)``: the data's tokenizer and mask spec, the model family and the
training arm fix the code path and the memory footprint; seeds, LRs and horizons do not.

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
   ``val_metric`` in ``train_log.csv`` is finite and the run stopped at its horizon; on CUDA the
   run-wide ``train_summary.peak_vram_bytes`` is within the envelope (below).
4. **Features and one probe fit**, in this process, from the run's ``primary.pt``: pooled
   features (``eval.features.encode_pooled``) of the medprobe set and of the validation split, and
   ONE linear probe fit (``eval.linear_probe.fit``, LR :data:`PROBE_LR`, probe seed 0) on the
   medprobe features, scored on val. Only finiteness and seconds are kept: P1 records no benefit
   numbers, and the test split is never read (R15; ``train.data.load_train_data`` loads train and
   val only).

Why the probe step comes after *all* the children
-------------------------------------------------
Each child's preflight checks that the GPU is idle (PF10: ``nvidia-smi --query-compute-apps``
lists nothing). Feature extraction on CUDA gives this process a CUDA context, which would then
appear in that list and refuse every later child; on this laptop even a CPU optimizer step
creates one while a GPU is visible (tests/conftest.py). So the training phase makes no torch
call (this module imports no torch at its top level), and the probes run once every child has
finished, one dataset load per ``(pool_slug, dataset)``.

The GPU resume-determinism test (CUDA only)
-------------------------------------------
Digest 06 D13: "CPU variant in ``make check`` + GPU variant in the P1 smoke; both exclude timing
columns". After the shapes and the probes, a CUDA smoke runs the ``cuda`` variant of
``tests/train/test_train_resume.py`` (two processes, a kill after the epoch-2 checkpoint, a
resume, bitwise equality with an uninterrupted run) as
``uv run --frozen --offline --no-sync python -I -m pytest -m gpu -q <that file>``, in the
queue's minimal environment plus ``JEPA_MU_ALLOW_CUDA_TESTS=1``. Its pytest temporary directory
and log live under ``<runs root>/determinism-gpu/``. The result is
``determinism_gpu: {passed, wall_s, determinism_warnings, exit_code, log, errors}``.
``determinism_warnings`` counts the ``determinism_warning`` events its training processes
recorded (``train.loop``: an op that ran without a deterministic kernel under ``warn_only``).
``passed`` needs pytest exit 0 *and* a JUnit report with at least one test passed and none
skipped, failed or errored. A skipped test (no CUDA in the child) is not a pass. The smoke
passes only if it passed. Its wall time is one ledger row. On the CPU it is ``null``: the
CPU variant runs in ``make check``. It is not run when a child refused (the smoke stopped).

VRAM, budget, refusals
----------------------
* VRAM: on CUDA ``peak_vram_bytes <= max(planning peak, 3.3 GiB)`` (the controller's ruling). The
  planning peaks of 01 §7 are all below the 3.3 GiB envelope of prereg §12.2 (largest: B3 Arm P,
  1.82 GiB), so the limit is the envelope for every shape. On the CPU the peak is ``null``.
* Budget: on CUDA every child attempt (killed ones included) is one ledger row in
  ``results/budget.csv``, run id ``{phase}-smoke``, category ``reserve/phase-smoke``, its
  ``CLOCK_MONOTONIC`` wall time. So is the determinism test, with ``cuda_gpu_s`` 0, because
  nothing meters its CUDA seconds. The CPU charges nothing.
* A child that *refuses* (R17 exit 2, 3, 4 or 6) stops the smoke: the refusal is a fact about
  the code, the data or the environment, and every later shape would refuse the same way (e.g.
  PF11 before ``results/env_baseline.json`` is recorded). A crash or a failed check fails its
  shape and the smoke moves on, so one result names every broken shape.

Where it writes
---------------
Run directories under ``runs/smoke/{phase}-{commit12}/`` (the only place ``--smoke-steps`` may
train, ``runner.run``); an existing run directory there is refused, never reused, because a
leftover checkpoint would turn child 1 into a replay (so is an existing ``determinism-gpu/`` on
CUDA). The result is ``results/smoke/{phase}.json``, written atomically whether or not it
passed: ``{commit, utc, device, steps, runs_root, shapes: [...], determinism_gpu, pass}``, one
``shapes`` entry per planned shape (``pool_slug, backbone, arm, base_run_id, finite, resumed,
killed_mid_run, peak_vram_bytes, train_wall_s, probe_s, exit_codes, errors``; ``errors`` empty =
the shape passed).
``killed_mid_run`` is true when child 1 was still running (training, or its stop phase after the
stopping checkpoint) when the kill landed, false when it had already exited; ``train_wall_s`` is
both children's wall time, startup and preflight included; ``probe_s`` is step 4 without the
shared data load. ``run_smoke`` returns what it wrote, read back.

The shape list (:func:`smoke_shapes`)
-------------------------------------
The unique ``(pool_slug, backbone, arm)`` of the train rows of ``configs/queues/{phase}a.csv``, in
first-appearance order, plus, for P1, each slot's ``(slot, "b1", "sup")``, the shape of the p1b
Arm S plateau pilots (generated mid-P1, so absent from p1a), when the queue does not already
have it. The base run of a shape is its ``-shape`` run when the queue has one, else its first
train row (an added S-pilot shape: its p1b run id, whose config must exist by then).
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

from jepa_mu.runner import budget, run
from jepa_mu.runner import queue as q
from jepa_mu.runner.p1 import P1_SLOTS
from jepa_mu.runner.plan import RunId, parse_run_id
from jepa_mu.runner.resolve import CONFIGS, REPO_ROOT, read_run_config, repo_path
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
# prereg §12.2 "The VRAM envelope" (analysis.p1.VRAM_LIMIT_GIB; restated: that module imports torch)
VRAM_ENVELOPE_GIB = 3.3
# A smoke run stops at its horizon: max_steps = N, or, where the config's max_epochs * spe < N
# (a 1-epoch shape config on a small dataset), its epoch horizon, which train.loop names
# epoch_cap for Arm P and hard_ceiling for Arm S (R11).
HORIZON_STOPS = frozenset({"max_steps", "epoch_cap", "hard_ceiling"})
PROBE_LR_INDEX, PROBE_SEED_INDEX = 1, 0  # eval.protocol: PROBE_LRS[1] = 1e-3, PROBE_SEEDS[0] = 0
CKPT_LAST = Path("ckpt") / "last.pt"  # train.checkpoint CKPT_DIR / LAST


class SmokeRefused(ValueError):
    """The smoke cannot start as asked; nothing was launched."""


@dataclass(frozen=True)
class SmokeTarget:
    """One shape and its base run's queue row."""

    shape: Shape
    row: q.QueueRow


# --------------------------------------------------------------------------- the shape list


def _shape_of(run_id: str) -> Shape:
    cfg = read_run_config(CONFIGS / "runs" / f"{run_id}.yaml")
    return (cfg.run.pool_slug, cfg.run.backbone, cfg.run.arm)


def _targets_from_rows(phase: str, rows: Sequence[q.QueueRow]) -> list[SmokeTarget]:
    by_shape: dict[Shape, list[q.QueueRow]] = {}
    for row in rows:
        if row.kind == "train":
            by_shape.setdefault(_shape_of(row.run_id), []).append(row)
    targets = []
    for shape, members in by_shape.items():
        shaped = [r for r in members if parse_run_id(r.run_id).suffix == "shape"]
        targets.append(SmokeTarget(shape, (shaped or members)[0]))
    if phase == "p1":
        for slot in P1_SLOTS:  # the p1b S-pilot shape (pool_slug = dataset for a slot's runs)
            shape = (slot, "b1", "sup")
            if shape not in by_shape:
                run_id = str(RunId("p1", slot, "b1", "sup", 0))
                row = q.QueueRow(order=-1, run_id=run_id, kind="train", depends_on=(),
                                 max_resumes=0, budget_category=CATEGORY)  # fmt: skip
                targets.append(SmokeTarget(shape, row))
    return targets


def smoke_targets(phase: str) -> list[SmokeTarget]:
    """The phase's shapes with their base runs (module docstring)."""
    path = repo_path(CONFIGS / "queues" / f"{phase}a.csv")
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no queue file for phase {phase!r}")
    return _targets_from_rows(phase, q.read_queue(path))


def smoke_shapes(phase: str) -> list[Shape]:
    """The unique ``(pool_slug, backbone, arm)`` the phase trains, first-appearance order."""
    return [t.shape for t in smoke_targets(phase)]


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


def run_attempt(
    argv: Sequence[str], env: Mapping[str, str], run_dir: Path, *, kill_at_checkpoint: bool
) -> _Attempt:
    """One child: with ``kill_at_checkpoint``, ``SIGKILL`` its group as soon as
    ``ckpt/last.pt`` exists (or let it exit first); else run it to completion. Either way a
    child alive after :data:`CHILD_TIMEOUT_S` is killed. Then whatever is left of the group is
    killed, and the call waits until no live member remains, for at most :data:`GROUP_GRACE_S`
    (``runner.queue.empty_group``). ``group_gone`` says whether that happened. The caller launches
    the next child only when it did, so that child never races a writer of the run, and on CUDA
    never meets a dying context in its PF10 check."""
    run_dir = Path(run_dir)
    t0, start_utc = time.monotonic(), utc_now()
    proc = launch_child(argv, env, run_dir)
    deadline = t0 + CHILD_TIMEOUT_S
    killed = timed_out = False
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
        try:
            rc = proc.wait(timeout=CHILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            timed_out = True
            _killpg(proc.pid)
            rc = proc.wait()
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


def determinism_command(basetemp: Path, junit: Path) -> list[str]:
    """The pytest run of the GPU resume-determinism variant (module docstring). ``--basetemp``
    puts the test's run directories where their warnings can be counted; ``--junitxml`` tells a
    skip from a pass; ``-p no:cacheprovider`` keeps pytest from writing into the repository."""
    return [
        "uv", "run", "--frozen", "--offline", "--no-sync", "python", "-I", "-m", "pytest",
        "-m", "gpu", "-q", str(DETERMINISM_TEST), "-p", "no:cacheprovider",
        f"--basetemp={basetemp}", f"--junitxml={junit}",
    ]  # fmt: skip


def determinism_env(commit: str) -> dict[str, str]:
    """The queue's minimal CUDA child environment plus the opt-in of tests/conftest.py."""
    return {**q.child_env(commit, device="cuda"), ALLOW_CUDA_TESTS_ENV: "1"}


def run_determinism_child(argv: Sequence[str], env: Mapping[str, str], log: Path) -> int:
    """The default :data:`DeterminismRunner`: like a smoke child (cwd = repo root, stdin closed,
    output to ``log``, its own session), at most :data:`DETERMINISM_TIMEOUT_S`, then the group
    emptied. A timed-out run returns the kill's ``-SIGKILL``."""
    with open(log, "ab") as out:
        proc = subprocess.Popen(
            list(argv),
            cwd=REPO_ROOT,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        rc = proc.wait(timeout=DETERMINISM_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        _killpg(proc.pid)
        rc = proc.wait()
    q.empty_group(proc.pid, grace_s=GROUP_GRACE_S)
    return rc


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


def count_determinism_warnings(basetemp: Path) -> int:
    """The ``determinism_warning`` events of every run directory under ``basetemp``."""
    return sum(
        e.get("kind") == DETERMINISM_EVENT
        for path in sorted(Path(basetemp).rglob("events.jsonl"))
        for e in _read_events(path)
    )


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
    return {
        "passed": passed,
        "wall_s": wall_s,
        "determinism_warnings": count_determinism_warnings(basetemp),
        "exit_code": rc,
        "log": str(log),
        "errors": errors,
    }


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


def trained_checks(run_dir: Path, device_type: str) -> tuple[dict, list[str]]:
    """``({finite, resumed, peak_vram_bytes}, errors)`` for a shape's run directory after child
    2 (module docstring, step 3). ``finite`` covers the logged losses and the stop reason; the
    probe step adds the features' finiteness."""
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
    finite = bool(rows) and all(
        _finite_cell(r["train_loss"]) and _finite_cell(r["val_metric"]) for r in rows
    )
    if not finite:
        errors.append(f"train_log.csv: {len(rows)} rows, a train_loss or val_metric not finite")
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


def probe_shape(run_dir: Path, data: TrainData, *, device: torch.device) -> dict:
    """Step 4 (module docstring): ``{finite, probe_s}`` for the run's ``primary.pt``. Needs TF32
    off (``encode_pooled`` refuses otherwise); the val score is computed and discarded."""
    import numpy as np
    import torch

    from jepa_mu.eval.features import encode_pooled
    from jepa_mu.eval.linear_probe import correct, fit, probe_rngs
    from jepa_mu.eval.protocol import PROBE_LRS, PROBE_SEEDS
    from jepa_mu.models.encoders import build_encoder
    from jepa_mu.models.recipes import load_recipe
    from jepa_mu.utils.seeding import Arm

    t0 = time.perf_counter()
    cfg = read_run_config(Path(run_dir) / run.RUN_CONFIG)
    encoder = build_encoder(load_recipe(cfg.run.backbone, root=repo_path(CONFIGS / "backbones")),
                            data.spec)  # fmt: skip
    weights = torch.load(Path(run_dir) / "primary.pt", map_location="cpu", weights_only=True)
    encoder.load_state_dict(weights["encoder"], strict=True)  # the online encoder, both arms
    encoder.to(device)
    idx = torch.from_numpy(data.medprobe_idx)
    z_med = encode_pooled(encoder, data.train.values[idx], device=device)
    z_val = encode_pooled(encoder, data.val.values, device=device)
    rngs = probe_rngs(cfg.run.cell_int, Arm[cfg.run.arm.upper()], cfg.run.seed,
                      PROBE_SEEDS[PROBE_SEED_INDEX])  # fmt: skip
    head = fit(z_med, data.train.y[idx].numpy(), data.n_classes, PROBE_LRS[PROBE_LR_INDEX], rngs)
    correct(head, z_val, data.val.y.numpy())  # train -> val; the count is not kept
    finite = bool(
        np.isfinite(z_med).all()
        and np.isfinite(z_val).all()
        and all(bool(torch.isfinite(p).all()) for p in head.parameters())
    )
    return {"finite": finite, "probe_s": time.perf_counter() - t0}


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
    exit_codes: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    trained: bool = False  # child 2 finished cleanly: the probe step may run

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
    return picked


def _refusal(a: _Attempt) -> bool:
    return not a.killed and not a.timed_out and a.rc in run.REFUSAL_CODES


class _Smoke:
    def __init__(self, phase, device, steps, runs_root, data_root, env, commit) -> None:
        self.phase, self.device, self.steps = phase, device, steps
        self.runs_root, self.data_root, self.env, self.commit = runs_root, data_root, env, commit
        self.budget_path = REPO_ROOT / BUDGET

    def charge(self, res: _ShapeResult, child: int, a: _Attempt) -> None:
        if self.device.type != "cuda":
            return  # the CPU charges nothing
        if child == 1 and a.killed:
            outcome = "interrupted"
        else:
            outcome = "done" if a.rc == 0 else "failed"
        charge_attempt(self.budget_path, phase=self.phase, commit=self.commit,
                       run_id=res.target.row.run_id, child=child, wall_s=a.wall_s,
                       cuda_gpu_s=float(a.status.get(run.F_CUDA_GPU_S) or 0.0),
                       start_utc=a.start_utc, outcome=outcome)  # fmt: skip

    def train(self, res: _ShapeResult) -> bool:
        """Children 1 and 2 of one shape, then the checks; False when a child refused (the
        smoke stops)."""
        ops = {"device": self.device.type, "data_root": self.data_root, "runs_root": self.runs_root}
        argv = [*q.child_command(res.target.row, **ops), run.SMOKE_STEPS_FLAG, str(self.steps)]
        res.run_dir.mkdir(parents=True)
        walls = []
        for child in (1, 2):
            a = run_attempt(argv, self.env, res.run_dir, kill_at_checkpoint=child == 1)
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
        fields, errors = trained_checks(res.run_dir, self.device.type)
        res.finite, res.resumed = fields["finite"], fields["resumed"]
        res.peak_vram_bytes = fields["peak_vram_bytes"]
        res.errors += errors
        res.trained = not res.errors and (res.run_dir / "primary.pt").is_file()
        return True

    def probes(self, results: Sequence[_ShapeResult]) -> None:
        """Step 4 for every cleanly trained shape, one data load per (pool_slug, dataset)."""
        from jepa_mu.data.registry import DEFAULT_DATA_ROOT
        from jepa_mu.train.data import load_train_data

        data_root = self.data_root or DEFAULT_DATA_ROOT
        todo = []
        for res in results:
            if res.trained:
                cfg = read_run_config(res.run_dir / run.RUN_CONFIG)
                todo.append(((cfg.run.pool_slug, cfg.run.dataset), res))
        todo.sort(key=lambda kr: kr[0])
        for key, group in groupby(todo, key=lambda kr: kr[0]):
            data = load_train_data(*key, data_root)  # train and val only (R15)
            for _, res in group:
                out = probe_shape(res.run_dir, data, device=self.device)
                res.probe_s = out["probe_s"]
                if not out["finite"]:
                    res.finite = False
                    res.errors.append("medprobe/val features or the probe head not finite")
                _say(f"{res.target.row.run_id} probe {res.probe_s:.1f} s finite={res.finite}")
            del data
        import torch

        if torch.cuda.is_initialized():  # hand the cached blocks back before the determinism test
            torch.cuda.empty_cache()


def run_smoke(
    phase: str,
    *,
    device: torch.device,
    steps: int = 50,
    runs_root: Path | None = None,
    data_root: Path | None = None,
    shapes: Sequence[Shape] | None = None,
    child_env_extra: Mapping[str, str] | None = None,
    out: Path | None = None,
    determinism_runner: DeterminismRunner | None = None,
) -> dict:
    """Run the phase smoke (module docstring); write and return ``results/smoke/{phase}.json``.

    ``runs_root`` defaults to ``runs/smoke/{phase}-{commit12}``, ``out`` to
    ``results/smoke/{phase}.json`` (relative paths: to the repository root). ``shapes`` (a
    subset of :func:`smoke_shapes`, in the order given), ``child_env_extra`` (merged over the
    queue's child environment), ``out`` and ``determinism_runner`` (replaces
    :func:`run_determinism_child`; a fake lets a CPU test drive the CUDA path) are test seams;
    ``tools/smoke.py`` exposes none of them. :class:`SmokeRefused` before anything is launched
    when the request cannot run."""
    if not 1 <= steps <= run.SMOKE_STEPS_MAX:
        raise SmokeRefused(f"steps must be 1..{run.SMOKE_STEPS_MAX}, got {steps}")
    commit = q.git_head(REPO_ROOT)
    root = repo_path(runs_root) if runs_root is not None else (
        REPO_ROOT / SMOKE_RUNS / f"{phase}-{commit[:12]}"
    )  # fmt: skip
    if not run.smoke_root_ok(root, REPO_ROOT):
        raise SmokeRefused(f"{root}: a smoke runs root must lie under runs/smoke (runner.run)")
    out_path = repo_path(out) if out is not None else REPO_ROOT / RESULTS / f"{phase}.json"
    targets = _plan(phase, shapes)
    for t in targets:
        if not repo_path(CONFIGS / "runs" / f"{t.row.run_id}.yaml").is_file():
            raise SmokeRefused(f"{t.shape}: base run {t.row.run_id} has no committed config")
        if (root / t.row.run_id).exists():
            raise SmokeRefused(
                f"{root / t.row.run_id} already exists (an earlier smoke at this commit?): "
                "a smoke trains fresh run directories only; move it away to re-run"
            )
    if device.type == "cuda" and (root / DETERMINISM_DIR).exists():
        raise SmokeRefused(f"{root / DETERMINISM_DIR} already exists: move it away to re-run")
    data_abs = repo_path(data_root) if data_root is not None else None
    env = {**q.child_env(commit, device=device.type), **(child_env_extra or {})}
    smoke = _Smoke(phase, device, steps, root, data_abs, env, commit)
    results = [_ShapeResult(t, root / t.row.run_id) for t in targets]
    _say(f"start: {len(targets)} {phase} shapes, {steps} steps, device {device.type}, "
         f"commit {commit}, runs root {root}")  # fmt: skip
    stopped_at = None
    for i, res in enumerate(results, start=1):
        _say(f"[{i}/{len(results)}] {res.target.shape} base run {res.target.row.run_id}")
        if not smoke.train(res):
            stopped_at = res.target.row.run_id
            _say(f"{stopped_at}: a child refused ({res.errors[-1]}); stopping the smoke")
            break
        state = "ok" if not res.errors else "; ".join(res.errors)
        _say(f"{res.target.row.run_id} trained {res.train_wall_s:.1f} s "
             f"killed_mid_run={res.killed_mid_run}: {state}")  # fmt: skip
    for res in results:
        if not res.exit_codes:
            res.errors.append(f"not run: the smoke stopped at {stopped_at} (a refusal)")
    smoke.probes(results)
    det = None  # the CPU: the CPU variant runs in make check
    if device.type == "cuda":
        if stopped_at is None:
            _say(f"GPU resume-determinism test: pytest -m gpu {DETERMINISM_TEST}")
            det = determinism_gpu(root, phase=phase, commit=commit, budget_path=smoke.budget_path,
                                  runner=determinism_runner or run_determinism_child)  # fmt: skip
            _say(f"determinism_gpu passed={det['passed']} {det['wall_s']:.1f} s, "
                 f"{det['determinism_warnings']} determinism warnings")  # fmt: skip
        else:
            det = {"passed": False, "wall_s": None, "determinism_warnings": None,
                   "exit_code": None, "log": None,
                   "errors": [f"not run: the smoke stopped at {stopped_at} (a refusal)"]}  # fmt: skip
    doc = {
        "commit": commit,
        "utc": utc_now(),
        "device": device.type,
        "steps": steps,
        "runs_root": str(root),
        "shapes": [r.record() for r in results],
        "determinism_gpu": det,
        "pass": all(not r.errors for r in results) and (det is None or det["passed"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_path, doc)
    written = json.loads(out_path.read_text(encoding="utf-8"))
    _say(f"wrote {out_path}: pass={written['pass']}")
    return written
