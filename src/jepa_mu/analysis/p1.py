"""P1 pilot analysis: epoch rates, the micro-batch choice, the tabular time-caps, the G2 verdict and
the R16 eval-timing pass (digest 05 §1.6-§1.8, 06 §2.2; plan Task 15a; rulings R12, R13, R15, R16).

P1 produces no endpoints. It measures what gate 3 needs to plan the grid on *this* GPU, and it
runs the G2 smoke pair. This module turns finished P1 run directories into those numbers. It only
reads run directories (no log is repaired, nothing is trained), and it imports neither the
training loop: they write the files below, and their formats are the contract. The runner's
passive modules are imported (``runner.budget``, ``runner.resolve``, ``runner.plan``), and so are
``runner.queue.read_queue`` and ``runner.run.read_status``, for ``p1_complete``: a state is read
through the runner's own readers, never re-parsed here. The dependency runs one way, or it would be
an import cycle: the run path (queue, run, budget, throughput) imports only
``analysis.results_io``; ``runner.grid`` also reads the G3 record and frozen readings
(``tests/test_phase3_guards.py``).

What a run directory holds (what is read here)
----------------------------------------------
* ``config.yaml``: run.py's copy of the committed config, read with ``read_run_config``. The
  directory name must be its ``run_id``.
* ``train_summary.json``: ``stopped_by``, ``epochs_trained``, ``steps``, ``spe`` and
  ``peak_vram_bytes`` (``None`` on the CPU) are read.
* ``train_log.csv``: one row per epoch. ``epoch``, ``step``, ``train_loss``, ``val_metric``,
  ``epoch_wall_s`` and the components ``t_train_s, t_val_s, t_snap_s, t_ckpt_s, t_other_s`` are
  read. A non-finite float is an empty field. The loop's timing contract (Task 9, controller
  ruling): row e is appended *before* epoch e's checkpoint, so ``epoch_wall_s(e)`` is the time
  between consecutive row appends and contains epoch e-1's checkpoint, whose duration is
  ``t_ckpt_s(e)``; ``t_snap_s(e)`` times the cadence snapshots (roles ``quarter`` / ``every5``)
  taken inside epoch e before its row, never the step-0 and never the final snapshot.
* ``events.jsonl``: the ``stop`` event (``stopped_by, epoch, step, ckpt_s, final_snapshot_s``) of
  a shape run, for the stop-time checkpoint and final snapshot, which come after the last row.
* ``mediators.jsonl``: ``asdict(Snapshot) | {"encoder": "online"}`` per line, non-finite floats as
  null (plus a ``nonfinite`` key). The rows are rebuilt into ``Snapshot`` objects and summarized by
  ``mediators.snapshots.trajectory_summary``; the slope and the counts are never re-implemented.
* ``step0_mu.json``: only ``class_agrees`` is read.
* ``meta.json``: only ``smoke_steps`` is read. A run trained with ``runner.run --smoke-steps``
  (the phase smoke) has its horizon cut, so none of its numbers is a P1 measurement. Every entry
  point here (``p1_rates``, ``shape_rate``, ``g2_verdict``, ``eval_timing``) refuses such a
  directory with a ``ValueError`` that names it, rather than skipping it. A silently skipped
  directory would make a rates file or a verdict look complete when it is not.
* ``primary.pt``: weights only, ``{name: state_dict}``; the online encoder is under ``"encoder"``.

Steady state (R13)
------------------
A run's rate is the **median full-protocol epoch wall time over epochs 6..N**, where the full
protocol is the logged ``epoch_wall_s``: training, validation, snapshots and checkpoint I/O (a
row carries the previous epoch's checkpoint, so every epoch's work is counted exactly once). Why
not the mean, and why from epoch 6: epochs 1-5 each carry 4 quarter-epoch snapshots (prereg
§10.5) and the first epoch also starts the loader workers, so they are slower by construction;
after epoch 5 a snapshot comes every 5 epochs and a checkpoint every >= 600 s, and the median is
robust to those occasional heavy epochs. The full-run mean, the epochs-1-5 mean and the longest
epoch are recorded beside it, so gate 3 can see what the median leaves out. A run that stopped
before epoch 6 has no steady state (``None``); its other values still stand (a non-finite loss
does not void the s/epoch measured before it, A12).

The shape-pass projection
-------------------------
A shape run trains ``min(200, spe)`` steps of one epoch, then validates once, snapshots (Arm P)
and writes one checkpoint (R12). It is one sample of a full-protocol epoch, scaled to the whole
epoch. Its only row has no checkpoint in it (there is no epoch 0), and its checkpoint and final
snapshot happen at stop, after the row, so those two durations come from the ``stop`` event::

    per_step_s = (t_train_s + t_other_s) / steps       # data loading rides with the steps
    snap_s     = t_snap_s / (cadence snapshot records with 0 < step <= steps)
               = stop.final_snapshot_s                 # when the epoch held no cadence snapshot
    ckpt_s     = stop.ckpt_s
    epoch_s    = per_step_s * spe + t_val_s + snap_s + ckpt_s

so one validation, one snapshot and one checkpoint write are charged to every projected epoch.
That is the literal "one timed full-protocol measurement" of 05:428-436, and it is conservative
next to a timing run's median epoch, which usually carries neither a snapshot nor a checkpoint.
A record counts as a cadence snapshot when its roles include ``quarter`` or ``every5``; a
``final`` (or ``primary``) record on a step of its own is not in ``t_snap_s`` and is not counted.
Arm S runs log no snapshots, so their ``snap_s`` is 0.

The rates file
--------------
``p1_rates`` rewrites ``results/p1/p1_rates.csv`` from scratch on every call (sorted rows, one
atomic write), so re-running it over the same run directories gives the same bytes, and a newly
finished run appears exactly once. It is keyed ``(dataset, backbone, arm, micro_batch)``. Rows
come from the measurement kinds only: ``timing`` and ``smoke`` (steady state) and ``shape``
(projection). Arm S plateau pilots (``s_pilot``) measure a plateau epoch, not a rate, and would
collide with the b1 ``sup`` shape key, so they are left to gate 3's own reader. The smoke pair
shares one key (same data, model and micro-batch; the runs differ only in gain, R3): its
epochs 6..75 are pooled into one median. Runs without a ``train_summary.json`` are still running
or never finished and are skipped; a shape run that stopped any other way than at its horizon
measured no full protocol and is skipped too.

The micro-batch and the tabular time-cap
----------------------------------------
The micro-batch is the largest of 256, 128, 64 whose **measured peak allocated memory is <= 3.3
GiB** (prereg §12.2 "The VRAM envelope", A12; GiB = 2**30 bytes). The tabular time-cap of a slot
is ``runner.budget.tabular_time_cap`` over its three families' Arm P (``jepa``) epoch times, the
"projected full-protocol epoch time, validation included" of the epoch-cap row (pr:1970), at the
chosen micro-batch; ``None`` = below 50 epochs = infeasible. A14's late-window clause (a timing
pass >= 40 min uses its own late throughput instead of / D) is not applied here: the 30-epoch
tabular timing runs are far shorter, and gate 3 owns the projection. ``late_window_epoch_s``
below is the reader gate 3 calls for it (RD-D6); it changes none of the numbers computed here.

G2 (prereg §6.2, verbatim)
--------------------------
"G2 passes iff both smoke runs finish 75 epochs with finite losses, **and** ``-muhi``'s
early-rank slope (epochs 0-5) is greater than ``-mulo``'s, **and** ``-muhi``'s realized unstable
count at epoch 5 is greater than ``-mulo``'s."

* *Finished* = ``epochs_trained == 75``, ``stopped_by == "epoch_cap"``, and ``train_log.csv`` holds
  epochs 1..75 with every ``train_loss`` and ``val_metric`` finite.
* *Slope* = ``trajectory_summary(...)["early_rank_slope"]``, the OLS slope of centred RankMe over
  the finite snapshots with 0 <= step/spe <= 5.
* *Count* = ``trajectory_summary(...)["realized_unstable_count"]`` (kappa = 1, t = end of epoch 5);
  ``None`` when the step-0 or the epoch-5 snapshot is missing or non-finite, never 0.
* Both comparisons are strict (``muhi > mulo``): a tie fails. ``class_agrees`` from each run's
  ``step0_mu.json`` is recorded and **never gates** (05:483-487: a disagreement is recorded, "never
  a reason to re-seed").

The verdict gates on exactly those three conditions: it passes iff ``reasons`` is empty. A
slope or a count that cannot be computed cannot be "greater", so it is a reason too. Reason codes
(stable; ``<role>`` is ``mulo`` or ``muhi``):

============================  ================================================================
``not_finished_<role>``       the run did not finish (always with one or more of the next five)
``no_summary_<role>``         ``train_summary.json`` is missing
``epochs_not_75_<role>``      ``epochs_trained != 75``
``not_epoch_cap_<role>``      ``stopped_by != "epoch_cap"``
``log_not_75_epochs_<role>``  ``train_log.csv`` is missing or its epochs are not exactly 1..75
``nonfinite_loss_<role>``     a ``train_loss`` or ``val_metric`` is empty or non-finite
``slope_undefined_<role>``    the early-rank slope is NaN (fewer than 2 finite points, no summary)
``count_undefined_<role>``    the realized count is ``None``
``slope_not_greater``         both slopes defined and ``muhi <= mulo``
``count_not_greater``         both counts defined and ``muhi <= mulo``
============================  ================================================================

``notes`` records what the ledger should see but the frozen rule does not gate on (controller
ruling, frozen §6.2): ``slope_points_<role>``, the slope was fitted on a number of distinct finite
points other than the pinned cadence's (step 0 plus 20 quarter steps: 21 for spe >= 4).

Passing the two directories in the wrong order, or a directory that is not the named smoke run,
raises ``ValueError``: that is a caller error, not a gate outcome.

Eval timing (R16, measurement only)
-----------------------------------
On a smoke run's ``primary.pt`` (its best-epoch weights): pooled extraction of the train and
validation splits, then the 9 linear CPU fits (3 LRs x 3 probe seeds) on train scored on val,
timed. R16 says "final checkpoints"; the timing does not depend on the weight values, so the
weights-only file written at stop is the one loaded. Only seconds come back; the probe's
accuracies are discarded, and the test split is never read (R15).
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import get_args

import torch

from jepa_mu.eval.features import encode_pooled
from jepa_mu.eval.linear_probe import run_protocol
from jepa_mu.mediators.snapshots import SLOPE_EPOCHS, Snapshot, snapshot_steps, trajectory_summary
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import RECIPE_NAMES, load_recipe
from jepa_mu.runner.budget import tabular_time_cap
from jepa_mu.runner.plan import parse_run_id
from jepa_mu.runner.queue import DONE_STATES, read_queue
from jepa_mu.runner.resolve import CONFIGS, RunConfig, read_run_config, repo_path
from jepa_mu.runner.run import read_status
from jepa_mu.train.data import TrainData
from jepa_mu.train.stopping import StopReason
from jepa_mu.utils.log import atomic_write_bytes, complete_lines, encode_csv_line, format_cell
from jepa_mu.utils.seeding import Arm

CONFIG = "config.yaml"
SUMMARY = "train_summary.json"
TRAIN_LOG = "train_log.csv"
MEDIATORS = "mediators.jsonl"
EVENTS = "events.jsonl"
STEP0_MU = "step0_mu.json"
META = "meta.json"
SMOKE_STEPS_KEY = "smoke_steps"  # runner.run's meta.json key for a --smoke-steps run
PRIMARY = "primary.pt"
ONLINE_ENCODER = "encoder"  # the online encoder's key in primary.pt

STEADY_FROM_EPOCH = 6  # R13: median over epochs 6..N
GIB = 2**30
VRAM_LIMIT_GIB = 3.3  # prereg §12.2: measured peak allocated memory <= 3.3 GiB (A12)
MICRO_BATCHES = (256, 128, 64)  # prereg A21: 256, OOM fallback 128 (or 64)
G2_EPOCHS = 75  # prereg §6.2: "both smoke runs finish 75 epochs"
G2_ROLES = ("mulo", "muhi")

RATE_KINDS = ("timing", "smoke", "shape")
SHAPE_STOPS = frozenset({"max_steps", "epoch_cap"})  # spe <= 200: the horizon is the epoch
STOP_FIELDS = ("stopped_by", "epoch", "step", "ckpt_s", "final_snapshot_s")  # Task 9 stop event
CADENCE_ROLES = frozenset({"quarter", "every5"})  # the snapshots t_snap_s times (Task 9)
RATE_KEY = ("dataset", "backbone", "arm", "micro_batch")
RATE_COLUMNS = (
    *RATE_KEY,
    "domain",
    "kind",
    "run_ids",
    "stopped_by",
    "spe",
    "epoch_s",  # timing/smoke: steady-state median; shape: the projection
    "epoch_s_mean",
    "epoch_s_mean_1_5",
    "epoch_s_max",
    "n_epochs",
    "per_step_s",
    "val_s",
    "snap_s",
    "ckpt_s",
    "peak_vram_bytes",
)
DEFAULT_RATES = Path("results/p1/p1_rates.csv")
EVAL_TIMING_KEYS = ("load_s", "extract_train_s", "extract_val_s", "probe_fits_s", "total_s")

_COMPONENTS = ("t_train_s", "t_val_s", "t_snap_s", "t_ckpt_s", "t_other_s")
_LOG_READ = ("epoch", "step", "train_loss", "val_metric", "epoch_wall_s", *_COMPONENTS)
_SNAP_FIELDS = frozenset(f.name for f in fields(Snapshot))
_SNAP_EXTRAS = frozenset({"encoder", "nonfinite"})


# --------------------------------------------------------------------------- readers


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path, need: Sequence[str]) -> list[dict[str, str]]:
    """``csv.DictReader`` rows; every ``need`` column present and every row complete."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames or []
    missing = [c for c in need if c not in header]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for line, row in enumerate(rows, start=2):
        if None in row or None in row.values():
            raise ValueError(f"{path}: line {line} has the wrong number of cells")
    return rows


def _cell(row: Mapping[str, str], col: str) -> float:
    """A float cell; the empty field is the log's non-finite value (NaN)."""
    s = row[col]
    return math.nan if s == "" else float(s)


def _seconds(row: Mapping[str, str], col: str, where: str) -> float:
    v = _cell(row, col)
    if not (math.isfinite(v) and v >= 0):
        raise ValueError(f"{where}: {col} = {row[col]!r} is not a finite non-negative time")
    return v


def _peak(summary: Mapping) -> int | None:
    v = summary["peak_vram_bytes"]
    if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
        raise ValueError(f"peak_vram_bytes must be a non-negative int or null, got {v!r}")
    return v


def _refuse_phase_smoke(run_dir: Path) -> None:
    meta = run_dir / META
    if meta.is_file():
        steps = _read_json(meta).get(SMOKE_STEPS_KEY)
        if steps is not None:
            raise ValueError(
                f"{run_dir}: a phase-smoke run (meta.json {SMOKE_STEPS_KEY}={steps!r}: its horizon "
                "was cut by runner.run --smoke-steps), not a P1 measurement; analyse the P1 runs "
                "root, never a runs/smoke root"
            )


def _config(run_dir: Path) -> RunConfig:
    _refuse_phase_smoke(run_dir)
    cfg = read_run_config(run_dir / CONFIG)
    if cfg.run.run_id != run_dir.name:
        raise ValueError(f"{run_dir}: config.yaml is run {cfg.run.run_id!r}, not the directory's")
    return cfg


def _num(v: object, where: str) -> float:
    if v is None:
        return math.nan  # a non-finite float, logged as null
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise TypeError(f"{where}: expected a number or null, got {v!r}")
    return float(v)


def read_snapshots(path: Path) -> list[Snapshot]:
    """The online encoder's snapshots in ``mediators.jsonl``, in logged order; ``[]`` if the file
    is missing. A row with a missing or unknown key raises: a format change must be loud."""
    if not path.exists():
        return []
    snaps = []
    for n, line in enumerate(complete_lines(path.read_bytes()), start=1):
        obj = json.loads(line)
        where = f"{path}:{n}"
        missing, extra = _SNAP_FIELDS - set(obj), set(obj) - _SNAP_FIELDS - _SNAP_EXTRAS
        if missing or extra or "encoder" not in obj:
            raise ValueError(
                f"{where}: not a snapshot row (missing {sorted(missing)}, "
                f"extra {sorted(extra)}, encoder {obj.get('encoder')!r})"
            )
        if obj["encoder"] != "online":
            continue
        snaps.append(
            Snapshot(
                step=int(obj["step"]),
                epoch_frac=_num(obj["epoch_frac"], where),
                roles=tuple(obj["roles"]),
                sv=tuple(_num(v, where) for v in obj["sv"]),
                sv_c=tuple(_num(v, where) for v in obj["sv_c"]),
                rankme=_num(obj["rankme"], where),
                rankme_c=_num(obj["rankme_c"], where),
                n_rows=int(obj["n_rows"]),
                probe_set_hash=str(obj["probe_set_hash"]),
            )
        )
    return snaps


# --------------------------------------------------------------------------- steady state


def _epoch_walls(train_log: Sequence[Mapping[str, str]]) -> list[tuple[int, float]]:
    """``(epoch, epoch_wall_s)`` per row; the epochs must be exactly 1..N."""
    epochs = [int(r["epoch"]) for r in train_log]
    if not epochs or epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"train_log epochs must be 1..N, each once; got {epochs}")
    out = []
    for e, r in zip(epochs, train_log, strict=True):
        w = _cell(r, "epoch_wall_s")
        if not (math.isfinite(w) and w > 0):
            raise ValueError(
                f"epoch {e}: epoch_wall_s = {r['epoch_wall_s']!r} is not a positive finite time"
            )
        out.append((e, w))
    return out


def _summarize(walls: Sequence[tuple[int, float]]) -> dict:
    all_w = [w for _, w in walls]
    steady = [w for e, w in walls if e >= STEADY_FROM_EPOCH]
    early = [w for e, w in walls if e < STEADY_FROM_EPOCH]
    return {
        "steady_s": statistics.median(steady) if steady else None,
        "mean_s": statistics.fmean(all_w),
        "mean_1_5_s": statistics.fmean(early) if early else None,
        "max_s": max(all_w),
        "n_epochs": len(all_w),
    }


def steady_state_epoch_s(train_log: Sequence[Mapping[str, str]]) -> dict:
    """R13 summary of one run's ``train_log.csv`` rows (``csv.DictReader`` dicts).

    Keys: ``steady_s`` (median ``epoch_wall_s`` over epochs 6..N, ``None`` if N < 6), ``mean_s``
    (all epochs), ``mean_1_5_s`` (epochs 1-5), ``max_s`` (the longest epoch), ``n_epochs``.
    """
    return _summarize(_epoch_walls(train_log))


# --------------------------------------------------------------------------- S pilot (G-19)

# G-19 / D G-1: a pilot is censored (its plateau epoch was never reached) iff it stopped by anything
# but the plateau rule. A pilot can only plateau-stop at or after W_ep + patience (pr:1997-1998),
# so "stopped before the plateau window" needs no branch of its own. Divergence is censored too:
# the epochs it did train say nothing about where the plateau would have been. An unknown
# ``stopped_by`` raises rather than defaulting to either side.
STOP_REASONS = frozenset(get_args(StopReason))


@dataclass(frozen=True)
class SPilot:
    """One Arm S plateau pilot (``p1-{slot}-b1-sup-s0``), as gate 3 reads it.

    ``wall_per_cuda`` is Σ``epoch_wall_s`` / Σ``gpu_s_epoch``: how much longer the budget clock
    (suspend-excluded wall) runs than the trainer's CUDA meter, per epoch of this pilot. It is
    NaN for a pilot that logged no epoch (a first-epoch divergence): there is no ratio to take.
    """

    slot: str
    stopped_by: str
    epochs_trained: int
    best_epoch: int | None
    censored: bool
    epoch_wall_s: tuple[float, ...]
    gpu_s_epoch: tuple[float, ...]
    wall_per_cuda: float


def s_pilot_summary(run_dir: Path) -> SPilot:
    """Read a finished Arm S pilot directory. Raises on a missing file or column, on a phase-smoke
    directory, and on a run that is not an Arm S run; a pilot that never finished (3 failed
    attempts: no ``train_summary.json``) is the caller's G-19 block, so it raises too."""
    run_dir = Path(run_dir)
    _refuse_phase_smoke(run_dir)
    rid = parse_run_id(run_dir.name)
    if rid.arm != "sup":
        raise ValueError(f"{run_dir}: not an Arm S run (arm {rid.arm!r})")
    summary = _read_json(run_dir / SUMMARY)
    rows = _read_csv(run_dir / TRAIN_LOG, ("epoch", "epoch_wall_s", "gpu_s_epoch"))
    wall = tuple(_seconds(r, "epoch_wall_s", run_dir.name) for r in rows)
    gpu = tuple(_seconds(r, "gpu_s_epoch", run_dir.name) for r in rows)
    best = summary["best_epoch"]
    if best is not None and (isinstance(best, bool) or not isinstance(best, int)):
        raise ValueError(f"{run_dir}: best_epoch must be an int or null, got {best!r}")
    stopped_by, epochs = summary["stopped_by"], summary["epochs_trained"]
    if stopped_by not in STOP_REASONS:
        raise ValueError(
            f"{run_dir}: stopped_by {stopped_by!r} is not one of {sorted(STOP_REASONS)}"
        )
    if isinstance(epochs, bool) or not isinstance(epochs, int):
        raise TypeError(f"{run_dir}: epochs_trained must be an int, got {epochs!r}")
    gpu_total = sum(gpu)
    return SPilot(
        slot=rid.dataset,
        stopped_by=stopped_by,
        epochs_trained=epochs,
        best_epoch=best,
        censored=stopped_by != "plateau",
        epoch_wall_s=wall,
        gpu_s_epoch=gpu,
        wall_per_cuda=sum(wall) / gpu_total if gpu_total > 0 else math.nan,
    )


# --------------------------------------------------------------------------- A14 late window


def _attempt_walls(run_dir: Path) -> list[list[float]]:
    """``epoch_wall_s`` per attempt, in log order (R18).

    ``train_log.csv`` has no attempt column (loop.py), so ``attempt_start`` events delimit the
    attempts: a log row belongs to the latest attempt started at or before its ``ts_utc``. A log
    with no ``attempt_start`` at all (no events file) is one attempt; rows stamped before the
    first start (a log older than its events) share one group of their own. Timestamps are
    fixed-width UTC ISO-8601 with ``Z`` (``utils.log.utc_now``), so they compare as strings.
    """
    rows = _read_csv(run_dir / TRAIN_LOG, ("epoch_wall_s", "ts_utc"))
    path = run_dir / EVENTS
    lines = complete_lines(path.read_bytes()) if path.is_file() else []
    starts = sorted(e["ts_utc"] for e in map(json.loads, lines) if e.get("kind") == "attempt_start")
    groups: dict[int, list[float]] = {}
    for r in rows:
        k = sum(1 for t in starts if t <= r["ts_utc"])  # 0 = before the first attempt_start
        groups.setdefault(k, []).append(_seconds(r, "epoch_wall_s", run_dir.name))
    return [groups[k] for k in sorted(groups)]


def late_window_epoch_s(run_dir: Path, lo: float = 2400.0, hi: float = 3600.0) -> float | None:
    """A14's late-throughput epoch time of a long timing pass (RD-D6), or ``None`` for ÷ D.

    One reading, no switch. A run qualifies through an attempt whose Σ``epoch_wall_s`` is at
    least ``lo`` (a resume restarts the thermal clock, so two 1,500 s attempts do not make a
    3,000 s pass). Within a qualifying attempt, an epoch is *wholly inside* the window when its
    span on the attempt's own cumulative wall clock lies inside ``[lo, hi)``. The value is the
    median ``epoch_wall_s`` of those epochs, with **no further ÷ D** (the late clock is already
    the hot machine). ``None`` when no attempt qualifies or the window holds no whole epoch: the
    caller then projects with ÷ D as before. If several attempts qualify their window epochs are
    pooled (the run-level median of equally valid hot-clock epochs).
    """
    window: list[float] = []
    for walls in _attempt_walls(Path(run_dir)):
        # A14's qualifying rule, stated explicitly. The window filter below implies it (an epoch
        # with start >= lo needs the attempt to have run at least lo), so this only short-cuts.
        if sum(walls) < lo:
            continue
        start = 0.0
        for w in walls:
            end = start + w
            if start >= lo and end <= hi:
                window.append(w)
            start = end
    return statistics.median(window) if window else None


# --------------------------------------------------------------------------- P1 completeness


def p1_complete(runs_root: Path, queues: Sequence[Path]) -> list[str]:
    """Run ids of the rows in ``queues`` that are not ``done`` or ``gc`` under ``runs_root``
    (queue order, each id once). ``[]`` means P1 is complete and G3 may run. A run with no
    ``status.json`` has not started, so it is listed."""
    runs_root = Path(runs_root)
    pending: list[str] = []
    for queue in queues:
        for row in read_queue(Path(queue)):
            status = read_status(runs_root / row.run_id)
            if (status is None or status["state"] not in DONE_STATES) and row.run_id not in pending:
                pending.append(row.run_id)
    return pending


# --------------------------------------------------------------------------- shape pass


def _stop_event(run_dir: Path, where: str) -> dict:
    """The last ``stop`` event in ``events.jsonl`` (the file is never rewound, so a retried run
    can hold earlier ones); its stop-time durations must be finite and non-negative."""
    path = run_dir / EVENTS
    lines = complete_lines(path.read_bytes()) if path.is_file() else []
    events = [json.loads(line) for line in lines]
    stops = [e for e in events if e.get("kind") == "stop"]
    if not stops:
        raise ValueError(f"{where}: no stop event in {path}")
    stop = stops[-1]
    missing = [k for k in STOP_FIELDS if k not in stop]
    if missing:
        raise ValueError(f"{where}: the stop event lacks {missing}")
    if stop.get("replayed"):
        # A child killed between its stopping checkpoint and ``done`` replays only the stop,
        # with ckpt_s 0.0; the real write time is in the earlier ``checkpoint`` event.
        writes = [
            e
            for e in events
            if e.get("kind") == "checkpoint"
            and "stop" in e.get("reasons", ())
            and e.get("step") == stop["step"]
        ]
        if not writes or "duration_s" not in writes[-1]:
            raise ValueError(
                f"{where}: the stop event is a replay (ckpt_s {stop['ckpt_s']!r}) and "
                f"{path} holds no stop checkpoint event at step {stop['step']} to take the time from"
            )
        stop = {**stop, "ckpt_s": writes[-1]["duration_s"]}
    for k in ("ckpt_s", "final_snapshot_s"):
        v = _num(stop[k], f"{where}: stop event {k}")
        if not (math.isfinite(v) and v >= 0):
            raise ValueError(f"{where}: stop event {k} = {stop[k]!r} is not a finite time")
    return stop


def _shape_rate(run_dir: Path, cfg: RunConfig, summary: Mapping) -> dict:
    where = cfg.run.run_id
    if cfg.run.kind != "shape":
        raise ValueError(f"{where}: not a shape run (kind {cfg.run.kind!r})")
    rows = _read_csv(run_dir / TRAIN_LOG, _LOG_READ)
    if len(rows) != 1:
        raise ValueError(f"{where}: a shape run logs one epoch row, found {len(rows)}")
    row = rows[0]
    spe, n_steps = int(summary["spe"]), int(row["step"])
    limits = [cfg.horizon.max_steps]
    if cfg.horizon.max_epochs is not None:
        limits.append(spe * cfg.horizon.max_epochs)
    horizon = min(x for x in limits if x is not None)
    if summary["stopped_by"] not in SHAPE_STOPS or not n_steps == int(summary["steps"]) == horizon:
        raise ValueError(
            f"{where}: incomplete shape run: stopped_by {summary['stopped_by']!r}, "
            f"steps {summary['steps']} (log {n_steps}), horizon {horizon} steps"
        )
    stop = _stop_event(run_dir, where)
    if (stop["stopped_by"], stop["step"]) != (summary["stopped_by"], n_steps):
        raise ValueError(
            f"{where}: the stop event ({stop['stopped_by']!r} at step {stop['step']}) is not "
            f"the summary's ({summary['stopped_by']!r} at step {n_steps})"
        )
    t = {c: _seconds(row, c, where) for c in _COMPONENTS}
    n_snap = 0
    if cfg.arm.mediators:
        snaps = read_snapshots(run_dir / MEDIATORS)
        n_snap = sum(1 for s in snaps if 0 < s.step <= n_steps and CADENCE_ROLES & set(s.roles))
    if n_snap == 0 and t["t_snap_s"] > 0:
        raise ValueError(
            f"{where}: t_snap_s = {t['t_snap_s']} but no cadence snapshot in (0, {n_steps}]"
        )
    if not cfg.arm.mediators:
        snap_s = 0.0  # Arm S logs no snapshots
    elif n_snap:
        snap_s = t["t_snap_s"] / n_snap
    else:
        snap_s = float(stop["final_snapshot_s"])  # the epoch held no cadence snapshot
    per_step = (t["t_train_s"] + t["t_other_s"]) / n_steps
    ckpt_s = float(stop["ckpt_s"])
    return {
        "spe": spe,
        "n_steps": n_steps,
        "per_step_s": per_step,
        "val_s": t["t_val_s"],
        "n_snapshots": n_snap,
        "snap_s": snap_s,
        "ckpt_s": ckpt_s,
        "epoch_s": per_step * spe + t["t_val_s"] + snap_s + ckpt_s,
        "peak_vram_bytes": _peak(summary),
        "micro_batch": cfg.trainer.micro_batch,
    }


def shape_rate(run_dir: Path) -> dict:
    """The projected full-protocol epoch of one finished shape run (see the module docstring).

    Keys: ``spe, n_steps, per_step_s, val_s, n_snapshots, snap_s, ckpt_s, epoch_s,
    peak_vram_bytes, micro_batch``. Raises unless the run completed its horizon and logged its
    ``stop`` event.
    """
    run_dir = Path(run_dir)
    return _shape_rate(run_dir, _config(run_dir), _read_json(run_dir / SUMMARY))


# --------------------------------------------------------------------------- rates file


_Member = tuple[Path, RunConfig, dict]  # run dir, its config, its train_summary.json


def rate_runs(runs_root: Path) -> list[tuple[tuple, list[_Member]]]:
    """The P1 run selection behind the rates file, shared by ``p1_rates`` and
    ``analysis.g3_cost.ref_table`` so the two can never measure different runs: every finished
    (``train_summary.json`` written) P1 timing, smoke and shape run under ``runs_root``, a shape
    run only if it reached its horizon, grouped by rates key and sorted by it. A key measured by
    several runs must be the smoke pair (pooled); anything else raises. Relative paths resolve
    against the repository root."""
    runs_root = repo_path(runs_root)
    groups: dict[tuple, list[_Member]] = {}
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if not (run_dir / CONFIG).is_file() or not (run_dir / SUMMARY).is_file():
            continue  # not a run directory, or not finished
        cfg = _config(run_dir)
        if cfg.run.phase != "p1" or cfg.run.kind not in RATE_KINDS:
            continue
        summary = _read_json(run_dir / SUMMARY)
        if cfg.run.kind == "shape" and summary["stopped_by"] not in SHAPE_STOPS:
            continue  # stopped before its horizon: no full-protocol measurement
        key = (cfg.run.dataset, cfg.run.backbone, cfg.run.arm, cfg.trainer.micro_batch)
        groups.setdefault(key, []).append((run_dir, cfg, summary))
    out = sorted(groups.items())
    for key, members in out:
        ids = [cfg.run.run_id for _, cfg, _ in members]
        kinds = {cfg.run.kind for _, cfg, _ in members}
        if len(kinds) != 1 or (len(members) > 1 and kinds != {"smoke"}):
            raise ValueError(
                f"rates key {key}: measured by several runs {ids}; only the smoke pair is pooled"
            )
    return out


def _rate_row(key: tuple, members: Sequence[_Member]) -> dict:
    ids = [cfg.run.run_id for _, cfg, _ in members]
    (kind,) = {cfg.run.kind for _, cfg, _ in members}  # one kind: rate_runs checked it
    summaries = [s for _, _, s in members]
    spes = {int(s["spe"]) for s in summaries}
    if len(spes) != 1:
        raise ValueError(f"rates key {key}: runs {ids} disagree on spe {sorted(spes)}")
    peaks = [p for p in map(_peak, summaries) if p is not None]
    row: dict = dict.fromkeys(RATE_COLUMNS)
    row.update(zip(RATE_KEY, key, strict=True))
    row.update(
        domain=members[0][1].dataset.domain,
        kind=kind,
        run_ids=";".join(ids),
        stopped_by=";".join(str(s["stopped_by"]) for s in summaries),
        spe=spes.pop(),
        peak_vram_bytes=max(peaks) if peaks else None,
    )
    if kind == "shape":
        r = _shape_rate(*members[0])
        row.update({c: r[c] for c in ("epoch_s", "per_step_s", "val_s", "snap_s", "ckpt_s")})
    else:
        logs = [_read_csv(d / TRAIN_LOG, _LOG_READ) for d, _, _ in members]
        walls = [w for log in logs for w in _epoch_walls(log)]
        s = _summarize(walls)
        row.update(
            epoch_s=s["steady_s"],
            epoch_s_mean=s["mean_s"],
            epoch_s_mean_1_5=s["mean_1_5_s"],
            epoch_s_max=s["max_s"],
            n_epochs=s["n_epochs"],
        )
    return row


def p1_rates(runs_root: Path, out: Path = DEFAULT_RATES) -> Path:
    """Rewrite the P1 rates file from every finished timing, smoke and shape run under
    ``runs_root``; returns ``out``. Relative paths resolve against the repository root."""
    out = repo_path(out)
    rows = [_rate_row(key, members) for key, members in rate_runs(runs_root)]
    data = encode_csv_line(RATE_COLUMNS) + b"".join(
        encode_csv_line([format_cell(r[c]) for c in RATE_COLUMNS]) for r in rows
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(out, data)
    return out


# --------------------------------------------------------------------------- micro-batch, caps


def choose_micro_batch(
    peak_vram_bytes_by_mb: Mapping[int, int], limit_gib: float = VRAM_LIMIT_GIB
) -> int | None:
    """The largest micro-batch in (256, 128, 64) whose measured peak is <= ``limit_gib`` GiB;
    ``None`` when none was measured within it (OOM even at 64 makes the slot infeasible)."""
    unknown = sorted(set(peak_vram_bytes_by_mb) - set(MICRO_BATCHES))
    if unknown:
        raise ValueError(f"unknown micro-batch sizes {unknown}; the ladder is {MICRO_BATCHES}")
    if any(isinstance(p, bool) or p < 0 for p in peak_vram_bytes_by_mb.values()):
        raise ValueError(f"peak VRAM bytes must be non-negative: {dict(peak_vram_bytes_by_mb)}")
    limit = limit_gib * GIB
    for mb in MICRO_BATCHES:
        peak = peak_vram_bytes_by_mb.get(mb)
        if peak is not None and peak <= limit:
            return mb
    return None


def _read_rates(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        header = tuple(next(csv.reader(f), ()))
    if header != RATE_COLUMNS:
        raise ValueError(f"{path}: header {header} is not the rates file's {RATE_COLUMNS}")
    return _read_csv(path, RATE_COLUMNS)


def _family_epoch_s(slot: str, backbone: str, rows: Sequence[Mapping[str, str]]) -> float:
    """The family's epoch time at its chosen micro-batch (one row when no peak is known)."""
    known = [r for r in rows if r["peak_vram_bytes"] != ""]
    if not known and len(rows) == 1:
        chosen = rows[0]  # CPU rehearsal: no VRAM measured, the single micro-batch stands
    elif known and len(known) == len(rows):
        mb = choose_micro_batch({int(r["micro_batch"]): int(r["peak_vram_bytes"]) for r in rows})
        if mb is None:
            raise ValueError(
                f"{slot} {backbone}: no micro-batch within {VRAM_LIMIT_GIB} GiB "
                f"(the slot is infeasible, A12)"
            )
        chosen = next(r for r in rows if int(r["micro_batch"]) == mb)
    else:
        raise ValueError(
            f"{slot} {backbone}: {len(rows)} micro-batches, peak VRAM known for "
            f"{len(known)}; cannot choose"
        )
    if chosen["epoch_s"] == "":
        raise ValueError(f"{slot} {backbone}: no epoch time at micro-batch {chosen['micro_batch']}")
    return float(chosen["epoch_s"])


def tabular_caps(rates: Path, d: float) -> dict[str, int | None]:
    """Per tabular slot in the rates file: ``budget.tabular_time_cap`` over its three families'
    Arm P epoch times at the chosen micro-batch and thermal discount ``d``; ``None`` = < 50
    epochs = infeasible. A slot missing a family raises (the cap averages all three)."""
    by_slot: dict[str, dict[str, list[dict[str, str]]]] = {}
    for r in _read_rates(repo_path(rates)):
        if r["domain"] == "tab" and r["arm"] == "jepa":
            by_slot.setdefault(r["dataset"], {}).setdefault(r["backbone"], []).append(r)
    caps: dict[str, int | None] = {}
    for slot, fams in sorted(by_slot.items()):
        missing = [b for b in RECIPE_NAMES if b not in fams]
        if missing:
            raise ValueError(
                f"{slot}: the tabular time-cap averages all three families; "
                f"no Arm P rate for {missing}"
            )
        epoch_s = {b: _family_epoch_s(slot, b, fams[b]) for b in RECIPE_NAMES}
        caps[slot] = tabular_time_cap(epoch_s, d)
    return caps


# --------------------------------------------------------------------------- G2


@dataclass(frozen=True)
class G2Verdict:
    """The G2 smoke-pair verdict; every dict is keyed by role (``mulo``, ``muhi``).

    ``passed`` is ``not reasons``; ``notes`` are recorded for the ledger and never gate."""

    passed: bool
    finished: dict[str, bool]
    slopes: dict[str, float]
    counts: dict[str, int | None]
    class_agrees: dict[str, bool | None]
    reasons: tuple[str, ...]
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Side:
    cfg: RunConfig
    finished: bool
    slope: float
    count: int | None
    class_agrees: bool | None
    reasons: tuple[str, ...]
    notes: tuple[str, ...]


def _class_agrees(run_dir: Path) -> bool | None:
    path = run_dir / STEP0_MU
    if not path.is_file():
        return None
    v = _read_json(path)["class_agrees"]
    if v is not None and not isinstance(v, bool):
        raise ValueError(f"{path}: class_agrees must be a bool or null, got {v!r}")
    return v


def _g2_side(run_dir: Path, role: str) -> _Side:
    cfg = _config(run_dir)
    if cfg.run.kind != "smoke" or cfg.run.suffix != role:
        raise ValueError(f"{run_dir}: expected the -{role} smoke run, found {cfg.run.run_id!r}")
    summary = _read_json(run_dir / SUMMARY) if (run_dir / SUMMARY).is_file() else None
    log = _read_csv(run_dir / TRAIN_LOG, _LOG_READ) if (run_dir / TRAIN_LOG).is_file() else []

    unfinished = []
    if summary is None:
        unfinished.append(f"no_summary_{role}")
    else:
        if summary["epochs_trained"] != G2_EPOCHS:
            unfinished.append(f"epochs_not_75_{role}")
        if summary["stopped_by"] != "epoch_cap":
            unfinished.append(f"not_epoch_cap_{role}")
    if [int(r["epoch"]) for r in log] != list(range(1, G2_EPOCHS + 1)):
        unfinished.append(f"log_not_75_epochs_{role}")
    if not all(math.isfinite(_cell(r, c)) for r in log for c in ("train_loss", "val_metric")):
        unfinished.append(f"nonfinite_loss_{role}")
    reasons = [f"not_finished_{role}", *unfinished] if unfinished else []

    slope, count, notes = math.nan, None, []
    if summary is not None:
        spe = int(summary["spe"])
        traj = trajectory_summary(read_snapshots(run_dir / MEDIATORS), spe)
        slope, count = traj["early_rank_slope"], traj["realized_unstable_count"]
        cadence = len(snapshot_steps(spe, SLOPE_EPOCHS * spe))  # 21 for spe >= 4
        if math.isfinite(slope) and traj["early_rank_n_points"] != cadence:
            notes.append(f"slope_points_{role}")  # recorded, never gates (frozen §6.2)
    if not math.isfinite(slope):
        reasons.append(f"slope_undefined_{role}")
    if count is None:
        reasons.append(f"count_undefined_{role}")
    return _Side(
        cfg, not unfinished, slope, count, _class_agrees(run_dir), tuple(reasons), tuple(notes)
    )


def g2_verdict(mulo_dir: Path, muhi_dir: Path) -> G2Verdict:
    """The pre-registered G2 rule on the smoke pair (see the module docstring)."""
    lo, hi = _g2_side(Path(mulo_dir), "mulo"), _g2_side(Path(muhi_dir), "muhi")
    same = ("dataset", "pool_slug", "backbone", "arm", "seed", "cell_int")
    if any(getattr(lo.cfg.run, f) != getattr(hi.cfg.run, f) for f in same):
        raise ValueError(
            f"{lo.cfg.run.run_id} and {hi.cfg.run.run_id} are not one smoke pair: "
            f"they must differ only in gain (R3)"
        )
    reasons = [*lo.reasons, *hi.reasons]
    if math.isfinite(lo.slope) and math.isfinite(hi.slope) and not hi.slope > lo.slope:
        reasons.append("slope_not_greater")
    if lo.count is not None and hi.count is not None and not hi.count > lo.count:
        reasons.append("count_not_greater")
    sides = {"mulo": lo, "muhi": hi}
    return G2Verdict(
        passed=not reasons,
        finished={k: s.finished for k, s in sides.items()},
        slopes={k: s.slope for k, s in sides.items()},
        counts={k: s.count for k, s in sides.items()},
        class_agrees={k: s.class_agrees for k, s in sides.items()},
        reasons=tuple(reasons),
        notes=(*lo.notes, *hi.notes),
    )


# --------------------------------------------------------------------------- eval timing


def eval_timing(run_dir: Path, data: TrainData, *, device: torch.device) -> dict:
    """R16: time extraction of train + val and the 9 linear CPU fits (train -> val).

    Loads the run's ``primary.pt``, i.e. its best-epoch weights. R16 says "final checkpoints",
    but the timing does not depend on the weight values. Returns seconds only
    (``EVAL_TIMING_KEYS``); the fits' accuracies are discarded and the test split is never read
    (R15). Needs TF32 off (``encode_pooled``).
    """
    run_dir = Path(run_dir)
    cfg = _config(run_dir)
    if (data.data_slug, data.pool_slug) != (cfg.run.dataset, cfg.run.pool_slug):
        raise ValueError(
            f"{cfg.run.run_id}: data is {data.data_slug}/{data.pool_slug}, the run "
            f"trained on {cfg.run.dataset}/{cfg.run.pool_slug}"
        )
    if data.n_classes != cfg.dataset.n_classes:
        raise ValueError(f"data has {data.n_classes} classes, the config {cfg.dataset.n_classes}")
    t0 = time.perf_counter()
    recipe = load_recipe(cfg.run.backbone, root=repo_path(CONFIGS / "backbones"))
    encoder = build_encoder(recipe, data.spec)
    weights = torch.load(run_dir / PRIMARY, map_location="cpu", weights_only=True)
    encoder.load_state_dict(weights[ONLINE_ENCODER], strict=True)
    encoder.to(device)
    t1 = time.perf_counter()
    z_train = encode_pooled(encoder, data.train.values, device=device)
    t2 = time.perf_counter()
    z_val = encode_pooled(encoder, data.val.values, device=device)
    t3 = time.perf_counter()
    run_protocol(
        {"train": z_train, "val": z_val},
        {"train": data.train.y.numpy(), "val": data.val.y.numpy()},
        data.n_classes,
        (cfg.run.cell_int, Arm[cfg.run.arm.upper()], cfg.run.seed),
        use_test=False,
    )
    t4 = time.perf_counter()
    return dict(zip(EVAL_TIMING_KEYS, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0), strict=True))
