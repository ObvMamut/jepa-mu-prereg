"""GPU-hour budget ledger and the two P1 sizing helpers (digest 06 section 1.8 / D22, digest 05
section 1.9; plan Task 13).

The study has a hard 300 GPU-hour budget (research/constraints.md). Every GPU attempt, including
failed, interrupted and lost ones, is charged here, because "spent" means GPU time that is gone
whether or not the run produced a result.

Two clocks (D22), never confused:

* ``wall_s`` is the *budget* clock: the attempt's suspend-excluded wall time while it held the
  GPU (validation, snapshots, checkpoint I/O and lost work included). ``spent_h`` sums it.
* ``cuda_gpu_s`` is the *cap* clock: the trainer's CUDA-event accumulator around forward,
  backward, optimizer step and EMA update. It is recorded for the compute caps and never summed
  into the budget.

The ledger is a :class:`~jepa_mu.utils.store.LockedCsv` keyed on ``(run_id, attempt)``. Charging
the same attempt twice is idempotent when only the timestamps differ (a writer that crashed after
the append and ran again), and a :class:`~jepa_mu.utils.store.DuplicateKeyError` when anything
else differs: two different measurements of one attempt is a bug to see, not to overwrite.

Phase 3 adds the grid categories, ``category_for`` (which category a queue row charges), and the
phase-gate arithmetic: ``phase_projection`` -> ``project`` -> ``ladder_savings`` -> ``ladder_plan``
(RD-D8, 05 section 5.5 item 4 and section 5.6). None of it changes how a charge is validated.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from jepa_mu.runner.plan import RunId, parse_run_id
from jepa_mu.utils.store import LockedCsv

BUDGET_COLUMNS = (
    "run_id",
    "attempt",
    "category",
    "wall_s",
    "cuda_gpu_s",
    "start_utc",
    "end_utc",
    "outcome",
    "code_commit",
    "note",
)

# "row{N}/{sub}" mirrors the ED rows (row1 = P1 measurements, row2 = G2 smoke, row3 = re-bench);
# "reserve/*" is spend outside the rows (per-phase smoke tests, lost work, re-executions).
CATEGORIES: frozenset[str] = frozenset(
    {
        "row1/timing",
        "row1/shape",
        "row1/s-pilot",
        "row1/alt-timing",
        "row1/eval",
        "row2/smoke-pair",
        "row2/g2-debug",
        "row3/rebench",
        "reserve/phase-smoke",
        "reserve/lost",
        "reserve/reexec",
    }
)
# Phase 3 (D G-13, C G-16): one ED row per (domain, arm); sweeps are "tuning" (05:1086-1087, in the
# `prefix/name` form); evaluation is row 13. Added by set union, so the P1 set is untouched.
CATEGORIES = CATEGORIES | frozenset(
    {
        "row4/ts-p",
        "row5/ts-s",
        "row6/au-p",
        "row7/au-s",
        "row8/sc-p",
        "row9/sc-s",
        "row10/tab-p",
        "row11/tab-s",
        "row12/anchor",
        "row13/eval",
        "reserve/tuning",
    }
)
# A queue marker for a CPU-only row (R10, X1): its wall time never reaches the GPU ledger, so it
# is NOT a category and `charge` refuses it like any unknown one.
UNCHARGED = "uncharged"
OUTCOMES: frozenset[str] = frozenset({"done", "failed", "interrupted", "lost"})

G2_ESCALATION_GPU_H = 10.0  # 05:509-512: after 10 GPU-h of G2 debugging the user chooses

# P1 tabular sizing (05:315): the tabular time-cap spends 1.6 GPU-h per family on average.
TABULAR_BUDGET_GPU_S = 1.6 * 3600
TABULAR_CAP_FLOOR = 50  # below this many epochs the family is infeasible (None)

# Thermal discount windows, in seconds of the 1 h re-bench (05:624-627).
COLD_WINDOW_S = (0.0, 300.0)
LATE_WINDOW_S = (2400.0, 3600.0)


class _Ledger(LockedCsv):
    # A retried charge differs only in when it ran; everything measured must match.
    volatile = ("start_utc", "end_utc")


def _ledger(path: Path) -> LockedCsv:
    return _Ledger(path, BUDGET_COLUMNS, key=("run_id", "attempt"))


def charge(
    path: Path,
    *,
    run_id: str,
    attempt: int,
    category: str,
    wall_s: float,
    cuda_gpu_s: float,
    start_utc: str,
    end_utc: str,
    outcome: Literal["done", "failed", "interrupted", "lost"],
    code_commit: str,
    note: str = "",
) -> None:
    """Append one attempt to the ledger at ``path`` (see the module docstring)."""
    if category not in CATEGORIES:
        raise ValueError(f"unknown budget category {category!r}; allowed: {sorted(CATEGORIES)}")
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}; allowed: {sorted(OUTCOMES)}")
    if attempt < 0:
        raise ValueError(f"attempt must be >= 0, got {attempt}")
    for name, v in (("wall_s", wall_s), ("cuda_gpu_s", cuda_gpu_s)):
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be a finite non-negative number, got {v!r}")
    _ledger(path).append(
        [
            {
                "run_id": run_id,
                "attempt": attempt,
                "category": category,
                "wall_s": wall_s,
                "cuda_gpu_s": cuda_gpu_s,
                "start_utc": start_utc,
                "end_utc": end_utc,
                "outcome": outcome,
                "code_commit": code_commit,
                "note": note,
            }
        ]
    )


def spent_h(path: Path, prefix: str = "") -> float:
    """GPU-hours charged to categories starting with ``prefix`` (all of them when empty).
    A missing ledger is 0.0. The match is a plain string prefix: to select one ED row, end the
    prefix with "/" (``"row1/"`` is row 1; ``"row1"`` also matches row10 to row13)."""
    rows = _ledger(path).read()
    return sum(float(r["wall_s"]) for r in rows if r["category"].startswith(prefix)) / 3600.0


def g2_escalation_due(path: Path) -> bool:
    """True once G2 debugging has used its 10 GPU-h (the user then rules, 05:509-512)."""
    return spent_h(path, "row2/g2-debug") >= G2_ESCALATION_GPU_H


def next_attempt(path: Path, run_id: str) -> int:
    """Attempt number for the next charge of ``run_id``: 1 + the largest already ledgered
    (the first attempt is 1). Retrying a failed run must be a new row, never a conflict."""
    done = [int(r["attempt"]) for r in _ledger(path).read() if r["run_id"] == run_id]
    return 1 + max(done, default=0)


def window_median(t_s: Sequence[float], img_s: Sequence[float], lo: float, hi: float) -> float:
    """Median of ``img_s`` over the samples with ``lo <= t < hi``."""
    if len(t_s) != len(img_s):
        raise ValueError(f"t_s ({len(t_s)}) and img_s ({len(img_s)}) differ in length")
    vals = [v for t, v in zip(t_s, img_s, strict=True) if lo <= t < hi]
    if not vals:
        raise ValueError(f"no samples in the window [{lo}, {hi}) s")
    return statistics.median(vals)


def thermal_discount(
    t_s: Sequence[float],
    img_s: Sequence[float],
    early_window_s: tuple[float, float] = COLD_WINDOW_S,
    late_window_s: tuple[float, float] = LATE_WINDOW_S,
) -> float:
    """D = min(1, median img/s over minutes 40-60 / median over minutes 0-5) of the 1 h re-bench.
    Projected time = measured time / D; a GPU that gets faster late is not credited (cap at 1).
    The windows default to the frozen ones; only tests of a short run pass others."""
    cold = window_median(t_s, img_s, *early_window_s)
    late = window_median(t_s, img_s, *late_window_s)
    if cold <= 0:
        raise ValueError(f"cold-window median throughput must be positive, got {cold}")
    return min(1.0, late / cold)


def tabular_time_cap(epoch_s_by_family: Mapping[str, float], d: float) -> int | None:
    """Epoch cap for the tabular slots: floor(1.6 h / mean over families of (epoch_s / D)).
    ``None`` when the cap would be below 50 epochs (infeasible)."""
    if not epoch_s_by_family:
        raise ValueError("no per-family epoch times")
    if not 0 < d <= 1:
        raise ValueError(f"D must be in (0, 1], got {d}")
    mean_projected = statistics.fmean(e / d for e in epoch_s_by_family.values())
    cap = math.floor(TABULAR_BUDGET_GPU_S / mean_projected)
    return cap if cap >= TABULAR_CAP_FLOOR else None


# --------------------------------------------------------------------------- Phase 3: categories

# The SpeechCommands views (rows 8/9); mirrors runner/p1.py's SC_FAMILY (a test pins them equal).
SC_DATASETS = frozenset({"sc35", "sc35b", "sc35c", "sc11"})

_FINAL_CATEGORY = {
    ("ts", "jepa"): "row4/ts-p",
    ("ts", "sup"): "row5/ts-s",
    ("audiomnist", "jepa"): "row6/au-p",
    ("audiomnist", "sup"): "row7/au-s",
    ("sc", "jepa"): "row8/sc-p",
    ("sc", "sup"): "row9/sc-s",
    ("tab", "jepa"): "row10/tab-p",
    ("tab", "sup"): "row11/tab-s",
}


def category_for(kind: str, arm: str, domain: str, dataset: str) -> str:
    """The ledger category a grid train row charges (D G-13).

    ``kind`` is ``sweep`` (-> ``reserve/tuning``), ``final`` (a P or S grid final -> its domain's
    row), ``anchor`` (a P6 anchor final, arm jepa only -> ``row12/anchor``) or ``rand`` (Arm R ->
    ``row13/eval``). ``domain`` is ``ts``, ``audio``, ``tab`` or ``anchor``; an audio dataset is
    AudioMNIST (rows 6/7) or one of the sc* slots (sc35, sc35b, sc35c, sc11: rows 8/9). A
    combination no row has raises, so a typo in the generator never charges the wrong row."""
    if kind == "rand":
        if arm != "rand":
            raise ValueError(f"kind rand needs arm rand, got {arm!r}")
        return "row13/eval"
    if arm not in ("jepa", "sup"):
        raise ValueError(f"kind {kind!r} needs arm jepa or sup, got {arm!r}")
    if kind == "sweep":
        return "reserve/tuning"
    if kind == "anchor":
        if domain != "anchor" or arm != "jepa":  # P6 is 6 jepa runs, no scratch arm (05:1020-1025)
            raise ValueError(
                f"kind anchor needs domain anchor and arm jepa, got {domain!r}, {arm!r}"
            )
        return "row12/anchor"
    if kind != "final":
        raise ValueError(f"unknown run kind {kind!r}")
    if domain == "audio":
        group = "audiomnist" if dataset == "audiomnist" else "sc" if dataset in SC_DATASETS else ""
    else:
        group = domain
    try:
        return _FINAL_CATEGORY[(group, arm)]
    except KeyError:
        raise ValueError(
            f"no budget row for a final of domain {domain!r}, dataset {dataset!r}, arm {arm!r}"
        ) from None


# --------------------------------------------------------------------------- Phase 3: RD-D8

WORKING_CAP_H = 240.0  # 05:1143-1146: above this the ladder is proposed
HARD_CAP_H = 300.0  # above this even after the full ladder, the grid stops
SWEEP_SUFFIXES = ("lrA", "lrB", "lrC")
ANCHOR_LADDER_CELL = "cifar100__b3"  # ladder item 1 drops the P6 anchor b3 cell (05:1169)
UNSCALED = frozenset({"smoke"})  # remaining planned hours that no ratio rescales
LADDER_ITEMS = (1, 2, 3, 4)
# The cells.csv columns RD-D8 reads (D G-20; G3 publishes them, nothing is re-derived here):
# planned_gpu_h_P/S per final, planned_sweep_point_h_P/S per sweep point (R-T9a),
# planned_eval_ckpt_h per probed checkpoint and planned_att_h for the attentive delta (R-T9b).
# planned_eval_ckpt_h is GPU-stage scope (R-T9i): the extraction plus the audit views of one probed
# checkpoint. The linear and kNN fits run in the CPU stage, which is uncharged (X1), so they are
# not in it; the attentive cost is planned_att_h.
_CELL_COLUMNS = (
    "planned_gpu_h_P",
    "planned_gpu_h_S",
    "planned_sweep_point_h_P",
    "planned_sweep_point_h_S",
    "planned_eval_ckpt_h",
    "planned_att_h",
)


@dataclass(frozen=True)
class Projection:
    """RD-D8's phase-gate numbers. ``remaining`` is planned GPU-h by ratio key: ``P_s0`` (the
    P finals that still continue, ``hfix`` true), ``P_s12`` (every other P final), ``P`` (the P
    sweep points), ``S``, ``eval`` and the unscaled ``smoke``. ``ratios`` has ``P`` (over every
    finished P final; it prices the P sweeps), ``S``, ``eval``, ``P_s0`` (over the finished P
    finals that continued, ``hfix`` true) and ``P_s12`` (over the other finished P finals): the
    same bit as the remaining side (R-X12g).

    Ladder bases, all from the same done/remaining classification, and only what an executor
    can still drop (R-X12b: no started run). ``remaining_s0_p`` is the remaining P seed-0
    planned train GPU-h that still continues, ``cifar100__b3`` excluded while item 1 can drop
    it (item 1 comes first in every prefix, so item 3 must not count b3 again). ``ladder_basis``
    is the remaining planned train (or attentive) GPU-h each item removes, by item number: 1
    (b3), 2 (the attentive deltas, eval ratio) and 4 (0). ``anchor_s0_p`` is the part of item
    1's that continues (b3-s0 while its ``hfix`` is true), priced at ``P_s0``, the rest of it at
    ``P_s12``: each at the ratio its ``remaining`` key has (R-X12f). ``ladder_eval_basis`` is the
    remaining planned GPU-stage eval GPU-h priced at the eval ratio: item 1 (b3's probed
    checkpoints) and item 3 (the hfix checkpoint each remaining P seed-0 run would no longer
    probe, R-T9f). The mappings are read-only."""

    spent: float
    remaining: Mapping[str, float]
    total: float
    ratios: Mapping[str, float]
    remaining_s0_p: float
    anchor_s0_p: float
    ladder_basis: Mapping[int, float]
    ladder_eval_basis: Mapping[int, float]

    def __post_init__(self) -> None:
        for name in ("remaining", "ratios", "ladder_basis", "ladder_eval_basis"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def project(spent: float, remaining: Mapping[str, float], ratios: Mapping[str, float]) -> float:
    """``spent + sum(remaining planned x measured-rate/planned-rate)`` (05 section 5.5 item 4).
    ``smoke`` is added unscaled; every other key needs a ratio."""
    total = spent
    for key, planned in remaining.items():
        if key in UNSCALED:
            total += planned
        elif key in ratios:
            total += planned * ratios[key]
        else:
            raise ValueError(f"remaining[{key!r}] has no ratio (ratios: {sorted(ratios)})")
    return total


def probed_checkpoints(run: RunId, *, hfix: bool) -> int:
    """How many checkpoints a run's evaluation probes (R-T9b): a final or anchor probes its
    primary, plus ``hfix`` when it is a P seed-0 run that still continues; Arm R probes its one
    primary; a sweep point probes none (its extraction is tuning, not row 13).

    ``hfix`` is the run's ``horizon.hfix``: false once ladder item 3 dropped its continuation
    (R-X12d; ``phase_projection`` reads it from the config). Every caller states it: G3's own
    planning (``analysis.g3_cost``) passes true, the grid as frozen, where every P seed-0 run
    continues.

    Task 17's ``plan_checkpoints`` and Task 5's ``expected_rows`` encode the same set and must
    agree with this."""
    if run.suffix is not None:
        return 0
    if run.arm == "rand":
        return 1
    return 2 if run.arm == "jepa" and run.seed == 0 and hfix else 1


def _stage_h(run_dir: Path, run_id: str, wall_h: float) -> float:
    """The GPU stage's own wall_s in hours (R5, R-T9e): ``eval/gpu_stage.json`` must exist for a
    completed final, anchor or rand run, and cannot exceed the run's ledgered wall time (the stage
    runs inside the run child, so it is part of that time)."""
    path = run_dir / "eval" / "gpu_stage.json"
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"{run_id}: completed but {path} is missing") from None
    try:
        wall_s = float(json.loads(text)["wall_s"])
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: no usable wall_s ({e!r})") from e
    if not math.isfinite(wall_s) or wall_s < 0:
        raise ValueError(f"{path}: wall_s must be finite and >= 0, got {wall_s!r}")
    stage = wall_s / 3600.0
    if stage > wall_h + 1e-9:
        raise ValueError(
            f"{run_id}: gpu_stage wall_s {stage:.6f} h exceeds the run's ledgered {wall_h:.6f} h "
            "(R5: the stage is inside the run's wall_s)"
        )
    return stage


# The rows whose completed runs carry a GPU stage that R5 reports under row 13: the grid finals'
# and the anchors'. Arm R's row13/eval is row 13 already (R-T9h), a sweep's stage stays in
# reserve/tuning, and P1 kinds and the phase smokes run no stage.
STAGE_ROWS = frozenset({*_FINAL_CATEGORY.values(), "row12/anchor"})


def gpu_stage_h(budget_csv: Path, runs_root: Path) -> float:
    """R5's row-13 reporting line: the GPU-stage hours inside the ledgered ``wall_s`` of every
    completed run charged to a ``STAGE_ROWS`` category, each its ``_stage_h`` (the same reading,
    refusals and bound as ``phase_projection``'s eval numerator). They stay charged to the run's
    own row; the reports only show them under row 13. A run is completed when the ledger holds a
    row of it with outcome ``done``; its ledgered hours are all its rows, as in RD-D8."""
    wall_h: dict[str, float] = {}
    done: set[str] = set()
    for r in _ledger(budget_csv).read():
        if r["category"] not in STAGE_ROWS:
            continue
        wall_h[r["run_id"]] = wall_h.get(r["run_id"], 0.0) + float(r["wall_s"]) / 3600.0
        if r["outcome"] == "done":
            done.add(r["run_id"])
    runs_root = Path(runs_root)
    return sum((_stage_h(runs_root / rid, rid, wall_h[rid]) for rid in sorted(done)), 0.0)


def _read_cells(cells_csv: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with Path(cells_csv).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            missing = [c for c in (*_CELL_COLUMNS, "in_grid", "domain") if c not in r]
            if missing:
                raise ValueError(f"{cells_csv}: no column(s) {missing}")
            cell: dict[str, Any] = {c: float(r[c]) for c in _CELL_COLUMNS}
            if r["in_grid"] not in ("true", "false"):
                raise ValueError(
                    f"{cells_csv}: {r['cell_id']} in_grid {r['in_grid']!r}, not true/false"
                )
            cell["in_grid"] = r["in_grid"] == "true"
            cell["domain"] = r["domain"]
            out[r["cell_id"]] = cell
    return out


def phase_projection(
    budget_csv: Path,
    cells_csv: Path,
    queues: Sequence[Path],
    runs_root: Path,
    *,
    smoke_h: float,
) -> Projection:
    """RD-D8 (D G-8): the projected total at a phase gate, with measured/planned ratios: one per
    arm, and Arm P's finals at their own seed ratio (R-X12f).

    Everything planned is read from ``cells.csv``, where G3 published it as the same all-in
    quantity as its test (ii) (05:1151-1153); nothing is re-derived. ``queues`` are every grid
    phase's queue file: an ``in_grid`` cell or a ``domain == "anchor"`` cell of ``cells.csv`` with
    no final in them raises, because a partial list (say, without ``p6a.csv``) would silently drop
    work. The one exception is ladder item 1 once executed (RD-C6): ``ANCHOR_LADDER_CELL`` with
    no final while another anchor's finals are queued and no config of it is left beside their
    queue (``grid.drop_anchor_b3`` moved them to the amendment's record).

    Ladder activations are read where the executors leave them, never from a flag file (RD-C6):
    item 1 in the queues (:func:`anchor_dropped`); items 3 and 2 in each P seed-0 run's config,
    ``horizon.hfix`` (R-X12d: a final or an anchor) and ``eval.attentive`` (a grid final), both
    read once by ``resolve.read_ladder_bits`` from ``../runs/{run_id}.yaml`` beside its queue
    file (``configs/queues/`` and ``configs/runs/``, genset's layout; a missing config raises).
    An executed item therefore saves 0 at the next gate.

    The ladder bases count only what an executor can still drop (ruling R-X12b), and a run it
    can no longer drop is one that has :func:`started` (the executors' own predicate): item 1's
    is 0 once any ``ANCHOR_LADDER_CELL`` run has started (``grid.drop_anchor_b3`` then refuses),
    and its seed-0 run's continuation is item 3's again; items 2 and 3 count unstarted P
    seed-0 runs only (``grid.drop_attentive`` and ``grid.drop_continuation`` keep a started
    run's config). The remaining hours themselves count every remaining run.

    * **Completed** = the ledger holds a row of this run with outcome ``done``; its measured hours
      are all its ledger rows (failed, interrupted and lost attempts included). Every other queue
      row is remaining.
    * ``ratios["P"]`` / ``["S"]`` = sum of measured ``wall_s`` over sum of planned
      (``planned_gpu_h_P/S``) over the completed finals and anchors of the arm, and nothing else:
      a running final, one with only failed attempts and a sweep do not enter. A run's GPU stage
      is inside its ledger ``wall_s`` (R5); its ``eval/gpu_stage.json`` ``wall_s`` moves to row 13,
      so it leaves the P/S numerator and joins the eval one. ``P_s0`` / ``P_s12`` are the P ratio
      over the continuing finals (``horizon.hfix`` true) and the non-continuing ones (seeds 1-2,
      and a seed-0 run that item 3 re-emitted), by the same bit as the remaining side (ruling
      R-X12g). With no completed run a ratio is the planning rate 1.0 (``P_s0`` / ``P_s12`` then
      follow ``P``).
    * A remaining P final is projected at its own ratio (ruling R-X12f): ``P_s0`` while it
      continues (a seed-0 final or anchor with ``horizon.hfix`` true), ``P_s12`` otherwise
      (seeds 1-2, and a seed-0 run once item 3 re-emitted it). Item 3's saving prices that move,
      ``P_s0 - P_s12`` per remaining hour, so its activation removes exactly what it predicted
      and the next gate does not count it again. An S final is projected at ``S``.
    * A remaining sweep point is planned at its cell's ``planned_sweep_point_h_P/S`` and projected
      with its arm's ratio (R-T9a).
    * Eval (R-T9b, RD-D4): a run's planned eval = ``probed_checkpoints`` (with its config's
      ``horizon.hfix``: one checkpoint once item 3 applied to it, as ``plan_checkpoints`` and
      ``expected_rows`` count it) x ``planned_eval_ckpt_h`` of its cell, plus ``planned_att_h``
      for a P seed-0 grid (``in_grid``) final whose ``eval.attentive`` is true (ladder item 2 not
      applied to it). ``planned_eval_ckpt_h`` is GPU-stage scope (R-T9i): extraction plus audit
      views; the linear and kNN fits are the uncharged CPU stage (X1). ``ratios["eval"]`` = measured over planned of
      the completed runs (1.0 with none). Measured is every completed final's and anchor's
      ``gpu_stage.json`` ``wall_s`` (a missing file raises, R-T9e), and for a rand run its whole
      ledger ``wall_s``: Arm R is an eval-only child, so all of it is row 13 (R-T9h; its stage file
      is still required and bounded). A sweep's stage stays in ``reserve/tuning``.
    * ``smoke_h``, the phase smokes still to run (G-18), is added unscaled.
    * ``spent`` is everything in the ledger, every category: the 300 h budget is one pot.
    * ``remaining_s0_p``, ``ladder_basis`` and ``ladder_eval_basis`` come from the same
      classification: item 1 = the remaining ``cifar100__b3`` runs' planned train (each at its
      own ratio, ``anchor_s0_p`` the continuing part) plus their probed checkpoints (eval ratio,
      R-T9g), while none of them has started; item 2 = the
      unstarted runs' remaining ``planned_att_h`` (eval ratio); item 3 = the unstarted remaining
      P seed-0 runs that still continue (``horizon.hfix`` true, R-X12d), other than b3 while
      item 1 can still drop it (continuation, plus one hfix checkpoint of the run's own cell
      each, R-T9f); item 4 = 0, the held-out confirmation is never queued at a phase gate."""
    if not math.isfinite(smoke_h) or smoke_h < 0:
        raise ValueError(f"smoke_h must be a finite non-negative number, got {smoke_h!r}")
    from jepa_mu.runner.queue import read_queue  # lazy: queue.py imports this module
    from jepa_mu.runner.resolve import read_ladder_bits  # lazy: resolve imports this module too

    wall_h: dict[str, float] = {}
    done_ids: set[str] = set()
    for r in _ledger(budget_csv).read():
        wall_h[r["run_id"]] = wall_h.get(r["run_id"], 0.0) + float(r["wall_s"]) / 3600.0
        if r["outcome"] == "done":
            done_ids.add(r["run_id"])
    cells = _read_cells(cells_csv)
    runs_root = Path(runs_root)

    measured = {"P": 0.0, "S": 0.0, "P_s0": 0.0, "P_s12": 0.0}
    planned = dict(measured)
    remaining = {"P": 0.0, "P_s0": 0.0, "P_s12": 0.0, "S": 0.0, "eval": 0.0}
    remaining_s0_p = s0_probe_h = remaining_att_h = 0.0
    anchor_b3_h = anchor_b3_eval_h = 0.0
    b3_started = False  # R-X12b: item 1 can drop the b3 anchor only while none of it has started
    b3_s0: list[tuple[float, float]] = []  # its unstarted seed-0 run: (train, hfix ckpt) for item 3
    eval_measured_h = eval_planned_done_h = 0.0
    finals_seen: set[str] = set()
    seen: set[str] = set()
    anchor_queues: set[Path] = set()  # the queue files holding anchor finals (P6)
    for queue in queues:
        for row in read_queue(queue):
            if row.kind != "train":
                continue
            if row.run_id in seen:
                raise ValueError(f"{row.run_id} is in two queue files")
            seen.add(row.run_id)
            run = parse_run_id(row.run_id)
            if run.suffix is not None and run.suffix not in SWEEP_SUFFIXES:
                raise ValueError(f"{row.run_id}: a grid queue holds no {run.suffix!r} rows")
            try:
                cell = cells[run.cell_id]
            except KeyError:
                raise ValueError(f"{row.run_id}: {run.cell_id} is not in {cells_csv}") from None
            done = row.run_id in done_ids
            key = "P" if run.arm == "jepa" else "S"  # rand rows never read it
            if run.suffix is not None:  # a sweep point: spent, never in a ratio or the eval plan
                if not done:
                    remaining[key] += cell[f"planned_sweep_point_h_{key}"]
                continue
            is_final = run.arm != "rand"
            is_b3 = run.cell_id == ANCHOR_LADDER_CELL and cell["domain"] == "anchor"
            fresh = not started(runs_root, row.run_id)  # R-X12b: an executor can still change it
            if is_final:
                finals_seen.add(run.cell_id)
                if cell["domain"] == "anchor":
                    anchor_queues.add(Path(queue))
            b3_started = b3_started or (is_b3 and not fresh)
            hfix = att = False
            if run.arm == "jepa" and run.seed == 0:  # ladder items 3 and 2 leave their activation
                config = runs_beside(queue) / f"{row.run_id}.yaml"  # in the config (R-X12d)
                hfix, attentive = read_ladder_bits(config, row.run_id)
                att = cell["in_grid"] and attentive  # RD-C6: grid finals only
            eval_h = probed_checkpoints(run, hfix=hfix) * cell["planned_eval_ckpt_h"]
            att_h = cell["planned_att_h"] if att else 0.0
            if not done:
                remaining["eval"] += eval_h + att_h
                remaining_att_h += att_h if fresh else 0.0
                if is_final:
                    plan_h = cell[f"planned_gpu_h_{key}"]
                    # R-X12f: a P final at its own ratio, P_s0 while it continues
                    remaining[key if key == "S" else "P_s0" if hfix else "P_s12"] += plan_h
                    s0 = key == "P" and run.seed == 0 and fresh and hfix
                    if is_b3:
                        anchor_b3_h += plan_h  # item 1; not item 3 again (item 1 applies first)
                        anchor_b3_eval_h += eval_h
                        if s0:  # item 3's again if item 1 cannot run (R-X12b)
                            b3_s0.append((plan_h, cell["planned_eval_ckpt_h"]))
                    elif s0:
                        remaining_s0_p += plan_h
                        s0_probe_h += cell["planned_eval_ckpt_h"]  # its hfix checkpoint
                continue
            wall = wall_h.get(row.run_id, 0.0)
            stage = _stage_h(runs_root / row.run_id, row.run_id, wall)
            # a rand run is an eval-only child (X2): all its ledgered time is row 13 (R-T9h)
            eval_measured_h += wall if run.arm == "rand" else stage
            eval_planned_done_h += eval_h + att_h
            if is_final:
                # R-X12g: measured by continuation, as the remaining side projects (R-X12f)
                buckets = (key,) if key == "S" else ("P", "P_s0" if hfix else "P_s12")
                for b in buckets:
                    measured[b] += wall - stage
                    planned[b] += cell[f"planned_gpu_h_{key}"]

    for cell_id, cell in cells.items():
        if (cell["in_grid"] or cell["domain"] == "anchor") and cell_id not in finals_seen:
            if (
                cell_id == ANCHOR_LADDER_CELL
                and anchor_queues
                and all(anchor_dropped(q) for q in anchor_queues)
            ):
                continue  # RD-C6: ladder item 1 executed; nothing of it is left to project
            raise ValueError(
                f"{cell_id} (in_grid or anchor) in {cells_csv} has no final in the queues"
            )
    anchor_s0_p = sum(plan_h for plan_h, _ in b3_s0)  # item 1's part at P_s0 (R-X12f)
    if b3_started:  # R-X12b: grid.drop_anchor_b3 refuses now, so item 1 drops nothing
        anchor_b3_h = anchor_b3_eval_h = 0.0
        remaining_s0_p += anchor_s0_p
        s0_probe_h += sum(ckpt_h for _, ckpt_h in b3_s0)
        anchor_s0_p = 0.0

    def ratio(k: str, fallback: float) -> float:
        return measured[k] / planned[k] if planned[k] > 0 else fallback

    ratios = {"P": ratio("P", 1.0), "S": ratio("S", 1.0)}
    ratios["P_s0"] = ratio("P_s0", ratios["P"])
    ratios["P_s12"] = ratio("P_s12", ratios["P"])
    ratios["eval"] = eval_measured_h / eval_planned_done_h if eval_planned_done_h > 0 else 1.0
    remaining["smoke"] = smoke_h
    spent = spent_h(budget_csv)
    # Item 4 (the optional held-out confirmation) is never queued at a phase gate: 0 (T-17).
    basis = {1: anchor_b3_h, 2: remaining_att_h, 4: 0.0}
    eval_basis = {1: anchor_b3_eval_h, 3: s0_probe_h}
    return Projection(
        spent,
        remaining,
        project(spent, remaining, ratios),
        ratios,
        remaining_s0_p,
        anchor_s0_p,
        basis,
        eval_basis,
    )


def runs_beside(queue: Path) -> Path:
    """The run configs of the queue file ``queue``: ``configs/runs/`` beside ``configs/queues/``
    (genset's layout)."""
    return Path(queue).parent.parent / "runs"


def started(runs_root: Path, run_id: str) -> bool:
    """A run has started once its directory exists under ``runs_root``, or a retired one
    (``.failed.{n}``, A09). The ladder executors (``runner.grid``) leave a started run's config
    as it is (nothing changes mid-run), and ladder item 1 refuses once any b3 run has started, so
    the ladder bases count only unstarted runs (R-X12b): one predicate for both."""
    runs_root = Path(runs_root)
    return (runs_root / run_id).exists() or any(runs_root.glob(f"{run_id}.failed.*"))


def anchor_dropped(queue: Path) -> bool:
    """Ladder item 1 executed (RD-C6): the anchors' queue file ``queue`` (``p6a.csv``) lists no
    ``ANCHOR_LADDER_CELL`` run, and no config of it is left in ``configs/runs/`` beside it
    (``grid.drop_anchor_b3`` moved them to the amendment's record). A row deleted by hand, its
    config still in place, is no drop. ``phase_projection`` and ``analysis.g3.remaining_smoke_h``
    both read item 1 here."""
    from jepa_mu.runner.queue import read_queue  # lazy: queue.py imports this module
    from jepa_mu.runner.resolve import ANCHOR_PHASE  # lazy: resolve imports this module too

    def b3(run_id: str) -> bool:
        return parse_run_id(run_id).cell_id == ANCHOR_LADDER_CELL

    if any(b3(row.run_id) for row in read_queue(queue) if row.kind == "train"):
        return False
    return not any(b3(p.stem) for p in runs_beside(queue).glob(f"{ANCHOR_PHASE}-*.yaml"))


def ladder_savings(proj: Projection) -> tuple[float, ...]:
    """The projected saving of each ladder item (05 section 5.6), items 1-4 in order, all from
    ``proj`` (R-T9d).

    * Item 1 (drop the b3 anchor): its remaining planned train, each run at the ratio
      ``phase_projection`` projects it at (R-X12f: ``anchor_s0_p`` at ``P_s0``, the rest at
      ``P_s12``), plus its probed checkpoints' planned eval x the eval ratio (R-T9g).
    * Item 2 (drop the attentive deltas): the remaining ``planned_att_h`` x the eval ratio.
    * Item 3 (drop the seed-0 continuations, 05:1172-1175): ``remaining_s0_p`` x (``P_s0`` -
      ``P_s12``), clamped at 0 (R-T9c), plus the hfix probe sets no longer taken: one checkpoint's
      planned eval per remaining P seed-0 run x the eval ratio (R-T9f). The b3 runs are in item 1,
      unless one has started (item 1 then saves 0 and b3-s0 is item 3's, R-X12b). The
      projection prices those runs at ``P_s0`` and, once item 3 re-emitted them, at ``P_s12``
      (R-X12f), so the activation removes exactly this saving, unless the clamp bit: with
      ``P_s0 < P_s12`` the move raises the projection by what the clamp left out.
    * Item 4: 0 at a phase gate.

    Every basis counts only runs not yet started (R-X12b): an item's executor leaves a started
    run as it is."""
    r = proj.ratios
    b3_rest = proj.ladder_basis[1] - proj.anchor_s0_p  # b3's runs that do not continue
    return (
        proj.anchor_s0_p * r["P_s0"] + b3_rest * r["P_s12"] + proj.ladder_eval_basis[1] * r["eval"],
        proj.ladder_basis[2] * r["eval"],
        max(0.0, proj.remaining_s0_p * (r["P_s0"] - r["P_s12"]))
        + proj.ladder_eval_basis[3] * r["eval"],
        proj.ladder_basis[4] * r["P"],
    )


@dataclass(frozen=True)
class LadderPlan:
    """``items`` are 1-based ladder items, a prefix of the ladder in order; ``after`` is the
    projected total once they are applied.

    ``items`` is RD-D8's prefix, not the proposal; an item may save 0 h (R-X12b: the gate
    blocks' ``_ladder_line`` proposes only the items that save more)."""

    items: tuple[int, ...]
    after: float
    action: Literal["none", "propose", "finish_disclose", "stop_user_rules"]


def ladder_plan(total: float, savings: Sequence[float]) -> LadderPlan:
    """RD-D8 (D G-8): at most 240 h -> ``none``; above it the shortest ladder prefix that reaches
    240 h -> ``propose``; if even the full ladder leaves more than 240 h: at most 300 h ->
    ``finish_disclose`` (finish the grid, disclose the breach), above 300 h -> ``stop_user_rules``
    (stop, the user rules the fallback switch). The ladder's order is fixed (05 section 5.6). A
    negative saving raises: it would make a longer prefix look worse."""
    if any(s < 0 for s in savings):
        raise ValueError(f"ladder savings must be >= 0, got {list(savings)}")
    if total <= WORKING_CAP_H:
        return LadderPlan((), total, "none")
    after = total
    for k, saving in enumerate(savings, start=1):
        after -= saving
        if after <= WORKING_CAP_H:
            return LadderPlan(tuple(range(1, k + 1)), after, "propose")
    action = "finish_disclose" if after <= HARD_CAP_H else "stop_user_rules"
    return LadderPlan(tuple(range(1, len(savings) + 1)), after, action)
