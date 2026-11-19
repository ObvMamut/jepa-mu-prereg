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
from typing import Literal

from jepa_mu.runner.plan import parse_run_id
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
# Phase 3 (D G-13, C G-16): one ED row per (domain, arm); sweeps are "tuning" (05:973-974, in the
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

G2_ESCALATION_GPU_H = 10.0  # 05:468-471: after 10 GPU-h of G2 debugging the user chooses

# P1 tabular sizing (05:285): the tabular time-cap spends 1.6 GPU-h per family on average.
TABULAR_BUDGET_GPU_S = 1.6 * 3600
TABULAR_CAP_FLOOR = 50  # below this many epochs the family is infeasible (None)

# Thermal discount windows, in seconds of the 1 h re-bench (05:583-586).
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
    A missing ledger is 0.0."""
    rows = _ledger(path).read()
    return sum(float(r["wall_s"]) for r in rows if r["category"].startswith(prefix)) / 3600.0


def g2_escalation_due(path: Path) -> bool:
    """True once G2 debugging has used its 10 GPU-h (the user then rules, 05:468-471)."""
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
    row), ``anchor`` (a P6 anchor final of either arm -> ``row12/anchor``) or ``rand`` (Arm R ->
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
        if domain != "anchor":
            raise ValueError(f"kind anchor needs domain anchor, got {domain!r}")
        return "row12/anchor"
    if kind != "final":
        raise ValueError(f"unknown run kind {kind!r}")
    if domain == "audio":
        group = (
            "audiomnist" if dataset == "audiomnist" else "sc" if dataset.startswith("sc") else ""
        )
    else:
        group = domain
    try:
        return _FINAL_CATEGORY[(group, arm)]
    except KeyError:
        raise ValueError(
            f"no budget row for a final of domain {domain!r}, dataset {dataset!r}, arm {arm!r}"
        ) from None


# --------------------------------------------------------------------------- Phase 3: RD-D8

WORKING_CAP_H = 240.0  # 05:1023-1026: above this the ladder is proposed
HARD_CAP_H = 300.0  # above this even after the full ladder, the grid stops
# 05:843: row 13 (evaluation) is planned at 3.6 GPU-h for the whole grid.
ROW13_PLANNED_H = 3.6
# 02 section 4.2: a sweep point is a quarter of a final (P: ceil(cap/4) epochs; S: 25% of cap_S).
SWEEP_FRACTION = 0.25
SWEEP_SUFFIXES = ("lrA", "lrB", "lrC")
UNSCALED = frozenset({"smoke"})  # remaining planned hours that no ratio rescales
# The ladder items (05 section 5.6) priced at an arm's ratio; item 3 is priced by the
# seed-0 / seeds-1-2 ratio gap (RD-D8), item 4 (the optional held-out confirmation) at P.
_LADDER_RATIO = {1: "P", 2: "eval", 4: "P"}
LADDER_ITEMS = (1, 2, 3, 4)


@dataclass(frozen=True)
class Projection:
    """RD-D8's phase-gate numbers. ``remaining`` is planned GPU-h by ratio key (``P``, ``S``,
    ``eval`` and the unscaled ``smoke``); ``ratios`` has ``P``, ``S``, ``eval``, ``P_s0`` (the P
    ratio over seed-0 finals) and ``P_s12`` (over seeds 1-2)."""

    spent: float
    remaining: Mapping[str, float]
    total: float
    ratios: Mapping[str, float]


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


def _stage_h(run_dir: Path) -> float:
    """The GPU stage's own wall_s in hours (R5): ``eval/gpu_stage.json``, 0 when absent."""
    path = run_dir / "eval" / "gpu_stage.json"
    try:
        wall_s = float(json.loads(path.read_text(encoding="utf-8"))["wall_s"])
    except FileNotFoundError:
        return 0.0
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"{path}: no usable wall_s ({e!r})") from e
    if not math.isfinite(wall_s) or wall_s < 0:
        raise ValueError(f"{path}: wall_s must be finite and >= 0, got {wall_s!r}")
    return wall_s / 3600.0


def _cell_planned(cells_csv: Path) -> dict[str, tuple[float, float]]:
    with Path(cells_csv).open(newline="", encoding="utf-8") as f:
        return {
            r["cell_id"]: (float(r["planned_gpu_h_P"]), float(r["planned_gpu_h_S"]))
            for r in csv.DictReader(f)
        }


def phase_projection(
    budget_csv: Path,
    cells_csv: Path,
    queues: Sequence[Path],
    runs_root: Path,
    *,
    smoke_h: float,
) -> Projection:
    """RD-D8 (D G-8): the projected total at a phase gate, with one measured/planned ratio per arm.

    ``queues`` are every grid phase's queue file (the eval plan below is the whole grid's).

    * ``ratios["P"]`` / ``["S"]`` = sum of measured ``wall_s`` over sum of planned (``cells.csv``
      ``planned_gpu_h_P/S`` per final) over the COMPLETED (a ledger row with outcome ``done``) grid
      finals of the arm, and nothing else: a running final, one with only failed attempts and a
      sweep do not enter; every row of the queues without a done row is remaining. A final's GPU
      stage is inside its ledger ``wall_s`` (R5); its recorded ``eval/gpu_stage.json`` ``wall_s``
      moves to row 13, so it leaves the P/S numerator and joins the eval one. ``P_s0`` / ``P_s12``
      are the P ratio over seed-0 and seeds-1-2 finals. With no completed run the ratio is the
      planning rate 1.0 (``P_s0`` / ``P_s12`` then follow ``P``).
    * Sweeps are projected with their arm's ratio, at ``SWEEP_FRACTION`` of the cell's final.
    * ``ratios["eval"]``: the eval units are every final (its stage) and every Arm R row; row 13's
      3.6 h plan (``ROW13_PLANNED_H``) is split equally over them. Measured = the completed
      finals' stage seconds + the completed rand runs' ledger ``wall_s`` (a rand run's own stage is
      its whole run, so its stage file is not added twice). A sweep's stage stays in
      ``reserve/tuning`` (A section 7).
    * ``smoke_h``, the phase smokes still to run (G-18), is added unscaled.
    * ``spent`` is everything in the ledger, every category: the 300 h budget is one pot."""
    if not math.isfinite(smoke_h) or smoke_h < 0:
        raise ValueError(f"smoke_h must be a finite non-negative number, got {smoke_h!r}")
    from jepa_mu.runner.queue import read_queue  # lazy: queue.py imports this module

    # A run is completed iff the ledger holds a "done" row for it; its measured hours are all of
    # its charged rows (failed, interrupted and lost attempts included: the ledger charged them).
    wall_h: dict[str, float] = {}
    done_ids: set[str] = set()
    for r in _ledger(budget_csv).read():
        wall_h[r["run_id"]] = wall_h.get(r["run_id"], 0.0) + float(r["wall_s"]) / 3600.0
        if r["outcome"] == "done":
            done_ids.add(r["run_id"])
    planned_by_cell = _cell_planned(cells_csv)
    runs_root = Path(runs_root)

    measured = {"P": 0.0, "S": 0.0, "P_s0": 0.0, "P_s12": 0.0}
    planned = dict(measured)
    remaining = {"P": 0.0, "S": 0.0}
    units = units_done = 0
    eval_measured_h = 0.0
    seen: set[str] = set()
    for queue in queues:
        for row in read_queue(queue):
            if row.kind != "train":
                continue
            if row.run_id in seen:
                raise ValueError(f"{row.run_id} is in two queue files")
            seen.add(row.run_id)
            run = parse_run_id(row.run_id)
            done = row.run_id in done_ids
            if run.arm == "rand":
                units += 1
                if done:
                    units_done += 1
                    eval_measured_h += wall_h.get(row.run_id, 0.0)
                continue
            if run.suffix is not None and run.suffix not in SWEEP_SUFFIXES:
                raise ValueError(f"{row.run_id}: a grid queue holds no {run.suffix!r} rows")
            try:
                p_h, s_h = planned_by_cell[run.cell_id]
            except KeyError:
                raise ValueError(f"{row.run_id}: {run.cell_id} is not in {cells_csv}") from None
            key = "P" if run.arm == "jepa" else "S"
            plan_h = p_h if key == "P" else s_h
            if run.suffix is not None:  # a sweep point: spent, never in a ratio
                if not done:
                    remaining[key] += SWEEP_FRACTION * plan_h
                continue
            units += 1
            if not done:
                remaining[key] += plan_h
                continue
            wall = wall_h.get(row.run_id, 0.0)
            stage = min(_stage_h(runs_root / row.run_id), wall)
            units_done += 1
            eval_measured_h += stage
            buckets = (key,) if key == "S" else ("P", "P_s0" if run.seed == 0 else "P_s12")
            for b in buckets:
                measured[b] += wall - stage
                planned[b] += plan_h

    def ratio(k: str, fallback: float) -> float:
        return measured[k] / planned[k] if planned[k] > 0 else fallback

    ratios = {"P": ratio("P", 1.0), "S": ratio("S", 1.0)}
    ratios["P_s0"] = ratio("P_s0", ratios["P"])
    ratios["P_s12"] = ratio("P_s12", ratios["P"])
    unit_h = ROW13_PLANNED_H / units if units else 0.0
    ratios["eval"] = eval_measured_h / (units_done * unit_h) if units_done else 1.0
    remaining["eval"] = (units - units_done) * unit_h
    remaining["smoke"] = smoke_h
    spent = spent_h(budget_csv)
    return Projection(spent, remaining, project(spent, remaining, ratios), ratios)


def ladder_savings(
    proj: Projection, remaining_planned: Mapping[int, float], remaining_s0_p: float
) -> tuple[float, ...]:
    """The projected saving of each ladder item (05 section 5.6), items 1-4 in order.

    Item 3 (drop the seed-0 continuations) saves ``remaining_s0_p`` (the remaining seed-0 P
    planned GPU-h) x (``P_s0`` - ``P_s12``) (RD-D8). Every other item saves the remaining planned
    GPU-h of the runs it removes (``remaining_planned[item]``, 0 when absent) x its ratio: P for
    items 1 and 4, eval for item 2."""
    bad = sorted(set(remaining_planned) - set(LADDER_ITEMS))
    if bad:
        raise ValueError(f"no ladder item {bad}; items are {LADDER_ITEMS}")
    out = []
    for item in LADDER_ITEMS:
        if item == 3:
            out.append(remaining_s0_p * (proj.ratios["P_s0"] - proj.ratios["P_s12"]))
        else:
            out.append(remaining_planned.get(item, 0.0) * proj.ratios[_LADDER_RATIO[item]])
    return tuple(out)


@dataclass(frozen=True)
class LadderPlan:
    """``items`` are 1-based ladder items, a prefix of the ladder in order; ``after`` is the
    projected total once they are applied."""

    items: tuple[int, ...]
    after: float
    action: Literal["none", "propose", "finish_disclose", "stop_user_rules"]


def ladder_plan(total: float, savings: Sequence[float]) -> LadderPlan:
    """RD-D8 (D G-8): at most 240 h -> ``none``; above it the shortest ladder prefix that reaches
    240 h -> ``propose``; if even the full ladder leaves more than 240 h: at most 300 h ->
    ``finish_disclose`` (finish the grid, disclose the breach), above 300 h -> ``stop_user_rules``
    (stop, the user rules the fallback switch). The ladder's order is fixed (05 section 5.6)."""
    if total <= WORKING_CAP_H:
        return LadderPlan((), total, "none")
    after = total
    for k, saving in enumerate(savings, start=1):
        after -= saving
        if after <= WORKING_CAP_H:
            return LadderPlan(tuple(range(1, k + 1)), after, "propose")
    action = "finish_disclose" if after <= HARD_CAP_H else "stop_user_rules"
    return LadderPlan(tuple(range(1, len(savings) + 1)), after, action)
