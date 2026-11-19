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
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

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
