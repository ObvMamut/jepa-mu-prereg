"""The weekly cadence report: thermal week, budget, disk, and the scoop sweep when asked (plan
Task 24; digest D G-16, T-18; 05 §8.3 (05:1386-1387), 06 §5.3 (06:555-556, 06:584-587);
rulings §3; the controller's parked note on empty thermal cells).

Why. The grid runs for weeks on a laptop GPU that throttles. 05 §8.3 asks for a manual weekly
look (about 30 minutes): the scoop sweep, a thermal and budget summary into the gate ledger, and
the disk check. This module computes that look; ``analysis.gate_blocks.weekly_block`` renders it,
and ``tools/weekly.py`` (or ``tools/gate_block.py weekly``) prints it. Nothing here schedules
anything: the user runs it by hand (D G-16, the user's standing rule), and nothing here writes a
file (the scoop sweep, behind ``--scoop``, writes only its own ``results/scoop/{date}/``).

The thermal week (06:584-587, D T-18), over the samples of ``results/gpu_log_all.csv`` with
``start <= timestamp < end``:

* only **busy** samples count (utilization >= 50 %, ``monitor.gpu_log``'s rule): an idle GPU sits
  cool at 210 MHz and says nothing about the training load;
* ``median_c`` and ``p95_c``: the median and the 95th percentile (linear interpolation, numpy's
  default) of their temperatures;
* ``throttled_min``: busy samples with software or hardware thermal slowdown active
  (``gpu_log.throttled_count``), 10 s each (the sidecar's cadence), in minutes;
* ``derate``: the median busy SM clock (``gpu_log.summarize``'s) over the re-bench's cold clock
  ``cold_sm_clock_mhz`` (06:555-556). A worsening derate across weeks is the early warning that
  slowdown will eat the reserve; the trend is read across the ledger's weekly blocks;
* ``n_busy`` (and ``busy_h``, 10 s each): how much load the figures above rest on, so a week of
  a few busy minutes is not read like a week of training.

Undefined values are NaN (no busy sample; no cold clock), never a guess.

The budget block is ``runner.budget.spent_h`` per ledger category, every ``CATEGORIES`` key; R5's
row-13 line, ``runner.budget.gpu_stage_h`` (the finals' and anchors' GPU stages, charged to their
own rows and reported under row 13); and the G-8 projection (``runner.budget.phase_projection``),
which exists only after G3 wrote ``results/cells.csv``. Its unscaled smoke term is
``analysis.g3.remaining_smoke_h`` (R-T24a, R-T24g): G3's ``smoke_h`` for the P2-P6 smokes not yet
passed on CUDA, never a hand-set number (X0.2). The disk block is ``monitor.disk.check``. ``thermal_missing``
counts the ``results.csv`` rows of CUDA-trained runs whose thermal cells are empty: such a run's
summary had
``thermal`` None-valued (no busy sample to report, typically a sidecar that logged nothing), and
that cannot be recovered once ``train_summary.json`` is final. Arm R trains nothing and is exempt
(Task 17); a CPU run has no GPU to report.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jepa_mu.analysis.scoop import ScoopSweep, read_sweeps
from jepa_mu.monitor import disk
from jepa_mu.monitor.disk import DiskState
from jepa_mu.monitor.gpu_log import is_busy, summarize, throttled_count
from jepa_mu.runner.budget import CATEGORIES, Projection, gpu_stage_h, phase_projection, spent_h
from jepa_mu.runner.plan import REPO_ROOT
from jepa_mu.utils.log import decode_csv_lines, rows_as_dicts

WEEK = timedelta(days=7)
SAMPLE_S = 10.0  # the sidecar's cadence (gpu_log.run_sidecar, interval_s=10): one sample = 10 s
P95 = 95.0
TRAINED_ARMS = ("jepa", "sup")  # Arm R trains nothing: exempt from thermal (Task 17)
# Where the tools find their inputs under a root (each the writer's own default path).
BUDGET_CSV = Path("results/budget.csv")
GPU_LOG_ALL = Path("results/gpu_log_all.csv")  # runner.run.GPU_LOG_ALL
BASELINE = Path("results/p1/thermal_baseline.json")  # tools/thermal_rebench.py's output
RESULTS_CSV = Path("results/results.csv")
CELLS_CSV = Path("results/cells.csv")  # written at G3: no projection before it
G3_JSON = Path("results/g3/g3.json")
QUEUES = Path("configs/queues")
SCOOP = Path("results/scoop")
GRID_QUEUE_GLOB = "p[2-7]a.csv"  # every grid phase's queue (phase_projection needs them all)


@dataclass(frozen=True)
class ThermalWeek:
    """One week's thermal summary (module docstring); NaN where undefined. ``n_busy`` is the
    busy samples the figures rest on."""

    median_c: float
    p95_c: float
    throttled_min: float
    derate: float
    n_busy: int

    @property
    def busy_h(self) -> float:
        return self.n_busy * SAMPLE_S / 3600.0


@dataclass(frozen=True)
class WeeklyReport:
    """D G-16's three blocks plus the optional sweep. ``spent`` has every ``CATEGORIES`` key in
    sorted order (0.0 when nothing is charged there); ``projection`` is None before G3;
    ``[start, end)`` is the thermal window; ``thermal_missing`` is run id -> rows; ``stage_h`` is
    R5's row-13 line, the GPU-stage hours inside ``spent`` (module docstring)."""

    thermal: ThermalWeek
    spent: Mapping[str, float]
    projection: Projection | None
    disk: DiskState
    scoop: ScoopSweep | None
    start: datetime
    end: datetime
    thermal_missing: Mapping[str, int]
    stage_h: float

    def __post_init__(self) -> None:
        for name in ("spent", "thermal_missing"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def _aware(t: datetime, name: str) -> None:
    if t.tzinfo is None:
        raise ValueError(f"{name} must carry a timezone (the GPU log is UTC), got {t!r}")


def utc_time(text: str) -> datetime:
    """An ISO-8601 time with a zone (``2026-11-19T12:00:00Z``) as UTC; the tools' ``--now``."""
    t = datetime.fromisoformat(text)
    _aware(t, "the time")
    return t.astimezone(UTC)


def _rows(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    return rows_as_dicts(decode_csv_lines(path.read_bytes()), path)


def _cold_clock(baseline: Mapping) -> float | None:
    v = baseline.get("cold_sm_clock_mhz")
    if isinstance(v, bool) or not isinstance(v, int | float) or not (math.isfinite(v) and v > 0):
        return None
    return float(v)


def thermal_week(
    gpu_log_all: Path, baseline: Mapping, start: datetime, end: datetime
) -> ThermalWeek:
    """The thermal week over ``[start, end)`` of ``gpu_log_all`` (module docstring, D T-18).
    ``baseline`` is the re-bench's ``thermal_baseline.json``; only ``cold_sm_clock_mhz`` is read."""
    _aware(start, "start")
    _aware(end, "end")
    window = [
        r for r in _rows(gpu_log_all) if start <= datetime.fromisoformat(r["timestamp_utc"]) < end
    ]
    busy = [r for r in window if is_busy(r)]
    temps = [float(r["temperature_gpu"]) for r in busy if r["temperature_gpu"] != ""]
    clock = summarize(window)["median_sm_clock_mhz"]
    cold = _cold_clock(baseline)
    return ThermalWeek(
        median_c=float(statistics.median(temps)) if temps else math.nan,
        p95_c=float(np.percentile(temps, P95, method="linear")) if temps else math.nan,
        throttled_min=throttled_count(window) * SAMPLE_S / 60.0,  # summarize's throttle count
        derate=clock / cold if clock is not None and cold is not None else math.nan,
        n_busy=len(busy),
    )


def spent_by_category(budget_csv: Path) -> dict[str, float]:
    """``runner.budget.spent_h`` of every ledger category, in sorted order. ``spent_h`` matches a
    prefix, so this refuses a category set in which one name prefixes another (it would count
    the longer one's hours twice)."""
    cats = sorted(CATEGORIES)
    clash = [(a, b) for a in cats for b in cats if a != b and b.startswith(a)]
    if clash:
        raise ValueError(f"budget categories prefix one another: {clash}")
    return {c: spent_h(budget_csv, c) for c in cats}


def thermal_missing(results_csv: Path, runs_root: Path) -> dict[str, int]:
    """Run id -> how many of its ``results.csv`` rows have an empty ``throttle_pct`` or
    ``median_sm_clock_mhz``, for the CUDA-trained runs (``train_summary.json`` ``device`` cuda,
    arm jepa or sup) only. No ``results.csv`` yet: none. A row whose run has no summary raises:
    its device cannot be told, and rows exist only for finished runs."""
    from jepa_mu.analysis.results_io import read_results  # its validation reads the predictions

    results_csv = Path(results_csv)
    if not results_csv.exists():
        return {}
    devices: dict[str, str] = {}
    out: dict[str, int] = {}
    for row in read_results(results_csv):
        if row["arm"] not in TRAINED_ARMS:
            continue
        rid = row["run_id"]
        if rid not in devices:
            path = Path(runs_root) / rid / "train_summary.json"
            try:
                devices[rid] = json.loads(path.read_text(encoding="utf-8"))["device"]
            except FileNotFoundError:
                raise FileNotFoundError(f"{rid}: rows in {results_csv} but no {path}") from None
        if devices[rid] == "cuda" and "" in (row["throttle_pct"], row["median_sm_clock_mhz"]):
            out[rid] = out.get(rid, 0) + 1
    return out


def weekly(
    budget_csv: Path,
    gpu_log_all: Path,
    baseline: Mapping,
    *,
    now: datetime,
    projection: Projection | None,
    disk_check: Callable[[Path], DiskState] = disk.check,
    scoop: ScoopSweep | None = None,
    root: Path = REPO_ROOT,
    runs_root: Path | None = None,
) -> WeeklyReport:
    """D G-16: the thermal week ending ``now``, spent per category and R5's GPU-stage hours,
    ``projection`` as given (None before G3), ``disk_check(root)``, ``scoop`` as given, and the
    empty-thermal row count over ``root/results/results.csv`` (run directories under
    ``runs_root``, default ``root/runs``)."""
    _aware(now, "now")
    root = Path(root)
    runs_root = root / "runs" if runs_root is None else Path(runs_root)
    start = now - WEEK
    return WeeklyReport(
        thermal=thermal_week(gpu_log_all, baseline, start, now),
        spent=spent_by_category(budget_csv),
        projection=projection,
        disk=disk_check(root),
        scoop=scoop,
        start=start,
        end=now,
        thermal_missing=thermal_missing(root / RESULTS_CSV, runs_root),
        stage_h=gpu_stage_h(budget_csv, runs_root),
    )


# --------------------------------------------------------------------------- the tools' inputs


def grid_projection(root: Path, runs_root: Path) -> Projection | None:
    """``runner.budget.phase_projection`` over every grid queue under ``root/configs/queues``;
    None before G3 (no ``root/results/cells.csv``). The smoke term is
    ``analysis.g3.remaining_smoke_h`` of G3's record and the queues and smoke results under
    ``root`` (R-T24a, R-T24g): the P2-P6 smokes not yet passed on CUDA."""
    root = Path(root)
    cells = root / CELLS_CSV
    if not cells.exists():
        return None
    from jepa_mu.analysis.g3 import read_g3, remaining_smoke_h  # lazy: the whole G3 stack

    g3 = read_g3(root / G3_JSON)
    smoke_h = remaining_smoke_h(g3.smoke_h, sum(c.in_grid for c in g3.cells), root=root)
    queues = sorted((root / QUEUES).glob(GRID_QUEUE_GLOB))
    if not queues:
        raise FileNotFoundError(f"{root / QUEUES}: no grid queue ({GRID_QUEUE_GLOB})")
    return phase_projection(root / BUDGET_CSV, cells, queues, runs_root, smoke_h=smoke_h)


def report_at(
    root: Path,
    *,
    now: datetime,
    runs_root: Path | None = None,
    scoop: ScoopSweep | None = None,
    disk_check: Callable[[Path], DiskState] = disk.check,
) -> WeeklyReport:
    """``weekly`` on the files under ``root`` (each at its writer's default path). ``scoop``
    defaults to the latest saved sweep dated inside the week, if any: no network here. Inside
    means after the UTC date of ``now - WEEK`` and up to ``now``'s, so a sweep belongs to one
    weekly report only, the earliest whose week covers it."""
    root = Path(root)
    runs_root = root / "runs" if runs_root is None else Path(runs_root)
    baseline_path = root / BASELINE
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    )
    if scoop is None:
        _aware(now, "now")
        lo, hi = (now - WEEK).astimezone(UTC).date(), now.astimezone(UTC).date()
        week = [s for s in read_sweeps(root / SCOOP) if lo < s.date <= hi]  # sweeps are UTC-dated
        scoop = week[-1] if week else None
    return weekly(
        root / BUDGET_CSV,
        root / GPU_LOG_ALL,
        baseline,
        now=now,
        projection=grid_projection(root, runs_root),
        disk_check=disk_check,
        scoop=scoop,
        root=root,
        runs_root=runs_root,
    )
