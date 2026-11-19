"""nvidia-smi sidecar: a 10 s GPU telemetry log beside every run (digest 06 section 1.3, D18).

Why it exists. A laptop RTX 3050 throttles under sustained load, and the study sizes its epoch
caps with a thermal discount D (``runner.budget.thermal_discount``). The sidecar records, per
run, whether the GPU was actually throttled, so a slow run can be told apart from a broken one
and the paper can report ``throttle_pct`` and ``median_sm_clock_mhz`` per run. It also records
whether the laptop is on AC power, because losing AC mid-run clocks the GPU down and is the
single most common cause of a "mysteriously slow" night.

Rules that are easy to get wrong:

* Never pass ``-c`` to nvidia-smi: that is ``--compute-mode``, not a count. ``-l SEC`` loops.
* Field names are the ``clocks_event_reasons.*`` forms the driver prints in its own header (D18).
* nvidia-smi prints timestamps in local time, so the child runs with ``TZ=UTC``.
* No power capping (``-pl``) is ever applied.

The sidecar is a child process of the run. It exits when its parent changes (the run died and the
sidecar was re-parented) or on SIGTERM, so it cannot outlive the run and keep logging.
"""

from __future__ import annotations

import csv
import os
import signal
import statistics
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from jepa_mu.utils.log import CsvLog, event

GPU_FIELDS = (
    "timestamp",
    "temperature.gpu",
    "utilization.gpu",
    "power.draw",
    "clocks.sm",
    "clocks_event_reasons.active",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
    "memory.used",
)
GPU_COLUMNS = (
    "timestamp_utc",
    "temperature_gpu",
    "utilization_gpu",
    "power_draw_w",
    "clocks_sm_mhz",
    "event_reasons_active",
    "sw_thermal_slowdown",
    "hw_thermal_slowdown",
    "memory_used_mib",
    "ac_online",
)
SOURCE = "gpu_log"
BUSY_UTIL_PCT = 50  # throttle_pct / median clock only look at samples under real load (K16)
MAX_SAMPLE_GAP_S = 30  # 3x the 10 s cadence; a longer gap ends a throttle stretch
COOLDOWN_SPAN_S = 600  # hw thermal slowdown for this long asks the queue for a 15 min idle gap
POWER_SUPPLY_DIR = Path("/sys/class/power_supply")


def sidecar_cmd(interval_s: int = 10) -> list[str]:
    return [
        "nvidia-smi",
        "--query-gpu=" + ",".join(GPU_FIELDS),
        "--format=csv,noheader,nounits",
        "-l",
        str(interval_s),
    ]


# --------------------------------------------------------------------------- parsing


def _num(cell: str) -> int | float | str:
    """Number as printed (``nounits``); ``[N/A]``/``N/A``/empty -> ``""``."""
    if cell in ("", "[N/A]", "N/A", "[Not Supported]", "Not Supported"):
        return ""
    try:
        return int(cell)
    except ValueError:
        return float(cell)


def _flag(cell: str) -> int | str:
    if cell == "Active":
        return 1
    if cell == "Not Active":
        return 0
    if cell in ("[N/A]", "N/A", "[Not Supported]", "Not Supported", ""):
        return ""
    raise ValueError(f"expected Active/Not Active, got {cell!r}")


def parse_sample(line: str, ac_online: int | None) -> dict[str, Any]:
    """One nvidia-smi CSV line (fields in :data:`GPU_FIELDS` order, TZ=UTC) -> a ``GPU_COLUMNS``
    row. ``2026/11/18 22:45:52.325`` becomes ``2026-11-18T22:45:52.325Z``. Raises ``ValueError``
    on a line that is not a sample."""
    cells = next(csv.reader([line.strip()], skipinitialspace=True))
    if len(cells) != len(GPU_FIELDS):
        raise ValueError(f"expected {len(GPU_FIELDS)} fields, got {len(cells)}: {line!r}")
    ts = datetime.strptime(cells[0], "%Y/%m/%d %H:%M:%S.%f")
    return {
        "timestamp_utc": ts.strftime("%Y-%m-%dT%H:%M:%S.") + f"{ts.microsecond // 1000:03d}Z",
        "temperature_gpu": _num(cells[1]),
        "utilization_gpu": _num(cells[2]),
        "power_draw_w": _num(cells[3]),
        "clocks_sm_mhz": _num(cells[4]),
        "event_reasons_active": cells[5],
        "sw_thermal_slowdown": _flag(cells[6]),
        "hw_thermal_slowdown": _flag(cells[7]),
        "memory_used_mib": _num(cells[8]),
        "ac_online": "" if ac_online is None else ac_online,
    }


def read_ac_online(root: Path = POWER_SUPPLY_DIR) -> int | None:
    """1 if any ``Mains`` supply is online, 0 if there are Mains supplies and none is online,
    ``None`` if there is none to read (a desktop, a container)."""
    seen = False
    for supply in sorted(Path(root).glob("*")):
        try:
            if (supply / "type").read_text().strip() != "Mains":
                continue
            online = (supply / "online").read_text().strip()
        except OSError:
            continue
        seen = True
        if online == "1":
            return 1
    return 0 if seen else None


# --------------------------------------------------------------------------- summary


def _ts(cell: str) -> datetime:
    return datetime.fromisoformat(cell)


def is_busy(row: Mapping[str, str]) -> bool:
    """A sample under load (utilization >= 50 %): the only samples any thermal figure reads (an
    idle GPU sits cool at 210 MHz and says nothing about throttling)."""
    return row["utilization_gpu"] != "" and float(row["utilization_gpu"]) >= BUSY_UTIL_PCT


def throttled_count(rows: Sequence[Mapping[str, str]]) -> int:
    """The busy samples among ``rows`` with software or hardware thermal slowdown active: the
    count behind ``summarize``'s ``throttle_pct`` and the weekly report's throttled minutes."""
    return sum(
        1
        for r in rows
        if is_busy(r) and (r["sw_thermal_slowdown"] == "1" or r["hw_thermal_slowdown"] == "1")
    )


def summarize(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Run-level thermal summary of ``gpu_log.csv`` rows (the ``GPU_COLUMNS`` strings).

    ``throttle_pct`` and ``median_sm_clock_mhz`` use only samples with ``utilization_gpu >= 50``:
    an idle GPU sits at 210 MHz and would say nothing about throttling. ``hw_thermal_max_span_s``
    is the longest stretch of consecutive *busy* samples with hardware thermal slowdown active
    (first to last sample of the stretch). A stretch ends at any sample that is idle or not
    hw-throttled, and at a gap of more than 30 s between samples (three sampling intervals: a
    suspend or a sidecar restart). ``cooldown_requested`` is that span reaching 600 s; it is the
    queue that acts on it, between runs and never mid-run.
    """
    if not rows:
        return {
            "n_samples": 0,
            "n_busy": 0,
            "throttle_pct": None,
            "median_sm_clock_mhz": None,
            "hw_thermal_max_span_s": None,
            "cooldown_requested": False,
        }
    busy = [r for r in rows if is_busy(r)]
    throttled = throttled_count(busy)
    clocks = [float(r["clocks_sm_mhz"]) for r in busy if r["clocks_sm_mhz"] != ""]
    max_span, start, last = 0.0, None, None
    for r in rows:
        if is_busy(r) and r["hw_thermal_slowdown"] == "1":
            now = _ts(r["timestamp_utc"])
            if last is not None and (now - last).total_seconds() > MAX_SAMPLE_GAP_S:
                start = None  # a suspend or a sidecar restart: the stretch is not continuous
            start = now if start is None else start
            last = now
            max_span = max(max_span, (last - start).total_seconds())
        else:
            start = last = None
    return {
        "n_samples": len(rows),
        "n_busy": len(busy),
        "throttle_pct": 100.0 * throttled / len(busy) if busy else None,
        "median_sm_clock_mhz": round(statistics.median(clocks)) if clocks else None,
        "hw_thermal_max_span_s": max_span,
        "cooldown_requested": max_span >= COOLDOWN_SPAN_S,
    }


# --------------------------------------------------------------------------- the sidecar


def run_sidecar(
    run_dir: Path,
    run_id: str,
    all_log: Path,
    *,
    interval_s: int = 10,
    popen: Callable[..., Any] = subprocess.Popen,
    read_ac: Callable[[], int | None] = read_ac_online,
    getppid: Callable[[], int] = os.getppid,
) -> int:
    """Stream nvidia-smi into ``run_dir/gpu_log.csv`` and ``all_log`` (same row, ``run_id`` first).

    AC flips are written to ``run_dir/events.jsonl`` (``ac_lost`` on 1 -> 0, ``ac_restored`` on
    0 -> 1; an unreadable AC state never raises an event). A line that is not a sample is
    recorded as a ``note`` event and skipped, so a driver hiccup cannot kill the log. Returns 0
    when the stream ends, the parent changes or SIGTERM arrives.
    """
    run_dir = Path(run_dir)
    own = CsvLog(run_dir / "gpu_log.csv", GPU_COLUMNS)
    everything = CsvLog(Path(all_log), ("run_id", *GPU_COLUMNS))
    parent = getppid()
    env = {**os.environ, "TZ": "UTC"}
    proc = popen(sidecar_cmd(interval_s), stdout=subprocess.PIPE, text=True, env=env, bufsize=1)
    stop = False

    def _on_term(signum: int, frame: Any) -> None:
        nonlocal stop
        stop = True
        proc.terminate()

    previous = None
    try:
        previous = signal.signal(signal.SIGTERM, _on_term)
    except ValueError:  # not the main thread: the caller owns signal handling
        pass
    prev_ac: int | None = None
    try:
        for line in proc.stdout:
            if stop or getppid() != parent:
                break
            if not line.strip():
                continue
            ac = read_ac()
            try:
                row = parse_sample(line, ac)
            except ValueError as exc:
                event(run_dir, "note", SOURCE, msg="unparsable nvidia-smi line", detail=str(exc))
                continue
            own.append(row)
            everything.append({"run_id": run_id, **row})
            if ac is not None:
                if prev_ac == 1 and ac == 0:
                    event(run_dir, "ac_lost", SOURCE)
                elif prev_ac == 0 and ac == 1:
                    event(run_dir, "ac_restored", SOURCE)
                prev_ac = ac
    finally:
        proc.terminate()
        proc.wait()
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--all-log", type=Path, required=True)
    ap.add_argument("--interval-s", type=int, default=10)
    a = ap.parse_args(argv)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    return run_sidecar(a.run_dir, a.run_id, a.all_log, interval_s=a.interval_s)


if __name__ == "__main__":
    sys.exit(main())
