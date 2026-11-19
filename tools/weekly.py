"""The weekly cadence report: thermal, budget and disk, and with --scoop the arXiv sweep (plan
Task 24; digest D G-16; 05 §8.3).

    uv run --frozen python -I tools/weekly.py [--scoop] [--now ISO] [--smoke-h H]
                                              [--root DIR] [--runs-root DIR]

Run by hand, about once a week (05:1241-1242); nothing schedules it (D G-16, the user's standing
rule). It prints the weekly block for the gate ledger (``analysis.gate_blocks.weekly_block``):
the thermal week of ``results/gpu_log_all.csv`` against the re-bench's cold clock, GPU-h spent per
ledger category and, after G3, the RD-D8 projection, and ``monitor.disk.check``. It never writes
the ledger: the user appends the block under the phase gate that covers the week.

``--scoop`` also runs the scoop sweep (``analysis.scoop.sweep``): 9 requests to the free, keyless
arXiv Atom API, 3 s apart, recorded under ``results/scoop/{date}/``. That is the only network
access, and only with the flag; without it a sweep already recorded this week is shown, and none
is fetched. ``--now`` sets the week's end (default: now; for re-rendering a past week).
``--smoke-h`` is the phase smokes still to run (G-18), default G3's projection of all of them.

Exit 1: an input is refused, with the reason; 2: a usage error. Thin entrypoint (06:222-224).
"""

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from jepa_mu.analysis import gate_blocks, scoop
from jepa_mu.analysis.g3 import G3Refused
from jepa_mu.monitor import weekly
from jepa_mu.runner.resolve import REPO_ROOT


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scoop", action="store_true", help="also run the arXiv sweep (network)")
    ap.add_argument(
        "--now", type=weekly.utc_time, default=None, help="the week's end, ...Z (default: now)"
    )
    ap.add_argument("--smoke-h", type=float, default=None, help="phase smokes still to run")
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="holds configs/ and results/")
    ap.add_argument("--runs-root", type=Path, default=None, help="default: ROOT/runs")
    args = ap.parse_args(argv)
    now = args.now if args.now is not None else datetime.now(UTC)
    try:
        sweep = None
        if args.scoop:
            # The module attribute, looked up here: the live fetch is used only with --scoop.
            sweep = scoop.sweep(args.root / weekly.SCOOP, fetch=scoop.http_fetch, now=now)
        report = weekly.report_at(
            args.root, now=now, runs_root=args.runs_root, smoke_h=args.smoke_h, scoop=sweep
        )
    except (G3Refused, ValueError, OSError) as e:
        print(f"weekly: refused: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(gate_blocks.weekly_block(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
