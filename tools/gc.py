"""Prune what finished runs no longer need (06 §8.3; digest 06 §1.4, §1.9). Dry run by default.

    uv run --frozen python -I tools/gc.py            # print the plan, delete nothing
    uv run --frozen python -I tools/gc.py --apply    # delete it, one `gc` event per run

Phase 2 collects only ``ckpt/prev.pt`` of runs whose ``status.json`` says ``done``; weights
files and ``runs/*.failed.{n}`` directories are never touched (``jepa_mu.monitor.disk``).
"""

import argparse
from pathlib import Path

from jepa_mu.monitor.disk import gc_apply, gc_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", type=Path, default=REPO_ROOT / "runs")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the plan only (default)")
    mode.add_argument("--apply", action="store_true", help="delete the planned files")
    args = ap.parse_args(argv)

    if not args.runs_root.is_dir():
        print(f"no runs directory at {args.runs_root}: nothing to collect")
        return 0
    verb = "delete" if args.apply else "would delete"
    total = 0
    for run_dir in sorted(p for p in args.runs_root.iterdir() if p.is_dir()):
        plan = gc_plan(run_dir)
        for p in plan:
            size = p.stat().st_size
            total += size
            print(f"{verb} {p} ({size} B)")
        if args.apply and plan:
            gc_apply(plan, run_dir)
    print(f"{'freed' if args.apply else 'would free'} {total} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
