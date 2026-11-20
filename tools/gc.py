"""Prune what finished runs no longer need (06 §8.3; digest 06 §1.4, §1.9). Dry run by default.

    uv run --frozen python -I tools/gc.py            # print the plan, delete nothing
    uv run --frozen python -I tools/gc.py --apply    # delete it, one `gc` event per run

Two rules (``jepa_mu.monitor.disk``), each listed with its files and bytes:

* **Phase 2:** ``ckpt/prev.pt`` of every run whose ``status.json`` says ``done``.
* **Pilot checkpoints after gate 3** (06 §8.3; review I2): once ``ROOT/results/g3/g3.json``
  exists, ``ckpt/last.pt`` of every done P1 run (``p1-…``).

Weights files and ``runs/*.failed.{n}`` directories are never touched. ``--root`` (default: the
repository) is where ``results/g3/g3.json`` is looked for; ``--runs-root`` defaults to
``ROOT/runs``.

**Never run ``--apply`` beside a live queue.** The tool takes no run lock, and the queue's ``GC``
now also deletes a done final's ``ckpt/prev.pt`` (user decision §9.6). A file one of them
removes under the other makes the queue halt on a ``gc`` refusal, or the tool crash.
"""

import argparse
from pathlib import Path

from jepa_mu.monitor.disk import G3_RECORD, gc_apply, gc_plan, pilot_plan

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="holds results/g3/g3.json")
    ap.add_argument("--runs-root", type=Path, default=None, help="default: ROOT/runs")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print the plan only (default)")
    mode.add_argument("--apply", action="store_true", help="delete the planned files")
    args = ap.parse_args(argv)
    runs_root = args.runs_root if args.runs_root is not None else args.root / "runs"

    if not runs_root.is_dir():
        print(f"no runs directory at {runs_root}: nothing to collect")
        return 0
    g3_json = args.root / G3_RECORD
    gate3 = g3_json.is_file()
    if gate3:
        print(f"pilot checkpoints: gate 3 has run ({g3_json}): done P1 runs' ckpt/last.pt go")
    else:
        print(f"pilot checkpoints: kept until gate 3 (no {g3_json})")
    verb = "delete" if args.apply else "would delete"
    total = 0
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        plan = gc_plan(run_dir) + (pilot_plan(run_dir) if gate3 else [])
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
