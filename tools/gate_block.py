"""Print one gate-ledger block: the mechanical fields, with TODO(user) for every human line (plan
Task 24; digest D G-15).

    uv run --frozen python -I tools/gate_block.py g2     [--root DIR] [--runs-root DIR]
    uv run --frozen python -I tools/gate_block.py g3     [--root DIR]
    uv run --frozen python -I tools/gate_block.py g4     [--root DIR] [--date YYYY-MM-DD]
    uv run --frozen python -I tools/gate_block.py phase  PHASE [--interim FILE]
                                                         [--root DIR] [--runs-root DIR]
    uv run --frozen python -I tools/gate_block.py weekly [--now ISO] [--root DIR] [--runs-root DIR]

It prints and writes nothing: it never appends to ``results/gate-ledger.md``, tags or switches
(D §0 item 7). The user fills the TODO(user) lines and appends the block in the entry's commit.

Inputs under ``ROOT`` (default: the repository; ``--runs-root`` defaults to ``ROOT/runs``):

* ``g2``: the smoke pair's run directories, ``results/budget.csv``, ``results/p1/p1_rates.csv``.
* ``g3``: ``results/g3/g3.json`` and ``results/g3/inputs.sha256`` (``tools/g3.py`` wrote them);
  the SC record quotes the repository's frozen ``prereg/predictions-v1.csv``.
* ``g4``: the latest sweep under ``results/scoop/`` (or ``--date``'s); ``tools/scoop_sweep.py``
  runs one. No network here.
* ``phase``: ``configs/queues/PHASEa.csv`` and every grid queue, ``results/{budget,cells,results}
  .csv``, the run statuses; ``--interim`` is the stamped P2/P3 interim
  (``python -I -m jepa_mu.analysis.scorecard --interim PHASE``). The smoke term is G3's
  ``smoke_h`` for the P2-P6 smokes not yet passed (``results/smoke/{phase}.json``; R-T24a), with
  no hand override. The disk projection measures the finished runs under the runs root and the
  usage of ``ROOT/{data,runs,results}`` (``monitor.disk.usage_bytes``), and scales T26's sizes by
  the repository's ``prereg/recipes-v1.csv`` (review I2).
* ``weekly``: as ``tools/weekly.py`` without ``--scoop`` (a sweep already recorded this week is
  included).

Exit 1: an input is missing or refused, with the reason; 2: a usage error. Thin entrypoint
(06:222-224): the rendering is ``jepa_mu.analysis.gate_blocks``'s.
"""

import argparse
import hashlib
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from jepa_mu.analysis import gate_blocks, scoop
from jepa_mu.analysis.g3 import G3Refused, g3_json_bytes, read_g3
from jepa_mu.analysis.p1 import g2_verdict
from jepa_mu.monitor import weekly
from jepa_mu.monitor.disk import usage_bytes
from jepa_mu.runner.budget import ladder_plan, ladder_savings
from jepa_mu.runner.p1 import SMOKE_RUN_IDS
from jepa_mu.runner.resolve import REPO_ROOT
from jepa_mu.utils.hashing import sha256_file


def _need(path: Path, hint: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: {hint}")
    return path


def render(args: argparse.Namespace) -> str:
    root = args.root
    runs_root = args.runs_root if args.runs_root is not None else root / "runs"
    results = root / "results"
    if args.kind == "g2":
        rates = _need(results / "p1/p1_rates.csv", "write it first (analysis.p1.p1_rates)")
        lo, hi = (runs_root / rid for rid in SMOKE_RUN_IDS)
        return gate_blocks.g2_block(g2_verdict(lo, hi), results / "budget.csv", sha256_file(rates))
    if args.kind == "g3":
        g3_json = _need(results / "g3/g3.json", "G3 has not run (tools/g3.py)")
        inputs = _need(results / "g3/inputs.sha256", "G3 has not run (tools/g3.py)")
        record = read_g3(g3_json)
        # The block quotes the record's sha256; it must be the file's (write_g3 writes exactly it).
        if hashlib.sha256(g3_json_bytes(record)).hexdigest() != sha256_file(g3_json):
            raise ValueError(f"{g3_json}: not the bytes write_g3 writes for its own record")
        return gate_blocks.g3_block(record, inputs_sha256=inputs.read_text("utf-8"))
    if args.kind == "g4":
        scoop_root = root / weekly.SCOOP
        if args.date is not None:
            sweep = scoop.read_sweep(scoop_root / args.date)
        else:
            sweep = scoop.latest_sweep(scoop_root)
            if sweep is None:
                raise FileNotFoundError(f"{scoop_root}: no sweep yet (tools/scoop_sweep.py)")
        return gate_blocks.g4_block(sweep)
    if args.kind == "phase":
        queue = _need(root / weekly.QUEUES / f"{args.phase}a.csv", "no such phase queue")
        proj = weekly.grid_projection(root, runs_root)
        if proj is None:
            raise FileNotFoundError(f"{root / weekly.CELLS_CSV}: a phase gate comes after G3")
        interim = args.interim.read_text(encoding="utf-8") if args.interim is not None else ""
        completeness = gate_blocks.phase_completeness(queue, runs_root, root=root)
        plan = ladder_plan(proj.total, ladder_savings(proj))
        queues = sorted((root / weekly.QUEUES).glob(weekly.GRID_QUEUE_GLOB))
        disk_proj = gate_blocks.disk_projection(queues, runs_root, usage_b=usage_bytes(root))
        return gate_blocks.phase_block(
            args.phase, proj, plan, completeness, interim, disk=disk_proj
        )
    now = args.now if args.now is not None else datetime.now(UTC)
    report = weekly.report_at(root, now=now, runs_root=runs_root)
    return gate_blocks.weekly_block(report)


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=REPO_ROOT, help="holds configs/ and results/")
    common.add_argument("--runs-root", type=Path, default=None, help="default: ROOT/runs")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    sub.add_parser("g2", parents=[common], help="the G2 entry (entry 7)")
    sub.add_parser("g3", parents=[common], help="the G3 entry (entry 8)")
    g4 = sub.add_parser("g4", parents=[common], help="the G4 entry (entry 9)")
    g4.add_argument("--date", default=None, help="the sweep's YYYY-MM-DD (default: the latest)")
    phase = sub.add_parser("phase", parents=[common], help="a phase gate and its checklist")
    phase.add_argument("phase", choices=gate_blocks.GATE_PHASES)
    phase.add_argument("--interim", type=Path, default=None, help="the P2/P3 stamped interim")
    wk = sub.add_parser("weekly", parents=[common], help="the weekly summary")
    wk.add_argument(
        "--now", type=weekly.utc_time, default=None, help="the week's end, ...Z (default: now)"
    )
    args = ap.parse_args(argv)
    try:
        text = render(args)
    except (G3Refused, ValueError, OSError) as e:
        print(f"gate_block: refused: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
