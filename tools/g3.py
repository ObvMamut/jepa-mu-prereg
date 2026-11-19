"""Gate 3: decide the grid's scale from P1's measurements and write the G3 record (05 G3; digest D
G-9, G-10, G-18; rulings X6, X8; plan Task 28).

    uv run --frozen python -I tools/g3.py [--root DIR] [--runs-root DIR]

It refuses (exit 1, nothing written) unless every P1 row is done: the ``p1a``, ``p1b``, ``p1c`` and
``p1mb`` queues under ``ROOT/configs/queues/`` that exist, where a base run superseded by a done
``-mbN`` retry, or a tabular run that failed the way TAB ID settles, counts as covered
(``analysis.g3.p1_pending``); a row that failed out of memory above 64 is printed with its
``gen_configs --phase p1mb`` call (X6). The gate ledger's last G2 entry must read pass (and the
smoke pair's own verdict must agree) or "ruled: proceed, recorded as failed". A pilot-budget
trigger prints every combination's (i) and (ii). The thermal baseline must have a D; a D
below 0.85 is printed for the user and not applied to the throughput reference (X8). The rates file
must be what the P1 runs give now. Then ``analysis.g3.walk`` decides; a key with no micro-batch
within 3.3 GiB stops it with "M4 needed" and the ``gen_configs --phase p1mb`` call (X6), and an
infeasible tabular primary may ask for an alternate's P1 treatment first (RD-D7).

Inputs, under ``ROOT/results/``: ``p1/p1_rates.csv``, ``p1/thermal_baseline.json``,
``p1/eval_timing.json``, ``budget.csv``, ``gate-ledger.md``; the run directories under
``--runs-root`` (default ``ROOT/runs``). Outputs, never overwritten: ``throughput_ref.csv``,
``g3/inputs.sha256`` and ``g3/g3.json`` (written last). ``--root`` defaults to the repository;
the dataset layers and manifests are always the repository's. Exit 2 is a usage error. Thin
entrypoint (06:222-224): the decisions are ``jepa_mu.analysis.g3``'s; this file finds the inputs.
"""

import argparse
import itertools
import json
import math
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from jepa_mu.analysis import g3, g3_cost
from jepa_mu.analysis.frozen import load_predictions
from jepa_mu.analysis.p1 import (
    SUMMARY,
    SPilot,
    g2_verdict,
    late_window_epoch_s,
    p1_rates,
    rate_runs,
    s_pilot_summary,
)
from jepa_mu.runner.p1 import P1_SLOTS, SMOKE_RUN_IDS
from jepa_mu.runner.plan import RunId
from jepa_mu.runner.resolve import REPO_ROOT

QUEUES = ("p1a", "p1b", "p1c", "p1mb")
D_FLOOR = 0.85  # X8 (C G-13): below it the throughput margin is under 10%; the user rules
A14_KINDS = ("timing", "smoke")  # the rate sources A14's late window can apply to (RD-D6)


@dataclass(frozen=True)
class Inputs:
    """What ``analysis.g3.walk`` and ``write_g3`` read, gathered from the P1 tree."""

    rates: g3_cost.Rates
    pilots: Mapping[str, SPilot]
    eval_timing: Mapping
    crashes: Mapping[str, int]
    ooms: frozenset[str]
    paths: tuple[Path, ...]  # hashed into inputs.sha256, after the thermal baseline
    throughput_ref: Sequence[Mapping[str, str]]


def load_pilots(
    runs_root: Path, slots: Sequence[str], *, among: Iterable[str]
) -> tuple[dict[str, SPilot], list[Path]]:
    """Each slot's Arm S plateau pilot ``p1-{slot}-b1-sup-s0`` (or its done ``-mbN`` retry), and
    the directories read; a slot with no done pilot refuses (G-19). Only the run ids ``among``
    lists (the queues G3 read) count, as in ``p1_pending``."""
    pilots, dirs = {}, []
    for slot in slots:
        d = g3.done_run(runs_root, RunId("p1", slot, "b1", "sup", 0), among=among)
        if d is None:
            raise g3.G3Refused(f"{slot}: no done S pilot under {runs_root} (G-19)")
        pilots[slot] = s_pilot_summary(d)
        dirs.append(d)
    return pilots, dirs


def load_inputs(root: Path, runs_root: Path, d: float, queues: Sequence[Path]) -> Inputs:
    """The P1 tree as G3's inputs: the rates (checked current against the runs, A14's late
    windows read for every timing and smoke run, projected at ``d``), the S pilots of the 8 P1
    slots and of each alternate whose pilot is done, the R16 eval timing, TAB ID's failures, and
    the raw throughput reference (X8)."""
    results = root / "results"
    rates_csv, budget = results / "p1/p1_rates.csv", results / "budget.csv"
    eval_path = results / "p1/eval_timing.json"
    with tempfile.TemporaryDirectory() as tmp:
        fresh = p1_rates(runs_root, Path(tmp) / "p1_rates.csv").read_bytes()
    if fresh != rates_csv.read_bytes():
        raise g3.G3Refused(
            f"{rates_csv} is not what the P1 runs under {runs_root} give now: rewrite it "
            "(analysis.p1.p1_rates) before G3"
        )
    a14 = {
        cfg.run.run_id: late_window_epoch_s(run_dir)
        for _, members in rate_runs(runs_root)
        for run_dir, cfg, _ in members
        if cfg.run.kind in A14_KINDS
    }
    rates = g3_cost.Rates.load(rates_csv, d, a14, runs_root, budget)
    listed = g3.queued_run_ids(queues)
    alternates = [
        a
        for a in g3.TAB_ALTERNATES
        if g3.done_run(runs_root, RunId("p1", a, "b1", "sup", 0), among=listed) is not None
    ]
    pilots, pilot_dirs = load_pilots(runs_root, (*P1_SLOTS, *alternates), among=listed)
    crashes, ooms = g3.tab_failures(runs_root, queues)
    return Inputs(
        rates=rates,
        pilots=pilots,
        eval_timing=json.loads(eval_path.read_text(encoding="utf-8")),
        crashes=crashes,
        ooms=ooms,
        paths=(rates_csv, budget, eval_path, *(p / SUMMARY for p in pilot_dirs)),
        throughput_ref=g3_cost.ref_table(runs_root),
    )


def _thermal_d(baseline: Path) -> float:
    d = json.loads(baseline.read_text(encoding="utf-8")).get("D")
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not (math.isfinite(d) and d > 0):
        raise g3.G3Refused(
            f"{baseline}: no usable thermal discount D ({d!r}); the re-bench must give one first"
        )
    return float(d)


def run(root: Path, runs_root: Path) -> tuple[g3.G3Result, list[Path], list[str]]:
    """The gate: refusals first, then the walk and the record. Returns the result, the outputs
    and the notices for the user."""
    queue_dir = root / "configs/queues"
    queues = [queue_dir / f"{q}.csv" for q in QUEUES if (queue_dir / f"{q}.csv").is_file()]
    if not queues or queues[0].name != "p1a.csv":
        raise g3.G3Refused(f"{queue_dir / 'p1a.csv'}: no P1 queue")
    pending = g3.p1_pending(runs_root, queues)
    if pending:
        m4 = "".join(f"\n  {line}" for line in g3.oom_retries(runs_root, queues, pending))
        raise g3.G3Refused(
            f"P1 is not complete: {len(pending)} row(s) not done ({', '.join(pending)}) "
            f"(D G-10){m4}"
        )
    results = root / "results"
    if g3.g2_ledger_outcome(results / "gate-ledger.md") == "pass":
        v = g2_verdict(runs_root / SMOKE_RUN_IDS[0], runs_root / SMOKE_RUN_IDS[1])
        if not v.passed:
            raise g3.G3Refused(
                f"the ledger's G2 entry reads pass, but g2_verdict on the smoke pair fails "
                f"({', '.join(v.reasons)}): the ledger must be corrected first"
            )
    baseline = results / "p1/thermal_baseline.json"
    d = _thermal_d(baseline)
    notes = []
    if d < D_FLOOR:
        notes.append(
            f"D = {d!r} < {D_FLOOR}: reported for the user (X8, C G-13) and not applied: "
            "throughput_ref.csv keeps the raw pilot img/s; the user rules whether the throughput "
            "guards use ref x D. The projections divide by D as always."
        )
    inputs = load_inputs(root, runs_root, d, queues)
    result = g3.walk(
        inputs.rates,
        inputs.pilots,
        load_predictions(),
        results / "budget.csv",
        eval_timing=inputs.eval_timing,
        crashes=inputs.crashes,
        ooms=inputs.ooms,
    )
    written = g3.write_g3(
        result,
        out_dir=results,
        inputs=(baseline, *inputs.paths),
        throughput_ref=inputs.throughput_ref,
    )
    return result, written, notes


def _row_line(row: g3.G3Row) -> str:
    return (
        f"  {row.combo}  (i) {row.test_i_h:8.3f}  (ii) {row.test_ii_h:8.3f}  "
        f"{'pass' if row.passed else 'fail'}"
    )


def _slot_costs(costs: Mapping[str, float]) -> list[str]:
    """The slot costs in full (``repr``) and the gaps between neighbours, high to low: the L1
    tie rule is exact, so a 6-dp print can hide which slot is the costliest."""
    ranked = sorted(sorted(costs, key=str.encode), key=costs.__getitem__, reverse=True)
    lines = ["  slot costs: " + ", ".join(f"{s} {costs[s]!r}" for s in costs)]
    if len(ranked) > 1:
        gaps = (f"{a} - {b} = {costs[a] - costs[b]!r} h" for a, b in itertools.pairwise(ranked))
        lines.append("  slot-cost gaps: " + ", ".join(gaps))
    return lines


def _summary(r: g3.G3Result) -> list[str]:
    rows = {row.combo: row for row in r.rows}
    chosen = rows[r.choice]
    swaps = ", ".join(f"{a} -> {b}" for a, b in r.swaps.items()) or "none"
    lines = [
        (
            f"G3: {r.choice} ({r.sweep_points}-point sweep; dropped {r.dropped or 'none'}; "
            f"swaps {swaps}; D {r.d_factor!r})"
        ),
    ]
    lines += [_row_line(row) for row in r.rows]
    lines.append(
        f"  headroom: (i) {g3.TEST_I_H - chosen.test_i_h:.3f} h, "
        f"(ii) {g3.TEST_II_H - chosen.test_ii_h:.3f} h"
    )
    if r.sweep_3pt_h is not None:
        lines.append(f"  L0-A 3-point sweep: {r.sweep_3pt_h:.3f} h (cut at {g3.SWEEP_CUT_H} h)")
    lines += _slot_costs(r.slot_costs)
    lines.append("  TAB ID: " + ", ".join(f"{t.slot} {t.reason}" for t in r.tab))
    one = ", ".join(r.one_class_domains) or "none"
    lines.append(f"  one-class domains: {one} (H2 scores at most {r.h2_domains_max})")
    lines.append(f"  longest epoch {r.longest_epoch_s:.1f} s; phase smokes ~{r.smoke_h:.3f} GPU-h")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="holds configs/ and results/")
    ap.add_argument("--runs-root", type=Path, default=None, help="default: ROOT/runs")
    args = ap.parse_args(argv)
    runs_root = args.runs_root if args.runs_root is not None else args.root / "runs"
    try:
        result, written, notes = run(args.root, runs_root)
    except (g3.G3Refused, ValueError, OSError) as e:
        print(f"g3: refused: {e}", file=sys.stderr)
        for row in getattr(e, "rows", ()):  # PilotBudgetTrigger: every combination tried
            print(_row_line(row), file=sys.stderr)
        return 1
    for line in (*notes, *_summary(result)):
        print(line)
    print("wrote " + ", ".join(str(p) for p in written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
