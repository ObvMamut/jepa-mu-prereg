"""Gate-ledger renderers: the blocks for G2, G3, G4, a phase gate and the weekly summary (plan
Task 24; digest D G-15 and its ledger-entry table, §0 item 7; 05 §5.5; the entry format at the top
of ``results/gate-ledger.md``).

Rendered, never appended (D §0 item 7, G-15). The ledger is the study's human-readable audit
trail: append-only, one commit per entry, each entry saying who decided what on which evidence.
Most of an entry is mechanical (a verdict, hours spent, hashes) and must be copied exactly; the
rest is a ruling that only the user makes. So every function here *returns markdown text* in the
ledger's entry format, with the mechanical fields filled in and every human field written as a
``TODO(user): ...`` line, and nothing in this module writes a file: it never appends to the
ledger, tags or switches anything. ``tools/gate_block.py`` prints a block; the user fills the
``TODO(user)`` lines, sets the entry number and date, and appends it in the entry's own commit.

Who fills what (D's table): **T** is rendered here; **U** is the user's; **X** is the executor's
(a session's relevance paragraph, still a human-checked line, so also ``TODO(user)``).

* **G2** (entry 7): T: ``analysis.p1.g2_verdict``'s fields, rows 1-3 spent per category,
  ``runner.budget.g2_escalation_due``, the rates file's sha256. U: which reading the debugging
  supports (05:639-641); the escalation choice (05:630-633); proceeding if failed. A failed
  verdict's Outcome line never reads as a ruling, so ``analysis.g3.g2_ledger_outcome`` refuses
  an unedited block (G3 waits for the user).
* **G3** (entry 8): T: (i) and (ii) per combination, the 25 h sweep test, slot costs, swaps, TAB
  ID, the choice and dropped slug, the sweep grid (the record's, never re-derived), the SC record
  (the record's ``sc``: candidate, priced s/epoch, block cost, the re-budgeted whole-grid total
  as judged; R-X11) with the filed ``sc35x__b*`` μ (pr:2174-2177), as
  ``analysis.g3.sc_record_lines`` renders it for the amendment-1 draft too (X0.2), micro-batch
  per (cell, arm), tabular caps,
  one-class domains and "H2 scores at most N", D, the longest epoch, the input and output
  sha256s. X/U: the amendment-1 draft, the approval line.
* **G4** (entry 9): T: the exact query strings, the date and windows, counts, XML sha256s,
  2610.02344's version, the new hits. X: one relevance paragraph per μ-bridge or
  transplant-benefit-prediction hit; U: scoop or clean (05:934-938).
* **Phase gate**: T: 05 §5.5 items 1-7 (completeness, audit flags, seed SD above 4 pts, the
  RD-D8 projection and ladder proposal, pointers to the thermal and scoop blocks, the P2/P3
  interim). U: ladder amendments, the variance and throughput reviews.
* **Weekly**: T: the thermal week and the busy samples behind it, spent per category, R5's
  row-13 line (the GPU eval stages inside it) and the projection, the disk check, the sweep if
  one ran this week. U: the derate trend; scoop or clean. It is not an entry: the ledger
  appends it under the phase gate that covers its week.

``phase_completeness`` gathers item 1-3's inputs for the tool from the phase queue, the run
statuses and ``results.csv`` (``results_io.expected_rows`` / ``missing_rows``, RD-A3's
``benefit.cell_flagged_k``). It reads; it writes nothing either.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from jepa_mu.analysis.frozen import PREDICTIONS
from jepa_mu.analysis.g3 import (
    SWEEP_CUT_H,
    TEST_I_H,
    TEST_II_H,
    G3Result,
    g3_json_bytes,
    sc_record_lines,
)
from jepa_mu.analysis.p1 import G2Verdict
from jepa_mu.analysis.scoop import WATCHED_ID, ScoopSweep
from jepa_mu.analysis.scorecard import INTERIM_PHASES  # 05 §5.5 item 7: P2 and P3 only (one home)
from jepa_mu.monitor.weekly import WeeklyReport, spent_by_category
from jepa_mu.runner.budget import (
    G2_ESCALATION_GPU_H,
    HARD_CAP_H,
    WORKING_CAP_H,
    LadderPlan,
    Projection,
    g2_escalation_due,
    ladder_plan,
    ladder_savings,
)
from jepa_mu.runner.p1 import SMOKE_RUN_IDS
from jepa_mu.runner.plan import GRID_ANCHORS, REPO_ROOT, parse_run_id

TODO = "TODO(user)"
G2_ROWS = ("row1/", "row2/", "row3/")  # the ED rows spent before G2 (D's table, entry 7)
GATE_PHASES = ("p2", "p3", "p4", "p5", "p6")  # the ledger's "phase gate (P2...P6)"
SD_REVIEW_PTS = 4.0  # 05 §5.5 item 3: a cell's seed SD above 4 pts triggers a review
COMPLETENESS_KEYS = frozenset({"runs", "flagged", "seed_sd"})
TRAINED_ARMS = ("jepa", "sup")


# --------------------------------------------------------------------------- formatting


def _h(x: float) -> str:
    return "n/a" if math.isnan(x) else f"{x:.3f} h"


def _yes(b: bool) -> str:
    return "yes" if b else "no"


def _num(x: float | None, fmt: str = ".6g") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "undefined"
    return format(x, fmt)


def _display(path: Path) -> str:
    path = Path(path).resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)


def _list(items: Iterable[str], indent: str = "  ") -> list[str]:
    return [f"{indent}- {item}" for item in items]


def _entry(
    *,
    title: str,
    source: str,
    event: str,
    decided_by: str,
    evidence: list[str],
    outcome: str,
    details: list[str],
    records: list[str],
    open_items: list[str],
) -> list[str]:
    """The ledger's entry format (``results/gate-ledger.md``, "Entry format"). ``details`` are
    already-indented lines under the Outcome bullet."""
    return [
        f"## Entry N — {title} (YYYY-MM-DD)",
        "",
        (
            f"<!-- rendered by `tools/gate_block.py {source}`: the mechanical fields only. "
            f"Set N (the next entry number) and the date in the heading, fill every {TODO} "
            "line, then append it in the entry's own commit. Nothing here was written to the "
            "ledger. -->"
        ),
        "",
        f"- **Event:** {event}",
        f"- **Date (UTC):** {TODO}: the date of the ruling",
        f"- **Decided by:** {decided_by}",
        "- **Evidence:**",
        *_list(evidence),
        f"- **Outcome:** {outcome}",
        *details,
        "- **Records:**",
        *_list(records),
        (
            f"- **Commit / tag:** {TODO}: this entry's commit subject; the hashes of earlier "
            "commits and tags it relies on"
        ),
        "- **Open items carried forward:**",
        *_list(open_items),
    ]


def _text(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- G2 (entry 7)


def g2_block(verdict: G2Verdict, budget_csv: Path, rates_sha: str) -> str:
    """The G2 entry (module docstring): the verdict's three conditions and its notes, rows 1-3
    spent per category (``runner.budget.spent_h``), the 10 GPU-h escalation test, the sha256 of
    ``results/p1/p1_rates.csv``."""
    spent = {c: h for c, h in spent_by_category(budget_csv).items() if c.startswith(G2_ROWS)}
    debug = spent["row2/g2-debug"]
    due = g2_escalation_due(budget_csv)
    lo, hi = SMOKE_RUN_IDS
    s, c = verdict.slopes, verdict.counts
    if verdict.passed:
        outcome = "pass (mechanical: `analysis.p1.g2_verdict`, 05:616-619)"
    else:
        # Never the words G3 reads as a ruling: an unedited fail block keeps G3 refusing.
        outcome = f"fail (mechanical: `analysis.p1.g2_verdict`) — {TODO}: the ruling"
    details = _list(
        [
            (
                "finished 75 epochs with finite losses: "
                f"mulo {_yes(verdict.finished['mulo'])}, muhi {_yes(verdict.finished['muhi'])}"
            ),
            (
                "early-rank slope, epochs 0-5 (muhi must exceed mulo): "
                f"muhi {_num(s['muhi'])}, mulo {_num(s['mulo'])}"
            ),
            (
                "realized unstable count at epoch 5 (muhi must exceed mulo): "
                f"muhi {_num(c['muhi'])}, mulo {_num(c['mulo'])}"
            ),
            "fail reasons: " + (", ".join(verdict.reasons) or "none"),
            "non-gating notes (recorded, never gate): " + (", ".join(verdict.notes) or "none"),
            (
                "`class_agrees` (recorded; never gates, never a reason to re-seed, 05:645-649): "
                f"mulo {verdict.class_agrees['mulo']}, muhi {verdict.class_agrees['muhi']}"
            ),
            "rows 1-3 spent per category (`runner.budget.spent_h`):",
        ]
    )
    details += _list((f"`{cat}`: {_h(h)}" for cat, h in spent.items()), "    ")
    details += _list(
        [
            (
                f"G2 debugging (`row2/g2-debug`): {_h(debug)} of {G2_ESCALATION_GPU_H:g} GPU-h; "
                f"escalation due: {_yes(due)}"
            )
        ]
    )
    open_items = [
        (
            f"{TODO}: which reading the debugging supports (05:639-641): our code is wrong, or the "
            "theory's own scope on images (K.2); write none if G2 passed without debugging"
        )
    ]
    if due:
        open_items.append(
            f"{TODO}: the escalation (05:630-633): fallback (as the pipeline trigger), or proceed "
            "with G2 recorded as failed under the source paper's K.2 caveat; for the latter the "
            "Outcome line must read `proceed, recorded as failed` (`analysis.g3` reads it)"
        )
    elif not verdict.passed:
        open_items.append(
            f"{TODO}: debug and re-run from the reserve (05:608-615; the executor cannot waive "
            f"G2); the escalation comes at {G2_ESCALATION_GPU_H:g} GPU-h of `row2/g2-debug`"
        )
    return _text(
        _entry(
            title="G2: smoke-pair verdict",
            source="g2",
            event="G2",
            decided_by="mechanical rule (`analysis.p1.g2_verdict`, the pass statistic of "
            "05:616-619); the user for the reading and the escalation",
            evidence=[
                (
                    f"the smoke pair `{lo}`, `{hi}` (`train_summary.json`, `train_log.csv`, "
                    "`mediators.jsonl`, `step0_mu.json`)"
                ),
                f"`results/p1/p1_rates.csv` sha256 `{rates_sha}`",
                "`results/budget.csv` (rows 1-3 below)",
            ],
            outcome=outcome,
            details=details,
            records=["05 G2 (05:608-649)", "`analysis.p1.g2_verdict`, `runner.budget`"],
            open_items=open_items,
        )
    )


# --------------------------------------------------------------------------- G3 (entry 8)


def _grid_label(g3: G3Result, cell_id: str, in_grid: bool) -> str:
    if in_grid:
        return "yes"
    if cell_id in GRID_ANCHORS:
        return "no (anchor)"
    if g3.dropped is None or cell_id.split("__")[0] != g3.dropped:
        raise ValueError(
            f"g3 record: {cell_id} is out of the grid, but it is no anchor and the record's "
            f"dropped slot is {g3.dropped!r}"
        )
    return f"no (dropped `{g3.dropped}`)"


def g3_block(
    g3: G3Result, *, inputs_sha256: str | None = None, predictions_csv: Path = PREDICTIONS
) -> str:
    """The G3 entry (module docstring) from the G3 record. ``inputs_sha256`` is the text of
    ``results/g3/inputs.sha256`` (the tool passes it); g3.json's own sha256 is computed from the
    record (``write_g3`` writes exactly ``g3_json_bytes``). ``predictions_csv`` is the filed
    predictions the SC record quotes (the frozen file; a copy must match its manifest sha256).
    The sweep grid is the record's ``sweep_points``, never re-derived here from the 25 h cut."""
    chosen = {r.combo: r for r in g3.rows}[g3.choice]
    details = ["  - the two tests per combination tried, in walk order (pr:2303-2342):", ""]
    details += [
        "    | combination | (i) matrix GPU-h | (ii) all-in GPU-h | both pass |",
        "    |---|---|---|---|",
        *(
            f"    | {r.combo} | {r.test_i_h:.3f} | {r.test_ii_h:.3f} | "
            f"{'pass' if r.passed else 'fail'} |"
            for r in g3.rows
        ),
        "",
    ]
    est = "not recorded" if g3.sweep_3pt_h is None else f"{g3.sweep_3pt_h:.3f} h"
    tab = "; ".join(
        f"{t.slot}: feasible" if t.feasible else f"{t.slot}: infeasible ({t.reason})"
        for t in g3.tab
    )
    costs = ", ".join(f"{slot} {cost:.3f} h" for slot, cost in g3.slot_costs.items())
    details += _list(
        [
            (
                f"{g3.choice} headroom (i) {TEST_I_H - chosen.test_i_h:.3f} h, "
                f"(ii) {TEST_II_H - chosen.test_ii_h:.3f} h"
            ),
            (
                f"the 25 h test (pr:2323-2328): L0-A's 3-point sweep estimate {est} against the "
                f"{SWEEP_CUT_H:g} h cut; the record's sweep grid: {g3.sweep_points} points"
            ),
            (
                f"slot costs (pr:2313-2318): {costs or 'none recorded'}; "
                f"dropped: {g3.dropped or 'none'}"
            ),
            "swaps: "
            + (", ".join(f"`{a}` -> `{b}`" for a, b in g3.swaps.items()) or "none (SC-A)"),
            f"TAB ID: {tab}",
            "tabular time-caps (epochs): "
            + (", ".join(f"{slot} {cap}" for slot, cap in g3.caps.items()) or "none"),
            (
                "one-class domains: "
                f"{', '.join(g3.one_class_domains) or 'none'}; H2 scores at most "
                f"{g3.h2_domains_max} domains"
            ),
            (
                f"thermal discount D = {g3.d_factor!r}; longest measured epoch "
                f"{g3.longest_epoch_s:.1f} s (05:659); P2-P6 phase smokes projected "
                f"{g3.smoke_h:.3f} GPU-h (G-18)"
            ),
        ]
    )
    details += [*sc_record_lines(g3, predictions_csv, indent="  "), ""]  # one renderer (X0.2)
    details += _list(["micro-batch per (cell, arm), fixed at G3 (A21):"])
    details += [
        "",
        "    | cell | in grid | micro-batch P | micro-batch S | epoch cap |",
        "    |---|---|---|---|---|",
    ]
    for cell in g3.cells:
        where = _grid_label(g3, cell.cell_id, cell.in_grid)
        mb_s = cell.micro_batch_S or "-"
        details.append(
            f"    | `{cell.cell_id}` | {where} | {cell.micro_batch_P} | {mb_s} | {cell.epoch_cap} |"
        )
    details.append("")
    sha = hashlib.sha256(g3_json_bytes(g3)).hexdigest()
    evidence = [f"`results/g3/g3.json` sha256 `{sha}`"]
    if inputs_sha256 is None:
        evidence.append("inputs.sha256 not given (the tool reads `results/g3/inputs.sha256`)")
    else:
        evidence += [
            f"`results/g3/inputs.sha256`: `{line}`"
            for line in inputs_sha256.splitlines()
            if line.strip()
        ]
    return _text(
        _entry(
            title=f"G3: grid freeze at {g3.choice}",
            source="g3",
            event="G3",
            decided_by="mechanical rule (`analysis.g3.walk`: TAB ID, the sweep cut, the L1 drop, "
            "the walk; pr:2300-2342); the user approves amendment 1",
            evidence=evidence,
            outcome=f"pass: {g3.choice} ({g3.sweep_points}-point sweep; dropped "
            f"{g3.dropped or 'none'})",
            details=details,
            records=["`results/g3/g3.json`, `results/cells.csv`", "05 G3, prereg pr:2300-2342"],
            open_items=[
                (
                    f"{TODO}: the amendment-1 draft (the executor; "
                    "`results/g3/amendment-1-draft/`, R16) and its sha256"
                ),
                f"{TODO}: the approval line: date, approver, amendment number (05:414-419)",
            ],
        )
    )


# --------------------------------------------------------------------------- G4 (entry 9)


def g4_block(sweep: ScoopSweep) -> str:
    """The G4 entry (module docstring) from one recorded sweep."""
    returned: dict[str, int] = defaultdict(int)
    queries_of: dict[str, list[str]] = defaultdict(list)
    for h in sweep.hits:
        returned[h.query_id] += 1
        queries_of[h.arxiv_id].append(h.query_id)
    details = [
        (
            f"  - the sweep of {sweep.date.isoformat()} (UTC), q1-q8 sorted by submission date, "
            "newest first; the exact strings sent:"
        ),
        "",
        "    | id | search_query (exact) | max_results | totalResults | returned | XML sha256 |",
        "    |---|---|---|---|---|---|",
        *(
            f"    | {q['id']} | `{q['search_query']}` | {q['max_results']} | "
            f"{sweep.counts[q['id']]} | {returned[q['id']]} | `{sweep.xml_sha256[q['id']]}` |"
            for q in sweep.queries
        ),
        "",
    ]
    n = len(sweep.new)
    details += _list(
        [
            (
                f"`id_list={WATCHED_ID}` sha256 `{sweep.xml_sha256['id_list']}`; "
                f"{WATCHED_ID}: v{sweep.watched_version} (review 1, 2026-11-09: v1)"
            ),
            f"{n} new {'hit' if n == 1 else 'hits'} (arXiv ids no earlier sweep returned):",
        ]
    )
    details += _list(
        (
            f"arXiv:{h.arxiv_id}v{h.version} — {h.title} (submitted {h.submitted.isoformat()}; "
            f"{', '.join(queries_of[h.arxiv_id])})"
            for h in sweep.new
        ),
        "    ",
    )
    return _text(
        _entry(
            title="G4: scoop sweep",
            source="g4",
            event="G4",
            decided_by="the user (scoop or clean, 05:934-938), on the executor's relevance "
            "paragraphs",
            evidence=[
                (
                    f"`{_display(sweep.out_dir)}/`: the raw XML of q1-q8 and the id_list check, "
                    "and `sweep.json`"
                ),
            ],
            outcome=f"{TODO}: scoop or clean (the user's ruling, 05:934-938; clean: grid "
            "training starts)",
            details=details,
            records=["`analysis.scoop` (the transcription, D G-17)", "05 G4 (05:934-938)"],
            open_items=[
                (
                    f"{TODO}: one relevance paragraph per μ-bridge or "
                    "transplant-benefit-prediction hit above (the executor's; the titles of every "
                    "new hit are scanned)"
                ),
            ],
        )
    )


# --------------------------------------------------------------------------- the phase gate


def _check_phase_inputs(phase: str, completeness: Mapping, interim_md: str) -> None:
    if phase not in GATE_PHASES:
        raise ValueError(f"no phase gate for phase {phase!r}; phase gates are {GATE_PHASES}")
    if set(completeness) != COMPLETENESS_KEYS:
        raise ValueError(
            f"completeness must have exactly the keys {sorted(COMPLETENESS_KEYS)}, got "
            f"{sorted(completeness)} (phase_completeness builds it)"
        )
    if phase in INTERIM_PHASES and not interim_md.strip():
        raise ValueError(f"{phase}: the read-only interim is item 7 of its gate (05 §5.5)")
    if phase not in INTERIM_PHASES and interim_md.strip():
        raise ValueError(f"{phase}: a read-only interim is P2 and P3 only (05 §5.5 item 7)")


# The budget line's labels: what each Projection key holds (review X12 minor; the keys stay).
# Remaining: P is the P sweep points; P_s0/P_s12 the continuing and the other P finals (R-X12f).
# Ratios: P is over every finished P final and prices the P sweeps; P_s0/P_s12 are over the
# continuing and the other finished P finals (R-X12g). Any other key prints as itself.
_REMAINING_LABEL = {
    "P": "P sweeps",
    "P_s0": "P_s0 continuing finals",
    "P_s12": "P_s12 other finals",
}
_RATIO_LABEL = {
    "P": "P all finals (prices the P sweeps)",
    "P_s0": "P_s0 continuing finals",
    "P_s12": "P_s12 other finals",
}


def _clamp_clause(proj: Projection) -> str:
    """R-T9c, said where it binds (review X12 minor): with ``P_s0 < P_s12`` item 3's training
    saving ``remaining_s0_p x (P_s0 - P_s12)`` is negative and clamped at 0, so executing item 3
    raises the projection by ``remaining_s0_p x (P_s12 - P_s0)`` h, which no saving shows."""
    s0, s12 = proj.ratios["P_s0"], proj.ratios["P_s12"]
    if not (s0 < s12 and proj.remaining_s0_p > 0):
        return ""
    left_out = proj.remaining_s0_p * (s12 - s0)
    return (
        f"; the R-T9c clamp binds (P_s0 {s0:.3f} < P_s12 {s12:.3f}): item 3's saving leaves out "
        f"{proj.remaining_s0_p:.3f} h x ({s12:.3f} - {s0:.3f}) = {left_out:.3f} h, by which "
        "executing item 3 would raise the projection"
    )


def _ladder_line(proj: Projection, plan: LadderPlan) -> str:
    return _ladder_action(proj, plan) + _clamp_clause(proj)


def _ladder_action(proj: Projection, plan: LadderPlan) -> str:
    total = f"{proj.total:.3f} h"
    if plan.action == "none":
        return f"{total} <= {WORKING_CAP_H:g} h: no action"
    if plan.action == "propose":
        # R-X12b: RD-D8's prefix may hold an item that saves 0 h (already executed, or ladder
        # item 1 once a b3 run has started, which its executor refuses); it is never proposed
        savings = ladder_savings(proj)
        idle = [k for k in plan.items if savings[k - 1] <= 0]
        items = ", ".join(str(k) for k in plan.items if k not in idle)
        line = (
            f"{total} > {WORKING_CAP_H:g} h: propose ladder item(s) {items}, projected "
            f"{plan.after:.3f} h after"
        )
        if idle:
            line += (
                f" (item(s) {', '.join(map(str, idle))} of the prefix save 0 h: nothing left "
                "that an executor can still drop)"
            )
        return line
    if plan.action == "finish_disclose":
        return (
            f"{total} > {WORKING_CAP_H:g} h even after the full ladder ({plan.after:.3f} h), "
            f"<= {HARD_CAP_H:g} h: the grid finishes and the breach of {WORKING_CAP_H:g} h is "
            "disclosed in the ledger and the paper"
        )
    return (
        f"{total}, still {plan.after:.3f} h > {HARD_CAP_H:g} h after the full ladder: the grid "
        "stops; the user rules the fallback switch (05 §8.2)"
    )


def phase_block(
    phase: str,
    proj: Projection,
    plan: LadderPlan,
    completeness: Mapping,
    interim_md: str,
    *,
    disk: DiskProjection,
) -> str:
    """A phase gate's entry and its 05 §5.5 checklist, items 1-7 (module docstring).

    ``completeness`` is ``phase_completeness``'s mapping: ``runs`` (run id -> ``"done"`` or what
    is missing), ``flagged`` (cell -> RD-A3's flagged Arm P primaries) and ``seed_sd`` (cell ->
    arm -> the seed SD in points, NaN with one run). ``proj`` is
    ``runner.budget.phase_projection``'s and ``plan`` its ``ladder_plan``. ``interim_md`` is the
    stamped read-only interim (``analysis.scorecard --interim``), required at P2 and P3 and refused
    elsewhere. ``disk`` is ``disk_projection``'s, rendered after item 7 (not a 05 §5.5 item;
    review I2)."""
    _check_phase_inputs(phase, completeness, interim_md)
    runs = completeness["runs"]
    done = sum(1 for v in runs.values() if v == "done")
    flagged = {c: k for c, k in completeness["flagged"].items() if k}
    sds = completeness["seed_sd"]
    above = [
        f"`{cell}` {arm} {sd:.2f} pts"
        for cell, by_arm in sds.items()
        for arm, sd in by_arm.items()
        if not math.isnan(sd) and sd > SD_REVIEW_PTS
    ]
    every_sd = "; ".join(
        f"`{cell}` "
        + (
            ", ".join(
                f"{arm} {'n/a' if math.isnan(sd) else f'{sd:.2f}'}" for arm, sd in by_arm.items()
            )
            or "no rows yet"
        )
        for cell, by_arm in sds.items()
    )
    savings = ladder_savings(proj)
    rem = ", ".join(f"{_REMAINING_LABEL.get(k, k)} {v:.3f} h" for k, v in proj.remaining.items())
    ratios = ", ".join(f"{_RATIO_LABEL.get(k, k)} {v:.3f}" for k, v in proj.ratios.items())
    up = phase.upper()

    check = [
        f"### 05 §5.5 checklist ({up})",
        "",
        (
            f"1. **Completeness** (item 1): {done} of {len(runs)} runs complete (status done "
            "and every expected row in `results.csv`)."
        ),
        *_list((f"`{rid}`: {state}" for rid, state in runs.items() if state != "done"), "   "),
        "2. **Audit flags** (item 2, RD-A3; flagged cells stay in, flagged, never deleted): "
        + (
            "; ".join(f"`{c}`: {k} flagged Arm P primary of 3" for c, k in flagged.items())
            or "no flagged cell"
        )
        + ".",
        f"3. **Variance sanity** (item 3: a seed SD above {SD_REVIEW_PTS:g} pts is a review "
        "trigger, not a threshold change): "
        + (("above: " + "; ".join(above)) if above else f"none above {SD_REVIEW_PTS:g} pts")
        + ".",
        *_list([f"all, in pts: {every_sd or 'no cell'}"], "   "),
    ]
    if above:
        check += _list(
            [
                (
                    f"{TODO}: the variance review (it may only look for a bug, 05 §4.4, or record "
                    "the fact; thresholds, seeds and arms never change)"
                )
            ],
            "   ",
        )
    check += [
        (
            f"4. **Budget** (item 4, RD-D8): spent {proj.spent:.3f} h; remaining planned {rem}; "
            f"ratios {ratios}; projected total {proj.total:.3f} h."
        ),
        *_list(
            [
                "ladder savings (05 §5.6): "
                + ", ".join(f"item {k} {s:.3f} h" for k, s in enumerate(savings, start=1)),
                _ladder_line(proj, plan),
            ],
            "   ",
        ),
    ]
    if plan.action != "none":
        check += _list(
            [
                (
                    f"{TODO}: the ladder amendment (05 §5.6; the user approves it as an "
                    "amendment), or the disclosure / the fallback ruling the line above names"
                )
            ],
            "   ",
        )
    check += [
        (
            "5. **Thermal/throughput** (item 5): the weekly blocks covering this phase "
            "(`tools/gate_block.py weekly`), appended under this entry; a run whose mean "
            "throughput is below 75% of its pilot rate stops the queue at the next run boundary "
            "(its `throughput_alert` and `stop` events)."
        ),
        *_list(
            [f"{TODO}: the throughput review, if a run stopped the queue (environment only)"],
            "   ",
        ),
        (
            "6. **Scoop watch** (item 6): this gate's sweep, `tools/scoop_sweep.py` then "
            "`tools/gate_block.py g4`."
        ),
        *_list([f"{TODO}: clean, or escalate the scoop trigger"], "   "),
        "7. **Read-only interim** (item 7): "
        + (
            "the stamped interim below."
            if phase in INTERIM_PHASES
            else "not applicable (P2 and P3 only)."
        ),
    ]
    check += disk_lines(disk)
    if phase in INTERIM_PHASES:
        check += ["", f"#### Read-only interim ({up})", "", interim_md.rstrip("\n")]

    entry = _entry(
        title=f"phase gate {up}",
        source="phase",
        event=f"phase gate ({up})",
        decided_by="the 05 §5.5 checklist, mechanical; the user for the ladder amendments and "
        "the variance and throughput reviews",
        evidence=[
            f"`configs/queues/{phase}a.csv`, `runs/*/status.json`, `results/results.csv`",
            (
                "`results/budget.csv`, `results/cells.csv`, every grid queue "
                "(`runner.budget.phase_projection`)"
            ),
        ],
        outcome=f"{TODO}: proceed to the next phase, or pause for the review the checklist names",
        details=[],
        records=["05 §5.5, §5.6", "the checklist below"],
        open_items=[f"{TODO}: what this gate did not settle, and who must settle it"],
    )
    return _text([*entry, "", *check])


def phase_completeness(queue_csv: Path, runs_root: Path, *, root: Path = REPO_ROOT) -> dict:
    """``phase_block``'s ``completeness`` for the phase queue ``queue_csv`` (05 §5.5 items 1-3).

    * ``runs``: each train row -> ``"done"`` when its status is done and ``results.csv`` holds
      every key ``results_io.expected_rows`` gives it (the config's kind and hfix, the summary's
      ``hfix_diverged``), else ``"missing k of n rows"``, its state, or ``"not started"``.
    * ``flagged``: each final's cell -> ``benefit.cell_flagged_k`` (RD-A3).
    * ``seed_sd``: each final's cell -> arm -> the seed SD in points, ``benefit.arm_seed_sd`` (the
      s_P and s_S of ``benefit``, with its refusals: a run with partial probe seeds raises).

    ``root`` holds ``configs/`` (the frozen layers the run configs are typed against) and
    ``results/`` (``results.csv``, ``cells.csv``)."""
    from jepa_mu.analysis.benefit import arm_seed_sd, cell_flagged_k
    from jepa_mu.analysis.results_io import (
        expected_rows,
        hfix_diverged,
        missing_rows,
        read_results,
    )
    from jepa_mu.runner.queue import DONE_STATES, read_queue
    from jepa_mu.runner.resolve import read_run_config
    from jepa_mu.runner.run import RUN_CONFIG, SUMMARY_FILE, read_status

    root = Path(root)
    results_csv, cells_csv = root / "results/results.csv", root / "results/cells.csv"
    results = read_results(results_csv) if results_csv.exists() else []
    by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in results:
        by_run[r["run_id"]].append(r)
    runs: dict[str, str] = {}
    cells: list[str] = []
    for row in read_queue(queue_csv):
        if row.kind != "train":
            continue
        rid = parse_run_id(row.run_id)
        if rid.suffix is None and rid.arm in TRAINED_ARMS and rid.cell_id not in cells:
            cells.append(rid.cell_id)
        run_dir = Path(runs_root) / row.run_id
        status = read_status(run_dir)
        if status is None:
            runs[row.run_id] = "not started"
            continue
        if status["state"] not in DONE_STATES:
            runs[row.run_id] = status["state"]
            continue
        # root's own cells.csv path even when absent (pre-G3 list): None means the repository's
        cfg = read_run_config(run_dir / RUN_CONFIG, root=root / "configs", cells_csv=cells_csv)
        summary = json.loads((run_dir / SUMMARY_FILE).read_text(encoding="utf-8"))
        expected = expected_rows(
            row.run_id,
            kind=cfg.run.kind,
            hfix=cfg.horizon.hfix,
            hfix_diverged=hfix_diverged(cfg, summary),
            attentive=cfg.attentive,  # RD-C6
        )
        missing = missing_rows(by_run.get(row.run_id, []), expected)
        runs[row.run_id] = (
            "done" if not missing else f"missing {len(missing)} of {len(expected)} rows"
        )
    return {
        "runs": runs,
        "flagged": {c: cell_flagged_k(results, c) for c in cells},
        "seed_sd": {c: arm_seed_sd(results, c) for c in cells},
    }


# --------------------------------------------------------------------------- the disk projection
# Review I2 (F2a): the watchdog (``monitor.disk``) sees only today's usage, and on T26's measured
# checkpoint sizes the grid's finished runs likely cross the 58 GB halt before P6. So each phase
# gate projects the usage at the grid's end: the usage now, plus every run not yet finished times
# the bytes a finished run of its class keeps. Since the user's decision §9.6 (2026-11-20), that
# is what a collected run keeps: no ckpt/last.pt, best.pt or prev.pt.

RECIPES_CSV = REPO_ROOT / "prereg/recipes-v1.csv"  # the param report (``models.param_report``)
# T26's measured b1 sizes. Task 26's CPU rehearsal ran forda b1 to the end and listed its finished
# runs' checkpoint files before pruning them (``ckpt-sizes-pruned.txt``, its report's item 6;
# quoted on the user page §9.6 and in 06 §8.3). Bytes, the median over the runs it listed.
T26_CELL = "forda__b1"
T26_LAST_B = {  # ckpt/last.pt; a collected final drops it (§9.6), so only the sweeps' are priced
    ("jepa", "final"): 140_167_923,
    ("sup", "final"): 85_801_047,
    ("jepa", "sweep"): 94_421_805,
    ("sup", "sweep"): 64_362_053,
}
T26_WEIGHTS_B = {"jepa": 45_745_227, "sup": 21_438_865}  # ckpt/best.pt
_ARM_LABEL = {"jepa": "P", "sup": "S", "rand": "R"}


@dataclass(frozen=True)
class DiskClass:
    """The runs of one (backbone, arm, kind, continuing) class still to finish. ``kind`` is
    ``final`` (anchors included: they keep the same files), ``sweep`` or ``rand``; ``hfix`` is a
    P seed-0 final's ``horizon.hfix`` (it keeps one more weights file, ``hfix.pt``).
    ``remaining_b`` is their projected bytes; ``measured_n`` the finished runs it was measured on,
    0 when it is T26's estimate."""

    backbone: str
    arm: str
    kind: str
    hfix: bool
    remaining: int
    remaining_b: int
    measured_n: int

    @property
    def label(self) -> str:
        what = "eval-only" if self.arm == "rand" else self.kind
        return f"`{self.backbone}` {_ARM_LABEL[self.arm]} {what}" + (
            " continuing" if self.hfix else ""
        )


@dataclass(frozen=True)
class DiskProjection:
    """``disk_projection``'s result: ``usage_b`` now (``monitor.disk.usage_bytes``) and the
    classes with runs remaining, or ``unavailable``, the reason no projection can be made (then
    ``classes`` is empty)."""

    usage_b: int
    classes: tuple[DiskClass, ...]
    unavailable: str | None

    @property
    def remaining_b(self) -> int:
        return sum(c.remaining_b for c in self.classes)

    @property
    def projected_b(self) -> int:
        return self.usage_b + self.remaining_b

    @property
    def estimated(self) -> bool:
        return any(c.measured_n == 0 for c in self.classes)


def _t26_kept_b(arm: str, kind: str, hfix: bool) -> int:
    """T26's bytes, at forda b1, for the files a finished run of this class keeps.

    T26 listed ``ckpt/last.pt`` and ``ckpt/best.pt``. The other weights files, ``init.pt``,
    ``primary.pt`` and ``hfix.pt``, have one writer with ``best.pt`` (``train.checkpoint.
    write_weights``, of the same ``arm.modules()``), so each is priced at ``best.pt``'s size.

    * **A final or anchor** is collected (``runner.queue`` ``GC``). Collection deletes its
      ``ckpt/last.pt``, ``best.pt`` and ``prev.pt`` (user decision §9.6,
      ``monitor.disk.collected_plan``). So it keeps ``init.pt``, ``primary.pt`` and, while it
      continues, ``hfix.pt``. T26's final ``last.pt`` sizes stay in :data:`T26_LAST_B` as its
      record only.
    * **A sweep point** is never collected. It keeps ``ckpt/last.pt``, ``init.pt`` and
      ``primary.pt``: it never writes ``best.pt`` (``train.loop``).
    * **Arm R** keeps ``primary.pt``, the encoder alone (``eval.stage.build_rand_primary``). It
      is priced at Arm S's weights (the encoder plus a head), an upper bound. Its collection
      deletes nothing more, since it writes no ``ckpt/``.

    Logs, eval records and a sweep point's feature cache (kept, ≤ 1.56 GB over the grid,
    06 §8.3) are left out."""
    if arm == "rand":
        return T26_WEIGHTS_B["sup"]
    if kind == "sweep":
        return T26_LAST_B[(arm, "sweep")] + 2 * T26_WEIGHTS_B[arm]
    return (3 if hfix else 2) * T26_WEIGHTS_B[arm]


def _recipe_params(recipes_csv: Path) -> dict[str, int]:
    with Path(recipes_csv).open(newline="", encoding="utf-8") as f:
        return {r["cell_id"]: int(r["total_params"]) for r in csv.DictReader(f)}


def disk_projection(
    queues: Iterable[Path], runs_root: Path, *, usage_b: int, recipes_csv: Path = RECIPES_CSV
) -> DiskProjection:
    """The grid's projected disk usage at its end (module comment above; review I2, F2a).

    Every train row of ``queues`` (the grid queues) falls in one class, by its run id and, for
    an Arm P seed-0 final, its config's ``horizon.hfix`` (beside the queue, as
    ``runner.budget.phase_projection`` reads it, R-X12d).

    * **Finished, and measured:** a final, anchor or rand run in state ``gc`` (collected), or a
      sweep point in state ``done`` (never collected, M4). Its bytes are the allocated bytes of
      its run directory (``monitor.disk.usage_bytes``), the watchdog's own count. A collected
      run has lost its arrays and its ``ckpt/last.pt``, ``best.pt`` and ``prev.pt`` (user
      decision §9.6), so the median is over the files a collected run keeps.
    * **Remaining:** every run whose state is not ``done`` or ``gc``: not started, running,
      interrupted, failed. A run with files on disk already is projected in full, so it is
      counted twice, the conservative side. A final in state ``done`` and not yet collected is
      neither. It is never measured, because its checkpoints and arrays are still on disk, and
      a median over them would price files that collection deletes. Its files are in
      ``usage_b``, so its checkpoints are counted until it is collected, the conservative side.
    * **A class's size per run** is the median over its finished runs. With none, it is T26's
      measured b1 forda bytes for the files that class keeps (``_t26_kept_b``), scaled by each
      remaining cell's ``total_params`` over ``forda__b1``'s, from the param report
      ``recipes_csv``: an estimate, and the line says so. With neither a finished run nor a
      recipe row, the result is ``unavailable``, with its reason: never a made-up number.

    Reads only; it writes nothing."""
    from jepa_mu.monitor.disk import usage_bytes
    from jepa_mu.runner.budget import runs_beside
    from jepa_mu.runner.queue import DONE_STATES, ROW_KINDS, read_queue
    from jepa_mu.runner.resolve import read_ladder_bits
    from jepa_mu.runner.run import read_status

    runs_root = Path(runs_root)
    finished: dict[tuple[str, str, str, bool], list[int]] = defaultdict(list)
    remaining: dict[tuple[str, str, str, bool], list[str]] = defaultdict(list)
    for queue in queues:
        for row in read_queue(queue):
            if row.kind != "train":
                continue
            run = parse_run_id(row.run_id)
            kind = "sweep" if run.suffix is not None else "rand" if run.arm == "rand" else "final"
            hfix = False
            if run.arm == "jepa" and run.seed == 0 and kind == "final":
                config = runs_beside(queue) / f"{row.run_id}.yaml"
                hfix = read_ladder_bits(config, row.run_id).hfix
            key = (run.backbone, run.arm, kind, hfix)
            status = read_status(runs_root / row.run_id)
            state = None if status is None else status["state"]
            if state not in DONE_STATES:
                remaining[key].append(run.cell_id)
            elif state == "gc" or kind not in ROW_KINDS:
                finished[key].append(usage_bytes(runs_root, (row.run_id,)))
    params: dict[str, int] | None = None
    classes = []
    for key, cells in sorted(remaining.items()):
        sizes = finished.get(key, [])
        if sizes:
            per_run = round(statistics.median(sizes))
            classes.append(DiskClass(*key, len(cells), per_run * len(cells), len(sizes)))
            continue
        label = DiskClass(*key, 0, 0, 0).label
        if params is None:
            try:
                params = _recipe_params(recipes_csv)
            except FileNotFoundError:
                return DiskProjection(
                    usage_b, (), f"no finished {label} run, and {recipes_csv} not found"
                )
        lacking = sorted({c for c in (*cells, T26_CELL) if c not in params})
        if lacking:
            reason = f"no finished {label} run, and {recipes_csv} has no row for {lacking[0]}"
            return DiskProjection(usage_b, (), reason)
        t26 = _t26_kept_b(*key[1:])
        est = sum(round(t26 * params[c] / params[T26_CELL]) for c in cells)
        classes.append(DiskClass(*key, len(cells), est, 0))
    return DiskProjection(usage_b, tuple(classes), None)


def disk_lines(d: DiskProjection) -> list[str]:
    """The phase gate's disk lines (``disk_projection``): the projected usage against the
    watchdog's warn and halt (``monitor.disk``) and the 60 GB cap, and one line per class."""
    from jepa_mu.monitor.disk import USAGE_CAP_B, USAGE_HALT_B, USAGE_WARN_B

    head = "**Disk** (06 §8.3, review I2; not one of 05 §5.5's items):"
    if d.unavailable is not None:
        return ["", head, *_list([f"disk projection: not available ({d.unavailable})"])]

    def gb(b: int) -> str:
        return f"{b / 10**9:.3f} GB"

    p = d.projected_b
    if p > USAGE_CAP_B:
        verdict = f"above the {USAGE_CAP_B / 10**9:g} GB cap"
    elif p > USAGE_HALT_B:
        verdict = f"above the {USAGE_HALT_B / 10**9:g} GB halt: PF08 refuses launches from there"
    elif p > USAGE_WARN_B:
        verdict = f"above the {USAGE_WARN_B / 10**9:g} GB warn"
    else:
        verdict = f"within the {USAGE_WARN_B / 10**9:g} GB warn"
    n = sum(c.remaining for c in d.classes)
    lines = [
        (
            f"disk projection{' (estimated)' if d.estimated else ''}: usage {gb(d.usage_b)} now "
            f"+ {gb(d.remaining_b)} for {n} remaining runs = {gb(p)} projected; {verdict} "
            f"(warn > {USAGE_WARN_B / 10**9:g} GB, halt > {USAGE_HALT_B / 10**9:g} GB, cap "
            f"{USAGE_CAP_B / 10**9:g} GB of `data/` + `runs/` + `results/`)"
        ),
        *(
            f"{c.label}: {c.remaining} remaining, {gb(c.remaining_b)} ("
            + (
                f"measured: median of {c.measured_n} finished runs"
                if c.measured_n
                else "estimated: T26's forda b1 bytes x each cell's parameter count"
            )
            + ")"
            for c in d.classes
        ),
    ]
    if d.estimated:
        lines.append(
            "estimated classes leave out logs, eval records and sweep-point feature caches "
            "(≤ 1.56 GB over the grid, 06 Flag 26)"
        )
    if p > USAGE_HALT_B:
        lines.append(
            f"{TODO}: free disk before the halt stops the grid (`tools/gc.py`; collection "
            "already drops the checkpoints, user page §9.6)"
        )
    return ["", head, *_list(lines)]


# --------------------------------------------------------------------------- the weekly summary


def weekly_block(report: WeeklyReport) -> str:
    """The weekly summary (module docstring): appended under the phase gate entry that covers its
    week, not an entry of its own."""
    t = report.thermal

    def f(x: float, fmt: str) -> str:
        return "n/a" if math.isnan(x) else format(x, fmt)

    def stamp(dt: datetime) -> str:
        return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%MZ")

    missing = report.thermal_missing
    rows = sum(missing.values())
    spent = {c: h for c, h in sorted(report.spent.items()) if h}
    zero = [c for c, h in report.spent.items() if not h]
    lines = [
        f"### Weekly summary — week ending {stamp(report.end)[:10]} (UTC)",
        "",
        (
            "<!-- rendered by `tools/weekly.py` / `tools/gate_block.py weekly`: append under the "
            f"phase gate entry that covers this week; fill every {TODO} line. -->"
        ),
        "",
        f"- **Window (UTC):** {stamp(report.start)} to {stamp(report.end)}",
        (
            "- **Thermal** (06 §5.3; busy samples of `results/gpu_log_all.csv`): median "
            f"{f(t.median_c, '.2f')} C, p95 {f(t.p95_c, '.2f')} C, throttled "
            f"{f(t.throttled_min, '.4f')} min, derate {f(t.derate, '.4f')} (median busy SM clock / "
            f"the re-bench's cold clock), over {t.n_busy} busy samples ({t.busy_h:.2f} h)"
        ),
        *_list(
            [
                f"CUDA-trained runs with empty thermal cells in `results.csv`: {len(missing)} "
                f"run(s), {rows} row(s)"
                + (": " + ", ".join(f"`{r}` ({n})" for r, n in missing.items()) if missing else ""),
                (
                    f"{TODO}: the derate trend against the previous weekly summaries (a worsening "
                    "derate means slowdown is eating the reserve)"
                ),
            ]
        ),
        (
            "- **Budget** (`runner.budget.spent_h` per category): "
            f"{sum(report.spent.values()):.3f} GPU-h spent in all"
        ),
        *_list((f"`{c}`: {_h(h)}" for c, h in spent.items())),
        *_list([f"{'every other' if spent else 'every'} category ({len(zero)}): 0.000 h"]),
        *_list(
            [
                (
                    f"of which GPU eval stages: {report.stage_h:.3f} h (R5: reported under row "
                    "13; charged to each final's and anchor's own row, "
                    "`runner.budget.gpu_stage_h`)"
                )
            ]
        ),
    ]
    p = report.projection
    if p is None:
        lines += _list(["projection (G-8): none before G3 (no `results/cells.csv`)"])
    else:
        plan = ladder_plan(p.total, ladder_savings(p))
        lines += _list([f"projection (G-8, RD-D8): {_ladder_line(p, plan)}"])
    d = report.disk
    lines.append(f"- **Disk** (`monitor.disk.check`): {d.level}: {d.detail}")
    s = report.scoop
    if s is None:
        lines.append(
            "- **Scoop:** no sweep this week (`tools/weekly.py --scoop` or "
            "`tools/scoop_sweep.py` runs one, by hand)"
        )
    else:
        counts = ", ".join(f"{q} {n}" for q, n in s.counts.items())
        lines.append(
            f"- **Scoop** (the sweep of {s.date.isoformat()}, `{_display(s.out_dir)}/`): "
            f"totalResults {counts}; {WATCHED_ID} v{s.watched_version}; {len(s.new)} new"
        )
        lines += _list(f"arXiv:{h.arxiv_id}v{h.version} — {h.title} ({h.query_id})" for h in s.new)
        lines += _list(
            [
                (
                    f"{TODO}: clean, or escalate the scoop trigger; one relevance paragraph per "
                    "μ-bridge or transplant-benefit-prediction hit (the executor's)"
                )
            ]
        )
    return _text(lines)
