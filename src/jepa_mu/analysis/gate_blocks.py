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
  supports (05:598-600); the escalation choice (05:589-592); proceeding if failed. A failed
  verdict's Outcome line never reads as a ruling, so ``analysis.g3.g2_ledger_outcome`` refuses
  an unedited block (G3 waits for the user).
* **G3** (entry 8): T: (i) and (ii) per combination, the 25 h sweep test, slot costs, swaps, TAB
  ID, the choice and dropped slug, the sweep grid (the record's, never re-derived), the SC record
  (the record's ``sc``: candidate, priced s/epoch, block cost, the re-budgeted whole-grid total
  as judged; R-X11) with the
  filed ``sc35x__b*`` μ (pr:2174-2177), micro-batch per (cell, arm), tabular caps,
  one-class domains and "H2 scores at most N", D, the longest epoch, the input and output
  sha256s. X/U: the amendment-1 draft, the approval line.
* **G4** (entry 9): T: the exact query strings, the date and windows, counts, XML sha256s,
  2610.02344's version, the new hits. X: one relevance paragraph per μ-bridge or
  transplant-benefit-prediction hit; U: scoop or clean (05:871-875).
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

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path

from jepa_mu.analysis.frozen import PREDICTIONS, load_predictions
from jepa_mu.analysis.g3 import (
    SC_SLUG,
    SC_SOURCE,
    SWEEP_CUT_H,
    TEST_I_H,
    TEST_II_H,
    G3Result,
    G3Row,
    g3_json_bytes,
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
from jepa_mu.runner.plan import BACKBONES, GRID_ANCHORS, REPO_ROOT, parse_run_id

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
        outcome = "pass (mechanical: `analysis.p1.g2_verdict`, 05:575-578)"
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
                "`class_agrees` (recorded; never gates, never a reason to re-seed, 05:604-608): "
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
            f"{TODO}: which reading the debugging supports (05:598-600): our code is wrong, or the "
            "theory's own scope on images (K.2); write none if G2 passed without debugging"
        )
    ]
    if due:
        open_items.append(
            f"{TODO}: the escalation (05:589-592): fallback (as the pipeline trigger), or proceed "
            "with G2 recorded as failed under the source paper's K.2 caveat; for the latter the "
            "Outcome line must read `proceed, recorded as failed` (`analysis.g3` reads it)"
        )
    elif not verdict.passed:
        open_items.append(
            f"{TODO}: debug and re-run from the reserve (05:567-574; the executor cannot waive "
            f"G2); the escalation comes at {G2_ESCALATION_GPU_H:g} GPU-h of `row2/g2-debug`"
        )
    return _text(
        _entry(
            title="G2: smoke-pair verdict",
            source="g2",
            event="G2",
            decided_by="mechanical rule (`analysis.p1.g2_verdict`, the pass statistic of "
            "05:575-578); the user for the reading and the escalation",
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
            records=["05 G2 (05:567-608)", "`analysis.p1.g2_verdict`, `runner.budget`"],
            open_items=open_items,
        )
    )


# --------------------------------------------------------------------------- G3 (entry 8)


def _sc_record(g3: G3Result, chosen: G3Row, predictions_csv: Path) -> list[str]:
    """The gate-3 SC record (amendment 1, pr:2174-2177): the record's ``sc`` (R-X11: the chosen
    candidate, the re-budgeted whole-grid total as judged, the projected block cost, the s/epoch
    its runs were priced at), then its cells' already-filed μ, verbatim from
    ``predictions-v1.csv`` (read through ``frozen.load_predictions``, which checks the file
    against the freeze manifest), marked as *the* audio predictions. The choice, the swaps and
    ``sc`` must name the same candidate, and ``sc``'s (i)/(ii) must be ``chosen``'s."""
    letter = g3.choice.split("-")[1]
    slug = SC_SLUG[letter]
    if g3.swaps.get(SC_SOURCE, SC_SOURCE) != slug:
        raise ValueError(
            f"g3 record: choice {g3.choice} is SC-{letter} ({slug}), but swaps give "
            f"{SC_SOURCE} -> {g3.swaps.get(SC_SOURCE, SC_SOURCE)}"
        )
    if g3.sc.candidate != slug:
        raise ValueError(
            f"g3 record: choice {g3.choice} is SC-{letter} (`{slug}`), but the SC record's "
            f"candidate is `{g3.sc.candidate}`"
        )
    if (g3.sc.test_i_h, g3.sc.grid_total_h) != (chosen.test_i_h, chosen.test_ii_h):
        raise ValueError(
            f"g3 record: the SC record's (i)/(ii) are {g3.sc.test_i_h:.3f}/"
            f"{g3.sc.grid_total_h:.3f} GPU-h, but {chosen.combo} was judged at "
            f"{chosen.test_i_h:.3f}/{chosen.test_ii_h:.3f}"
        )
    rows = [r for r in load_predictions(predictions_csv) if r["dataset"] == slug]
    if not rows:
        raise ValueError(f"{predictions_csv}: no filed prediction for {slug}")
    sha = hashlib.sha256(Path(predictions_csv).read_bytes()).hexdigest()
    if g3.sc.s_priced_by == "epoch":
        s_how = (
            "Arm S `g3_cost.s_epoch_wall_s`: b1 the S pilot's median epoch / D, b2/b3 the S shape "
            "rows"
        )
    else:  # the censored pilot: s_run_h never reads an S epoch
        s_how = "Arm S none: the censored S pilot prices every S final at cap_S_proj_wall (RD-D1)"
    lines = _list(
        [
            (
                f"SC record (pr:2174-2177): SC-{letter}, `{slug}`, chosen with the grid at "
                f"{g3.choice}; re-budgeted whole-grid total (the two-threshold test as judged, "
                f"pr:2157-2161): (i) {g3.sc.test_i_h:.3f} GPU-h, (ii) {g3.sc.grid_total_h:.3f} "
                f"GPU-h; projected block cost {g3.sc.block_h:.3f} GPU-h (its 3 cells' marginal "
                f"all-in, R-T28c); s/epoch as the walk priced it (Arm P `Rates.epoch_s`; {s_how}; "
                "RD-D2 for SC-B/C):"
            )
        ]
    )

    def s(v: float | None) -> str:
        return "-" if v is None else f"{v:.3f}"

    epoch = g3.sc.s_per_epoch
    lines += [
        "",
        "    | backbone | Arm P s/epoch | Arm S s/epoch |",
        "    |---|---|---|",
        *(f"    | {b} | {s(epoch[f'{b}/jepa'])} | {s(epoch[f'{b}/sup'])} |" for b in BACKBONES),
        "",
    ]
    lines += _list(
        [
            (
                f"its already-filed μ, verbatim from `{_display(predictions_csv)}` (sha256 "
                f"`{sha}`), are *the* audio predictions:"
            )
        ]
    )
    lines += [
        "",
        "    | cell | role | frac_unstable | unstable_count | mu_max | H2 predicted positive |",
        "    |---|---|---|---|---|---|",
        *(
            f"    | `{r['cell_id']}` | {r['role']} | {r['frac_unstable']} | "
            f"{r['unstable_count']} | {r['mu_max']} | {r['h2_predicted_positive']} |"
            for r in rows
        ),
        "",
    ]
    return lines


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
                f"{g3.longest_epoch_s:.1f} s (05:618); P2-P6 phase smokes projected "
                f"{g3.smoke_h:.3f} GPU-h (G-18)"
            ),
        ]
    )
    details += _sc_record(g3, chosen, predictions_csv)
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
                f"{TODO}: the approval line: date, approver, amendment number (05:384-389)",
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
            decided_by="the user (scoop or clean, 05:871-875), on the executor's relevance "
            "paragraphs",
            evidence=[
                (
                    f"`{_display(sweep.out_dir)}/`: the raw XML of q1-q8 and the id_list check, "
                    "and `sweep.json`"
                ),
            ],
            outcome=f"{TODO}: scoop or clean (the user's ruling, 05:871-875; clean: grid "
            "training starts)",
            details=details,
            records=["`analysis.scoop` (the transcription, D G-17)", "05 G4 (05:871-875)"],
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


def _ladder_line(proj: Projection, plan: LadderPlan) -> str:
    total = f"{proj.total:.3f} h"
    if plan.action == "none":
        return f"{total} <= {WORKING_CAP_H:g} h: no action"
    items = ", ".join(map(str, plan.items))
    if plan.action == "propose":
        return (
            f"{total} > {WORKING_CAP_H:g} h: propose ladder item(s) {items}, projected "
            f"{plan.after:.3f} h after"
        )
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
    phase: str, proj: Projection, plan: LadderPlan, completeness: Mapping, interim_md: str
) -> str:
    """A phase gate's entry and its 05 §5.5 checklist, items 1-7 (module docstring).

    ``completeness`` is ``phase_completeness``'s mapping: ``runs`` (run id -> ``"done"`` or what
    is missing), ``flagged`` (cell -> RD-A3's flagged Arm P primaries) and ``seed_sd`` (cell ->
    arm -> the seed SD in points, NaN with one run). ``proj`` is
    ``runner.budget.phase_projection``'s and ``plan`` its ``ladder_plan``. ``interim_md`` is the
    stamped read-only interim (``analysis.scorecard --interim``), required at P2 and P3 and refused
    elsewhere."""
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
    rem = ", ".join(f"{k} {v:.3f} h" for k, v in proj.remaining.items())
    ratios = ", ".join(f"{k} {v:.3f}" for k, v in proj.ratios.items())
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
