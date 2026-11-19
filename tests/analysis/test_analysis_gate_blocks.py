"""The gate-ledger renderers and ``tools/gate_block.py`` (plan Task 24; digest D G-15 and its
ledger-entry table, §0 item 7; 05 §5.5; ``results/gate-ledger.md``'s entry format).

The renderers print markdown and write nothing: every block carries ``TODO(user)`` for its human
lines, and neither the functions nor the tool touch ``results/gate-ledger.md`` (its bytes and
mtime are checked, the repository's and a scratch root's).
"""

import dataclasses
import hashlib
import importlib.util
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fixtures.grid_root import grid_config, make_root
from fixtures.p1_runs import MUHI, MULO, set_state, smoke_dir, write_queue_file

from jepa_mu.analysis import benefit, frozen, g3, gate_blocks, scoop, stats
from jepa_mu.analysis.g3 import G3Cell, G3Result, G3Row, ScRecord, TabCheck
from jepa_mu.analysis.p1 import G2Verdict, g2_verdict
from jepa_mu.monitor import weekly
from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner.budget import (
    CATEGORIES,
    Projection,
    charge,
    ladder_plan,
    ladder_savings,
)

REPO = Path(__file__).resolve().parents[2]
LEDGER = REPO / "results" / "gate-ledger.md"
FIX = REPO / "tests" / "fixtures" / "scoop"
NOW = datetime(2026, 11, 19, 8, 30, tzinfo=UTC)
TODO = "TODO(user)"
RATES_SHA = "ab" * 32


def _fetch(url: str) -> bytes:
    """The scoop fixtures: id_list -> id_list.xml, q8 -> q8.xml, every other query -> q1.xml."""
    if "id_list=" in url:
        return (FIX / "id_list.xml").read_bytes()
    name = "q8" if "search_query=all%3A%22JEPA%22" in url else "q1"
    return (FIX / f"{name}.xml").read_bytes()


def _ledger(path: Path) -> Path:
    for rid, cat, hours in (
        ("p1-forda-b1-jepa-s0", "row1/timing", 6.0),
        ("p1-cifar100-b1-jepa-s0-mulo", "row2/smoke-pair", 1.7),
        ("p1-cifar100-b1-jepa-s0-muhi", "row2/smoke-pair", 1.7),
        ("p1-g2debug", "row2/g2-debug", 2.0),
        ("p1-rebench", "row3/rebench", 1.0),
        ("p2-forda-b1-jepa-s0-lrA", "reserve/tuning", 0.5),
    ):
        charge(path, run_id=rid, attempt=1, category=cat, wall_s=hours * 3600.0,
               cuda_gpu_s=hours * 1800.0, start_utc="2026-11-19T00:00:00.000Z",
               end_utc="2026-11-19T01:00:00.000Z", outcome="done", code_commit="abcdef0")  # fmt: skip
    return path


def _verdict(passed: bool) -> G2Verdict:
    return G2Verdict(
        passed=passed,
        finished={"mulo": True, "muhi": True},
        slopes={"mulo": 0.1, "muhi": 0.5 if passed else 0.1},
        counts={"mulo": 3, "muhi": 12},
        class_agrees={"mulo": True, "muhi": None},
        reasons=() if passed else ("slope_not_greater",),
        notes=("slope_points_mulo",),
    )


def _cell(cell_id: str, in_grid: bool = True, mb_s: int = 256) -> G3Cell:
    return G3Cell(cell_id, in_grid, 1320, 300, 256, mb_s, 2.5, 1.25, 0.6, 0.3, 0.05, 0.1)


def _g3() -> G3Result:
    return G3Result(
        rows=(
            G3Row("L0-A", 201.3, 233.5, False),
            G3Row("L0-B", 175.125, 201.792, True),
            G3Row("L0-C", 162.05, 185.9, True),
        ),
        choice="L0-B",
        sweep_points=2,
        dropped=None,
        swaps={"sc35": "sc35b"},
        cells=(
            _cell("adult__b1"),
            _cell("cifar100__b1", in_grid=False, mb_s=0),
            _cell("forda__b1"),
        ),
        caps={"adult": 163},
        one_class_domains=("tab",),
        h2_domains_max=2,
        d_factor=0.85,
        tab=(TabCheck("adult", True, "ok"), TabCheck("helena", False, "time_cap_lt_50")),
        longest_epoch_s=122.3,
        smoke_h=2.5,
        sc=ScRecord(
            candidate="sc35b",
            s_priced_by="epoch",
            s_per_epoch={
                "b1/jepa": 116.9,
                "b1/sup": 15.5,
                "b2/jepa": 118.25,
                "b2/sup": 15.75,
                "b3/jepa": 121.5,
                "b3/sup": 16.0,
            },
            block_h=36.762,
            test_i_h=175.125,
            grid_total_h=201.792,
        ),
        slot_costs={"adult": 20.0, "helena": 20.0, "jannis": 19.0},
        sweep_3pt_h=48.25,
    )


def _proj(total: float = 245.0) -> Projection:
    return Projection(
        spent=143.0,
        remaining={"P": 60.0, "S": 40.0, "eval": 0.0, "smoke": 0.0},
        total=total,
        ratios={"P": 0.9, "S": 1.2, "eval": 1.0, "P_s0": 0.9, "P_s12": 0.9},
        remaining_s0_p=0.0,
        anchor_s0_p=0.0,
        ladder_basis={1: 15.0, 2: 2.5, 4: 0.0},
        ladder_eval_basis={1: 0.0, 3: 0.0},
    )


def _completeness() -> dict:
    return {
        "runs": {
            "p2-forda-b1-jepa-s0": "done",
            "p2-forda-b1-jepa-s1": "missing 17 of 17 rows",
            "p2-forda-b1-sup-s0": "failed",
        },
        "flagged": {"forda__b1": 1, "elecdev__b1": 0},
        "seed_sd": {"forda__b1": {"jepa": 4.5, "sup": 1.2}, "elecdev__b1": {"jepa": math.nan}},
    }


def _weekly_report(sweep: scoop.ScoopSweep | None) -> weekly.WeeklyReport:
    spent = dict.fromkeys(CATEGORIES, 0.0) | {"row1/timing": 6.0, "row4/ts-p": 12.5}
    return weekly.WeeklyReport(
        thermal=weekly.ThermalWeek(80.0, 88.75, 20.0 / 60.0, 1500 / 1800, 6),
        spent=spent,
        projection=_proj(),
        disk=DiskState("ok", 400 * 10**9, 20 * 10**9, "free 400.0 GB, usage 20.0 GB"),
        scoop=sweep,
        start=NOW - timedelta(days=7),
        end=NOW,
        thermal_missing={"p2-forda-b1-jepa-s1": 17},
        stage_h=0.25,
    )


def _tool():
    spec = importlib.util.spec_from_file_location(
        "tool_gate_block", REPO / "tools" / "gate_block.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _state(path: Path) -> tuple[int, bytes]:
    return path.stat().st_mtime_ns, path.read_bytes()


# --------------------------------------------------------------------------- the binding rule


def test_blocks_todo_user_never_write_ledger(tmp_path, capsys):
    """D G-15, §0 item 7: each block holds TODO(user) for the human lines, and rendering (the
    functions and the tool) never touches the gate ledger, the repository's or a scratch
    root's."""
    repo_before = _state(LEDGER)
    root = tmp_path / "root"
    (root / "results" / "g3").mkdir(parents=True)
    scratch_ledger = root / "results" / "gate-ledger.md"
    scratch_ledger.write_bytes(LEDGER.read_bytes())
    scratch_before = _state(scratch_ledger)
    budget = _ledger(root / "results" / "budget.csv")
    sweep = scoop.sweep(root / "results" / "scoop", fetch=_fetch, sleep_s=0.0, now=NOW)
    blocks = {
        "g2": gate_blocks.g2_block(_verdict(True), budget, RATES_SHA),
        "g3": gate_blocks.g3_block(_g3()),
        "g4": gate_blocks.g4_block(sweep),
        "phase": gate_blocks.phase_block(
            "p2", _proj(), ladder_plan(245.0, ladder_savings(_proj())), _completeness(), "interim"
        ),
        "weekly": gate_blocks.weekly_block(_weekly_report(sweep)),
    }
    for name, text in blocks.items():
        assert TODO in text, name

    # The tool, for every kind it can render from a scratch root.
    runs = root / "runs"
    smoke_dir(runs, MULO, slope=0.1, count=3)
    smoke_dir(runs, MUHI, slope=0.5, count=12)
    (root / "results" / "p1").mkdir()
    (root / "results" / "p1" / "p1_rates.csv").write_text("slot\nforda\n")
    (root / "results" / "g3" / "g3.json").write_bytes(g3.g3_json_bytes(_g3()))
    (root / "results" / "g3" / "inputs.sha256").write_text(
        f"{RATES_SHA}  results/p1/p1_rates.csv\n"
    )
    tool = _tool()
    for argv in (["g2"], ["g3"], ["g4"], ["weekly", "--now", "2026-11-19T12:00:00Z"]):
        assert tool.main([*argv, "--root", str(root), "--runs-root", str(runs)]) == 0, argv
        out = capsys.readouterr().out
        assert TODO in out, argv
    assert _state(LEDGER) == repo_before
    assert _state(scratch_ledger) == scratch_before
    assert sorted(p.name for p in (root / "results").iterdir()) == sorted(
        ["budget.csv", "budget.csv.lock", "g3", "gate-ledger.md", "p1", "scoop"]
    )


# --------------------------------------------------------------------------- G2


def test_g2_block_fields(tmp_path):
    """Entry 7 (G2): the verdict's fields, rows 1-3 spent per category, the escalation test, the
    rates sha; the human lines are TODO(user)."""
    budget = _ledger(tmp_path / "budget.csv")
    text = gate_blocks.g2_block(_verdict(True), budget, RATES_SHA)
    assert "- **Event:** G2" in text
    assert "- **Outcome:** pass" in text
    assert RATES_SHA in text
    for cat in ("row1/timing", "row2/smoke-pair", "row2/g2-debug", "row3/rebench"):
        assert f"`{cat}`" in text
    assert "`reserve/tuning`" not in text  # rows 1-3 only
    assert "3.400 h" in text  # the smoke pair, 2 x 1.7 h
    assert "2.000 h of 10 GPU-h" in text and "escalation due: no" in text
    lines = text.splitlines()  # the verdict's numbers, each on its own rendered line
    for line in (
        "  - finished 75 epochs with finite losses: mulo yes, muhi yes",
        "  - early-rank slope, epochs 0-5 (muhi must exceed mulo): muhi 0.5, mulo 0.1",
        "  - realized unstable count at epoch 5 (muhi must exceed mulo): muhi 12, mulo 3",
        "  - fail reasons: none",
        "  - non-gating notes (recorded, never gate): slope_points_mulo",
        (
            "  - `class_agrees` (recorded; never gates, never a reason to re-seed, 05:604-608): "
            "mulo True, muhi None"
        ),
        "    - `row2/smoke-pair`: 3.400 h",
    ):
        assert line in lines, line
    assert "slope_points_mulo" in text  # a note, recorded, never gating
    assert "which reading the debugging supports" in text and TODO in text


def test_g2_block_reads_back_through_g3s_ledger_reader(tmp_path):
    """The rendered entry, appended as is, is what ``g3.g2_ledger_outcome`` reads: a passed
    verdict reads ``pass``; an unedited failed one never reads as a ruling (no accidental
    "proceed, recorded as failed"), so G3 refuses until the user writes the outcome."""
    budget = _ledger(tmp_path / "budget.csv")
    ledger = tmp_path / "gate-ledger.md"
    ledger.write_text("# Gate ledger\n\n" + gate_blocks.g2_block(_verdict(True), budget, RATES_SHA))
    assert g3.g2_ledger_outcome(ledger) == "pass"
    ledger.write_text(
        "# Gate ledger\n\n" + gate_blocks.g2_block(_verdict(False), budget, RATES_SHA)
    )
    with pytest.raises(g3.G3Refused, match="outcome"):
        g3.g2_ledger_outcome(ledger)
    text = ledger.read_text()
    assert "slope_not_greater" in text and "- **Outcome:** fail" in text


def test_g2_block_escalation_due(tmp_path):
    budget = tmp_path / "budget.csv"
    charge(budget, run_id="p1-g2debug", attempt=1, category="row2/g2-debug", wall_s=10.5 * 3600,
           cuda_gpu_s=1.0, start_utc="2026-11-19T00:00:00.000Z", end_utc="2026-11-19T00:00:00.000Z",
           outcome="done", code_commit="abcdef0")  # fmt: skip
    text = gate_blocks.g2_block(_verdict(False), budget, RATES_SHA)
    assert "escalation due: yes" in text and "10.500 h of 10 GPU-h" in text
    assert f"{TODO}: the escalation" in text


def test_g2_tool_reads_the_smoke_pair(tmp_path, capsys):
    root, runs = tmp_path / "root", tmp_path / "runs"
    (root / "results" / "p1").mkdir(parents=True)
    rates = root / "results" / "p1" / "p1_rates.csv"
    rates.write_text("slot\nforda\n")
    _ledger(root / "results" / "budget.csv")
    lo = smoke_dir(runs, MULO, slope=0.1, count=3)
    hi = smoke_dir(runs, MUHI, slope=0.5, count=12)
    assert _tool().main(["g2", "--root", str(root), "--runs-root", str(runs)]) == 0
    out = capsys.readouterr().out
    sha = hashlib.sha256(rates.read_bytes()).hexdigest()
    assert out == gate_blocks.g2_block(g2_verdict(lo, hi), root / "results" / "budget.csv", sha)


# --------------------------------------------------------------------------- G3


def test_g3_block_fields():
    """Entry 8 (G3): (i)/(ii) per combination, the 25 h test, slot costs, swaps, TAB ID, the
    micro-batch per (cell, arm), caps, one-class domains, D, the longest epoch, and the shas."""
    r = _g3()
    inputs = f"{RATES_SHA}  results/p1/p1_rates.csv\n"
    text = gate_blocks.g3_block(r, inputs_sha256=inputs)
    assert "- **Event:** G3" in text and "- **Outcome:** pass: L0-B" in text
    for row in ("| L0-A | 201.300 | 233.500 | fail |", "| L0-B | 175.125 | 201.792 | pass |",
                "| L0-C | 162.050 | 185.900 | pass |"):  # fmt: skip
        assert row in text
    assert "headroom (i) 4.875 h, (ii) 38.208 h" in text
    # the record's sweep grid, never re-derived from the estimate and the cut (minor 11)
    assert (
        "the 25 h test (pr:2323-2328): L0-A's 3-point sweep estimate 48.250 h against the 25 h "
        "cut; the record's sweep grid: 2 points" in text
    )
    three = gate_blocks.g3_block(dataclasses.replace(r, sweep_points=3))
    assert "the record's sweep grid: 3 points" in three and "3-point sweep;" in three
    assert "`sc35` -> `sc35b`" in text
    # the gate-3 SC record (amendment 1, pr:2174-2177; R-X11): the candidate, the re-budgeted
    # whole-grid total as judged (R-X11b), the block cost and the priced s/epoch (R-X11a) from
    # g3.sc, then SC-B's filed μ, verbatim from predictions-v1.csv
    # R-T23g: analysis.g3.sc_record_lines, the amendment-1 draft's renderer too, nested here
    pred = frozen.PREDICTIONS
    lines = text.splitlines()
    block = "\n".join(g3.sc_record_lines(r, indent="  "))
    assert f"\n{block}\n\n  - micro-batch per (cell, arm)" in text
    for line in (
        "  - SC record (pr:2174-2177): SC-B, `sc35b`, chosen with the grid at L0-B.",
        (
            "  - re-budgeted whole-grid total, the two-threshold test as judged (pr:2157-2161): "
            "(i) 175.125 GPU-h, (ii) 201.792 GPU-h."
        ),
        "  - projected block cost: 36.762 GPU-h (its 3 cells' marginal all-in, R-T28c).",
        (
            "  - measured s/epoch, as the walk priced it (Arm P `Rates.epoch_s`; Arm S priced by "
            "`epoch`: min(stop epoch × s/epoch, cap_S_proj_wall) (RD-D1), its s/epoch "
            "`g3_cost.s_epoch_wall_s`: b1 the S pilot's median epoch / D, b2/b3 the S shape rows; "
            "RD-D2 for SC-B/C):"
        ),
        "    | backbone | Arm P s/epoch | Arm S s/epoch |",
        "    | b1 | 116.900 | 15.500 |",
        "    | b2 | 118.250 | 15.750 |",
        "    | b3 | 121.500 | 16.000 |",
    ):
        assert line in lines, line
    # R-X11a: a censored S pilot prices every S final at cap_S_proj_wall: no S epoch, the path named
    capped = dataclasses.replace(
        r.sc,
        s_priced_by="cap_S_proj_wall",
        s_per_epoch={k: None if k.endswith("/sup") else s for k, s in r.sc.s_per_epoch.items()},
    )
    cap_lines = gate_blocks.g3_block(dataclasses.replace(r, sc=capped)).splitlines()
    assert "    | b1 | 116.900 | — |" in cap_lines
    assert any(
        "Arm S priced by `cap_S_proj_wall`: the censored S pilot prices every S final at "
        "cap_S_proj_wall, so no S epoch is read (RD-D1)" in x
        for x in cap_lines
    )
    # R-X11b: the record's (i) and (ii) are the chosen row's, or the record is inconsistent
    with pytest.raises(ValueError, match=r"SC record's \(i\)/\(ii\) are 175.125/201.000"):
        gate_blocks.g3_block(
            dataclasses.replace(r, sc=dataclasses.replace(r.sc, grid_total_h=201.0))
        )
    assert f"sha256 `{hashlib.sha256(pred.read_bytes()).hexdigest()}`" in text
    assert "its already-filed μ, verbatim from" in text and "are *the* audio predictions:" in text
    for row in (
        "    | `sc35b__b1` | alternate | 0.99994802475 | 98298.890625 | 61.4285395769 | true |",
        "    | `sc35b__b2` | alternate | 1 | 131072 | 416787.256606 | true |",
        "    | `sc35b__b3` | alternate | 0.998664975166 | 261794.03125 | 1793079.73233 | false |",
    ):
        assert row in lines, row
    assert "`sc35__b1`" not in text and "`sc35c__b1`" not in text  # the chosen candidate only
    sc_a = dataclasses.replace(
        r,
        choice="L0-A",
        swaps={},
        sc=dataclasses.replace(r.sc, candidate="sc35", test_i_h=201.3, grid_total_h=233.5),
    )
    assert "SC-A, `sc35`," in gate_blocks.g3_block(sc_a)
    with pytest.raises(ValueError, match="SC-A"):  # choice and swaps must agree
        gate_blocks.g3_block(dataclasses.replace(r, choice="L0-A", sc=sc_a.sc))
    with pytest.raises(ValueError, match="SC record's candidate is `sc35b`"):  # and the SC record
        gate_blocks.g3_block(dataclasses.replace(r, choice="L0-A", swaps={}))
    assert "adult 20.000 h, helena 20.000 h, jannis 19.000 h" in text
    assert "dropped: none" in text
    assert "helena: infeasible (time_cap_lt_50)" in text
    assert "| `adult__b1` | yes | 256 | 256 | 300 |" in text
    assert "| `cifar100__b1` | no (anchor) | 256 | - | 300 |" in text
    assert "adult 163" in text
    assert "one-class domains: tab; H2 scores at most 2 domains" in text
    assert "D = 0.85" in text and "122.3 s" in text
    assert hashlib.sha256(g3.g3_json_bytes(r)).hexdigest() in text
    assert inputs.strip() in text
    assert "amendment-1" in text and TODO in text
    assert "inputs.sha256 not given" in gate_blocks.g3_block(r)


def test_g3_block_names_the_dropped_slot():
    """Minor 10: an L1-dropped slot's cells are "no (dropped `slug`)", naming ``g3.dropped``; an
    out-of-grid cell that is neither an anchor nor the dropped slot is an inconsistent record."""
    r = dataclasses.replace(
        _g3(),
        rows=(*_g3().rows, G3Row("L1-B", 170.0, 190.0, True)),
        choice="L1-B",
        dropped="helena",
        cells=(*_g3().cells, _cell("helena__b1", in_grid=False)),
        sc=dataclasses.replace(_g3().sc, test_i_h=170.0, grid_total_h=190.0),
    )
    text = gate_blocks.g3_block(r)
    assert "    | `helena__b1` | no (dropped `helena`) | 256 | 256 | 300 |" in text.splitlines()
    assert "| `cifar100__b1` | no (anchor) |" in text
    assert "- **Outcome:** pass: L1-B (2-point sweep; dropped helena)" in text
    stray = dataclasses.replace(r, cells=(*r.cells, _cell("jannis__b1", in_grid=False)))
    with pytest.raises(ValueError, match=r"jannis__b1 is out of the grid.*'helena'"):
        gate_blocks.g3_block(stray)
    with pytest.raises(ValueError, match="dropped slot is None"):
        gate_blocks.g3_block(dataclasses.replace(stray, dropped=None, choice="L0-B", sc=_g3().sc))


# --------------------------------------------------------------------------- G4


def test_g4_block_fields(tmp_path):
    """Entry 9 (G4): the exact query strings, the date and windows, counts, XML shas, 2610.02344's
    version, the new hits; the relevance paragraphs and the ruling are TODO(user)."""
    s = scoop.sweep(tmp_path / "scoop", fetch=_fetch, sleep_s=0.0, now=NOW)
    text = gate_blocks.g4_block(s)
    assert "- **Event:** G4" in text and "2026-11-19" in text
    for q in s.queries:
        assert f"`{q['search_query']}`" in text
        assert s.xml_sha256[q["id"]] in text
    assert s.xml_sha256["id_list"] in text
    assert "| q8 | " in text and "| 3 | 3 |" in text
    assert "2610.02344: v1" in text
    assert "arXiv:2699.00002v1" in text and "Synthetic Fixture Entry B" in text
    assert "3 new hits" in text
    assert f"{TODO}: scoop or clean" in text
    assert "relevance paragraph" in text


# --------------------------------------------------------------------------- phase gate


def test_phase_block_fields():
    """The §5.5 checklist, items 1-7, from the mechanical inputs; human reviews are TODO(user)."""
    proj = _proj()
    plan = ladder_plan(proj.total, ladder_savings(proj))
    assert plan.action == "propose" and plan.items == (1,)  # D T-17: 245.0 -> 231.5, item 1
    text = gate_blocks.phase_block("p2", proj, plan, _completeness(), "READ-ONLY INTERIM table")
    assert "- **Event:** phase gate (P2)" in text
    for k in range(1, 8):
        assert f"\n{k}. **" in text
    assert "1 of 3 runs complete" in text
    assert (
        "`p2-forda-b1-jepa-s1`: missing 17 of 17 rows" in text
        and "`p2-forda-b1-sup-s0`: failed" in text
    )
    assert "`forda__b1`: 1 flagged" in text
    assert "`forda__b1` jepa 4.50 pts" in text  # above 4 pts: a review trigger
    assert f"{TODO}: the variance review" in text
    assert "245.000 h" in text and "propose ladder item(s) 1" in text and "231.500 h" in text
    assert f"{TODO}: the ladder amendment" in text
    assert "READ-ONLY INTERIM table" in text
    assert "tools/gate_block.py weekly" in text and "tools/gate_block.py g4" in text
    # P4 has no interim; P2/P3 must have one; only P2-P6 have phase gates
    p4 = gate_blocks.phase_block("p4", proj, plan, _completeness(), "")
    assert "not applicable (P2 and P3 only)" in p4
    with pytest.raises(ValueError, match="interim"):
        gate_blocks.phase_block("p3", proj, plan, _completeness(), "")
    with pytest.raises(ValueError, match="interim"):
        gate_blocks.phase_block("p4", proj, plan, _completeness(), "a table")
    with pytest.raises(ValueError, match="phase"):
        gate_blocks.phase_block("p7", proj, plan, _completeness(), "")
    with pytest.raises(ValueError, match="completeness"):
        gate_blocks.phase_block("p4", proj, plan, {"runs": {}}, "")


def test_phase_block_within_cap_and_breach():
    proj = _proj(total=202.0)
    text = gate_blocks.phase_block(
        "p5", proj, ladder_plan(202.0, ladder_savings(proj)), _completeness(), ""
    )
    assert "202.000 h <= 240 h: no action" in text
    proj = _proj(total=332.0)
    plan = ladder_plan(332.0, ladder_savings(proj))
    text = gate_blocks.phase_block("p5", proj, plan, _completeness(), "")
    assert plan.action == "stop_user_rules" and "the grid stops; the user rules" in text


def _lin(run_id: str, probe_seed: int, value: float) -> dict[str, str]:
    """The fields ``benefit`` reads of one linear primary test row (fractions, as stored)."""
    arm, seed = run_id.split("-")[3], run_id.split("-")[4][1:]
    return {"run_id": run_id, "cell_id": "forda__b1", "arm": arm, "train_seed": seed,
            "endpoint": "linear", "checkpoint": "primary", "metric": "top1_acc",
            "probe_seed": str(probe_seed), "value": repr(value)}  # fmt: skip


def test_arm_seed_sd_is_benefits_s_p():
    """R-T24b: per-run means (over probe seeds) 70, 72, 74 pts give s_P = 2.00 pts, ddof=1, the
    same as benefit's own reading of ``cell_runs``; one run gives NaN; benefit's refusals hold
    (a run with partial probe seeds, an empty value)."""
    rows = []
    for seed, mean in ((0, 0.70), (1, 0.72), (2, 0.74)):
        rid = f"p2-forda-b1-jepa-s{seed}"
        rows += [_lin(rid, 0, mean - 0.01), _lin(rid, 1, mean), _lin(rid, 2, mean + 0.01)]
    rows += [_lin("p2-forda-b1-sup-s0", k, 0.60) for k in range(3)]
    sd = benefit.arm_seed_sd(rows, "forda__b1")
    assert sd["jepa"] == pytest.approx(2.0, abs=1e-9)
    assert math.isnan(sd["sup"])  # one Arm S run: undefined
    acc_p = benefit.cell_runs(rows, "forda__b1").acc_p
    assert sd["jepa"] == math.sqrt(stats.var1(stats.arm_mean(acc_p)))  # bit for bit
    assert benefit.arm_seed_sd(rows, "adult__b1") == {}  # no rows: no arm
    with pytest.raises(ValueError, match=r"probe seeds \['0', '1'\]"):
        benefit.arm_seed_sd([*rows, *[_lin("p2-forda-b1-sup-s1", k, 0.6) for k in (0, 1)]],
                            "forda__b1")  # fmt: skip
    empty = [{**r, "value": ""} if r["run_id"].endswith("jepa-s2") else r for r in rows]
    with pytest.raises(ValueError, match="empty value"):
        benefit.arm_seed_sd(empty, "forda__b1")


def test_phase_completeness(tmp_path, monkeypatch):
    """Item 1 (05 §5.5): status done and every expected row present (``results_io``'s
    ``expected_rows``/``missing_rows``); flags (RD-A3's flagged_k) and the per-arm seed SD from
    ``results.csv``."""
    root = make_root(tmp_path / "root")
    runs = tmp_path / "runs"
    ids = [
        "p2-forda-b1-jepa-s0",
        "p2-forda-b1-jepa-s1",
        "p2-forda-b1-sup-s0",
        "p2-forda-b1-rand-s0",
    ]
    (root / "configs" / "queues").mkdir()
    queue = write_queue_file(
        root / "configs" / "queues" / "p2a.csv",
        [
            (i, "row13/eval" if "rand" in i else "row5/ts-s" if "sup" in i else "row4/ts-p")
            for i in ids
        ],
    )
    # seed 0: done, no rows yet -> all 44 of its slots missing (results_io's table)
    d = set_state(runs, ids[0], "done")
    (d / "config.yaml").write_bytes(grid_config(root, ids[0]).read_bytes())
    (d / "train_summary.json").write_text(json.dumps({"hfix_path": "hfix.pt"}))
    set_state(runs, ids[1], "failed")
    set_state(runs, ids[2], "running")
    c = gate_blocks.phase_completeness(queue, runs, root=root)
    assert c["runs"] == {
        ids[0]: "missing 44 of 44 rows",
        ids[1]: "failed",
        ids[2]: "running",
        ids[3]: "not started",
    }
    assert c["flagged"] == {"forda__b1": 0}
    assert c["seed_sd"] == {"forda__b1": {}}
    # item 3 is benefit's own helper (R-T24b), called per final's cell, never a second formula
    calls = []

    def spy(results, cell_id):
        calls.append(cell_id)
        return {"jepa": 2.0}

    monkeypatch.setattr(benefit, "arm_seed_sd", spy)
    assert gate_blocks.phase_completeness(queue, runs, root=root)["seed_sd"] == {
        "forda__b1": {"jepa": 2.0}
    }
    assert calls == ["forda__b1"]
    proj = _proj()
    text = gate_blocks.phase_block("p4", proj, ladder_plan(proj.total, ladder_savings(proj)), c, "")
    assert "0 of 4 runs complete" in text
    # Minor 1 (RD-C6): seed 0 as ladder item 2 re-emits it (its run's own config.yaml) expects
    # its 44 slots less the 12 attentive ones
    dropped = grid_config(root, ids[0], amendment=2, attentive=False)
    (d / "config.yaml").write_bytes(dropped.read_bytes())
    c = gate_blocks.phase_completeness(queue, runs, root=root)
    assert c["runs"][ids[0]] == "missing 32 of 32 rows"
