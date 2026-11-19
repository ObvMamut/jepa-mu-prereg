"""Budget ledger and the two P1 sizing helpers (plan Task 13)."""

from pathlib import Path

import pytest

from jepa_mu.runner import budget
from jepa_mu.runner.resolve import ConfigError
from jepa_mu.utils.store import DuplicateKeyError


def _charge(path, run_id, attempt=1, category="row1/timing", wall_s=1800.0, **kw):
    args = {
        "run_id": run_id,
        "attempt": attempt,
        "category": category,
        "wall_s": wall_s,
        "cuda_gpu_s": wall_s * 0.9,
        "start_utc": "2026-11-20T00:00:00.000Z",
        "end_utc": "2026-11-20T00:30:00.000Z",
        "outcome": "done",
        "code_commit": "abc1234",
        **kw,
    }
    budget.charge(path, **args)


def test_charge_and_spent(tmp_path):
    p = tmp_path / "budget.csv"
    assert budget.spent_h(p) == 0.0  # no file yet
    _charge(p, "a")
    _charge(p, "b")
    _charge(p, "c", category="row2/smoke-pair", wall_s=3600.0)
    assert budget.spent_h(p, "row1") == 1.0
    assert budget.spent_h(p, "row1/timing") == 1.0
    assert budget.spent_h(p, "row2") == 1.0
    assert budget.spent_h(p) == 2.0
    with pytest.raises(ValueError, match="category"):
        _charge(p, "d", category="row9/nope")
    with pytest.raises(ValueError, match="outcome"):
        _charge(p, "d", outcome="weird")
    assert budget.spent_h(p) == 2.0  # failed calls wrote nothing


def test_charge_is_idempotent_but_conflicts_raise(tmp_path):
    p = tmp_path / "budget.csv"
    _charge(p, "a")
    _charge(p, "a", end_utc="2026-11-20T00:30:07.000Z")  # retry: fresh timestamp only -> skipped
    assert budget.spent_h(p) == 0.5
    with pytest.raises(DuplicateKeyError):
        _charge(p, "a", wall_s=99.0)
    _charge(p, "a", attempt=2)  # another attempt of the same run is its own row
    assert budget.spent_h(p) == 1.0


P1_CATEGORIES = {
    "row1/timing",
    "row1/shape",
    "row1/s-pilot",
    "row1/alt-timing",
    "row1/eval",
    "row2/smoke-pair",
    "row2/g2-debug",
    "row3/rebench",
    "reserve/phase-smoke",
    "reserve/lost",
    "reserve/reexec",
}
GRID_CATEGORIES = {
    "row4/ts-p",
    "row5/ts-s",
    "row6/au-p",
    "row7/au-s",
    "row8/sc-p",
    "row9/sc-s",
    "row10/tab-p",
    "row11/tab-s",
    "row12/anchor",
    "row13/eval",
    "reserve/tuning",
}


def test_categories_extended_p1_unchanged():
    # the P1 set is the Phase-2 pin, verbatim (this replaces test_categories_pinned's equality)
    assert isinstance(budget.CATEGORIES, frozenset)
    assert budget.CATEGORIES == P1_CATEGORIES | GRID_CATEGORIES
    assert not P1_CATEGORIES & GRID_CATEGORIES


def test_charge_refuses_uncharged(tmp_path):
    # R10: "uncharged" is a queue marker, never a ledger category
    assert budget.UNCHARGED == "uncharged"
    assert budget.UNCHARGED not in budget.CATEGORIES
    p = tmp_path / "budget.csv"
    with pytest.raises(ValueError, match="category"):
        _charge(p, "a", category=budget.UNCHARGED)
    assert budget.spent_h(p) == 0.0
    _charge(p, "b", category="row13/eval")  # a new grid category charges like any other
    assert budget.spent_h(p, "row13") == 0.5


def test_g2_escalation(tmp_path):
    p = tmp_path / "budget.csv"
    assert budget.g2_escalation_due(p) is False
    _charge(p, "a", category="row2/g2-debug", wall_s=9.99 * 3600)
    assert budget.g2_escalation_due(p) is False
    _charge(p, "b", category="row2/g2-debug", wall_s=0.01 * 3600)
    assert budget.g2_escalation_due(p) is True
    assert budget.G2_ESCALATION_GPU_H == 10.0


def test_thermal_discount():
    t = [float(x) for x in range(0, 3600, 10)]
    assert budget.thermal_discount(t, [1000.0] * len(t)) == 1.0
    early_late = [1000.0 if x < 300 else 800.0 if x >= 2400 else 5.0 for x in t]
    assert budget.thermal_discount(t, early_late) == pytest.approx(0.8)
    faster_late = [1000.0 if x < 300 else 1100.0 for x in t]
    assert budget.thermal_discount(t, faster_late) == 1.0
    with pytest.raises(ValueError, match="window"):
        budget.thermal_discount([0.0, 10.0], [1.0, 1.0])  # no minutes-40-60 samples


def test_tabular_time_cap():
    assert budget.tabular_time_cap({"a": 60.0, "b": 90.0, "c": 120.0}, 0.9) == 57
    assert budget.tabular_time_cap({"a": 120.0, "b": 120.0, "c": 120.0}, 1.0) is None
    with pytest.raises(ValueError):
        budget.tabular_time_cap({"a": 60.0}, 0.0)
    with pytest.raises(ValueError):
        budget.tabular_time_cap({}, 1.0)


def test_thermal_discount_explicit_windows():
    t = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    img = [100.0, 100.0, 50.0, 50.0, 80.0, 80.0]
    assert budget.thermal_discount(t, img, (0.0, 2.0), (4.0, 6.0)) == pytest.approx(0.8)
    with pytest.raises(ValueError, match="window"):
        budget.thermal_discount(t, img)  # the frozen 3600 s windows hold no such samples


# --------------------------------------------------------------------------- Phase 3: categories


@pytest.mark.parametrize(
    ("kind", "arm", "domain", "dataset", "category"),
    [
        ("final", "jepa", "ts", "forda", "row4/ts-p"),
        ("final", "sup", "ts", "forda", "row5/ts-s"),
        ("final", "jepa", "audio", "audiomnist", "row6/au-p"),
        ("final", "sup", "audio", "audiomnist", "row7/au-s"),
        ("final", "jepa", "audio", "sc35", "row8/sc-p"),
        ("final", "sup", "audio", "sc35", "row9/sc-s"),
        ("final", "jepa", "audio", "sc35b", "row8/sc-p"),  # the alternates ride sc35's rows
        ("final", "sup", "audio", "sc35b", "row9/sc-s"),
        ("final", "jepa", "audio", "sc35c", "row8/sc-p"),
        ("final", "sup", "audio", "sc11", "row9/sc-s"),
        ("final", "jepa", "tab", "helena", "row10/tab-p"),
        ("final", "sup", "tab", "helena", "row11/tab-s"),
        ("anchor", "jepa", "anchor", "cifar100", "row12/anchor"),
        ("rand", "rand", "ts", "forda", "row13/eval"),
        ("rand", "rand", "audio", "sc35b", "row13/eval"),
        ("sweep", "jepa", "ts", "forda", "reserve/tuning"),
        ("sweep", "sup", "audio", "sc35", "reserve/tuning"),
        ("sweep", "jepa", "tab", "adult", "reserve/tuning"),
    ],
)
def test_category_for_table(kind, arm, domain, dataset, category):
    got = budget.category_for(kind, arm, domain, dataset)
    assert got == category
    assert got in budget.CATEGORIES


@pytest.mark.parametrize(
    ("kind", "arm", "domain", "dataset"),
    [
        ("final", "jepa", "anchor", "cifar100"),  # an anchor is kind "anchor"
        ("anchor", "jepa", "ts", "forda"),
        ("anchor", "sup", "anchor", "cifar100"),  # P6 has no scratch arm (05:1020-1025)
        ("final", "jepa", "audio", "scx"),  # an explicit SC set, not a prefix
        ("final", "rand", "ts", "forda"),
        ("rand", "jepa", "ts", "forda"),
        ("final", "jepa", "audio", "forda"),  # not an audio dataset
        ("final", "jepa", "vision", "x"),
        ("nope", "jepa", "ts", "forda"),
    ],
)
def test_category_for_refuses_inconsistent(kind, arm, domain, dataset):
    with pytest.raises(ValueError):
        budget.category_for(kind, arm, domain, dataset)


# --------------------------------------------------------------------------- Phase 3: RD-D8


def test_rd_d8_ladder():
    # D T-17: remaining P 60 h at ratio 0.9, S 40 h at 1.2; ladder savings 13.5, 2.5, 4.0, 0
    savings = [13.5, 2.5, 4.0, 0.0]
    remaining = {"P": 60.0, "S": 40.0}
    ratios = {"P": 0.9, "S": 1.2}
    expect = {
        100.0: (202.0, "none", (), 202.0),
        143.0: (245.0, "propose", (1,), 231.5),
        173.0: (275.0, "finish_disclose", (1, 2, 3, 4), 255.0),
        230.0: (332.0, "stop_user_rules", (1, 2, 3, 4), 312.0),
    }
    for spent, (total, action, items, after) in expect.items():
        got = budget.project(spent, remaining, ratios)
        assert got == pytest.approx(total)
        plan = budget.ladder_plan(got, savings)
        assert (plan.action, plan.items) == (action, items), spent
        assert plan.after == pytest.approx(after)


def test_ladder_plan_boundaries_and_shortest_prefix():
    savings = [13.5, 2.5, 4.0, 0.0]
    assert budget.ladder_plan(240.0, savings).action == "none"  # <= 240 is no action
    p = budget.ladder_plan(240.0 + 13.5 + 2.5, savings)  # needs items 1 and 2, exactly
    assert (p.action, p.items) == ("propose", (1, 2))
    assert p.after == pytest.approx(240.0)
    assert budget.ladder_plan(240.0 + 20.0, savings).action == "propose"  # items 1-3 reach it
    assert budget.ladder_plan(240.0 + 20.001, savings).action == "finish_disclose"
    full = budget.ladder_plan(300.0 + 20.0, savings)  # 300 after the full ladder: finish
    assert full.action == "finish_disclose"
    assert full.after == pytest.approx(300.0)
    assert budget.ladder_plan(300.0 + 20.001, savings).action == "stop_user_rules"
    assert budget.ladder_plan(250.0, []).action == "finish_disclose"  # no ladder to apply


def test_project_unscaled_smoke_and_unknown_keys():
    assert budget.project(10.0, {"P": 2.0, "smoke": 1.5}, {"P": 1.2}) == pytest.approx(13.9)
    with pytest.raises(ValueError, match="ratio"):
        budget.project(10.0, {"Q": 1.0}, {"P": 1.0})


def _proj(**kw):
    args = {
        "spent": 0.0,
        "remaining": {},
        "total": 0.0,
        "ratios": {"P": 1.1, "S": 1.0, "eval": 0.5, "P_s0": 1.3, "P_s12": 1.0},
        "remaining_s0_p": 12.0,
        "anchor_s0_p": 4.0,
        "ladder_basis": {1: 10.0, 2: 3.0, 4: 0.0},
        "ladder_eval_basis": {1: 0.0, 3: 0.0},
        **kw,
    }
    return budget.Projection(**args)


def test_rd_d8_item3_saving():
    # remaining seed-0 P planned 12.0 h x (1.3 - 1.0) = 3.6 h; item 2 at eval, 4 at the P ratio.
    # R-X12f: item 1's b3 runs at their own ratios, the continuing seed 0 (4 h) at P_s0 and the
    # other 6 h at P_s12: 4 x 1.3 + 6 x 1.0 = 11.2
    out = budget.ladder_savings(_proj())
    assert out == pytest.approx((11.2, 1.5, 3.6, 0.0))


def test_rd_d8_item3_probe_sets():
    # R-T9f: item 3 also saves the hfix checkpoint each remaining P seed-0 run would no longer
    # probe: 0.35 h of planned eval x the eval ratio 0.5. Item 1 adds b3's probed checkpoints.
    proj = _proj(ladder_eval_basis={1: 0.2, 3: 0.35})
    out = budget.ladder_savings(proj)
    assert out == pytest.approx((11.2 + 0.2 * 0.5, 1.5, 3.6 + 0.35 * 0.5, 0.0))
    # the probe term is not clamped away with a negative continuation gap
    neg = _proj(
        ratios={"P": 1.0, "S": 1.0, "eval": 1.0, "P_s0": 0.9, "P_s12": 1.2},
        ladder_eval_basis={1: 0.0, 3: 0.35},
    )
    assert budget.ladder_savings(neg)[2] == pytest.approx(0.35)


def test_rd_d8_item3_clamped():
    # R-T9c: seed 0 cheaper than seeds 1-2 -> no saving, never a negative one
    proj = _proj(ratios={"P": 1.0, "S": 1.0, "eval": 1.0, "P_s0": 0.9, "P_s12": 1.2})
    assert budget.ladder_savings(proj)[2] == 0.0
    with pytest.raises(ValueError, match="savings"):
        budget.ladder_plan(250.0, [1.0, -0.5, 2.0, 0.0])


def test_projection_mappings_are_read_only():
    proj = _proj()
    for m in (proj.remaining, proj.ratios, proj.ladder_basis, proj.ladder_eval_basis):
        with pytest.raises(TypeError):
            m["x"] = 1.0


def test_spent_h_prefix_needs_a_slash(tmp_path):
    p = tmp_path / "budget.csv"
    _charge(p, "a", category="row1/timing", wall_s=3600.0)
    _charge(p, "b", category="row10/tab-p", wall_s=3600.0)
    _charge(p, "c", category="row13/eval", wall_s=3600.0)
    assert budget.spent_h(p, "row1/") == 1.0  # row 1 only
    assert budget.spent_h(p, "row1") == 3.0  # a bare "row1" also matches row10 and row13


def test_sc_datasets_mirror_p1_sc_family():
    from jepa_mu.runner import p1

    assert budget.SC_DATASETS == frozenset(p1.SC_FAMILY)


# --------------------------------------------------------------------------- Phase 3: projection

CELLS_HEADER = (
    "position,cell_id,domain,dataset,backbone,in_grid,planned_gpu_h_P,planned_gpu_h_S,"
    "planned_sweep_point_h_P,planned_sweep_point_h_S,planned_eval_ckpt_h,planned_att_h\n"
)
QUEUE_HEADER = "order,run_id,kind,depends_on,max_resumes,budget_category\n"
DOMAIN = {"forda": "ts", "adult": "tab", "cifar100": "anchor"}


def _cells(path, rows):
    """rows: (cell_id, planned P, S, sweep point P, S, eval per ckpt, attentive, in_grid)."""
    lines = []
    for i, (cid, p, s, swp, sws, ev, att, in_grid) in enumerate(rows):
        ds, bb = cid.split("__")
        dom = DOMAIN[ds]
        lines.append(
            f"{i},{cid},{dom},{ds},{bb},{str(in_grid).lower()},{p},{s},{swp},{sws},{ev},{att}"
        )
    path.write_text(CELLS_HEADER + "\n".join(lines) + "\n")


QUEUE = Path("configs") / "queues" / "q.csv"  # genset's layout: configs/runs/ beside it


def _configs(queue, run_ids, *, hfix_off=()):
    """Each run's config beside ``queue`` (``configs/runs/``), where ``phase_projection`` reads
    the ladder bits: ``horizon.hfix`` (true on a P seed-0 final or anchor as the grid froze it;
    false for ``hfix_off``, ladder item 3 applied, R-X12d) and ``eval.attentive`` (RD-C6; the
    block left out, absent means true, R1)."""
    runs = queue.parent.parent / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for rid in run_ids:
        parts = rid.split("-")
        hfix = parts[3] == "jepa" and parts[4] == "s0" and len(parts) == 5 and rid not in hfix_off
        text = f"run:\n  run_id: {rid}\nhorizon:\n  hfix: {str(hfix).lower()}\n"
        (runs / f"{rid}.yaml").write_text(text)


def _queue(path, run_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    _configs(path, run_ids)
    lines = []
    for i, rid in enumerate(run_ids):
        parts = rid.split("-")
        ds, arm = parts[1], parts[3]
        if arm == "rand":
            kind = "rand"
        elif len(parts) > 5:
            kind = "sweep"
        else:
            kind = "anchor" if ds == "cifar100" else "final"
        category = budget.category_for(kind, arm, DOMAIN[ds], ds)
        lines.append(f"{i},{rid},train,,3,{category}")
    path.write_text(QUEUE_HEADER + "\n".join(lines) + "\n")


def _stage(runs, rid, wall_s):
    d = runs / rid / "eval"
    d.mkdir(parents=True, exist_ok=True)
    (d / "gpu_stage.json").write_text(f'{{"wall_s": {wall_s}}}')


def _h(path, rid, hours, category, attempt=1, outcome="done"):
    _charge(path, rid, attempt=attempt, category=category, wall_s=hours * 3600.0, outcome=outcome)


def _world(tmp_path):
    cells, queue = tmp_path / "cells.csv", tmp_path / QUEUE
    runs, ledger = tmp_path / "runs", tmp_path / "budget.csv"
    # forda: P 5 h, S 4 h, sweep point 1.25/1.0, 0.1 h per probed ckpt, attentive 0.2 h
    # adult: P 8 h, S 6 h, sweep point 2.0/1.5, 0.2 h per probed ckpt; anchors b1 (0.15 h per
    # ckpt) and b3 (0.1 h): P 3 h each, not in the grid
    _cells(
        cells,
        [
            ("adult__b1", 8.0, 6.0, 2.0, 1.5, 0.2, 0.2, True),
            ("cifar100__b1", 3.0, 0.0, 0.0, 0.0, 0.15, 0.2, False),
            ("cifar100__b3", 3.0, 0.0, 0.0, 0.0, 0.1, 0.2, False),
            ("forda__b1", 5.0, 4.0, 1.25, 1.0, 0.1, 0.2, True),
        ],
    )
    ids = [
        "p2-forda-b1-jepa-s0-lrA",  # 0: a done sweep: spent, in no ratio
        "p2-forda-b1-jepa-s0",  # 1: done seed-0 final (2 probed ckpts + attentive)
        "p2-forda-b1-jepa-s1",  # 2: done seeds-1-2 final, after a failed attempt
        "p2-forda-b1-jepa-s2",  # 3: interrupted, not done: planned in full
        "p2-forda-b1-sup-s0",  # 4: only a failed attempt: remaining S final
        "p2-adult-b1-jepa-s0-lrB",  # 5: remaining sweep point: adult planned_sweep_point_h_P
        "p2-forda-b1-rand-s0",  # 6: done Arm R row
        "p2-forda-b1-rand-s1",  # 7: remaining Arm R row
        "p2-adult-b1-jepa-s0",  # 8: remaining seed-0 P final (2 ckpts + attentive)
        "p6-cifar100-b3-jepa-s0",  # 9: remaining anchor b3 (2 ckpts, no attentive: not in_grid)
        "p6-cifar100-b1-jepa-s0",  # 10: remaining anchor b1: item 3, never item 1
    ]
    _queue(queue, ids)
    h = 3600.0
    _stage(runs, ids[0], 0.1 * h)  # a sweep's stage stays in reserve/tuning
    _stage(runs, ids[1], 0.1 * h)
    _stage(runs, ids[2], 0.1 * h)
    _stage(runs, ids[6], 0.04 * h)  # inside the rand run's 0.05 h ledgered
    _h(ledger, ids[0], 1.0, "reserve/tuning")
    _h(ledger, ids[1], 6.6, "row4/ts-p")  # 6.5 h training + the 0.1 h stage, inside wall_s (R5)
    # a failed attempt counts toward the done run's measured hours: 0.4 + 5.0 = 5.4 (5.3 + stage)
    _h(ledger, ids[2], 0.4, "row4/ts-p", attempt=1, outcome="failed")
    _h(ledger, ids[2], 5.0, "row4/ts-p", attempt=2)
    # an interrupted final and a final with only a failed attempt are not done: spent only
    _h(ledger, ids[3], 1.0, "row4/ts-p", outcome="interrupted")
    _h(ledger, ids[4], 0.5, "row5/ts-s", outcome="failed")
    _h(ledger, ids[6], 0.05, "row13/eval")
    return cells, [queue], runs, ledger


def test_gpu_stage_seconds_move_to_row13(tmp_path):
    cells, queues, runs, ledger = _world(tmp_path)
    proj = budget.phase_projection(ledger, cells, queues, runs, smoke_h=0.0)
    # R5: the stage sits inside the final's wall_s. P measures 6.5 + 5.3 = 11.8 h over 10.0 h
    # planned; the finals' 0.2 h of stage seconds are in the eval numerator (the sweep's 0.1 h is
    # not), plus the rand row's whole 0.05 h ledgered wall_s (R-T9h: an eval-only child). Their
    # planned eval: s0 final 2 x 0.1 + 0.2 = 0.4, s1 final 0.1, rand 0.1.
    assert proj.ratios["P"] == pytest.approx(1.18)
    assert proj.ratios["eval"] == pytest.approx(0.25 / 0.6)
    assert proj.spent == pytest.approx(1.0 + 6.6 + 5.4 + 1.0 + 0.5 + 0.05)  # nothing is added


def test_gpu_stage_h_is_the_row13_line(tmp_path):
    """R5's reporting line (R-T24d): the stages inside the done finals' own rows (0.1 + 0.1 h),
    read through ``_stage_h``. Not the sweep's (reserve/tuning), not Arm R's (its whole wall is
    row13/eval already), not a final that is not done. A done final's stage is required."""
    _, _, runs, ledger = _world(tmp_path)
    assert budget.gpu_stage_h(ledger, runs) == pytest.approx(0.2)
    assert budget.gpu_stage_h(tmp_path / "none.csv", runs) == 0.0
    assert "reserve/tuning" not in budget.STAGE_ROWS and "row13/eval" not in budget.STAGE_ROWS
    assert {"row4/ts-p", "row11/tab-s", "row12/anchor"} <= budget.STAGE_ROWS
    (runs / "p2-forda-b1-jepa-s1" / "eval" / "gpu_stage.json").unlink()
    with pytest.raises(FileNotFoundError, match="p2-forda-b1-jepa-s1"):
        budget.gpu_stage_h(ledger, runs)


def test_rd_d8_ratios_completed_finals_only(tmp_path):
    cells, queues, runs, ledger = _world(tmp_path)
    proj = budget.phase_projection(ledger, cells, queues, runs, smoke_h=1.5)
    # the interrupted final, the failed-only one and the done sweep's 1.0 h do not enter the ratios
    assert proj.ratios["P"] == pytest.approx(1.18)
    assert proj.ratios["P_s0"] == pytest.approx(6.5 / 5.0)
    assert proj.ratios["P_s12"] == pytest.approx(5.3 / 5.0)
    assert proj.ratios["S"] == 1.0  # no completed S final yet: the planning rate
    # R-X12f: each remaining P final at its own ratio. P_s0 while it continues: adult s0 (8) and
    # the anchors' seed 0, b3 and b1 (3 + 3); P_s12 otherwise: forda s2 (5). The adult sweep
    # point (2.0, R-T9a) stays at the arm's ratio.
    assert proj.remaining["P"] == pytest.approx(2.0)
    assert proj.remaining["P_s0"] == pytest.approx(14.0)
    assert proj.remaining["P_s12"] == pytest.approx(5.0)
    assert proj.remaining["S"] == pytest.approx(4.0)
    # remaining eval: forda s2 0.1, sup s0 0.1, rand s1 0.1, adult s0 2 x 0.2 + 0.2, anchor b3
    # 2 x 0.1, anchor b1 2 x 0.15
    assert proj.remaining["eval"] == pytest.approx(1.4)
    assert proj.remaining["smoke"] == 1.5  # unscaled
    expect = proj.spent + 2.0 * 1.18 + 14.0 * 1.3 + 5.0 * 1.06 + 4.0
    expect += 1.4 * proj.ratios["eval"] + 1.5
    assert proj.total == pytest.approx(expect)
    assert budget.project(proj.spent, proj.remaining, proj.ratios) == pytest.approx(proj.total)
    # R-T9d: one path feeds the ladder. Item 3 (continuations) covers adult s0 (8) and anchor b1
    # (3) but not b3, which item 1 removes first (no double count); its probe sets are one
    # checkpoint of each run's own cell: adult 0.2 + anchor b1 0.15.
    assert proj.remaining_s0_p == pytest.approx(11.0)
    assert proj.ladder_basis == pytest.approx({1: 3.0, 2: 0.2, 4: 0.0})
    # item 1: b3 only (R-T9g): its 3.0 h train, all of it b3-s0's, which continues (P_s0,
    # R-X12f), and 2 x 0.1 h of probed checkpoints; b1 adds nothing
    assert proj.anchor_s0_p == pytest.approx(3.0)
    assert proj.ladder_eval_basis == pytest.approx({1: 0.2, 3: 0.35})
    e = proj.ratios["eval"]
    assert budget.ladder_savings(proj) == pytest.approx(
        (3.0 * 1.3 + 0.2 * e, 0.2 * e, 11.0 * (1.3 - 1.06) + 0.35 * e, 0.0)
    )


def test_rd_d8_measured_ratios_bucket_by_continuation(tmp_path):
    # R-X12g: the measured P ratios are bucketed by continuation, as the remaining hours are
    # (R-X12f). A done seed-0 final that ladder item 3 re-emitted (horizon.hfix false) stopped at
    # the plateau like seeds 1-2, so its 6.5 h over 5.0 h planned joins the non-continuing ratio
    # P_s12 with forda s1's 5.3 h; the continuing ratio P_s0 then has no completed run and falls
    # back to the arm's ratio P.
    cells, queues, runs, ledger = _world(tmp_path)
    done_s0 = "p2-forda-b1-jepa-s0"
    _configs(queues[0], (done_s0,), hfix_off=(done_s0,))
    proj = budget.phase_projection(ledger, cells, queues, runs, smoke_h=0.0)
    assert proj.ratios["P"] == pytest.approx(1.18)
    assert proj.ratios["P_s12"] == pytest.approx((6.5 + 5.3) / 10.0)
    assert proj.ratios["P_s0"] == proj.ratios["P"]  # no completed continuing final yet


def test_rd_d8_exact_example(tmp_path):
    # done P finals 12.0 h measured (after moving the stage out) against 10.0 h planned -> 1.2; a
    # remaining sweep point planned at 2.0 h projects at 2.4 h; smoke_h 1.5 is added unscaled
    cells, queue = tmp_path / "c.csv", tmp_path / QUEUE
    runs, ledger = tmp_path / "r", tmp_path / "b.csv"
    _cells(cells, [("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True)])
    ids = ["p2-forda-b1-jepa-s0", "p2-forda-b1-jepa-s1", "p2-forda-b1-jepa-s0-lrA"]
    _queue(queue, ids)
    for rid in ids[:2]:
        _h(ledger, rid, 6.2, "row4/ts-p")
        _stage(runs, rid, 0.2 * 3600.0)
    proj = budget.phase_projection(ledger, cells, [queue], runs, smoke_h=1.5)
    assert proj.ratios["P"] == pytest.approx(1.2)
    assert proj.remaining["P"] == pytest.approx(2.0)
    assert proj.total == pytest.approx(12.4 + 2.0 * 1.2 + 1.5)  # spent 12.4 + 2.4 + 1.5
    assert proj.total == pytest.approx(16.3)


def test_rd_d8_stage_file_required_and_bounded(tmp_path):
    cells, queue = tmp_path / "c.csv", tmp_path / QUEUE
    runs, ledger = tmp_path / "r", tmp_path / "b.csv"
    _cells(cells, [("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True)])
    _queue(queue, ["p2-forda-b1-jepa-s0", "p2-forda-b1-rand-s0"])
    _h(ledger, "p2-forda-b1-jepa-s0", 6.0, "row4/ts-p")
    with pytest.raises(FileNotFoundError, match="p2-forda-b1-jepa-s0"):
        budget.phase_projection(ledger, cells, [queue], runs, smoke_h=0.0)
    _stage(runs, "p2-forda-b1-jepa-s0", 6.5 * 3600.0)  # more than the run's ledgered 6.0 h
    with pytest.raises(ValueError, match="R5"):
        budget.phase_projection(ledger, cells, [queue], runs, smoke_h=0.0)
    _stage(runs, "p2-forda-b1-jepa-s0", 0.5 * 3600.0)
    _h(ledger, "p2-forda-b1-rand-s0", 0.1, "row13/eval")  # a done rand row needs its stage too
    with pytest.raises(FileNotFoundError, match="p2-forda-b1-rand-s0"):
        budget.phase_projection(ledger, cells, [queue], runs, smoke_h=0.0)


def test_phase_projection_refuses_missing_cell_and_ingrid_cell_without_final(tmp_path):
    cells, queue = tmp_path / "c.csv", tmp_path / QUEUE
    _cells(cells, [("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True)])
    queue.parent.mkdir(parents=True)
    _configs(queue, ["p2-forda-b1-jepa-s0"])
    # a bench row is skipped; no ledger yet -> planning rates, all of the eval plan remaining
    queue.write_text(
        QUEUE_HEADER
        + "0,p2-lrsel-forda-b1-jepa,bench,,1,reserve/tuning\n"
        + "1,p2-forda-b1-jepa-s0,train,,3,row4/ts-p\n"
    )
    proj = budget.phase_projection(
        tmp_path / "none.csv", cells, [queue], tmp_path / "runs", smoke_h=0.0
    )
    assert proj.total == pytest.approx(5.0 + 2 * 0.1 + 0.2)
    # RD-C6: the P seed-0 final's eval.attentive is read from its config beside the queue; a
    # missing config raises rather than guessing the bit
    config = queue.parent.parent / "runs" / "p2-forda-b1-jepa-s0.yaml"
    config.unlink()
    with pytest.raises(ConfigError, match="no config file"):
        budget.phase_projection(tmp_path / "n.csv", cells, [queue], tmp_path / "runs", smoke_h=0.0)
    config.write_text(
        "run:\n  run_id: p2-forda-b1-jepa-s0\nhorizon:\n  hfix: true\neval:\n  attentive: false\n"
    )
    proj = budget.phase_projection(
        tmp_path / "none.csv", cells, [queue], tmp_path / "runs", smoke_h=0.0
    )
    assert proj.total == pytest.approx(5.0 + 2 * 0.1)  # ladder item 2 applied: no planned_att_h
    queue.write_text(QUEUE_HEADER + "0,p2-adult-b1-jepa-s0,train,,3,row10/tab-p\n")
    with pytest.raises(ValueError, match=r"adult__b1"):
        budget.phase_projection(tmp_path / "n.csv", cells, [queue], tmp_path / "runs", smoke_h=0.0)
    # an anchor cell with no final in the queues (a forgotten p6a.csv) raises even though it is
    # not in the grid
    _cells(
        cells,
        [
            ("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True),
            ("cifar100__b3", 3.0, 0.0, 0.0, 0.0, 0.1, 0.2, False),
        ],
    )
    queue.write_text(QUEUE_HEADER + "0,p2-forda-b1-jepa-s0,train,,3,row4/ts-p\n")
    with pytest.raises(ValueError, match=r"cifar100__b3.*no final"):
        budget.phase_projection(tmp_path / "n.csv", cells, [queue], tmp_path / "runs", smoke_h=0.0)
    _cells(cells, [("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True)])
    # a partial queue list: forda is in_grid but only a sweep of it is queued
    queue.write_text(QUEUE_HEADER + "0,p2-forda-b1-jepa-s0-lrA,train,,3,reserve/tuning\n")
    with pytest.raises(ValueError, match=r"forda__b1.*no final"):
        budget.phase_projection(tmp_path / "n.csv", cells, [queue], tmp_path / "runs", smoke_h=0.0)


@pytest.mark.parametrize(
    ("run_id", "n"),
    [
        ("p2-forda-b1-jepa-s0", 2),  # primary + hfix
        ("p2-forda-b1-jepa-s1", 1),
        ("p2-forda-b1-sup-s0", 1),
        ("p6-cifar100-b3-jepa-s0", 2),  # an anchor carries hfix too
        ("p2-forda-b1-rand-s0", 1),
        ("p2-forda-b1-jepa-s0-lrA", 0),
        ("p2-forda-b1-sup-s2-lrC", 0),
    ],
)
def test_probed_checkpoints(run_id, n):
    # the frozen grid: every P seed-0 run continues (hfix true); ladder item 3 is R-X12d's test
    assert budget.probed_checkpoints(budget.parse_run_id(run_id), hfix=True) == n


def test_cells_in_grid_must_be_true_or_false(tmp_path):
    cells, queue = tmp_path / "c.csv", tmp_path / QUEUE
    _cells(cells, [("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True)])
    cells.write_text(cells.read_text().replace(",true,", ",True,"))
    queue.parent.mkdir(parents=True)
    queue.write_text(QUEUE_HEADER + "0,p2-forda-b1-jepa-s0,train,,3,row4/ts-p\n")
    with pytest.raises(ValueError, match="in_grid"):
        budget.phase_projection(tmp_path / "n.csv", cells, [queue], tmp_path / "r", smoke_h=0.0)


def test_rand_measured_is_whole_ledger_wall(tmp_path):
    # R-T9h: Arm R is an eval-only child, so its whole ledgered wall_s is row 13 (0.3 h), not just
    # its 0.1 h stage; planned = 1 probed checkpoint x 0.1 h
    cells, queue = tmp_path / "c.csv", tmp_path / QUEUE
    runs, ledger = tmp_path / "r", tmp_path / "b.csv"
    _cells(cells, [("forda__b1", 5.0, 4.0, 2.0, 1.0, 0.1, 0.2, True)])
    _queue(queue, ["p2-forda-b1-jepa-s0", "p2-forda-b1-rand-s0"])
    _h(ledger, "p2-forda-b1-rand-s0", 0.3, "row13/eval")
    _stage(runs, "p2-forda-b1-rand-s0", 0.1 * 3600.0)
    proj = budget.phase_projection(ledger, cells, [queue], runs, smoke_h=0.0)
    assert proj.ratios["eval"] == pytest.approx(0.3 / 0.1)


def test_r_x12b_bases_count_only_what_an_executor_can_drop(tmp_path):
    # R-X12b: a ladder basis counts only runs its executor can still change. A started P seed-0
    # final keeps its attentive probe and its continuation (grid leaves a started run's config);
    # once any b3-anchor run has started, ladder item 1 is refused (RD-C6, dropped whole or not at
    # all), so it saves 0 and b3-s0's continuation is item 3's again. The gate block then never
    # proposes item 1, though RD-D8's prefix still holds it.
    from jepa_mu.analysis import gate_blocks

    cells, queue = tmp_path / "cells.csv", tmp_path / QUEUE
    runs, ledger = tmp_path / "runs", tmp_path / "budget.csv"
    _cells(
        cells,
        [
            ("adult__b1", 8.0, 6.0, 2.0, 1.5, 0.2, 0.2, True),
            ("cifar100__b1", 3.0, 0.0, 0.0, 0.0, 0.15, 0.2, False),
            ("cifar100__b3", 3.0, 0.0, 0.0, 0.0, 0.1, 0.2, False),
            ("forda__b1", 5.0, 4.0, 1.0, 1.0, 0.1, 0.2, True),
        ],
    )
    ids = [
        "p2-forda-b1-jepa-s0",  # started (a run directory), not done
        "p2-adult-b1-jepa-s0",
        "p6-cifar100-b3-jepa-s0",
        "p6-cifar100-b3-jepa-s1",
        "p6-cifar100-b1-jepa-s0",
    ]
    _queue(queue, ids)
    (runs / ids[0]).mkdir(parents=True)
    _h(ledger, "p2-adult-b1-jepa-s0-lrZ", 216.5, "reserve/tuning")  # spent on no queued run

    def project():
        return budget.phase_projection(ledger, cells, [queue], runs, smoke_h=0.0)

    p0 = project()
    # item 1: b3 s0 + s1 (3 + 3 h, 2 + 1 probed checkpoints x 0.1 h); item 2: adult's 0.2 h only
    # (forda's started run keeps its probe); item 3: adult 8 + b1 3, one ckpt each 0.2 + 0.15
    assert p0.ladder_basis == pytest.approx({1: 6.0, 2: 0.2, 4: 0.0})
    assert p0.ladder_eval_basis == pytest.approx({1: 0.3, 3: 0.35})
    assert p0.remaining_s0_p == pytest.approx(11.0) and p0.anchor_s0_p == pytest.approx(3.0)
    assert p0.total == pytest.approx(216.5 + 22.0 + 1.6)
    assert budget.ladder_plan(p0.total, budget.ladder_savings(p0)).items == (1,)

    (runs / f"{ids[3]}.failed.1").mkdir()  # b3-s1 has started (a retired attempt, A09)
    p1 = project()
    assert p1.ladder_basis == pytest.approx({1: 0.0, 2: 0.2, 4: 0.0})
    assert p1.ladder_eval_basis == pytest.approx({1: 0.0, 3: 0.45})  # + b3-s0's hfix checkpoint
    assert p1.remaining_s0_p == pytest.approx(14.0)  # + b3-s0's 3 h
    assert p1.anchor_s0_p == 0.0
    assert p1.total == p0.total and p1.remaining == p0.remaining
    savings = budget.ladder_savings(p1)
    assert savings[0] == 0.0
    plan = budget.ladder_plan(p1.total, savings)
    assert plan.items == (1, 2) and plan.action == "propose"
    none = {"runs": {}, "flagged": {}, "seed_sd": {}}
    disk = gate_blocks.DiskProjection(0, (), None)
    block = gate_blocks.phase_block("p6", p1, plan, none, "", disk=disk)
    assert "propose ladder item(s) 2, projected" in block
    assert "item(s) 1 of the prefix save 0 h" in block
    assert "item(s) 1, 2" not in block


def test_r_x12d_item_3_is_read_back_from_the_configs(tmp_path):
    # R-X12d: ladder item 3 leaves horizon.hfix: false in each P seed-0 config it re-emits, and
    # the projection reads it there, beside eval.attentive. Such a run probes one checkpoint
    # (as eval.stage.plan_checkpoints and results_io.expected_rows count it) and leaves item 3's
    # bases, so the next gate never counts item 3 again. R-X12f: its train moves from the P_s0
    # ratio to P_s12, so the total falls by item 3's whole predicted saving, train part included.
    cells, queues, runs, ledger = _world(tmp_path)
    p0 = budget.phase_projection(ledger, cells, queues, runs, smoke_h=0.0)
    s0_saving = budget.ladder_savings(p0)[2]
    assert p0.ratios["P_s0"] > p0.ratios["P_s12"]  # 1.3 > 1.06: no clamp (R-T9c)
    off = ("p2-adult-b1-jepa-s0", "p6-cifar100-b1-jepa-s0")  # adult s0 and anchor b1 s0
    _configs(queues[0], off, hfix_off=off)
    p1 = budget.phase_projection(ledger, cells, queues, runs, smoke_h=0.0)
    assert p1.remaining_s0_p == 0.0 and p1.ladder_eval_basis[3] == 0.0
    assert budget.ladder_savings(p1)[2] == 0.0
    assert p1.remaining["P_s0"] == pytest.approx(p0.remaining["P_s0"] - 11.0)  # b3-s0's 3 h left
    assert p1.remaining["P_s12"] == pytest.approx(p0.remaining["P_s12"] + 11.0)
    assert p1.remaining["P"] == p0.remaining["P"] and p1.remaining["S"] == p0.remaining["S"]
    assert p1.remaining["eval"] == pytest.approx(p0.remaining["eval"] - 0.2 - 0.15)
    assert p1.ratios == p0.ratios
    assert p1.total == pytest.approx(p0.total - s0_saving, rel=0, abs=1e-12)
    # items 1 and 2 are untouched: b3 still continues, adult's attentive probe still runs
    assert p1.ladder_basis == p0.ladder_basis and p1.ladder_eval_basis[1] == 0.2
    assert p1.anchor_s0_p == p0.anchor_s0_p == pytest.approx(3.0)
    s0 = budget.parse_run_id("p2-adult-b1-jepa-s0")
    assert budget.probed_checkpoints(s0, hfix=True) == 2
    assert budget.probed_checkpoints(s0, hfix=False) == 1
    with pytest.raises(TypeError):  # every caller states the run's hfix (no frozen-grid default)
        budget.probed_checkpoints(s0)
    # a config with no horizon.hfix is refused, not guessed
    (queues[0].parent.parent / "runs" / f"{off[0]}.yaml").write_text(f"run:\n  run_id: {off[0]}\n")
    with pytest.raises(ConfigError, match="hfix"):
        budget.phase_projection(ledger, cells, queues, runs, smoke_h=0.0)
