"""``results.csv``: schema, staged rows, read-time checks, expected rows (plan Task 5).

Spec: 05 §6.2 (the 32 columns), digest B G11-G15, C1, C2, R27 and T15; digest A §5 (rows per
checkpoint) and T12; digest C G-2 / G-7; rulings X4, X5; plan R9 and R15 and Review Focus 5.

Every row here is built by ``make_row`` from a run id and the slot's fields, in the format the
eval stage writes (all cells already strings; floats via ``repr``). The pinned totals come from
digest B T15, never re-derived: the test builds the full pre-G3 grid run list and counts what
``expected_rows`` returns.
"""

import dataclasses
import hashlib
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from jepa_mu.analysis import results_io as rio
from jepa_mu.eval.linear_probe import select_lr
from jepa_mu.eval.protocol import LAYER, PROBE_LRS, PROBE_SEEDS
from jepa_mu.runner import plan
from jepa_mu.runner.resolve import read_run_config
from jepa_mu.utils.store import DuplicateKeyError, LockedCsv

REPO = Path(__file__).resolve().parents[2]
TS1 = "2026-11-19T01:02:03.456Z"
TS2 = "2026-11-20T09:08:07.654Z"
DOMAIN = {
    "adult": "tab",
    "helena": "tab",
    "jannis": "tab",
    "forda": "ts",
    "elecdev": "ts",
    "pendigits": "ts",
    "audiomnist": "audio",
    "sc35": "audio",
    "cifar100": "anchor",
}
# 05 §5: P2 time series, P3 AudioMNIST, P4 SpeechCommands, P5 tabular, P6 anchor.
PHASE = {
    "forda": "p2",
    "elecdev": "p2",
    "pendigits": "p2",
    "audiomnist": "p3",
    "sc35": "p4",
    "adult": "p5",
    "helena": "p5",
    "jannis": "p5",
    "cifar100": "p6",
}
MEDIATOR_COLS = ("rank_slope_e1", "rankme_final", "rankme_c_final", "realized_unstable_count")
P1 = "p2-forda-b1-jepa-s1"  # an Arm P grid final, seed 1: primary only, no hfix
P0 = "p2-forda-b1-jepa-s0"  # the seed-0 grid final: attentive + hfix
N_VAL, N_TEST, N_MED = 3241, 1320, 2048

# 05 §6.2, columns 1-31 with 13b `checkpoint` after `layer` (32 in all), copied from the table.
COLUMNS_05 = (
    "row_id",
    "timestamp_utc",
    "phase",
    "run_id",
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "arm",
    "train_seed",
    "endpoint",
    "probe_seed",
    "layer",
    "checkpoint",
    "metric",
    "value",
    "n_test",
    "epochs_trained",
    "stopped_by",
    "train_gpu_h",
    "peak_vram_gib",
    "throttle_pct",
    "median_sm_clock_mhz",
    "rank_slope_e1",
    "rankme_final",
    "rankme_c_final",
    "realized_unstable_count",
    "config_hash",
    "code_commit",
    "env_fingerprint",
    "status",
    "note",
)
KEY_05 = ("run_id", "endpoint", "probe_seed", "layer", "checkpoint")  # 05:1093, before C1


def make_row(run_id, endpoint, probe_seed, checkpoint, metric, probe_lr, value, n_test, **over):
    """One complete, valid row of ``run_id``'s slot; ``over`` replaces cells before ``row_id``."""
    run = plan.parse_run_id(run_id)
    row = {
        "timestamp_utc": TS1,
        "phase": run.phase,
        "run_id": run_id,
        "cell_id": run.cell_id,
        "domain": DOMAIN[run.dataset],
        "dataset": run.dataset,
        "backbone": run.backbone,
        "arm": run.arm,
        "train_seed": str(run.seed),
        "endpoint": endpoint,
        "probe_seed": str(probe_seed),
        "layer": LAYER,
        "checkpoint": checkpoint,
        "metric": metric,
        "value": value,
        "n_test": str(n_test),
        "epochs_trained": "87",
        "stopped_by": "plateau",
        "train_gpu_h": repr(0.4321),
        "peak_vram_gib": repr(1.23),
        "throttle_pct": repr(0.0),
        "median_sm_clock_mhz": "1740",
        "rank_slope_e1": repr(0.0125),
        "rankme_final": repr(55.5),
        "rankme_c_final": repr(50.25),
        "realized_unstable_count": "3",
        "config_hash": "0123456789ab",
        "code_commit": "abcdef0",
        "env_fingerprint": "ba9876543210",
        "status": "ok",
        "note": "",
        "probe_lr": probe_lr,
    }
    if run.arm != "jepa":
        row.update(dict.fromkeys(MEDIATOR_COLS, ""))
    if run.arm == "rand":
        row.update(stopped_by="", epochs_trained="0", train_gpu_h=repr(0.0))
    row.update(over)
    row["row_id"] = rio.row_id(row)
    return {c: row[c] for c in rio.COLUMNS}


def probe_rows(run_id, val, test, *, endpoint="linear", checkpoint="primary", **over):
    """The 12 rows of one probe fit set: 9 val (``n_test`` = n_val) + 3 test at select_lr."""
    chosen = repr(select_lr(val))
    rows = [
        make_row(
            run_id,
            endpoint,
            s,
            checkpoint,
            "val_top1_acc",
            repr(lr),
            repr(val[lr][s] / N_VAL),
            N_VAL,
            **over,
        )
        for lr in PROBE_LRS
        for s in PROBE_SEEDS
    ]
    rows += [
        make_row(
            run_id,
            endpoint,
            s,
            checkpoint,
            "top1_acc",
            chosen,
            repr(test[s] / N_TEST),
            N_TEST,
            **over,
        )
        for s in PROBE_SEEDS
    ]
    return rows


def knn_rows(run_id, checkpoint="primary", **over):
    return [
        make_row(
            run_id, f"knn{k}", -1, checkpoint, "top1_acc", "", repr(c / N_TEST), N_TEST, **over
        )
        for k, c in ((10, 901), (20, 911), (200, 873))
    ]


def retrieval_rows(run_id, **over):
    return [
        make_row(run_id, "retrieval", -1, "primary", "mrr", "", repr(0.4375), N_MED, **over),
        make_row(run_id, "retrieval", -1, "primary", "top1_acc", "", repr(0.25), N_MED, **over),
    ]


def diverged_hfix_rows(run_id):
    """R15's 6 rows: linear test rows for probe seeds 0-2 and the 3 kNN rows, all empty."""
    over = {"stopped_by": "diverged", "note": "hfix_diverged"}
    return [
        make_row(run_id, "linear", s, "hfix", "top1_acc", "", "", N_TEST, **over)
        for s in PROBE_SEEDS
    ] + [
        make_row(run_id, f"knn{k}", -1, "hfix", "top1_acc", "", "", N_TEST, **over)
        for k in (10, 20, 200)
    ]


VAL_A = {3e-4: (2101, 2099, 2110), 1e-3: (2161, 2170, 2158), 3e-3: (2150, 2149, 2160)}  # 1e-3
VAL_B = {3e-4: (2101, 2099, 2110), 1e-3: (2161, 2170, 2158), 3e-3: (2190, 2191, 2188)}  # 3e-3
TEST = (880, 884, 879)


def primary_set(run_id=P1, val=VAL_A, **over):
    """12 linear + 3 kNN rows: one probed checkpoint, the batch G11 says commits together."""
    return probe_rows(run_id, val, TEST, **over) + knn_rows(run_id, **over)


def key(row):
    return tuple(row[k] for k in rio.DEDUPE_KEY)


def run_dir_of(tmp_path, run_id):
    d = tmp_path / "runs" / run_id
    d.mkdir(parents=True)
    return d


def results_of(tmp_path):
    out = tmp_path / "results" / "results.csv"
    out.parent.mkdir(exist_ok=True)
    return out


def grid_runs(drop=()):
    """The full pre-G3 grid as (run_id, kind, hfix): 24 primary cells with P s0-2 (s0 hfix),
    S s0-4 and R s0-2, plus the 2 anchor cells with P s0-2 only (05 §5; rulings X2)."""
    runs = []
    for cell in plan.GRID_CELLS_PRE_G3:
        ds, bb = cell.split("__")
        if ds in drop:
            continue
        ph = PHASE[ds]
        p_kind = "anchor" if cell in plan.GRID_ANCHORS else "final"
        runs += [(f"{ph}-{ds}-{bb}-jepa-s{k}", p_kind, k == 0) for k in range(3)]
        if p_kind == "final":
            runs += [(f"{ph}-{ds}-{bb}-sup-s{k}", "final", False) for k in range(5)]
            runs += [(f"{ph}-{ds}-{bb}-rand-s{k}", "rand", False) for k in range(3)]
    return runs


def all_expected(runs):
    sets = [rio.expected_rows(r, kind=kind, hfix=hfix) for r, kind, hfix in runs]
    union = frozenset().union(*sets)
    assert sum(map(len, sets)) == len(union)  # no key is expected from two runs
    return union


# --------------------------------------------------------------------------- schema


def test_columns_and_key():
    assert len(rio.COLUMNS) == 33
    assert rio.COLUMNS[:32] == COLUMNS_05
    assert rio.COLUMNS[-1] == "probe_lr"
    assert rio.DEDUPE_KEY == (
        "run_id",
        "endpoint",
        "probe_seed",
        "layer",
        "checkpoint",
        "metric",
        "probe_lr",
    )
    assert set(rio.DEDUPE_KEY) <= set(rio.COLUMNS)
    assert rio.ENDPOINTS == ("linear", "knn10", "knn20", "knn200", "attentive", "retrieval")
    assert rio.METRICS == ("top1_acc", "val_top1_acc", "mrr")  # X5: balanced_acc dropped
    assert rio.STATUSES == ("ok", "flagged_degenerate", "excluded_prereg")
    assert rio.STOPPED_BY == (
        "plateau",
        "epoch_cap",
        "compute_cap",
        "hard_ceiling",
        "diverged",
        "max_steps",
        "manual",
        "",
    )
    assert rio.NOTES == ("", "nonfinite_features", "hfix_diverged", "retrieval_flag")
    assert rio.ANY_LR == "*"
    assert rio.RESULTS_CSV == plan.REPO_ROOT / "results" / "results.csv"
    assert rio.STAGED == "rows.csv"
    row = primary_set()[0]
    want = hashlib.sha1("\x1f".join(key(row)).encode()).hexdigest()[:12]
    assert rio.row_id(row) == row["row_id"] == want


# --------------------------------------------------------------------------- expected rows


def test_expected_rows_totals():
    """Digest B T15 over the full grid run list (pinned values quoted, not re-derived)."""
    assert len(plan.GRID_CELLS_PRE_G3) == 26
    expected = all_expected(grid_runs())
    assert len(expected) == 4884

    per_cell = Counter(plan.parse_run_id(k[0]).cell_id for k in expected)
    assert len(per_cell) == 26
    for cell, n in per_cell.items():
        assert n == (66 if cell in plan.GRID_ANCHORS else 198), cell

    assert sum(k[5] != "val_top1_acc" for k in expected) == 2004  # test rows only
    assert sum(k[1] != "attentive" for k in expected) == 4596  # R9: B's "gate" count
    assert Counter(k[1] for k in expected) == {
        "linear": 3552,
        "knn10": 296,
        "knn20": 296,
        "knn200": 296,
        "retrieval": 156,
        "attentive": 288,
    }
    assert len({(k[0], k[4]) for k in expected}) == 296  # probed checkpoints
    assert sum(k[1] == "linear" and k[5] == "top1_acc" for k in expected) == 888
    # A test row's chosen LR is unknown in advance: its slot carries ANY_LR (R9).
    assert {k[6] for k in expected if k[5] == "top1_acc" and k[1] in ("linear", "attentive")} == {
        rio.ANY_LR
    }
    assert len(all_expected(grid_runs(drop=("jannis",)))) == 4290


def test_expected_rows_per_kind():
    """Sweep, P1 and smoke runs expect nothing; a kind / arm / hfix mismatch is refused."""
    for run_id, kind in [
        ("p2-forda-b1-jepa-s0-lrA", "sweep"),
        ("p1-forda-b1-jepa-s0", "timing"),
        ("p1-forda-b1-sup-s0", "s_pilot"),
        ("p1-forda-b1-sup-s0-shape", "shape"),
        ("p1-cifar100-b1-jepa-s0-mulo", "smoke"),
    ]:
        assert rio.expected_rows(run_id, kind=kind, hfix=False) == frozenset()
    rand = rio.expected_rows("p2-forda-b1-rand-s2", kind="rand", hfix=False)
    assert len(rand) == 15 and {k[4] for k in rand} == {"primary"}
    anchor0 = rio.expected_rows("p6-cifar100-b3-jepa-s0", kind="anchor", hfix=True)
    assert len(anchor0) == 32 and not any(k[1] == "attentive" for k in anchor0)
    bad = [
        ("p2-forda-b1-jepa-s0", "final", False),  # P seed 0 always has the hfix checkpoint
        ("p2-forda-b1-jepa-s1", "final", True),  # hfix is seed 0 only
        ("p2-forda-b1-sup-s0", "final", True),  # and Arm P only
        ("p2-forda-b1-rand-s0", "final", False),  # rand runs are kind rand
        ("p2-forda-b1-jepa-s1", "rand", False),
        ("p6-cifar100-b1-sup-s1", "anchor", False),  # anchors are Arm P only
        ("p2-forda-b1-jepa-s1", "anchor", False),  # not an anchor cell
        ("p6-cifar100-b1-jepa-s1", "final", False),  # an anchor cell's runs are kind anchor
        ("p2-forda-b1-jepa-s1", "bogus", False),
        ("p2-forda-b1-jepa-s0-lrA", "sweep", True),
    ]
    for run_id, kind, hfix in bad:
        with pytest.raises(ValueError):
            rio.expected_rows(run_id, kind=kind, hfix=hfix)
    with pytest.raises(ValueError, match="hfix_diverged"):
        rio.expected_rows(P1, kind="final", hfix=False, hfix_diverged=True)


def test_rd_c2_hfix_diverged_slots(tmp_path):
    """RD-C2 (C G-2 (a)) and R15: a diverged seed 0 with no ``hfix.pt`` expects exactly 6 hfix
    slots, linear test seeds 0-2 and the 3 kNN, all with ``probe_lr=""`` and no val slot."""
    normal = rio.expected_rows(P0, kind="final", hfix=True)
    diverged = rio.expected_rows(P0, kind="final", hfix=True, hfix_diverged=True)
    hfix = {k for k in diverged if k[4] == "hfix"}
    assert len(hfix) == 6
    assert {k[6] for k in hfix} == {""}
    assert {k[5] for k in hfix} == {"top1_acc"}
    assert sorted((k[1], k[2]) for k in hfix) == [
        ("knn10", "-1"),
        ("knn20", "-1"),
        ("knn200", "-1"),
        ("linear", "0"),
        ("linear", "1"),
        ("linear", "2"),
    ]
    # The primary is untouched: the frozen best weights are still e*'s (C G-2).
    assert {k for k in diverged if k[4] == "primary"} == {k for k in normal if k[4] == "primary"}
    assert len(normal) == 44 and len(diverged) == 35

    # R15's rows themselves validate, stage, commit and complete the expected set.
    rows = (
        probe_rows(P0, VAL_A, TEST)
        + knn_rows(P0)
        + retrieval_rows(P0)
        + probe_rows(P0, VAL_A, TEST, endpoint="attentive")
        + diverged_hfix_rows(P0)
    )
    out = results_of(tmp_path)
    rio.stage_rows(run_dir_of(tmp_path, P0), rows)
    assert rio.commit_staged(tmp_path / "runs" / P0, out) == 35
    assert rio.missing_rows(rio.read_results(out), diverged) == frozenset()
    # Read without hfix_diverged, the 9 val + 3 test hfix slots stay missing for ever (the kNN
    # keys coincide), which is why the queue must pass it.
    assert len(rio.missing_rows(rio.read_results(out), normal)) == 12


def test_missing_rows_any_lr():
    rows = primary_set() + retrieval_rows(P1)
    expected = rio.expected_rows(P1, kind="final", hfix=False)
    assert len(expected) == 17
    assert rio.missing_rows(rows, expected) == frozenset()

    seed2 = (P1, "linear", "2", LAYER, "primary", "top1_acc", rio.ANY_LR)
    no_seed2 = [
        r
        for r in rows
        if not (r["metric"] == "top1_acc" and r["probe_seed"] == "2" and r["endpoint"] == "linear")
    ]
    assert rio.missing_rows(no_seed2, expected) == {seed2}
    no_val = [r for r in rows if r["row_id"] != rows[0]["row_id"]]
    assert rio.missing_rows(no_val, expected) == {key(rows[0])}

    # "*" matches exactly one row: a second chosen LR for one probe seed is two answers.
    other_lr = make_row(P1, "linear", 0, "primary", "top1_acc", repr(3e-3), repr(0.5), N_TEST)
    with pytest.raises(ValueError, match="probe_lr"):
        rio.missing_rows([*rows, other_lr], expected)


# --------------------------------------------------------------------------- appends


def test_mrr_and_top1_both_append(tmp_path):
    """A T12 / B C1: with ``metric`` in the key both retrieval rows append; under 05's 5-tuple
    key the second one collides, which is why the key changed."""
    rows = retrieval_rows(P1)
    out = results_of(tmp_path)
    rio.stage_rows(run_dir_of(tmp_path, P1), rows)
    assert rio.commit_staged(tmp_path / "runs" / P1, out) == 2
    assert {r["metric"] for r in rio.read_results(out)} == {"mrr", "top1_acc"}

    old = LockedCsv(tmp_path / "old.csv", rio.COLUMNS, KEY_05)
    with pytest.raises(DuplicateKeyError):
        old.append(rows)


def test_reeval_idempotent_and_lr_collision(tmp_path):
    """Review Focus 5. Identical rows re-committed with a new timestamp append 0. A
    re-evaluation that chose a different LR collides on the LR-independent ``val_top1_acc`` keys
    and raises, leaving ``results.csv`` byte-unchanged (its new test keys never get in)."""
    run_dir, out = run_dir_of(tmp_path, P1), results_of(tmp_path)
    first = primary_set()
    rio.stage_rows(run_dir, first)
    assert rio.commit_staged(run_dir, out) == 15
    before = out.read_bytes()

    assert rio.commit_staged(run_dir, out) == 0  # the queue re-runs COMMIT_STAGED after a crash
    again = primary_set(timestamp_utc=TS2)  # RE_EVAL ran again: same numbers, a new time
    assert [r["row_id"] for r in again] == [r["row_id"] for r in first]
    rio.stage_rows(run_dir, again)
    assert rio.commit_staged(run_dir, out) == 0
    assert out.read_bytes() == before

    second = primary_set(val=VAL_B, timestamp_utc=TS2)  # select_lr now picks 3e-3, not 1e-3
    assert select_lr(VAL_A) == 1e-3 and select_lr(VAL_B) == 3e-3
    new_test_keys = {key(r) for r in second if r["metric"] == "top1_acc"} - {key(r) for r in first}
    assert len(new_test_keys) == 3  # alone, these three would have appended
    rio.stage_rows(run_dir, second)
    with pytest.raises(DuplicateKeyError):
        rio.commit_staged(run_dir, out)
    assert out.read_bytes() == before


def test_stage_rows_checks_the_batch(tmp_path):
    run_dir, out = run_dir_of(tmp_path, P1), results_of(tmp_path)
    rows = primary_set()
    with pytest.raises(ValueError, match="no rows"):
        rio.stage_rows(run_dir, [])
    with pytest.raises(ValueError, match="run_id"):
        rio.stage_rows(run_dir, knn_rows("p2-forda-b1-jepa-s2"))
    with pytest.raises(ValueError, match="twice"):
        rio.stage_rows(run_dir, [*rows, rows[0]])
    with pytest.raises(ValueError, match="metric"):
        rio.stage_rows(run_dir, [*rows[:-1], {**rows[-1], "metric": "balanced_acc"}])
    assert not (run_dir / rio.STAGED).exists()

    path = rio.stage_rows(run_dir, rows)
    assert path == run_dir / rio.STAGED
    # A staged file edited by hand is re-validated at commit, before the lock is taken.
    path.write_text(path.read_text().replace("enc_final_meanpool", "enc_mid", 1))
    with pytest.raises(ValueError, match="layer"):
        rio.commit_staged(run_dir, out)
    assert not out.exists()


# --------------------------------------------------------------------------- validate_row


def _mutated(row, **cells):
    row = {**row, **cells}
    row["row_id"] = rio.row_id(row)
    return row


LIN_VAL = primary_set()[0]
LIN_TEST = primary_set()[9]
KNN = knn_rows(P1)[0]
RAND = knn_rows("p2-forda-b1-rand-s0")[0]
SUP = knn_rows("p2-forda-b1-sup-s3")[0]
RETR = retrieval_rows(P1)[0]

REJECTS = [
    # the brief's four
    ("balanced_acc", LIN_TEST, {"metric": "balanced_acc"}, "metric"),
    ("cell mismatch", LIN_TEST, {"cell_id": "forda__b2"}, "cell_id"),
    ("rand with stopped_by", RAND, {"stopped_by": "plateau"}, "stopped_by"),
    ("linear without LR", LIN_TEST, {"probe_lr": ""}, "probe_lr"),
    # identity and enums
    ("bad run id", KNN, {"run_id": "p2-forda-b1-jepa-s9"}, "run_id"),
    ("dataset mismatch", KNN, {"dataset": "elecdev"}, "dataset"),
    ("seed mismatch", KNN, {"train_seed": "2"}, "train_seed"),
    ("bad domain", KNN, {"domain": "image"}, "domain"),
    ("bad layer", KNN, {"layer": "enc_mid"}, "layer"),
    ("bad checkpoint", KNN, {"checkpoint": "best"}, "checkpoint"),
    ("bad status", KNN, {"status": "maybe"}, "status"),
    ("bad note", KNN, {"note": "looked odd"}, "note"),
    ("stale row_id", {**KNN, "row_id": "000000000000"}, {}, "row_id"),
    ("timestamp", KNN, {"timestamp_utc": "2026-11-19 01:02:03"}, "timestamp_utc"),
    # slot structure
    ("knn with a probe seed", KNN, {"probe_seed": "0"}, "probe_seed"),
    ("linear seed -1", LIN_TEST, {"probe_seed": "-1"}, "probe_seed"),
    ("knn with an LR", KNN, {"probe_lr": "0.001"}, "probe_lr"),
    ("LR off the grid", LIN_VAL, {"probe_lr": "0.01"}, "probe_lr"),
    ("ANY_LR in a row", LIN_TEST, {"probe_lr": "*"}, "probe_lr"),
    ("val on knn", KNN, {"metric": "val_top1_acc"}, "metric"),
    ("mrr on linear", LIN_TEST, {"metric": "mrr"}, "metric"),
    ("retrieval on sup", knn_rows("p2-forda-b1-sup-s0")[0], {"endpoint": "retrieval"}, "arm"),
    ("retrieval on hfix", retrieval_rows(P0)[0], {"checkpoint": "hfix"}, "checkpoint"),
    ("hfix on seed 1", KNN, {"checkpoint": "hfix"}, "hfix"),
    (
        "attentive on an anchor",
        primary_set("p6-cifar100-b1-jepa-s0")[0],
        {"endpoint": "attentive"},
        "attentive",
    ),
    # values
    ("empty value", LIN_TEST, {"value": ""}, "value"),
    ("non-repr value", KNN, {"value": "0.50"}, "value"),
    ("value above 1", KNN, {"value": "1.5"}, "value"),
    ("nan value", KNN, {"value": "nan"}, "value"),
    ("nonfinite empty off retrieval", KNN, {"value": "", "note": "nonfinite_features"}, "value"),
    (
        "hfix_diverged on primary",
        KNN,
        {"value": "", "note": "hfix_diverged", "stopped_by": "diverged"},
        "hfix_diverged",
    ),
    ("hfix_diverged with a value", diverged_hfix_rows(P0)[0], {"value": "0.5"}, "hfix_diverged"),
    ("diverged hfix, no note", knn_rows(P0, "hfix")[0], {"stopped_by": "diverged"}, "hfix_div"),
    ("n_test zero", KNN, {"n_test": "0"}, "n_test"),
    ("epochs blank", KNN, {"epochs_trained": ""}, "epochs_trained"),
    ("float as int", KNN, {"train_gpu_h": "1"}, "train_gpu_h"),
    ("throttle above 100", KNN, {"throttle_pct": "100.5"}, "throttle_pct"),
    ("sup with a mediator", SUP, {"rankme_final": "40.0"}, "rankme_final"),
    ("rand trained", RAND, {"epochs_trained": "3"}, "epochs_trained"),
    ("blank stopped_by on P", KNN, {"stopped_by": ""}, "stopped_by"),
    ("config_hash length", KNN, {"config_hash": "0123456789abcdef"}, "config_hash"),
    ("code_commit", KNN, {"code_commit": "HEAD"}, "code_commit"),
]


@pytest.mark.parametrize(("why", "row", "cells", "match"), REJECTS, ids=[r[0] for r in REJECTS])
def test_validate_row_rejects(why, row, cells, match):
    bad = _mutated(row, **cells) if cells else row
    with pytest.raises(ValueError, match=match):
        rio.validate_row(bad)


def test_validate_row_accepts():
    for row in [*primary_set(), *retrieval_rows(P1), RAND, SUP, *diverged_hfix_rows(P0)]:
        rio.validate_row(row)
    rio.validate_row(_mutated(SUP, stopped_by="hard_ceiling"))  # X4: verbatim, not epoch_cap
    rio.validate_row(_mutated(RETR, value="", note="nonfinite_features"))  # G-A8
    rio.validate_row(_mutated(KNN, peak_vram_gib="", throttle_pct="", median_sm_clock_mhz=""))
    with pytest.raises(ValueError, match="columns"):
        rio.validate_row({k: v for k, v in KNN.items() if k != "probe_lr"})
    with pytest.raises(ValueError, match="str"):
        rio.validate_row({**KNN, "n_test": N_TEST})


# --------------------------------------------------------------------------- reading back


def test_read_results_keeps_every_status(tmp_path):
    """B G12: the analysis never filters on status, so the reader returns every row."""
    out, run_dir = results_of(tmp_path), run_dir_of(tmp_path, P1)
    flagged = retrieval_rows(P1, status="flagged_degenerate", note="retrieval_flag")
    excluded = knn_rows(P1, status="excluded_prereg")
    for rows in (flagged, excluded):
        rio.stage_rows(run_dir, rows)
        rio.commit_staged(run_dir, out)
    rio.stage_rows(run_dir_of(tmp_path, P0), knn_rows(P0))
    rio.commit_staged(tmp_path / "runs" / P0, out)
    got = rio.read_results(out)
    assert len(got) == 8
    assert Counter(r["status"] for r in got) == {
        "ok": 3,
        "flagged_degenerate": 2,
        "excluded_prereg": 3,
    }
    assert rio.read_results(tmp_path / "results" / "absent.csv") == []


def test_value_repr_round_trip(tmp_path):
    """Floats are written with repr and parsed with float(): bit-exact both ways."""
    val = {3e-4: (2161, 1, 3240), 1e-3: (1000, 1001, 999), 3e-3: (3241, 0, 7)}
    rows = probe_rows(P1, val, (1, 1319, 660))
    out = results_of(tmp_path)
    rio.stage_rows(run_dir_of(tmp_path, P1), rows)
    rio.commit_staged(tmp_path / "runs" / P1, out)
    back = {key(r): r for r in rio.read_results(out)}
    for row in rows:
        got = back[key(row)]
        assert got == row
        assert repr(float(got["value"])) == got["value"]
    assert float(back[key(rows[0])]["value"]) == 2161 / N_VAL  # 0.6667386609071274...
    assert float(back[key(rows[-1])]["value"]) == 660 / N_TEST


def test_read_results_hfix_diverged_exempt(tmp_path):
    """The chosen-LR check skips R15's rows: they have no val rows and ``probe_lr=""``."""
    rows = primary_set(P0) + retrieval_rows(P0) + diverged_hfix_rows(P0)
    out = results_of(tmp_path)
    rio.stage_rows(run_dir_of(tmp_path, P0), rows)
    assert rio.commit_staged(tmp_path / "runs" / P0, out) == 23
    assert len(rio.read_results(out)) == 23


def _raw(tmp_path, rows):
    """Write rows past ``results_io`` (as a hand edit would), to exercise the read checks."""
    out = tmp_path / "raw" / "results.csv"
    out.parent.mkdir(parents=True)
    LockedCsv(out, rio.COLUMNS, rio.DEDUPE_KEY).append(rows)
    return out


def test_read_results_checks_chosen_lr(tmp_path):
    """B G11's read-time checks: the test rows' LR is select_lr of the val rows, and a
    (run, endpoint, seed, layer, checkpoint) has one ``top1_acc`` answer."""
    rows = primary_set()
    wrong = [
        _mutated(r, probe_lr=repr(3e-4))
        if r["metric"] == "top1_acc" and r["endpoint"] == "linear"
        else r
        for r in rows
    ]
    with pytest.raises(ValueError, match="select_lr"):
        rio.read_results(_raw(tmp_path / "a", wrong))
    second = make_row(P1, "linear", 1, "primary", "top1_acc", repr(3e-4), repr(0.5), N_TEST)
    with pytest.raises(ValueError, match="top1_acc"):
        rio.read_results(_raw(tmp_path / "b", [*rows, second]))
    orphan = [r for r in rows if r["metric"] != "val_top1_acc"]
    with pytest.raises(ValueError, match="val"):
        rio.read_results(_raw(tmp_path / "c", orphan))
    not_counts = [_mutated(rows[0], value=repr(0.5))] + rows[1:]  # 0.5 * 3241 is not a count
    with pytest.raises(ValueError, match="count"):
        rio.read_results(_raw(tmp_path / "d", not_counts))


# --------------------------------------------------------------------------- hfix predicate


def test_hfix_diverged_predicate():
    """I2 / RD-C2: an hfix config whose summary has ``hfix_path`` None diverged (before or after
    e_p). Configs are typed first, then replaced (a P1-kind dict with hfix fails ``_check``)."""
    cfg = read_run_config(REPO / "configs" / "runs" / "p1-adult-b1-jepa-s0.yaml")
    assert cfg.horizon.hfix is False
    cfg_h = dataclasses.replace(cfg, horizon=dataclasses.replace(cfg.horizon, hfix=True))
    assert rio.hfix_diverged(cfg_h, {"hfix_path": None}) is True
    assert rio.hfix_diverged(cfg_h, {"hfix_path": "hfix.pt"}) is False
    assert rio.hfix_diverged(cfg, {"hfix_path": None}) is False
    assert rio.hfix_diverged(cfg, {}) is False  # a non-hfix run never reads the field
    with pytest.raises(KeyError):
        rio.hfix_diverged(cfg_h, {})
    with pytest.raises(ValueError, match="hfix_path"):
        rio.hfix_diverged(cfg_h, {"hfix_path": "ckpt/last.pt"})


# --------------------------------------------------------------------------- import weight


def test_commit_keeps_torch_out(tmp_path):
    """The queue process calls ``commit_staged``; it must never load torch (or numpy)."""
    rio.stage_rows(run_dir_of(tmp_path, P1), primary_set())
    out = results_of(tmp_path)
    code = (
        "import sys\nfrom pathlib import Path\n"
        "from jepa_mu.analysis import results_io\n"
        "n = results_io.commit_staged(Path(sys.argv[1]), Path(sys.argv[2]))\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy'))\n"
        "print(n, bad)\n"
        "sys.exit(0 if n == 15 and not bad else 1)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code, str(tmp_path / "runs" / P1), str(out)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        cwd=tmp_path,
    )
    assert r.returncode == 0, (r.stdout, r.stderr)
    assert len(rio.read_results(out)) == 15
