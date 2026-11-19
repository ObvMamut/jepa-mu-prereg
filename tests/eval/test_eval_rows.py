"""``eval.rows``: one checkpoint's endpoint measurements as ``results.csv`` rows (plan Task 17).

Spec: digest A G-A3 (RD-A3), G-A8 (RD-A8, the row side), G-A16, T12; digest B G11-G13; digest C
G-2 (RD-C2) and G-7; rulings X4, X5; plan R2, R5, R15; the controller's parked findings for
Task 17 (non-finite rows at the tie-break LR, ``format_cell`` exactly, thermal context on CUDA
rows, launch provenance, and the audit-only non-finite ruling).

``analysis.results_io`` is the one judge of a row: every batch built here goes through
``stage_rows``, which runs ``validate_row`` on each row and the batch rules (val groups, exact
counts, the chosen LR, per-checkpoint constancy of the facts, the flag and the note) on the
whole. ``expected_rows`` is the one statement of which rows a run has, so every case is checked
against it with no row missing and none extra.
"""

import dataclasses
import math
import subprocess
import sys
from pathlib import Path

import pytest

from jepa_mu.analysis import results_io as rio
from jepa_mu.eval import rows as er
from jepa_mu.eval.linear_probe import ProbeResult
from jepa_mu.eval.lr_select import select_lr
from jepa_mu.eval.protocol import KNN_KS, PROBE_LRS, PROBE_SEEDS
from jepa_mu.eval.retrieval_audit import AuditResult
from jepa_mu.runner.plan import parse_run_id, seed_cell_int
from jepa_mu.runner.resolve import from_dict, resolve_dict

N_VAL, N_TEST, N_MED = 3241, 1320, 2048
NO_CELLS = Path("/nonexistent-p3-task17/cells.csv")  # the pre-G3 positions, whatever the repo has
LAUNCH = {  # the run's launch provenance (meta.json / ledger), never the eval-time HEAD
    "config_hash": "0123456789ab",
    "code_commit": "abcdef0",
    "env_fingerprint": "ba9876543210",
}
MEDIATORS = {
    "rank_slope_e1": repr(0.0125),
    "rankme_final": repr(55.5),
    "rankme_c_final": repr(50.25),
    "realized_unstable_count": "3",
}
NO_MEDIATORS = dict.fromkeys(MEDIATORS, "")
THERMAL = {"throttle_pct": 2.5, "median_sm_clock_mhz": 1740}


# --------------------------------------------------------------------------- builders


def cfg_of(
    run_id: str,
    kind: str,
    *,
    schedule: int,
    max_epochs: int,
    plateau: bool,
    hfix: bool,
    lr: float | None = None,
    amendment: int = 1,
):
    """A grid run's config, as the G3 generator writes it, typed by ``from_dict``."""
    rid = parse_run_id(run_id)
    run = {
        "run_id": run_id,
        "phase": rid.phase,
        "kind": kind,
        "dataset": rid.dataset,
        "pool_slug": rid.dataset,
        "mu_cell": rid.cell_id,
        "backbone": rid.backbone,
        "arm": rid.arm,
        "seed": rid.seed,
        "suffix": rid.suffix,
        "cell_int": seed_cell_int(rid, cells_csv=NO_CELLS),
        "pred_init_gain": 1.0,
        "amendment": amendment,
    }
    horizon = {
        "schedule_epochs": schedule,
        "max_epochs": max_epochs,
        "max_steps": None,
        "plateau_stop": plateau,
        "hfix": hfix,
    }
    fields = {"run": run, "lr": lr, "compute_cap_gpu_s": None, "horizon": horizon}
    return from_dict(resolve_dict(fields), cells_csv=NO_CELLS)


CFG = {
    "p_s0": lambda: cfg_of(
        "p2-forda-b1-jepa-s0", "final", schedule=300, max_epochs=300, plateau=True, hfix=True
    ),
    "p_s0_ladder3": lambda: cfg_of(  # ladder item 3: seed 0 without hfix, amendment >= 2
        "p2-forda-b1-jepa-s0",
        "final",
        schedule=300,
        max_epochs=300,
        plateau=True,
        hfix=False,
        amendment=2,
    ),
    "p_s1": lambda: cfg_of(
        "p2-forda-b1-jepa-s1", "final", schedule=300, max_epochs=300, plateau=True, hfix=False
    ),
    "s": lambda: cfg_of(
        "p2-forda-b1-sup-s0", "final", schedule=300, max_epochs=900, plateau=True, hfix=False
    ),
    "rand": lambda: cfg_of(
        "p2-forda-b1-rand-s0", "rand", schedule=300, max_epochs=0, plateau=False, hfix=False
    ),
    "anchor_s0": lambda: cfg_of(
        "p6-cifar100-b1-jepa-s0",
        "anchor",
        schedule=200,
        max_epochs=200,
        plateau=True,
        hfix=True,
        lr=1e-3,
    ),
    "anchor_s1": lambda: cfg_of(
        "p6-cifar100-b1-jepa-s1",
        "anchor",
        schedule=200,
        max_epochs=200,
        plateau=True,
        hfix=False,
        lr=1e-3,
    ),
    "p_sweep": lambda: cfg_of(
        "p2-forda-b1-jepa-s0-lrB",
        "sweep",
        schedule=300,
        max_epochs=75,
        plateau=False,
        hfix=False,
        lr=1e-3,
    ),
}


def summary(
    *,
    stopped_by="plateau",
    primary_stopped_by="plateau",
    epochs=87,
    gpu_s=1555.25,
    hfix_path=None,
    device="cpu",
    peak=None,
    thermal=None,
    **over,
):
    """A ``train_summary.json`` (Task 12's ``RunOutcome`` fields) plus the launch provenance.

    The defaults are a run whose primary is its own stop (seeds 1-2, Arm S): Task 12 then sets
    ``primary_gpu_s = gpu_s`` and, at a plateau, ``plateau_epoch = epochs_trained``. A seed-0
    continuation overrides both with its e_p values."""
    s = {
        "stopped_by": stopped_by,
        "epochs_trained": epochs,
        "gpu_s": gpu_s,
        "peak_vram_bytes": peak,
        "primary_stopped_by": primary_stopped_by,
        "primary_gpu_s": gpu_s,
        "plateau_epoch": epochs if primary_stopped_by == "plateau" else None,
        "hfix_path": hfix_path,
        "device": device,
        "thermal": thermal,
        **LAUNCH,
    }
    s.update(over)
    return s


def seed0_summary(*, e_p=87, primary_gpu_s=1555.25, cap=300, gpu_s=5400.0, **over):
    """Seed 0 continued past its plateau decision e_p to the cap (H_fix): the run ended at the
    cap, its primary at e_p (C G-7; ``primary_gpu_s`` is ``gpu_s_cum`` of log row e_p)."""
    kw = {
        "stopped_by": "epoch_cap",
        "primary_stopped_by": "plateau",
        "epochs": cap,
        "gpu_s": gpu_s,
        "plateau_epoch": e_p,
        "primary_gpu_s": primary_gpu_s,
        "hfix_path": "hfix.pt",
    }
    return summary(**{**kw, **over})


SUMMARY = {
    "p_s0": lambda: seed0_summary(),
    "p_s0_ladder3": lambda: summary(),
    "p_s1": lambda: summary(),
    "s": lambda: summary(stopped_by="hard_ceiling", primary_stopped_by="hard_ceiling", epochs=900),
    # Task 21's eval-only child: stopped_by None, 0 epochs, gpu_s 0.0, the 4 C G-7 fields None
    "rand": lambda: summary(
        stopped_by=None,
        primary_stopped_by=None,
        epochs=0,
        gpu_s=0.0,
        primary_gpu_s=None,
        plateau_epoch=None,
    ),
    "anchor_s0": lambda: seed0_summary(e_p=61, primary_gpu_s=2000.5, cap=200, gpu_s=6000.0),
}


def probe(val, test, *, n_val=N_VAL, n_test=N_TEST):
    """A ``ProbeResult`` as ``run_protocol`` returns it: the chosen LR is ``select_lr``'s."""
    return ProbeResult(select_lr(val), val, n_val, tuple(test), n_test)


LINEAR = probe(
    {3e-4: (2000, 2010, 1990), 1e-3: (2100, 2105, 2090), 3e-3: (2050, 2060, 2040)},
    (900, 905, 899),
)  # chosen 1e-3
ATTENTIVE = probe(
    {3e-4: (2200, 2210, 2190), 1e-3: (2150, 2160, 2140), 3e-3: (2100, 2110, 2090)},
    (950, 949, 951),
)  # chosen 3e-4
KNN = {10: 901, 20: 911, 200: 873}


def audit(*, flagged=False, mrr=0.4375, top1=0.25):
    """The audit mapping Task 27 passes: ``dataclasses.asdict`` of Task 8's ``AuditResult``."""
    return dataclasses.asdict(
        AuditResult(
            mrr=mrr,
            top1=top1,
            null_p999=0.0062092,
            flagged=flagged,
            null_degenerate=False,
            n=N_MED,
        )
    )


def _pick(v, default):
    """``True`` -> the default result, ``False`` -> none, anything else is the result itself."""
    return default if v is True else None if v is False else v


def inputs(checkpoint="primary", *, linear=True, knn=True, attentive=False, aud=None, **over):
    kw = {
        "checkpoint": checkpoint,
        "n_val": N_VAL,
        "n_test": N_TEST,
        "linear": _pick(linear, LINEAR),
        "knn": _pick(knn, KNN),
        "attentive": _pick(attentive, ATTENTIVE),
        "audit": aud,
        "nonfinite": False,
        "majority_shares": None,
    }
    kw.update(over)
    return er.EndpointInputs(**kw)


def nonfinite_inputs(checkpoint="primary", *, val=1700, test=700, aud=None):
    """RD-A8: no probe fit; the values are the train-majority class's shares (Task 27's)."""
    shares = {"train": 0.5, "val": val / N_VAL, "test": test / N_TEST}
    return inputs(
        checkpoint,
        linear=False,
        knn=False,
        aud=aud,
        nonfinite=True,
        majority_shares=shares,
    )


def mediators_for(cfg):
    return MEDIATORS if cfg.arm.name == "jepa" else NO_MEDIATORS


def key(row):
    """A row's dedupe key, with a probed test row's chosen LR replaced by ``ANY_LR`` (R9)."""
    k = tuple(row[c] for c in rio.DEDUPE_KEY)
    probed_test = row["endpoint"] in ("linear", "attentive") and row["metric"] == "top1_acc"
    if probed_test and row["probe_lr"] != "":  # R15's hfix_diverged rows have no LR
        k = (*k[:-1], rio.ANY_LR)
    return k


def expected(cfg, s):
    return rio.expected_rows(
        cfg.run.run_id,
        kind=cfg.run.kind,
        hfix=cfg.horizon.hfix,
        hfix_diverged=rio.hfix_diverged(cfg, s),
    )


def stage(tmp_path, rows):
    """``results_io.stage_rows`` over the batch: every row valid, every batch rule kept."""
    run_dir = tmp_path / rows[0]["run_id"]
    run_dir.mkdir(exist_ok=True)
    return rio.stage_rows(run_dir, rows)


def by(rows, **want):
    return [r for r in rows if all(r[k] == v for k, v in want.items())]


# --------------------------------------------------------------------------- the row set

# (case, {checkpoint: (inputs kwargs, row count)}); counts are the module table's (B G15, T15).
CASES = [
    (
        "p_s0",
        {
            "primary": ({"attentive": True, "aud": "audit"}, 29),
            "hfix": ({}, 15),
        },
    ),
    ("p_s0_ladder3", {"primary": ({"attentive": True, "aud": "audit"}, 29)}),
    ("p_s1", {"primary": ({"aud": "audit"}, 17)}),
    ("s", {"primary": ({}, 15)}),
    ("rand", {"primary": ({}, 15)}),
    ("anchor_s0", {"primary": ({"aud": "audit"}, 17), "hfix": ({}, 15)}),
]


@pytest.mark.parametrize(("case", "checkpoints"), CASES, ids=[c for c, _ in CASES])
def test_rows_equal_expected_rows(tmp_path, case, checkpoints):
    cfg, s = CFG[case](), SUMMARY[case]()
    rows = []
    for ckpt, (kw, count) in checkpoints.items():
        if kw.get("aud") == "audit":
            kw = {**kw, "aud": audit()}
        got = er.endpoint_rows(cfg, s, inputs(ckpt, **kw), mediators_for(cfg))
        assert len(got) == count, ckpt
        assert {r["checkpoint"] for r in got} == {ckpt}
        rows += got
    want = expected(cfg, s)
    assert rio.missing_rows(rows, want) == frozenset()
    assert len(rows) == len(want) and {key(r) for r in rows} == want  # no extras
    staged = stage(tmp_path, rows)  # valid rows; the batch rules hold over the run's batch
    for r in rows:
        assert (r["status"], r["note"]) == ("ok", "")
    # The whole path: one append into results.csv, read back bit for bit; a re-commit adds 0.
    (tmp_path / "results").mkdir()
    results_csv = tmp_path / "results" / "results.csv"
    assert rio.commit_staged(staged.parent, results_csv) == len(rows)
    back = rio.read_results(results_csv)
    assert sorted(back, key=key) == sorted(rows, key=key)
    assert rio.missing_rows(back, want) == frozenset()
    assert rio.commit_staged(staged.parent, results_csv) == 0


def test_rows_carry_the_measurements(tmp_path):
    cfg, s = CFG["p_s0"](), SUMMARY["p_s0"]()
    rows = er.endpoint_rows(
        cfg, s, inputs(attentive=True, aud=audit(mrr=0.4375, top1=0.25)), MEDIATORS
    )
    for endpoint, result in (("linear", LINEAR), ("attentive", ATTENTIVE)):
        for i, ps in enumerate(PROBE_SEEDS):
            for lr in PROBE_LRS:
                slot = {"probe_lr": repr(lr), "probe_seed": str(ps)}
                (v,) = by(rows, endpoint=endpoint, metric="val_top1_acc", **slot)
                assert v["value"] == repr(result.val_correct[lr][i] / N_VAL)
                assert v["n_test"] == str(N_VAL)  # a val row's n_test holds n_val (B G11)
            (t,) = by(rows, endpoint=endpoint, metric="top1_acc", probe_seed=str(ps))
            assert t["probe_lr"] == repr(result.chosen_lr)
            assert t["value"] == repr(result.test_correct[i] / N_TEST)
            assert t["n_test"] == str(N_TEST)
    assert {r["probe_lr"] for r in by(rows, endpoint="linear", metric="top1_acc")} == {"0.001"}
    assert {r["probe_lr"] for r in by(rows, endpoint="attentive", metric="top1_acc")} == {"0.0003"}
    assert tuple(f"knn{k}" for k in KNN_KS) == rio.KNN_ENDPOINTS  # rows.py zips the two
    for k in KNN_KS:
        (r,) = by(rows, endpoint=f"knn{k}")
        assert (r["value"], r["n_test"], r["probe_seed"], r["probe_lr"]) == (
            repr(KNN[k] / N_TEST),
            str(N_TEST),
            "-1",
            "",
        )
    (mrr,) = by(rows, endpoint="retrieval", metric="mrr")
    (top1,) = by(rows, endpoint="retrieval", metric="top1_acc")
    assert (mrr["value"], top1["value"]) == ("0.4375", "0.25")
    assert mrr["n_test"] == top1["n_test"] == str(N_MED)  # retrieval's n is n_medprobe
    assert {r["domain"] for r in rows} == {"ts"}
    assert len({r["timestamp_utc"] for r in rows}) == 1
    stage(tmp_path, rows)


@pytest.mark.parametrize(
    ("case", "ckpt", "kw", "match"),
    [
        ("p_s0", "primary", {"aud": "audit"}, "attentive"),  # the seed-0 grid primary has it
        ("p_s1", "primary", {"attentive": True, "aud": "audit"}, "attentive"),
        ("p_s1", "primary", {}, "audit"),  # a missing audit is not a non-finite checkpoint
        ("s", "primary", {"aud": "audit"}, "audit"),  # only Arm P primaries are audited
        ("p_s0", "hfix", {"aud": "audit"}, "audit"),  # the audit reads the primary only
        ("p_s0", "hfix", {"attentive": True}, "attentive"),
        ("p_s0", "primary", {"linear": False, "attentive": True, "aud": "audit"}, "linear"),
        ("s", "primary", {"knn": False}, "knn"),
        ("p_s1", "hfix", {}, "no hfix rows"),  # seed 1 has no hfix checkpoint
        ("p_s0_ladder3", "hfix", {}, "no hfix rows"),
    ],
)
def test_inputs_must_match_the_checkpoint(case, ckpt, kw, match):
    cfg, s = CFG[case](), SUMMARY[case]()
    if kw.get("aud") == "audit":
        kw = {**kw, "aud": audit()}
    with pytest.raises(ValueError, match=match):
        er.endpoint_rows(cfg, s, inputs(ckpt, **kw), mediators_for(cfg))


def test_runs_without_rows_and_malformed_inputs_refused():
    cfg, s = CFG["p_s1"](), SUMMARY["p_s1"]()
    with pytest.raises(ValueError, match="no primary rows"):  # a sweep stages a point record
        er.endpoint_rows(CFG["p_sweep"](), summary(), inputs(), MEDIATORS)
    sweep_like = ProbeResult(1e-3, {lr: (2000,) for lr in PROBE_LRS}, N_VAL, None, None)
    with pytest.raises(ValueError, match="probe seeds"):  # the sweep's 1-tuples, no test read
        er.endpoint_rows(cfg, s, inputs(aud=audit(), linear=sweep_like), MEDIATORS)
    other_split = probe(LINEAR.val_correct, LINEAR.test_correct, n_val=N_VAL + 1)
    with pytest.raises(ValueError, match="n_val"):
        er.endpoint_rows(cfg, s, inputs(aud=audit(), linear=other_split), MEDIATORS)
    with pytest.raises(ValueError, match="k in"):
        er.endpoint_rows(cfg, s, inputs(aud=audit(), knn={10: 1, 20: 2}), MEDIATORS)
    five = {k: v for k, v in audit().items() if k != "n"}  # the brief's listed keys: no n
    with pytest.raises(ValueError, match="audit keys"):
        er.endpoint_rows(cfg, s, inputs(aud=five), MEDIATORS)
    with pytest.raises(ValueError, match="checkpoint"):
        inputs("final")
    with pytest.raises(ValueError, match="n_test"):
        inputs(n_test=0)


# --------------------------------------------------------------------------- RD-A8


def test_rd_a8_rows(tmp_path):
    # RD-A8: no probe is fit; every value is the train-majority class's share (the val share on
    # every val LR, so select_lr ties to PROBE_LRS[0], the test rows' probe_lr); retrieval is
    # empty and flagged; every row is noted nonfinite_features.
    cfg, s = CFG["p_s0"](), SUMMARY["p_s0"]()
    rows = er.endpoint_rows(cfg, s, nonfinite_inputs(val=1700, test=700), MEDIATORS)
    hfix = er.endpoint_rows(cfg, s, nonfinite_inputs("hfix", val=1600, test=650), MEDIATORS)
    assert len(rows) == 29 and len(hfix) == 15
    for endpoint in ("linear", "attentive"):
        val = by(rows, endpoint=endpoint, metric="val_top1_acc")
        test = by(rows, endpoint=endpoint, metric="top1_acc")
        assert len(val) == 9 and {r["value"] for r in val} == {repr(1700 / N_VAL)}
        assert {r["probe_lr"] for r in val} == {repr(lr) for lr in PROBE_LRS}
        assert len(test) == 3 and {r["value"] for r in test} == {repr(700 / N_TEST)}
        assert {r["probe_lr"] for r in test} == {"0.0003"} == {repr(PROBE_LRS[0])}
    for k in KNN_KS:
        (r,) = by(rows, endpoint=f"knn{k}")
        assert r["value"] == repr(700 / N_TEST)
    retrieval = by(rows, endpoint="retrieval")
    assert len(retrieval) == 2 and {(r["value"], r["n_test"]) for r in retrieval} == {("", "")}
    assert {(r["status"], r["note"]) for r in rows} == {
        ("flagged_degenerate", "nonfinite_features")
    }
    # the hfix checkpoint is not audited (RD-A3): noted, never flagged
    assert {(r["status"], r["note"]) for r in hfix} == {("ok", "nonfinite_features")}
    assert {r["value"] for r in by(hfix, metric="top1_acc")} == {repr(650 / N_TEST)}
    stage(tmp_path, rows + hfix)


def test_rd_a8_arm_s_and_format_cell_exact(tmp_path):
    # Arm S has no audit, so no flag; a share of 0 is spelled "0.0" (format_cell), never "0".
    cfg, s = CFG["s"](), SUMMARY["s"]()
    rows = er.endpoint_rows(cfg, s, nonfinite_inputs(val=0, test=0), NO_MEDIATORS)
    assert len(rows) == 15
    assert {r["value"] for r in rows} == {"0.0"}
    assert {(r["status"], r["note"]) for r in rows} == {("ok", "nonfinite_features")}
    stage(tmp_path, rows)


def test_rd_a8_audit_only_nonfinite(tmp_path):
    # Controller ruling: non-finite audit views with finite train/val/test features make the
    # checkpoint non-finite under RD-A8 (the audit files live in the checkpoint's cache). Task 27
    # then fits no probe, so every row of the checkpoint, the probe rows included, carries
    # nonfinite_features and the majority values, and the retrieval rows are empty and flagged.
    cfg, s = CFG["p_s1"](), SUMMARY["p_s1"]()
    rows = er.endpoint_rows(cfg, s, nonfinite_inputs(val=1700, test=700), MEDIATORS)
    assert len(rows) == 17
    assert {r["note"] for r in rows} == {"nonfinite_features"}
    assert {r["status"] for r in rows} == {"flagged_degenerate"}
    assert {r["value"] for r in by(rows, endpoint="linear", metric="top1_acc")} == {
        repr(700 / N_TEST)
    }
    assert {r["value"] for r in by(rows, endpoint="retrieval")} == {""}
    stage(tmp_path, rows)
    # A mixed checkpoint (real probe values beside an empty retrieval) has no legal row shape:
    # nonfinite_features covers all of a checkpoint's rows or none. Refused at the input.
    with pytest.raises(ValueError, match="RD-A8"):
        inputs(aud=None, nonfinite=True, majority_shares={"val": 0.5, "test": 0.5})


def test_rd_a8_shares_must_be_counts():
    with pytest.raises(ValueError, match="majority_shares"):
        inputs(linear=False, knn=False, nonfinite=True, majority_shares=None)
    with pytest.raises(ValueError, match="val"):
        inputs(linear=False, knn=False, nonfinite=True, majority_shares={"val": 0.3, "test": 0.5})
    with pytest.raises(ValueError, match="majority_shares"):  # only a non-finite ckpt has them
        inputs(majority_shares={"val": 0.5, "test": 0.5})


# --------------------------------------------------------------------------- RD-A3, notes


def test_rd_a3_flag_primary_rows_only(tmp_path):
    # RD-A3: a flagged audit puts flagged_degenerate + retrieval_flag on EVERY row of the run's
    # primary checkpoint (linear, kNN, attentive, retrieval); hfix rows stay ok.
    cfg, s = CFG["p_s0"](), SUMMARY["p_s0"]()
    primary = er.endpoint_rows(cfg, s, inputs(attentive=True, aud=audit(flagged=True)), MEDIATORS)
    hfix = er.endpoint_rows(cfg, s, inputs("hfix"), MEDIATORS)
    assert {r["endpoint"] for r in primary} == set(rio.ENDPOINTS)
    assert {(r["status"], r["note"]) for r in primary} == {("flagged_degenerate", "retrieval_flag")}
    assert {(r["status"], r["note"]) for r in hfix} == {("ok", "")}
    assert {r["value"] for r in by(primary, endpoint="retrieval")} == {"0.4375", "0.25"}
    stage(tmp_path, primary + hfix)
    cfg1, s1 = CFG["p_s1"](), SUMMARY["p_s1"]()
    rows1 = er.endpoint_rows(cfg1, s1, inputs(aud=audit(flagged=True)), MEDIATORS)
    assert len(rows1) == 17
    assert {r["status"] for r in rows1} == {"flagged_degenerate"}


def test_note_precedence(tmp_path):
    # One note per row: hfix_diverged > nonfinite_features > retrieval_flag > "". Non-finite AND
    # a flagged audit (one run on finite audit views) gives nonfinite_features, still flagged.
    cfg, s = CFG["p_s0"](), SUMMARY["p_s0"]()
    rows = er.endpoint_rows(cfg, s, nonfinite_inputs(aud=audit(flagged=True)), MEDIATORS)
    assert {(r["status"], r["note"]) for r in rows} == {
        ("flagged_degenerate", "nonfinite_features")
    }
    assert {r["value"] for r in by(rows, endpoint="retrieval")} == {""}  # RD-A8 files NaN
    stage(tmp_path, rows)
    for diverged in (False, True):
        for nonfinite in (False, True):
            for flag in (False, True):
                want = (
                    "hfix_diverged"
                    if diverged
                    else "nonfinite_features"
                    if nonfinite
                    else "retrieval_flag"
                    if flag
                    else ""
                )
                got = er._note(hfix_diverged=diverged, nonfinite=nonfinite, retrieval_flag=flag)
                assert got == want


# --------------------------------------------------------------------------- RD-C2


@pytest.mark.parametrize(
    ("primary_stop", "e_p", "primary_gpu_s", "primary_epochs"),
    [
        ("plateau", 13, 455.0, "13"),  # diverged after e_p: the primary stopped at e_p
        ("diverged", None, 700.0, "20"),  # before e_p: Task 12's primary fields are the run's
    ],
)
def test_rd_c2_rows(tmp_path, primary_stop, e_p, primary_gpu_s, primary_epochs):
    # RD-C2, R15: seed 0 diverged and left no hfix.pt: exactly 6 empty hfix rows (linear test
    # rows of probe seeds 0-2 with probe_lr "", knn10/20/200), stopped_by diverged, note
    # hfix_diverged, no val rows. The primary is unaffected.
    cfg = CFG["p_s0"]()
    s = summary(
        stopped_by="diverged",
        primary_stopped_by=primary_stop,
        epochs=20,
        gpu_s=700.0,
        plateau_epoch=e_p,
        primary_gpu_s=primary_gpu_s,
        hfix_path=None,
    )
    rows = er.hfix_diverged_rows(cfg, s)
    assert len(rows) == 6
    for r in rows:
        rio.validate_row(r)
        assert (r["checkpoint"], r["metric"], r["value"], r["probe_lr"]) == (
            "hfix",
            "top1_acc",
            "",
            "",
        )
        assert (r["stopped_by"], r["status"], r["note"]) == ("diverged", "ok", "hfix_diverged")
        assert (r["epochs_trained"], r["train_gpu_h"]) == ("20", repr(700.0 / 3600))  # the run's
    assert sorted((r["endpoint"], r["probe_seed"]) for r in rows) == sorted(
        [("linear", str(ps)) for ps in PROBE_SEEDS] + [(f"knn{k}", "-1") for k in KNN_KS]
    )
    primary = er.endpoint_rows(cfg, s, inputs(attentive=True, aud=audit()), MEDIATORS)
    assert {(r["stopped_by"], r["epochs_trained"], r["train_gpu_h"]) for r in primary} == {
        (primary_stop, primary_epochs, repr(primary_gpu_s / 3600))
    }
    batch = primary + rows
    want = expected(cfg, s)
    assert rio.missing_rows(batch, want) == frozenset() and {key(r) for r in batch} == want
    assert len(batch) == len(want) == 35
    stage(tmp_path, batch)
    with pytest.raises(ValueError, match="hfix_diverged_rows"):  # no hfix features exist
        er.endpoint_rows(cfg, s, inputs("hfix"), MEDIATORS)


def test_rd_c2_rows_refused_without_divergence():
    with pytest.raises(ValueError, match="RD-C2"):  # the continuation finished: hfix.pt exists
        er.hfix_diverged_rows(CFG["p_s0"](), SUMMARY["p_s0"]())
    with pytest.raises(ValueError, match="RD-C2"):  # Arm S has no continuation
        er.hfix_diverged_rows(CFG["s"](), SUMMARY["s"]())
    inconsistent = summary(stopped_by="epoch_cap", hfix_path=None)
    with pytest.raises(ValueError, match="diverged"):
        er.hfix_diverged_rows(CFG["p_s0"](), inconsistent)


# --------------------------------------------------------------------------- run facts


def test_stopped_by_mapping(tmp_path):
    # C G-7: a P primary reads primary_stopped_by, the hfix rows how the run ended; Arm S is
    # verbatim (X4: hard_ceiling is never relabelled epoch_cap); Arm R trains nothing: "" (R2).
    cfg, s = CFG["p_s0"](), SUMMARY["p_s0"]()
    primary = er.endpoint_rows(cfg, s, inputs(attentive=True, aud=audit()), MEDIATORS)
    hfix = er.endpoint_rows(cfg, s, inputs("hfix"), MEDIATORS)
    assert {r["stopped_by"] for r in primary} == {"plateau"}
    assert {r["stopped_by"] for r in hfix} == {"epoch_cap"}
    stage(tmp_path, primary + hfix)
    rows_s = er.endpoint_rows(CFG["s"](), SUMMARY["s"](), inputs(), NO_MEDIATORS)
    assert {r["stopped_by"] for r in rows_s} == {"hard_ceiling"}
    rows_r = er.endpoint_rows(CFG["rand"](), SUMMARY["rand"](), inputs(), NO_MEDIATORS)
    assert {(r["stopped_by"], r["epochs_trained"]) for r in rows_r} == {("", "0")}
    capped = summary(stopped_by="epoch_cap", primary_stopped_by="epoch_cap")  # never plateaued
    p1 = er.endpoint_rows(CFG["p_s1"](), capped, inputs(aud=audit()), MEDIATORS)
    assert {r["stopped_by"] for r in p1} == {"epoch_cap"}
    with pytest.raises(ValueError, match="primary_stopped_by"):  # a summary without C G-7
        er.endpoint_rows(
            CFG["p_s1"](), summary(primary_stopped_by=None), inputs(aud=audit()), MEDIATORS
        )


FACTS = ("stopped_by", "epochs_trained", "train_gpu_h")


def facts(rows, cols=FACTS):
    return {tuple(r[c] for c in cols) for r in rows}


@pytest.mark.parametrize(
    ("s0", "s1", "attentive"),
    [("p_s0", "p_s1", True), ("anchor_s0", "anchor_s1", False)],  # anchors fit no attentive
)
@pytest.mark.parametrize(("e_p", "primary_gpu_s"), [(87, 1555.25), (31, 600.0)])
def test_seed0_primary_reads_like_seed1(tmp_path, s0, s1, attentive, e_p, primary_gpu_s):
    # R-T17a, C G-7: seed 0 trained on past e_p to the cap (H_fix), but its primary rows
    # describe the primary's weights, so they equal a seed-1 run that plateaued at the same e_p
    # with the same primary compute (Task 12: such a run has epochs_trained == plateau_epoch
    # and primary_gpu_s == gpu_s). Finals and anchors alike.
    cfg0, cfg1 = CFG[s0](), CFG[s1]()
    cap = cfg0.horizon.max_epochs
    seed0 = seed0_summary(e_p=e_p, primary_gpu_s=primary_gpu_s, cap=cap, gpu_s=9000.0)
    seed1 = summary(epochs=e_p, gpu_s=primary_gpu_s)
    p0 = er.endpoint_rows(cfg0, seed0, inputs(attentive=attentive, aud=audit()), MEDIATORS)
    p1 = er.endpoint_rows(cfg1, seed1, inputs(aud=audit()), MEDIATORS)
    assert facts(p0) == facts(p1) == {("plateau", str(e_p), repr(primary_gpu_s / 3600))}
    hfix = er.endpoint_rows(cfg0, seed0, inputs("hfix"), MEDIATORS)  # the whole run's
    assert facts(hfix) == {("epoch_cap", str(cap), "2.5")}
    stage(tmp_path, p0 + hfix)  # constant per (run, checkpoint), distinct across checkpoints


def test_train_gpu_h_training_only(tmp_path):
    # train_gpu_h is the trainer's clock (the GPU stage's wall_s is reported from
    # eval/gpu_stage.json, never here: R5). R-T17a: an Arm P primary reads primary_gpu_s (the
    # GPU-s at its stop decision, gpu_s_cum of log row e_p), every other row gpu_s.
    s = seed0_summary(e_p=87, primary_gpu_s=1800.0, gpu_s=5400.0)
    primary = er.endpoint_rows(CFG["p_s0"](), s, inputs(attentive=True, aud=audit()), MEDIATORS)
    hfix = er.endpoint_rows(CFG["p_s0"](), s, inputs("hfix"), MEDIATORS)
    assert facts(primary) == {("plateau", "87", "0.5")}
    assert facts(hfix) == {("epoch_cap", "300", "1.5")}
    # A primary that never plateaued stopped where the run did: epochs_trained is the run's.
    capped = summary(stopped_by="epoch_cap", primary_stopped_by="epoch_cap", epochs=300)
    p1 = er.endpoint_rows(CFG["p_s1"](), capped, inputs(aud=audit()), MEDIATORS)
    assert facts(p1) == {("epoch_cap", "300", repr(1555.25 / 3600))}
    # Arm S reads the run's own fields even where primary_* would differ (no continuation).
    sup = summary(stopped_by="hard_ceiling", epochs=900, gpu_s=1234.5, primary_gpu_s=1.0)
    rows_s = er.endpoint_rows(CFG["s"](), sup, inputs(), NO_MEDIATORS)
    assert facts(rows_s) == {("hard_ceiling", "900", repr(1234.5 / 3600))}
    # a JSON integer 0 is still spelled as a float (format_cell): "0.0", never "0"
    rand = summary(stopped_by=None, epochs=0, gpu_s=0, primary_gpu_s=None, plateau_epoch=None)
    rows_r = er.endpoint_rows(CFG["rand"](), rand, inputs(), NO_MEDIATORS)
    assert facts(rows_r) == {("", "0", "0.0")}
    stage(tmp_path, rows_r)
    for bad, match in (
        ({"primary_gpu_s": None}, "primary_gpu_s"),
        ({"primary_gpu_s": math.nan}, "primary_gpu_s"),
        ({"primary_gpu_s": math.inf}, "primary_gpu_s"),
        ({"plateau_epoch": None}, "plateau_epoch"),
        ({"plateau_epoch": -1}, "plateau_epoch"),
    ):
        with pytest.raises(ValueError, match=match):
            er.endpoint_rows(
                CFG["p_s0"](), {**s, **bad}, inputs(attentive=True, aud=audit()), MEDIATORS
            )


THERMAL_COLS = ("peak_vram_gib", "throttle_pct", "median_sm_clock_mhz")


def test_thermal_cells(tmp_path):
    # R-T17b, 05 cols 20-22. A trained run's summary carries peak_vram_bytes and thermal;
    # present values fill the cells.
    cfg = CFG["s"]()
    cuda = summary(device="cuda", peak=3 * 2**29, thermal=THERMAL)
    rows = er.endpoint_rows(cfg, cuda, inputs(), NO_MEDIATORS)
    assert facts(rows, THERMAL_COLS) == {("1.5", "2.5", "1740")}
    stage(tmp_path, rows)
    # A None value is an empty cell, accepted: the CPU (no GPU), or a CUDA run with no busy
    # sample (gpu_log.summarize gives thermal None, or None fields).
    for s, want in (
        (summary(), ("", "", "")),
        (summary(device="cuda", peak=2**30, thermal=None), ("1.0", "", "")),
        (summary(device="cuda", peak=2**30, thermal={**THERMAL, "throttle_pct": None}),
         ("1.0", "", "1740")),
    ):  # fmt: skip
        assert facts(er.endpoint_rows(cfg, s, inputs(), NO_MEDIATORS), THERMAL_COLS) == {want}
    # The keys' absence is a producer bug, refused.
    for drop in ("thermal", "peak_vram_bytes"):
        s = summary(device="cuda", peak=2**30, thermal=THERMAL)
        del s[drop]
        with pytest.raises(ValueError, match=drop):
            er.endpoint_rows(cfg, s, inputs(), NO_MEDIATORS)
    with pytest.raises(ValueError, match="median_sm_clock_mhz"):  # a malformed thermal block
        er.endpoint_rows(
            cfg, summary(device="cuda", thermal={"throttle_pct": 2.5}), inputs(), NO_MEDIATORS
        )
    # Arm R has no training window: empty cells on any device, whatever the summary holds.
    for s in (
        summary(device="cuda", peak=2**30, thermal=THERMAL),
        {k: v for k, v in SUMMARY["rand"]().items() if k not in ("thermal", "peak_vram_bytes")},
    ):
        rows_r = er.endpoint_rows(CFG["rand"](), {**s, "device": "cuda"}, inputs(), NO_MEDIATORS)
        assert facts(rows_r, THERMAL_COLS) == {("", "", "")}


def test_launch_provenance():
    # 05 col 28 "HEAD at launch": code_commit and env_fingerprint are the run's launch values,
    # handed in with the summary; rows.py never asks git, so a P7 re-evaluation at a later HEAD
    # writes the same cells and results_io's per-checkpoint constancy holds.
    cfg = CFG["s"]()
    rows = er.endpoint_rows(cfg, summary(), inputs(), NO_MEDIATORS)
    assert {(r["config_hash"], r["code_commit"], r["env_fingerprint"]) for r in rows} == {
        tuple(LAUNCH[c] for c in ("config_hash", "code_commit", "env_fingerprint"))
    }
    for k in LAUNCH:
        s = summary()
        del s[k]
        with pytest.raises(ValueError, match=k):
            er.endpoint_rows(cfg, s, inputs(), NO_MEDIATORS)


def test_mediator_columns():
    # G-A16: cols 23-26 are the caller's strings for Arm P, empty for sup and rand.
    cfg, s = CFG["p_s1"](), SUMMARY["p_s1"]()
    rows = er.endpoint_rows(cfg, s, inputs(aud=audit()), MEDIATORS)
    assert {tuple(r[c] for c in MEDIATORS) for r in rows} == {tuple(MEDIATORS.values())}
    rows_s = er.endpoint_rows(CFG["s"](), SUMMARY["s"](), inputs(), {})
    assert {tuple(r[c] for c in MEDIATORS) for r in rows_s} == {("", "", "", "")}
    with pytest.raises(ValueError, match="mediator"):  # sup has none (05 cols 23-26)
        er.endpoint_rows(CFG["s"](), SUMMARY["s"](), inputs(), MEDIATORS)
    with pytest.raises(ValueError, match="mediator"):  # Arm P names all four
        er.endpoint_rows(cfg, s, inputs(aud=audit()), {"rank_slope_e1": "0.5"})


def test_rows_imports_plain_values_only():
    # The interface: rows.py imports nothing from the stages, kNN or the audit (their results
    # arrive as plain values), so it needs neither torch nor numpy.
    code = (
        "import sys\n"
        "import jepa_mu.eval.rows\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy') or m in (\n"
        "    'jepa_mu.eval.stage', 'jepa_mu.eval.knn', 'jepa_mu.eval.retrieval_audit',\n"
        "    'jepa_mu.eval.attentive', 'jepa_mu.eval.linear_probe', 'jepa_mu.eval.cache'))\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert r.returncode == 0, (r.stdout, r.stderr)
