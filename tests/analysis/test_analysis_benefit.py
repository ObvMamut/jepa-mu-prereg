"""Per-cell benefit, the hybrid interval, Δ_fix and the attentive and kNN context (plan Task 11).

Spec: prereg §10.3-§10.4 and pr:2006-2008; digest B R4-R8, R29, G4 (RD-B4), G5 (RD-B5), G9, G10,
§6 T4 and T6; digest C G-2 (RD-C2); digest A §1 item 6 and G-A3 (RD-A3). Every pinned number is
quoted from digest B §6 or the plan's Task 11 text, never re-derived; each test recomputes it
through ``jepa_mu.analysis.benefit`` and states its tolerance. The results rows are built in the
eval stage's format and read back through ``results_io.read_results``, so every fixture is a row
set the real reader accepts.
"""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from jepa_mu.analysis import benefit, frozen, stats
from jepa_mu.analysis import results_io as rio
from jepa_mu.eval.lr_select import select_lr
from jepa_mu.eval.protocol import KNN_KS, LAYER, PROBE_LRS, PROBE_SEEDS
from jepa_mu.runner import plan
from jepa_mu.utils.log import encode_csv_line

# Digest B T4: a cell's test top-1 accuracies in points, (runs, probe seeds).
ACC_P = np.array([[71.20, 71.45, 71.05], [72.80, 72.60, 72.95], [70.10, 70.35, 70.00]])
ACC_S = np.array(
    [
        [69.00, 69.30, 68.90],
        [70.40, 70.10, 70.55],
        [68.20, 68.45, 68.05],
        [69.90, 70.05, 69.70],
        [67.60, 67.80, 67.55],
    ]
)
TOL = 1e-6  # digest B §6 prints 6 decimals

PRED = {r["cell_id"]: r for r in frozen.load_predictions()}
POS = plan.grid_cell_positions(plan.GRID_CELLS_PRE_G3)
TS1 = "2026-11-19T01:02:03.456Z"
N_VAL, N_TEST, N_MED = 3241, 2000, 2048
VAL = {3e-4: (2101, 2099, 2110), 1e-3: (2161, 2170, 2158), 3e-3: (2150, 2149, 2160)}
MEDIATOR_COLS = ("rank_slope_e1", "rankme_final", "rankme_c_final", "realized_unstable_count")


# --------------------------------------------------------------------------- row fixtures


def make_row(run_id, endpoint, probe_seed, checkpoint, metric, probe_lr, value, n_test, **over):
    """One complete, valid ``results.csv`` row of ``run_id``'s slot (all cells strings)."""
    run = plan.parse_run_id(run_id)
    row = {
        "timestamp_utc": TS1,
        "phase": run.phase,
        "run_id": run_id,
        "cell_id": run.cell_id,
        "domain": PRED[run.cell_id]["domain"],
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


def probe_rows(run_id, test, *, endpoint="linear", checkpoint="primary", **over):
    """9 val rows + 3 test rows at ``select_lr``; ``test`` holds the 3 test fractions."""
    chosen = repr(select_lr(VAL))
    rows = [
        make_row(
            run_id,
            endpoint,
            s,
            checkpoint,
            "val_top1_acc",
            repr(lr),
            repr(VAL[lr][s] / N_VAL),
            N_VAL,
            **over,
        )
        for lr in PROBE_LRS
        for s in PROBE_SEEDS
    ]
    rows += [
        make_row(
            run_id, endpoint, s, checkpoint, "top1_acc", chosen, repr(float(v)), N_TEST, **over
        )
        for s, v in zip(PROBE_SEEDS, test, strict=True)
    ]
    return rows


def knn_rows(run_id, knn, checkpoint="primary", **over):
    return [
        make_row(
            run_id, f"knn{k}", -1, checkpoint, "top1_acc", "", repr(float(knn[k])), N_TEST, **over
        )
        for k in KNN_KS
    ]


def retrieval_rows(run_id, **over):
    return [
        make_row(run_id, "retrieval", -1, "primary", "mrr", "", repr(0.4375), N_MED, **over),
        make_row(run_id, "retrieval", -1, "primary", "top1_acc", "", repr(0.25), N_MED, **over),
    ]


def diverged_hfix_rows(run_id):
    """RD-C2 / R15's 6 rows: linear test rows for probe seeds 0-2 and the 3 kNN rows, empty."""
    over = {"stopped_by": "diverged", "note": "hfix_diverged"}
    return [
        make_row(run_id, "linear", s, "hfix", "top1_acc", "", "", N_TEST, **over)
        for s in PROBE_SEEDS
    ] + [
        make_row(run_id, f"knn{k}", -1, "hfix", "top1_acc", "", "", N_TEST, **over) for k in KNN_KS
    ]


def _knn_default(test):
    m = float(np.mean(test))
    return {10: m - 0.01, 20: m - 0.005, 200: m - 0.02}


def cell_rows(
    cell_id,
    frac_p,
    frac_s,
    *,
    phase="p2",
    knn_p=None,
    knn_s=None,
    flagged=(),
    hfix=None,
    attentive=None,
    rand=None,
):
    """Every row of one cell: P seeds (linear, kNN, retrieval), S seeds (linear, kNN), Arm R.

    ``frac_p``/``frac_s`` are (runs, 3) test fractions, row k = seed k (a missing run is a
    missing row of the table). ``flagged`` lists the P seeds whose primary is flagged (RD-A3).
    ``hfix`` is P seed 0's 3 hfix test fractions, or ``"diverged"`` for R15's rows.
    ``attentive`` is P seed 0's 3 attentive test fractions.
    """
    ds, bb = cell_id.split("__")
    rows = []
    for k, test in enumerate(frac_p):
        run = f"{phase}-{ds}-{bb}-jepa-s{k}"
        over = {"status": "flagged_degenerate", "note": "retrieval_flag"} if k in flagged else {}
        knn = knn_p[k] if knn_p is not None else _knn_default(test)
        rows += probe_rows(run, test, **over) + knn_rows(run, knn, **over)
        rows += retrieval_rows(run, **over)
        if k == 0 and attentive is not None:
            rows += probe_rows(run, attentive, endpoint="attentive", **over)
        if k == 0 and isinstance(hfix, str) and hfix == "diverged":
            rows += diverged_hfix_rows(run)
        elif k == 0 and hfix is not None:
            rows += probe_rows(run, hfix, checkpoint="hfix") + knn_rows(
                run, _knn_default(hfix), "hfix"
            )
    for k, test in enumerate(frac_s):
        run = f"{phase}-{ds}-{bb}-sup-s{k}"
        knn = knn_s[k] if knn_s is not None else _knn_default(test)
        rows += probe_rows(run, test) + knn_rows(run, knn)
    for k, test in enumerate(() if rand is None else rand):
        run = f"{phase}-{ds}-{bb}-rand-s{k}"
        rows += probe_rows(run, test) + knn_rows(run, _knn_default(test))
    return rows


def write_read(tmp_path: Path, rows) -> list[dict[str, str]]:
    """Write ``rows`` as ``results/results.csv`` and read them back through ``read_results``."""
    out = tmp_path / "results" / "results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    data = encode_csv_line(rio.COLUMNS) + b"".join(
        encode_csv_line([r[c] for c in rio.COLUMNS]) for r in rows
    )
    out.write_bytes(data)
    return rio.read_results(out)


def cells_csv(dropped=()):
    """The 26-row ``cells.csv`` list (R19): positions from the pre-G3 order, anchors and
    ``dropped`` cells ``in_grid=false``."""
    out = []
    for cell in plan.GRID_CELLS_PRE_G3:
        ds, bb = cell.split("__")
        out.append(
            {
                "position": str(POS[cell]),
                "cell_id": cell,
                "domain": PRED[cell]["domain"],
                "dataset": ds,
                "backbone": bb,
                "in_grid": "false" if cell in plan.GRID_ANCHORS or cell in dropped else "true",
            }
        )
    return out


FRAC_P = ACC_P / 100.0
FRAC_S = ACC_S / 100.0

# R-T11a: ``cell_benefit``'s per-cell context is required, never defaulted. The tests that call it
# on a bare CellRuns pass this one explicitly; each value states a fact about that test cell: it
# is unflagged, has no hfix measurement, no kNN rows, no Arm R runs and no attentive rows.
CTX = {
    "cell_id": "t4",
    "flagged_k": 0,
    "delta_fix": None,
    "knn_d": dict.fromkeys(KNN_KS, math.nan),
    "arm_r_floor": None,
    "attentive_delta": None,
}


class _Counter:
    """Counts calls to ``stats.analysis_rng`` and forwards them, recording the keys."""

    def __init__(self):
        self.calls = []
        self.real = stats.analysis_rng

    def __call__(self, *args):
        self.calls.append(args)
        return self.real(*args)


def _no_randomness(monkeypatch):
    """Patch every door to randomness: ``analysis_rng`` counts, numpy's generators raise."""
    counter = _Counter()
    monkeypatch.setattr(stats, "analysis_rng", counter)

    def boom(*a, **k):
        raise AssertionError("a point estimate drew randomness")

    monkeypatch.setattr(np.random, "default_rng", boom)
    monkeypatch.setattr(np.random, "SeedSequence", boom)
    return counter


# --------------------------------------------------------------------------- T4 (B §6)


@pytest.fixture(scope="module")
def t4():
    """The T4 cell at position 9, B = 10,000, with a spy on the analysis stream."""
    counter = _Counter()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(stats, "analysis_rng", counter)
        res = benefit.cell_benefit(stats.CellRuns(ACC_P, ACC_S), 9, **CTX)
    return res, counter.calls


def test_cell_benefit_t4(t4):
    res, calls = t4
    # One stream, key [20261118, 900, 1, 9] (pr:1857, 1874-1878): analysis id 1, position 9.
    # This also proves the spy sees benefit's calls, so the "never called" tests below are real.
    assert calls == [(frozen.AID["cell"], 9)]
    assert res.complete and res.label == "ok"
    # Point estimates.
    assert abs(res.delta - 2.352222) < TOL
    assert abs(res.s_p - 1.323540) < TOL
    assert abs(res.s_s - 1.119238) < TOL
    assert abs(res.s_pooled - 1.191239) < TOL
    assert abs(res.d - 1.974602) < TOL
    assert abs(res.jd - 1.715192) < TOL
    # Percentile CIs.
    assert abs(res.delta_ci[0] - 0.887750) < TOL and abs(res.delta_ci[1] - 3.850083) < TOL
    assert abs(res.d_ci[0] - 1.038254) < TOL and abs(res.d_ci[1] - 5.114234) < TOL
    # Hybrid: Var*(mean_P) 0.396869 and Var*(mean_S) 0.198635, both ddof=1, rescaled by
    # n/(n - 1); SE = sqrt(0.396869 * 3/2 + 0.198635 * 5/4) = 0.918475 (ddof=0 gives 0.918429).
    assert abs(res.delta_se - 0.918475) < TOL
    assert abs(res.delta_se - 0.918429) > 10 * TOL
    assert abs(res.delta_df - 3.740172) < TOL
    t = (res.delta_hybrid[1] - res.delta) / res.delta_se
    assert abs(t - 2.854192) < TOL
    assert abs(res.delta_hybrid[0] - (-0.269282)) < TOL
    assert abs(res.delta_hybrid[1] - 4.973726) < TOL
    # B finding 7: the percentile CI excludes 0, the hybrid does not, and only the hybrid decides.
    assert res.delta_ci[0] > 0
    assert res.resolvable is False


def test_rd_b5_both_variances(t4):
    """RD-B5 (B G5): both variances are filed, and v-bar is Var*(Δ*)/s²_pooled."""
    res, _ = t4
    assert abs(res.var_d_boot - 1.396607) < TOL
    assert abs(res.var_delta_boot / res.s_pooled**2 - 0.416505) < TOL
    assert res.v_bar == res.var_delta_boot / res.s_pooled**2
    # The rejected reading Var*(d*) is 3.4x larger in this cell (B G5).
    assert res.var_d_boot / res.v_bar > 3.3


# --------------------------------------------------------------------------- T6, G10


def test_hybrid_edges():
    """B T6: a bound exactly at 0 is not resolvable; SE = 0 is labelled unresolvable."""
    args = (0.396869, 0.198635, 1.323540, 1.119238)
    half = benefit.hybrid_interval(0.0, *args).hi
    assert half > 0
    at_zero = benefit.hybrid_interval(half, *args)  # lo = half - half = 0.0 exactly
    assert at_zero.lo == 0.0 and at_zero.defined and not at_zero.resolvable
    at_zero_hi = benefit.hybrid_interval(-half, *args)  # hi = 0.0 exactly
    assert at_zero_hi.hi == 0.0 and not at_zero_hi.resolvable
    # RD-B9 (Task X10a): "excludes 0 strictly" with ties settled by the tolerance. A bound one
    # ulp past 0 ties 0 (|lo| <= TIE_EPS), so it is not resolvable either; one past it is.
    ulp = benefit.hybrid_interval(math.nextafter(half, math.inf), *args)
    assert 0 < ulp.lo <= frozen.TIE_EPS and ulp.defined and not ulp.resolvable
    past = benefit.hybrid_interval(half + 2 * frozen.TIE_EPS, *args)
    assert past.lo > frozen.TIE_EPS and past.resolvable
    past_hi = benefit.hybrid_interval(-half - 2 * frozen.TIE_EPS, *args)
    assert past_hi.hi < -frozen.TIE_EPS and past_hi.resolvable
    # SE = 0, or an undefined df, leaves the interval undefined (G10).
    flat = benefit.hybrid_interval(2.0, 0.0, 0.0, 0.0, 0.0)
    assert flat.se == 0.0 and math.isnan(flat.df) and not flat.defined and not flat.resolvable
    assert math.isnan(flat.lo) and math.isnan(flat.hi)

    # A constant cell: every bootstrap arm mean equals the observed one, so SE = 0.
    const = benefit.cell_benefit(
        stats.CellRuns(np.full((3, 3), 72.0), np.full((5, 3), 70.0)), 4, b=200, **CTX
    )
    assert const.complete and const.label == "unresolvable" and const.resolvable is False
    assert const.delta_se == 0.0 and math.isnan(const.delta_df)
    assert all(math.isnan(x) for x in const.delta_hybrid)
    # G10's degenerate d: s_pooled = 0 gives +inf, and so does every replicate's d*.
    assert const.delta == 2.0 and const.s_pooled == 0.0 and const.d == math.inf
    assert const.d_ci == (math.inf, math.inf) and const.delta_ci == (2.0, 2.0)
    assert const.var_delta_boot == 0.0 and math.isnan(const.v_bar) and math.isnan(const.var_d_boot)

    # Equal run means but varying probe seeds: SE > 0, yet df is undefined (both s = 0).
    p = np.tile([71.0, 72.0, 73.0], (3, 1))
    s = np.tile([69.0, 70.0, 71.0], (5, 1))
    flat_runs = benefit.cell_benefit(stats.CellRuns(p, s), 4, b=200, **CTX)
    assert flat_runs.delta_se > 0 and math.isnan(flat_runs.delta_df)
    assert flat_runs.label == "unresolvable" and not flat_runs.resolvable


def test_dstar_ci_with_pos_inf_top():
    """R-T11d through cell_benefit: more than 2.5% of the replicates have s* = 0, so d* = +inf
    (G10) at the top; the d CI is (finite, +inf) and does not raise."""
    p = np.array([[72.0] * 3, [72.0] * 3, [73.0] * 3])  # run means constant across probe seeds
    s = np.array([[70.0] * 3] * 4 + [[71.0] * 3])
    res = benefit.cell_benefit(stats.CellRuns(p, s), 4, b=2000, **CTX)
    # The same stream, one replicate at a time (RD-B2's order): d* = +inf wherever s* = 0.
    rng = stats.analysis_rng(frozen.AID["cell"], 4)
    d_star = []
    for _ in range(2000):
        r = stats.resample_cell(rng, stats.CellRuns(p, s))
        mp, ms = r.acc_p.mean(axis=1), r.acc_s.mean(axis=1)
        d_star.append(stats.cohen_d(float(mp.mean() - ms.mean()), stats.pooled_sd(mp, ms)))
    d_star = np.array(d_star)
    assert np.mean(d_star == math.inf) > 0.025 and np.isfinite(d_star).any()
    assert res.label == "ok" and math.isfinite(res.d)
    assert res.d_ci[1] == math.inf
    assert math.isfinite(res.d_ci[0])
    assert res.d_ci[0] == float(np.percentile(d_star, 2.5, method="linear"))
    assert math.isnan(res.var_d_boot)  # RD-B5: an infinite d* leaves Var*(d*) undefined
    assert all(math.isfinite(v) for v in res.delta_ci)


# Two points of the accuracy lattice k/n_test (n_test = 2000), in points: 52.5 and
# 51.349999999999994. The plain mean of five copies of the plain mean of three 51.349999999999994
# is not their common value, which is what broke the constant cell below.
LAT_P = 100.0 * (1050 / 2000)
LAT_S = 100.0 * (1027 / 2000)


def test_r_x10d_point_small_arms():
    """R-X10d: ``_point`` takes Δ, s_pooled and d from ``stats.cell_parts`` once m = n_P + n_S - 2
    >= 1; with one run per arm (an incomplete cell's kNN d, G9) s_pooled and d stay NaN and Δ is
    the plain difference, as before the refactor. J·d needs m >= 2."""
    one = benefit._point(np.array([71.2]), np.array([70.4]))
    assert one.delta == 71.2 - 70.4 and type(one.delta) is float
    assert all(math.isnan(x) for x in (one.s_p, one.s_s, one.s_pooled, one.d, one.jd))
    p, s = np.array([71.2]), np.array([70.4, 70.9])
    two = benefit._point(p, s)
    assert (two.delta, two.s_pooled, two.d) == stats.cell_parts(p, s)
    assert math.isnan(two.s_p) and two.s_s == math.sqrt(stats.var1(s)) and math.isnan(two.jd)
    p, s = np.array([71.2, 71.45, 71.05]), np.array([70.9, 71.3, 70.6, 70.2, 70.75])
    full = benefit._point(p, s)
    assert (full.delta, full.s_pooled, full.d) == stats.cell_parts(p, s)
    assert full.jd == stats.hedges_j(6) * full.d


def test_x10b_degenerate_cell_not_resolvable():
    """X10b (G10): every P run at a and every S run at b != a, on the accuracy lattice, is a
    constant cell. Every resampled arm mean is then exactly a or b (``stats.arm_mean``), so the
    bootstrap SE is exactly 0, the hybrid interval undefined and the cell NOT resolvable, as
    ``hybrid_interval`` states. Before X10b the plain means left residues: SE ~ 7.9e-15, a Welch
    df of 4 from s_S ~ 7.9e-15, and the cell came out "ok" and resolvable, i.e. counted toward H2's
    12 and scored for its sign (a verdict-class bug); its d was ~1.8e14 instead of +inf."""
    # The hazard, in plain numpy: the plain SD of five equal run means is not 0.
    assert float(np.std(np.full(5, np.full(3, LAT_S).mean()), ddof=1)) > 0

    runs = stats.CellRuns(np.full((3, 3), LAT_P), np.full((5, 3), LAT_S))
    res = benefit.cell_benefit(runs, 4, **CTX)
    assert res.resolvable is False, (res.label, res.delta_se, res.delta_df, res.delta_hybrid)
    assert res.complete and res.delta_se == 0.0
    assert res.s_p == 0.0 and res.s_s == 0.0 and res.s_pooled == 0.0
    assert math.isnan(res.delta_df) and all(math.isnan(x) for x in res.delta_hybrid)
    assert res.label == "unresolvable" and res.resolvable is False
    hy = benefit.hybrid_interval(res.delta, 0.0, 0.0, res.s_p, res.s_s)
    assert hy.se == 0.0 and not hy.defined and not hy.resolvable
    # The point and every replicate are exact: Δ = a - b, d = +inf (G10), Var*(Δ*) = 0.
    assert res.delta == LAT_P - LAT_S and res.d == math.inf and res.d_ci == (math.inf, math.inf)
    assert res.delta_ci == (LAT_P - LAT_S, LAT_P - LAT_S) and res.var_delta_boot == 0.0
    assert math.isnan(res.var_d_boot) and math.isnan(res.v_bar)

    # Identical constant arms: Δ = 0 exactly, so d = 0 (not an O(1) ratio of two residues).
    same = benefit.cell_benefit(
        stats.CellRuns(np.full((3, 3), LAT_S), np.full((5, 3), LAT_S)), 4, b=200, **CTX
    )
    assert same.delta == 0.0 and same.s_pooled == 0.0 and same.d == 0.0
    assert same.d_ci == (0.0, 0.0) and same.var_d_boot == 0.0 and not same.resolvable


# --------------------------------------------------------------------------- RD-B4


def test_rd_b4_incomplete_label(monkeypatch):
    """RD-B4 (B G4): a partial cell gets its partial Δ and d, NaN CIs, and draws nothing (I14)."""
    counter = _no_randomness(monkeypatch)
    res = benefit.cell_benefit(stats.CellRuns(ACC_P[:2], ACC_S), 9, **CTX)
    assert counter.calls == []
    assert res.label == "incomplete" and res.complete is False and res.resolvable is False
    rp, rs = ACC_P[:2].mean(axis=1), ACC_S.mean(axis=1)
    assert abs(res.delta - (rp.mean() - rs.mean())) < 1e-12
    s_pooled = math.sqrt((1 * rp.var(ddof=1) + 4 * rs.var(ddof=1)) / 5)  # n_P = 2: 5 df
    assert abs(res.s_pooled - s_pooled) < 1e-12
    assert abs(res.d - res.delta / s_pooled) < 1e-12
    assert abs(res.jd - stats.hedges_j(5) * res.d) < 1e-12
    for pair in (res.delta_ci, res.d_ci, res.delta_hybrid):
        assert all(math.isnan(x) for x in pair)
    for x in (res.delta_se, res.delta_df, res.var_d_boot, res.var_delta_boot, res.v_bar):
        assert math.isnan(x)

    # One P run: s_P is undefined, and s_pooled comes from sums of squares (G10), here s_S.
    one = benefit.cell_benefit(stats.CellRuns(ACC_P[:1], ACC_S), 9, **CTX)
    assert counter.calls == []
    assert one.label == "incomplete" and math.isnan(one.s_p)
    assert abs(one.s_pooled - rs.std(ddof=1)) < 1e-12
    assert abs(one.d - one.delta / one.s_pooled) < 1e-12


def test_cell_benefit_context_required():
    """R-T11a: no silent context defaults. Each context argument is required and checked."""
    runs = stats.CellRuns(ACC_P[:2], ACC_S)  # incomplete: no bootstrap, so the test is fast
    for name in CTX:
        partial = {k: v for k, v in CTX.items() if k != name}
        with pytest.raises(TypeError, match=name):
            benefit.cell_benefit(runs, 9, **partial)
    with pytest.raises(TypeError, match="cell_id"):
        benefit.cell_benefit(runs, 9, **{**CTX, "cell_id": ""})
    with pytest.raises(ValueError, match="flagged_k"):
        benefit.cell_benefit(runs, 9, **{**CTX, "flagged_k": 4})
    with pytest.raises(ValueError, match="knn_d"):
        benefit.cell_benefit(runs, 9, **{**CTX, "knn_d": {10: 0.5}})  # every k, NaN if undefined
    for name in ("delta_fix", "arm_r_floor", "attentive_delta"):
        with pytest.raises(TypeError, match=name):
            benefit.cell_benefit(runs, 9, **{**CTX, name: "1.0"})
    # None is a legal explicit value (RD-C2: diverged, or ladder item 3 with no hfix).
    got = benefit.cell_benefit(runs, 9, **{**CTX, "delta_fix": 1.25, "arm_r_floor": 11.0})
    assert got.delta_fix == 1.25 and got.arm_r_floor == 11.0 and got.attentive_delta is None
    assert got.cell_id == "t4" and set(got.knn_d) == set(KNN_KS)


def test_rd_b4_cell_without_an_arm(tmp_path, monkeypatch):
    """A cell with no Arm S row has no ``CellRuns``; its input is incomplete, all NaN."""
    results = write_read(tmp_path, cell_rows("forda__b1", FRAC_P, ()))
    assert benefit.cell_runs(results, "forda__b1") is None
    counter = _no_randomness(monkeypatch)
    inputs = benefit.cell_inputs(results, cells_csv(), frozen.load_predictions())
    assert counter.calls == []
    (cell,) = [c for c in inputs if c.cell_id == "forda__b1"]
    assert cell.runs is None
    assert cell.benefit.label == "incomplete" and not cell.benefit.complete
    assert math.isnan(cell.benefit.delta) and math.isnan(cell.benefit.d)
    assert cell.benefit.delta_fix is None


# --------------------------------------------------------------------------- rows -> runs


def test_cell_runs_from_rows(tmp_path):
    rows = cell_rows("forda__b1", FRAC_P, FRAC_S, rand=FRAC_P)
    results = write_read(tmp_path, rows)
    runs = benefit.cell_runs(results, "forda__b1")
    assert runs.complete
    # Points = 100 x the stored fraction; rows are seeds in order, columns probe seeds.
    np.testing.assert_allclose(runs.acc_p, ACC_P, rtol=0, atol=1e-12)
    np.testing.assert_allclose(runs.acc_s, ACC_S, rtol=0, atol=1e-12)
    # Arm R never enters Δ, and another cell's rows are never read.
    assert benefit.cell_runs(results, "forda__b2") is None
    # Only the linear primary has both arms; the others say where to look instead.
    for endpoint, checkpoint in (
        ("knn10", "primary"),
        ("attentive", "primary"),
        ("linear", "hfix"),
    ):
        with pytest.raises(ValueError):
            benefit.cell_runs(results, "forda__b1", endpoint=endpoint, checkpoint=checkpoint)
    # An incomplete seed set keeps the seeds it has, in seed order.
    partial = [r for r in rows if r["run_id"] != "p2-forda-b1-jepa-s1"]
    runs2 = benefit.cell_runs(write_read(tmp_path, partial), "forda__b1")
    assert not runs2.complete
    np.testing.assert_allclose(runs2.acc_p, ACC_P[[0, 2]], rtol=0, atol=1e-12)


def test_cell_runs_refuses_two_phases_of_one_seed(tmp_path):
    rows = cell_rows("forda__b1", FRAC_P, FRAC_S)
    rows += probe_rows("p3-forda-b1-sup-s0", FRAC_S[0])
    with pytest.raises(ValueError, match="sup seed 0"):
        benefit.cell_runs(write_read(tmp_path, rows), "forda__b1")


# --------------------------------------------------------------------------- RD-A3


def test_rd_a3_cell_flag_k_of_3(tmp_path):
    """RD-A3 (A G-A3): one flagged P run gives k = 1, and the cell stays in (04:972)."""
    plain = write_read(tmp_path / "a", cell_rows("forda__b1", FRAC_P, FRAC_S))
    flag = write_read(tmp_path / "b", cell_rows("forda__b1", FRAC_P, FRAC_S, flagged=(1,)))
    assert sum(r["status"] == "flagged_degenerate" for r in flag) > 0
    preds = frozen.load_predictions()
    (a,) = [c for c in benefit.cell_inputs(plain, cells_csv(), preds) if c.cell_id == "forda__b1"]
    (b,) = [c for c in benefit.cell_inputs(flag, cells_csv(), preds) if c.cell_id == "forda__b1"]
    assert a.benefit.flagged_k == 0 and b.benefit.flagged_k == 1
    # Flagged cells stay in every statistic: the same runs, the same numbers, the same label.
    np.testing.assert_array_equal(a.runs.acc_p, b.runs.acc_p)
    np.testing.assert_array_equal(a.runs.acc_s, b.runs.acc_s)
    assert dataclasses.replace(b.benefit, flagged_k=0) == a.benefit
    assert b.benefit.complete and b.benefit.label == "ok"
    # k counts runs, not rows: every primary row of a flagged run carries the status.
    three = write_read(tmp_path / "c", cell_rows("forda__b1", FRAC_P, FRAC_S, flagged=(0, 1, 2)))
    assert benefit.cell_flagged_k(three, "forda__b1") == 3


# --------------------------------------------------------------------------- RD-C2, Δ_fix


def test_rd_c2_delta_fix_missing(tmp_path):
    """RD-C2 (C G-2): a seed 0 that diverged with no hfix.pt has no Δ_fix (None)."""
    div = write_read(tmp_path / "a", cell_rows("forda__b1", FRAC_P, FRAC_S, hfix="diverged"))
    assert sum(r["note"] == "hfix_diverged" for r in div) == 6
    assert benefit.delta_fix(div, "forda__b1") is None
    preds = frozen.load_predictions()
    (cell,) = [c for c in benefit.cell_inputs(div, cells_csv(), preds) if c.cell_id == "forda__b1"]
    assert cell.benefit.delta_fix is None
    assert cell.benefit.label == "ok"  # the primary is unaffected
    # A finished continuation: P seed 0 at H_fix minus the mean of the 5 S primaries (pr:2006).
    hfix = np.array([0.7301, 0.7322, 0.7290])
    ok = write_read(tmp_path / "b", cell_rows("forda__b1", FRAC_P, FRAC_S, hfix=hfix))
    want = 100 * hfix.mean() - ACC_S.mean(axis=1).mean()
    assert abs(benefit.delta_fix(ok, "forda__b1") - want) < 1e-9
    # No hfix row at all (not yet evaluated): no Δ_fix either.
    none = write_read(tmp_path / "c", cell_rows("forda__b1", FRAC_P, FRAC_S))
    assert benefit.delta_fix(none, "forda__b1") is None


# --------------------------------------------------------------------------- G9: kNN, attentive


def test_knn_d_draws_nothing(tmp_path, monkeypatch):
    """G9: kNN d is a point estimate per k, from one kNN value per run; it draws nothing."""
    knn_p = [
        {10: 0.70, 20: 0.71, 200: 0.69},
        {10: 0.72, 20: 0.725, 200: 0.70},
        {10: 0.71, 20: 0.70, 200: 0.71},
    ]
    knn_s = [
        {10: 0.69, 20: 0.69, 200: 0.68},
        {10: 0.70, 20: 0.705, 200: 0.69},
        {10: 0.68, 20: 0.68, 200: 0.70},
        {10: 0.695, 20: 0.70, 200: 0.685},
        {10: 0.675, 20: 0.67, 200: 0.66},
    ]
    results = write_read(tmp_path, cell_rows("forda__b1", FRAC_P, FRAC_S, knn_p=knn_p, knn_s=knn_s))
    counter = _no_randomness(monkeypatch)
    got = benefit.cell_knn_d(results, "forda__b1")
    assert counter.calls == []
    assert set(got) == set(KNN_KS)
    for k in KNN_KS:
        p = 100 * np.array([r[k] for r in knn_p])
        s = 100 * np.array([r[k] for r in knn_s])
        sp = math.sqrt((2 * p.var(ddof=1) + 4 * s.var(ddof=1)) / 6)
        assert abs(got[k] - (p.mean() - s.mean()) / sp) < 1e-9, k


def _input(cell_id, d, knn, *, complete=True):
    """A ``CellInput`` whose benefit has linear ``d`` and kNN ``knn`` (other fields NaN)."""
    nan2 = (math.nan, math.nan)
    b = benefit.CellBenefit(
        cell_id=cell_id,
        complete=complete,
        label="ok" if complete else "incomplete",
        delta=d,
        s_p=1.0,
        s_s=1.0,
        s_pooled=1.0,
        d=d,
        jd=d,
        delta_ci=nan2,
        d_ci=nan2,
        delta_se=math.nan,
        delta_df=math.nan,
        delta_hybrid=nan2,
        resolvable=False,
        var_d_boot=math.nan,
        var_delta_boot=math.nan,
        v_bar=math.nan,
        flagged_k=0,
        delta_fix=None,
        knn_d=knn,
        arm_r_floor=None,
        attentive_delta=None,
    )
    p = PRED[cell_id]
    return benefit.CellInput(
        cell_id=cell_id,
        domain=p["domain"],
        dataset=p["dataset"],
        backbone=p["backbone"],
        position=POS[cell_id],
        mu=float(p["unstable_count"]),
        runs=None,
        benefit=b,
        row=p,
    )


def test_knn_rho_no_draws(monkeypatch):
    """G9: d_k equal to linear d gives ρ = 1.0 per domain and k; nothing is drawn."""
    cells = {
        "ts": ["elecdev__b1", "forda__b2", "pendigits__b3"],
        "audio": ["audiomnist__b1", "sc35__b2", "audiomnist__b3"],
        "tab": ["adult__b1", "helena__b2", "jannis__b3"],
    }
    inputs = []
    for dom, ids in cells.items():
        for i, cid in enumerate(ids):
            d = 0.3 * i - 0.2 + (0.05 if dom == "audio" else 0.0)
            inputs.append(_input(cid, d, {k: d for k in KNN_KS}))
    # RD-B4: an incomplete cell is dropped from the rank statistic (its kNN d would break ρ = 1).
    inputs.append(_input("forda__b3", 5.0, {k: -5.0 for k in KNN_KS}, complete=False))
    counter = _no_randomness(monkeypatch)
    rho = benefit.knn_rho(inputs)
    assert counter.calls == []
    assert set(rho) == {(dom, k) for dom in frozen.DOMAIN_ORDER for k in KNN_KS}
    assert all(v == 1.0 for v in rho.values()), rho
    # A domain with one usable cell has an undefined Spearman (NaN), never a guess.
    lone = benefit.knn_rho(inputs[:1])
    assert math.isnan(lone[("ts", 10)]) and math.isnan(lone[("tab", 200)])


def test_attentive_delta(tmp_path, monkeypatch):
    """B G9, pr:1755-1761: per domain, the mean over its cells of (attentive - linear) at the
    P seed-0 primary, each the mean over probe seeds 0-2; n_params from the sidecars."""
    rows = cell_rows(
        "forda__b1",
        np.array([[0.78] * 3, FRAC_P[1], FRAC_P[2]]),
        FRAC_S,
        attentive=[0.80, 0.81, 0.79],
    )
    rows += cell_rows(
        "forda__b2",
        np.array([[0.71] * 3, FRAC_P[1], FRAC_P[2]]),
        FRAC_S,
        attentive=[0.70, 0.70, 0.70],
    )
    results = write_read(tmp_path, rows)
    sidecars = {
        "p2-forda-b1-jepa-s0": {"attentive": {"n_params": 84_771}},
        "p2-forda-b2-jepa-s0": {"attentive": {"n_params": 101_234}},
    }
    counter = _no_randomness(monkeypatch)
    out = benefit.attentive_delta(results, sidecars)
    assert counter.calls == []
    assert list(out) == ["ts"]
    ts = out["ts"]
    assert ts.domain == "ts" and ts.n_cells == 2
    assert abs(ts.delta - (2.0 - 1.0) / 2) < 1e-9  # (80 - 78) and (70 - 71), in points
    assert dict(ts.n_params) == {"forda__b1": 84_771, "forda__b2": 101_234}
    # A P seed-0 run with attentive rows but no sidecar refuses: n_params is reported with it.
    with pytest.raises(KeyError):
        benefit.attentive_delta(results, {"p2-forda-b1-jepa-s0": sidecars["p2-forda-b1-jepa-s0"]})
    # M3: the sidecar run id is the one the validated P seed-0 rows name; attentive rows under
    # another run id than the linear rows they are differenced against refuse.
    moved = [
        {**r, "run_id": "p2-forda-b1-jepa-s0-other"}
        if r["endpoint"] == "attentive" and r["cell_id"] == "forda__b1"
        else r
        for r in results
    ]
    with pytest.raises(ValueError, match="own linear rows"):
        benefit.attentive_delta(moved, sidecars)


# --------------------------------------------------------------------------- inputs and exports


def test_cell_inputs_join(tmp_path):
    """The in-grid cells of cells.csv in position order, μ from predictions-v1.csv (pr:1890)."""
    results = write_read(tmp_path, cell_rows("forda__b1", FRAC_P, FRAC_S))
    preds = frozen.load_predictions()
    counter = _Counter()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(stats, "analysis_rng", counter)
        inputs = benefit.cell_inputs(results, cells_csv(dropped=("jannis__b1",)), preds)
    # One stream per complete cell, keyed by its position (pr:1874); empty cells draw nothing.
    assert counter.calls == [(frozen.AID["cell"], POS["forda__b1"])]
    ids = [c.cell_id for c in inputs]
    assert len(ids) == 23  # 26 rows - 2 anchors - 1 in_grid=false
    assert "jannis__b1" not in ids and not set(plan.GRID_ANCHORS) & set(ids)
    assert [c.position for c in inputs] == sorted(c.position for c in inputs)
    (cell,) = [c for c in inputs if c.cell_id == "forda__b1"]
    assert (cell.domain, cell.dataset, cell.backbone, cell.position) == ("ts", "forda", "b1", 11)
    assert cell.mu == float(PRED["forda__b1"]["unstable_count"])
    assert cell.row["h2_predicted_positive"] == PRED["forda__b1"]["h2_predicted_positive"]
    assert cell.benefit.cell_id == "forda__b1" and cell.benefit.label == "ok"
    assert abs(cell.benefit.delta - 2.352222) < TOL  # T4's cell, read from rows
    assert set(cell.benefit.knn_d) == set(KNN_KS)
    # A cells.csv row that disagrees with the filed predictions refuses.
    bad = cells_csv()
    bad[POS["forda__b1"]] = {**bad[POS["forda__b1"]], "domain": "audio"}
    with pytest.raises(ValueError, match="forda__b1"):
        benefit.cell_inputs(results, bad, preds)


def test_benefit_and_grid_tables(tmp_path):
    rows = cell_rows("forda__b1", FRAC_P, FRAC_S, hfix=np.array([0.73, 0.73, 0.73]), rand=FRAC_P)
    results = write_read(tmp_path, rows)
    inputs = benefit.cell_inputs(results, cells_csv(), frozen.load_predictions())
    table = benefit.benefit_table(inputs)
    assert len(table) == 24
    assert all(tuple(r) == benefit.BENEFIT_COLUMNS for r in table)
    # The hybrid's columns keep the prereg's names (pr:1803-1804), and both variances (RD-B5).
    for col in ("delta_se", "delta_df", "delta_hybrid_lo", "delta_hybrid_hi"):
        assert col in benefit.BENEFIT_COLUMNS
    for col in ("var_d_boot", "var_delta_boot", "v_bar", "delta_fix", "flagged_k"):
        assert col in benefit.BENEFIT_COLUMNS
    (row,) = [r for r in table if r["cell_id"] == "forda__b1"]
    (cell,) = [c for c in inputs if c.cell_id == "forda__b1"]
    # The table copies the cell's benefit (position 11's stream, not T4's position 9).
    assert row["delta_hybrid_lo"] == cell.benefit.delta_hybrid[0]
    assert row["delta_se"] == cell.benefit.delta_se and row["v_bar"] == cell.benefit.v_bar
    assert row["position"] == 11 and row["mu"] == cell.mu
    assert row["resolvable"] is False and row["label"] == "ok" and row["flagged"] is False
    assert abs(row["delta_fix"] - (73.0 - ACC_S.mean())) < 1e-9

    grid = benefit.grid_table(results)
    assert all(tuple(r) == benefit.GRID_COLUMNS for r in grid)
    # One row per (run, checkpoint, endpoint, probe seed) test accuracy, all arms, all seeds:
    # P 3 x (3 linear + 3 kNN) + hfix (3 + 3) + S 5 x 6 + R 3 x 6; no val or retrieval rows.
    assert len(grid) == 18 + 6 + 30 + 18
    assert {r["arm"] for r in grid} == {"jepa", "sup", "rand"}
    lin = [r for r in grid if r["endpoint"] == "linear" and r["checkpoint"] == "primary"]
    assert all(r["probe_lr"] == repr(select_lr(VAL)) for r in lin)
    assert abs(lin[0]["top1_acc"] - FRAC_P[0][0]) < 1e-15


def test_benefit_csv_floor_and_attentive_columns(tmp_path):
    """R-T11c, 04 §7.8 item 2 with §3.2 and §3.3: the per-cell Arm R floor and attentive delta,
    in points like Δ's arm means; report-only, so neither enters d, a CI, the hybrid or v_bar."""
    rand = np.array([[0.10, 0.11, 0.12], [0.13, 0.13, 0.13], [0.09, 0.10, 0.11]])
    att = [0.75, 0.76, 0.74]
    plain = write_read(tmp_path / "a", cell_rows("forda__b1", FRAC_P, FRAC_S))
    full = write_read(
        tmp_path / "b", cell_rows("forda__b1", FRAC_P, FRAC_S, rand=rand, attentive=att)
    )
    two = write_read(tmp_path / "c", cell_rows("forda__b1", FRAC_P, FRAC_S, rand=rand[:2]))
    # Arm R floor: the mean over the R runs of acc(r) = (11 + 13 + 10) / 3 points; 2 runs: 12.
    assert abs(benefit.cell_arm_r_floor(full, "forda__b1") - 34 / 3) < 1e-9
    assert abs(benefit.cell_arm_r_floor(two, "forda__b1") - 12.0) < 1e-9
    assert benefit.cell_arm_r_floor(plain, "forda__b1") is None
    # Attentive: P seed 0's 75.0 - mean(71.20, 71.45, 71.05) = 3.766667 points.
    assert abs(benefit.cell_attentive_delta(full, "forda__b1") - (75.0 - 213.7 / 3)) < 1e-9
    assert benefit.cell_attentive_delta(plain, "forda__b1") is None

    preds = frozen.load_predictions()
    (a,) = [c for c in benefit.cell_inputs(plain, cells_csv(), preds) if c.cell_id == "forda__b1"]
    (b,) = [c for c in benefit.cell_inputs(full, cells_csv(), preds) if c.cell_id == "forda__b1"]
    assert abs(b.benefit.arm_r_floor - 34 / 3) < 1e-9
    assert abs(b.benefit.attentive_delta - 3.766667) < TOL
    # Report-only: every other field, d, CIs, hybrid and v_bar included, is unchanged.
    assert dataclasses.replace(b.benefit, arm_r_floor=None, attentive_delta=None) == a.benefit
    np.testing.assert_array_equal(b.runs.acc_p, a.runs.acc_p)  # Arm R never joins a table
    np.testing.assert_array_equal(b.runs.acc_s, a.runs.acc_s)

    (row,) = benefit.benefit_table([b])
    assert row["arm_r_floor"] == b.benefit.arm_r_floor
    assert row["attentive_delta"] == b.benefit.attentive_delta
    (empty,) = benefit.benefit_table([a])
    assert empty["arm_r_floor"] is None and empty["attentive_delta"] is None
    # The names 04 §3.2 / §3.3 give, in §7.8's order: kNN ranks, attentive delta, Arm R floor,
    # then the fixed-horizon sensitivity delta_fix.
    assert benefit.BENEFIT_COLUMNS[-6:] == (
        "knn10_d",
        "knn20_d",
        "knn200_d",
        "attentive_delta",
        "arm_r_floor",
        "delta_fix",
    )
