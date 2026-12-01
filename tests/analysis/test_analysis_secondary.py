"""Secondary hypotheses H3 and H4, and anchor OK (plan Task 14).

Spec: prereg §5 (H3, H4 and the Q5 gloss), §10.5-§10.6; 04 §7.4-§7.6; 05 §8.1; digest B R21, R22,
G4 (RD-B4, H3 side), G5-G7 (RD-B5-RD-B7), G10, §6 T12 and T18; the controller rulings §2 and the
two parked Task-14 rulings (refused replicates; a complete cell with s_pooled = 0). Pinned numbers
are quoted from digest B §6 or the plan's Task 14 text, never re-derived; each test recomputes
them through ``jepa_mu.analysis.secondary`` and states its tolerance.
"""

import dataclasses
import math

import numpy as np
import pytest

from jepa_mu.analysis import benefit, frozen, secondary, stats
from jepa_mu.eval.protocol import KNN_KS
from jepa_mu.runner import plan

PRED = {r["cell_id"]: r for r in frozen.load_predictions()}
GRID = sorted(cid for cid, r in PRED.items() if r["role"] == "primary")  # the 24 grid cells
POS = plan.grid_cell_positions(plan.GRID_CELLS_PRE_G3)
NAN_KNN = dict.fromkeys(KNN_KS, math.nan)
TOL = 1e-6  # digest B §6 prints 6 decimals

# Per-run accuracy offsets (points) with SS_P + SS_S = 2 + 4 = 6, so s_pooled = 1 and a cell's d
# is its Δ; the probe-seed offsets average to 0, so they move only the bootstrap run means.
P_RUNS = np.array([-1.0, 0.0, 1.0])
S_RUNS = math.sqrt(0.4) * np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
PROBE = np.array([-0.05, 0.0, 0.05])


def runs_for(d: float) -> stats.CellRuns:
    """A complete cell whose d is ``d`` (to rounding): Δ = d points with s_pooled = 1."""
    return stats.CellRuns((70.0 + d + P_RUNS)[:, None] + PROBE, (70.0 + S_RUNS)[:, None] + PROBE)


def make_input(cid, runs, *, b=20, mu=None, position=None, dataset=None, backbone=None):
    """A ``CellInput`` for ``cid`` with its benefit bootstrapped at ``b`` (Task 11's code)."""
    p = PRED[cid]
    pos = POS[cid] if position is None else position
    ben = benefit.cell_benefit(
        runs,
        pos,
        cell_id=cid,
        flagged_k=0,
        delta_fix=None,
        knn_d=NAN_KNN,
        arm_r_floor=None,
        attentive_delta=None,
        b=b,
    )
    return benefit.CellInput(
        cell_id=cid,
        domain=p["domain"],
        dataset=p["dataset"] if dataset is None else dataset,
        backbone=p["backbone"] if backbone is None else backbone,
        position=pos,
        mu=float(p["unstable_count"]) if mu is None else mu,
        runs=runs,
        benefit=ben,
        row=p,
    )


# Per-domain interaction patterns with zero row and column sums, so a domain's own backbone means
# are exactly its alpha (H3b sees the alpha order) and the full grid's are too.
GAMMA = {
    "ts": np.array([[1.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]),
    "audio": np.array([[1.0, -1.0], [-2.0, 2.0], [1.0, -1.0]]),
    "tab": np.array([[1.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]),
}


def grid_d(alpha, beta, gamma_amp):
    """d per grid cell = 1 + alpha_b + beta_dataset + gamma_amp * GAMMA[domain][b, dataset]."""
    out = {}
    for dom in frozen.DOMAIN_ORDER:
        datasets = sorted({PRED[c]["dataset"] for c in GRID if PRED[c]["domain"] == dom})
        for j, ds in enumerate(datasets):
            for i, bb in enumerate(("b1", "b2", "b3")):
                cid = f"{ds}__{bb}"
                out[cid] = 1.0 + alpha[bb] + beta.get(ds, 0.0) + gamma_amp * GAMMA[dom][i, j]
    return out


def grid_cells(d_by_cell, *, b=20):
    return [make_input(cid, runs_for(d), b=b) for cid, d in d_by_cell.items()]


BETA = {
    "adult": -1.5,
    "audiomnist": 1.0,
    "elecdev": 0.5,
    "forda": -0.5,
    "helena": 1.5,
    "jannis": 0.0,
    "pendigits": -1.0,
    "sc35": 2.0,
}
MATCH = {"b1": 0.0, "b2": 2.0, "b3": 1.0}  # descending b2, b3, b1: the T_b order
MISMATCH = {"b1": 2.0, "b2": 1.0, "b3": 0.0}


# --------------------------------------------------------------------------- H3 (RD-B5, RD-B6)


def test_rd_b5_b6_h3_t18():
    """B T18: at MS_B 0.447819, MS_D 1.106164, MS_BC 1.490517 (n_b 3, n_d 8, so the EMS
    coefficients are coef_b = n_d = 8 and coef_d = n_b = 3), v-bar 3.089428 (Var*(d*), the
    rejected reading) zeroes every component, so H3 is not estimable; the filed v-bar 0.359567
    (RD-B5) gives sigma2_BC 1.13095 > 0 = sigma2_B + sigma2_D, so falsified."""
    ms = (0.447819, 1.106164, 1.490517)
    orders = dict.fromkeys(frozen.DOMAIN_ORDER, "match")  # (b) cannot be what decides
    r1 = stats.h3_components(*ms, 3.089428, 8, 3)
    assert r1["zeroed"] == ("sigma2_b", "sigma2_d", "sigma2_bc")
    assert secondary._h3_verdict(r1, orders, h1_pass=True) == "not_estimable"
    r2 = stats.h3_components(*ms, 0.359567, 8, 3)
    assert r2["sigma2_bc"] == pytest.approx(1.13095, abs=1e-5)  # pinned to 5 dp
    assert r2["zeroed"] == ("sigma2_b", "sigma2_d")
    assert secondary._h3_verdict(r2, orders, h1_pass=False) == "falsified"


def _t18_cells():
    """digest B's ``s5_h3.py`` grid, ported: a 3 x 8 synthetic grid (rng 11), cell (b, c) at
    analysis-1 position 8b + c. Columns map to the 8 grid datasets in byte order."""
    g = np.random.default_rng(11)
    nb, nd = 3, 8
    alpha = np.array([-0.3, 0.4, 0.0])
    beta = g.normal(0, 0.5, nd)
    gamma = g.normal(0, 0.8, (nb, nd))
    datasets = sorted({PRED[c]["dataset"] for c in GRID})
    cells = []
    for b in range(nb):
        for c in range(nd):
            true = 1.5 + alpha[b] + beta[c] + gamma[b, c]
            rp = 70 + true + g.normal(0, 1.5, 3)
            rs = 70 + g.normal(0, 1.5, 5)
            p = rp[:, None] + g.normal(0, 0.3, (3, 3))
            s = rs[:, None] + g.normal(0, 0.3, (5, 3))
            cid = f"{datasets[c]}__b{b + 1}"
            runs = stats.CellRuns(p, s)
            cells.append(make_input(cid, runs, b=frozen.B_MAIN, position=8 * b + c))
    return cells


@pytest.mark.slow
def test_rd_b5_b6_h3_t18_full_pipeline():
    """B T18 end to end: the per-cell benefits (analysis 1, B = 10,000) give the pinned mean
    squares and v-bar; RD-B5's v-bar makes H3 falsified, the rejected Var*(d*) not estimable."""
    cells = _t18_cells()
    res = secondary.h3(cells, h1_pass=False)
    assert res.mean_squares["ms_b"] == pytest.approx(0.447819, abs=TOL)
    assert res.mean_squares["ms_d"] == pytest.approx(1.106164, abs=TOL)
    assert res.mean_squares["ms_bc"] == pytest.approx(1.490517, abs=TOL)
    assert (res.n_b, res.n_d) == (3, 8)
    assert res.v_bar == pytest.approx(0.359567, abs=TOL)
    assert res.components["sigma2_bc"] == pytest.approx(1.13095, abs=1e-5)
    assert res.components["sigma2_b"] == res.components["sigma2_d"] == 0.0
    assert res.zeroed == ("sigma2_b", "sigma2_d")
    assert res.share == 0.0 and res.verdict == "falsified"
    assert res.incomplete == () and res.degenerate == ()
    # The rejected reading R1: v-bar = mean Var*(d*), the same cells otherwise.
    r1 = [
        dataclasses.replace(c, benefit=dataclasses.replace(c.benefit, v_bar=c.benefit.var_d_boot))
        for c in cells
    ]
    res1 = secondary.h3(r1, h1_pass=False)
    assert res1.v_bar == pytest.approx(3.089428, abs=TOL)
    assert res1.zeroed == ("sigma2_b", "sigma2_d", "sigma2_bc")
    assert math.isnan(res1.share) and res1.verdict == "not_estimable"


def test_rd_b6_verdict_table():
    """RD-B6, one case per clause: pass iff (a) AND (b) >= 2 of 3; falsified iff the interaction
    dominates OR (>= 2 mismatches AND H1 passes); not estimable iff every component is 0 and (b)
    does not falsify; else not supported."""

    def comp(b, d, bc):
        return {"sigma2_b": b, "sigma2_d": d, "sigma2_bc": bc}

    def order(*o):
        return dict(zip(frozen.DOMAIN_ORDER, o, strict=True))

    m3 = order("match", "match", "match")
    m2 = order("match", "mismatch", "match")
    m1 = order("mismatch", "match", "mismatch")
    v = secondary._h3_verdict
    assert v(comp(0.5, 0.3, 0.2), m2, h1_pass=False) == "pass"
    assert v(comp(0.3, 0.3, 0.4), m3, h1_pass=True) == "pass"  # share exactly 0.60 passes
    assert v(comp(0.3, 0.3, 0.4), m1, h1_pass=False) == "not_supported"  # (b) fails, no H1
    assert v(comp(0.3, 0.3, 0.4), m1, h1_pass=True) == "falsified"  # (b) falsifies under H1
    assert v(comp(0.1, 0.1, 0.3), m3, h1_pass=False) == "falsified"  # interaction-dominated
    assert v(comp(0.25, 0.25, 0.5), m3, h1_pass=False) == "not_supported"  # equal is not >
    assert v(comp(0.0, 0.0, 0.0), m3, h1_pass=True) == "not_estimable"
    assert v(comp(0.0, 0.0, 0.0), m1, h1_pass=False) == "not_estimable"
    assert v(comp(0.0, 0.0, 0.0), m1, h1_pass=True) == "falsified"  # (b) still falsifies
    # An undefined order (a backbone with no usable cell) is neither a match nor a mismatch.
    und = order("mismatch", "undefined", "undefined")
    assert v(comp(0.3, 0.3, 0.4), und, h1_pass=True) == "not_supported"
    # The clauses read the zeroed components: raw (-0.05, -0.133, -0.1) would put sigma2_BC
    # above the main effects, but all three are estimated as 0, so H3 is not estimable.
    zero = stats.h3_components(0.1, 0.1, 0.5, 0.6, 8, 3)
    assert zero["raw"]["sigma2_bc"] > zero["raw"]["sigma2_b"] + zero["raw"]["sigma2_d"]
    assert v(zero, m3, h1_pass=False) == "not_estimable"

    # End to end, on synthetic grids whose components and orders are known by construction.
    def run(alpha, beta, amp, h1_pass):
        return secondary.h3(grid_cells(grid_d(alpha, beta, amp)), h1_pass=h1_pass, b=20)

    res = run(MATCH, BETA, 0.05, False)
    assert res.verdict == "pass" and res.share > 0.99
    assert res.order_match == dict.fromkeys(frozen.DOMAIN_ORDER, True)
    assert res.alpha["ts"]["b2"] > res.alpha["ts"]["b3"] > res.alpha["ts"]["b1"]
    assert sum(res.shares.values()) == pytest.approx(1.0, abs=1e-12)
    assert res.share_ci[0] <= res.share_ci[1]
    assert run(MISMATCH, BETA, 0.05, True).verdict == "falsified"
    res = run(MISMATCH, BETA, 0.05, False)
    assert res.verdict == "not_supported" and res.share > 0.99
    assert not res.interaction_dominated
    assert res.order_match == dict.fromkeys(frozen.DOMAIN_ORDER, False)
    res = run({"b1": 0.0, "b2": 0.02, "b3": 0.01}, {}, 2.0, False)
    assert res.verdict == "falsified"
    assert res.components["sigma2_bc"] > res.components["sigma2_b"] + res.components["sigma2_d"]
    assert res.interaction_dominated  # R-T20a: the falsifier, filed for the scorecard's row 6
    tiny_match = {"b1": 0.0, "b2": 0.002, "b3": 0.001}
    tiny_mismatch = {"b1": 0.002, "b2": 0.001, "b3": 0.0}
    res = run(tiny_match, {}, 0.05, True)
    assert res.zeroed == ("sigma2_b", "sigma2_d", "sigma2_bc")
    assert res.verdict == "not_estimable" and math.isnan(res.share)
    assert run(tiny_mismatch, {}, 0.05, False).verdict == "not_estimable"
    assert run(tiny_mismatch, {}, 0.05, True).verdict == "falsified"


def test_h3b_order_tie_is_mismatch():
    """pr Q5: (b) matches iff the descending order of α̂_b is T_b's (b2, b3, b1); an exact float
    tie has no order and is a mismatch; a domain missing a backbone has no 3-rank order at all."""
    beta = {"elecdev": 0.0, "forda": 0.4, "pendigits": -0.3}
    keys = [(bb, ds) for bb in ("b1", "b2", "b3") for ds in beta]

    def with_alpha(a):  # a TS-shaped 3 x 3 grid, d = alpha_b + beta_dataset
        return {k: a[k[0]] + beta[k[1]] for k in keys}

    assert secondary._backbone_order(with_alpha(MATCH))[0] == "match"
    assert secondary._backbone_order(with_alpha(MISMATCH))[0] == "mismatch"
    tie = secondary._backbone_order(with_alpha({"b1": 0.0, "b2": 1.0, "b3": 1.0}))
    assert tie[0] == "mismatch" and tie[1]["b2"] == tie[1]["b3"]
    # Unbalanced (one cell left out): the additive fit's effects, which still recover alpha.
    short = with_alpha(MATCH)
    del short[("b2", "forda")]
    o, alpha = secondary._backbone_order(short)
    assert o == "match"
    assert alpha["b2"] - alpha["b1"] == pytest.approx(2.0, abs=1e-12)
    assert sum(alpha.values()) == pytest.approx(0.0, abs=1e-12)
    no_b3 = {k: v for k, v in with_alpha(MATCH).items() if k[0] != "b3"}
    assert secondary._backbone_order(no_b3) == ("undefined", {})


def test_h3_requires_explicit_h1_verdict():
    cells = grid_cells(grid_d(MATCH, BETA, 0.05))
    for bad in (1, None, "pass"):
        with pytest.raises(TypeError, match="h1_pass"):
            secondary.h3(cells, h1_pass=bad, b=2)
    anchor = make_input("cifar100__b1", runs_for(0.5))
    with pytest.raises(ValueError, match="not a grid domain"):
        secondary.h3([*cells, anchor], h1_pass=False, b=2)


# --------------------------------------------------------------------------- H3 draws (RD-B2)


def hand_h3(cells, b, v_bar, layout):
    """Hand-sequenced ``analysis_rng(4)``: every complete cell resampled in domain, then cell_id,
    order (RD-B2); ``layout`` are the cells whose d* enters the 3 x 8 decomposition (all 24, or
    23 with the missing cell's mean squares from Yates' formulas and Henderson III's EMS
    coefficients 7.5 and 20/7). Returns the main-effect share per kept replicate, the number of
    discarded replicates (a layout cell with s* = 0) and, of those, how many had every d* finite
    (Δ* = 0 at s* = 0, G10's d* = 0), which a screen on finite d* alone would have kept."""
    order = sorted(
        (c for c in cells if c.benefit.complete),
        key=lambda c: (frozen.DOMAIN_ORDER.index(c.domain), c.cell_id),
    )
    where = {c.cell_id: (c.backbone, c.dataset) for c in cells}
    rows, cols = ["b1", "b2", "b3"], sorted(BETA)
    missing = [(r, c) for r in rows for c in cols if (r, c) not in {where[x] for x in layout}]
    rng = stats.analysis_rng(4)
    shares, discarded, finite_d = [], 0, 0
    for _ in range(b):
        d_star, s_star = {}, {}
        for c in order:
            rep = stats.resample_cell(rng, c.runs)
            # X10b/X10c: per-run means exact on a constant probe row, d* the one cell_d.
            rp, rs = stats.arm_mean(rep.acc_p), stats.arm_mean(rep.acc_s)
            s_star[c.cell_id] = stats.pooled_sd(rp, rs)
            d_star[c.cell_id] = stats.cell_d(rp, rs)
        if not all(s_star[cid] > 0 for cid in layout):
            discarded += 1
            finite_d += all(math.isfinite(d_star[cid]) for cid in layout)
            continue
        used = {where[cid]: d_star[cid] for cid in layout}
        if not missing:
            y = np.array([[used[(r, c)] for c in cols] for r in rows])
            e = stats.ems_decomposition(y, v_bar)
        else:
            (miss,) = missing
            e = stats.h3_components(*yates_mean_squares(used, rows, cols, miss), v_bar, 7.5, 20 / 7)
        main = e["sigma2_b"] + e["sigma2_d"]
        shares.append(main / (main + e["sigma2_bc"]))
    return shares, discarded, finite_d


def test_rd_b2_h3_draw_order_and_discards():
    """RD-B2 (id 4): no dataset draw, every complete cell resampled in domain then cell_id order
    whatever the input order. Ruling 1: a replicate in which a layout cell has s* = 0 is counted
    and discarded, never a crash, whether its d* is +-inf (Δ* != 0) or G10's 0 (Δ* = 0): there
    is no d scale in that replicate, the full-data rule for s_pooled = 0. One cell's runs make
    s* = 0 in about 1 replicate in 10, mostly with Δ* = 0. Its runs sit at 25.61, where X10b's
    exact zeros matter: the plain means of equal runs leave an ulp of residue there."""
    d = grid_d(MATCH, BETA, 0.3)
    cells = grid_cells(d)
    risky = "forda__b2"
    i = next(k for k, c in enumerate(cells) if c.cell_id == risky)
    p = np.repeat(np.array([25.61, 25.61, 26.61])[:, None], 3, axis=1)  # two P runs at 25.61
    s = np.repeat(np.array([25.61, 25.61, 25.61, 25.61, 26.61])[:, None], 3, axis=1)  # four S
    cells[i] = make_input(risky, stats.CellRuns(p, s))
    assert cells[i].benefit.s_pooled > 0  # not degenerate on the full data
    shuffled = cells[::-1]
    b = 60
    res = secondary.h3(shuffled, h1_pass=False, b=b)
    v_bar = math.fsum(c.benefit.v_bar for c in cells) / len(cells)
    assert res.v_bar == pytest.approx(v_bar, abs=1e-15)
    shares, discarded, finite_d = hand_h3(cells, b, res.v_bar, [c.cell_id for c in cells])
    assert discarded > 0 and res.discarded_replicates == discarded
    assert finite_d > 0  # a screen on finite d* alone would have kept these replicates
    assert res.undefined_share_replicates == 0
    want = (stats.pctl(shares, 2.5), stats.pctl(shares, 97.5))
    assert res.share_ci == pytest.approx(want, abs=1e-12)
    assert 0 < sum(res.order_match_rate.values()) <= 3


# --------------------------------------------------------------------------- H3 RD-B4 and ruling 2


def yates_mean_squares(d, rows, cols, missing):
    """The classical missing-plot estimates for one empty cell of a two-way layout without
    replication (Yates): the residual MS of the completed grid on one df fewer, and each main
    effect's SS less its bias [B - (t - 1) x]² / (t (t - 1)). An independent check of the
    least-squares mean squares."""
    t, nb_ = len(rows), len(cols)
    mi, mj = rows.index(missing[0]), cols.index(missing[1])
    y = np.array([[d.get((r, c), math.nan) for c in cols] for r in rows])
    row_t, col_t, total = np.nansum(y[mi]), np.nansum(y[:, mj]), np.nansum(y)
    x = (t * row_t + nb_ * col_t - total) / ((t - 1) * (nb_ - 1))
    y[mi, mj] = x
    m, rb, cb = y.mean(), y.mean(axis=1), y.mean(axis=0)
    ss_res = ((y - rb[:, None] - cb[None, :] + m) ** 2).sum()
    ss_b = nb_ * ((rb - m) ** 2).sum() - (col_t - (t - 1) * x) ** 2 / (t * (t - 1))
    ss_d = t * ((cb - m) ** 2).sum() - (row_t - (nb_ - 1) * x) ** 2 / (nb_ * (nb_ - 1))
    return ss_b / (t - 1), ss_d / (nb_ - 1), ss_res / ((t - 1) * (nb_ - 1) - 1)


def test_rd_b4_h3_without_incomplete():
    """RD-B4: an incomplete cell is excluded from the mean squares (the least-squares additive fit
    on the cells that remain, checked against Yates' missing-plot formulas), listed in
    ``incomplete``, and draws nothing: the result equals the grid without it. The components
    solve the unbalanced layout's expected mean squares (Henderson III, R-T14b): with N = 23
    cells of 3 x 8, k_B = (N - n_D)/(n_B - 1) = 7.5 and k_D = (N - n_B)/(n_D - 1) = 20/7."""
    d = grid_d(MATCH, BETA, 0.3)
    full = grid_cells(d)
    x = "forda__b2"
    short = stats.CellRuns(runs_for(d[x]).acc_p[:2], runs_for(d[x]).acc_s)  # one P run lost
    cells = [make_input(x, short) if c.cell_id == x else c for c in full]
    without = [c for c in full if c.cell_id != x]
    res = secondary.h3(cells, h1_pass=False, b=15)
    assert res.incomplete == (x,)
    assert (res.n_b, res.n_d) == (3, 8)
    used = {(c.backbone, c.dataset): c.benefit.d for c in without}
    rows, cols = ["b1", "b2", "b3"], sorted({c.dataset for c in full})
    want = yates_mean_squares(used, rows, cols, ("b2", "forda"))
    got = (res.mean_squares["ms_b"], res.mean_squares["ms_d"], res.mean_squares["ms_bc"])
    assert got == pytest.approx(want, abs=1e-12)
    # Henderson III's coefficients, not the full grid's n_D = 8 and n_B = 3.
    assert res.coef_b == 7.5 and res.coef_d == pytest.approx(20 / 7, abs=1e-15)
    ms_b, ms_d, ms_bc = got
    assert res.raw["sigma2_b"] == pytest.approx((ms_b - ms_bc) / 7.5, abs=1e-15)
    assert res.raw["sigma2_d"] == pytest.approx((ms_d - ms_bc) * 7 / 20, abs=1e-15)
    assert res.raw["sigma2_bc"] == pytest.approx(ms_bc - res.v_bar, abs=1e-15)
    v_bar = math.fsum(c.benefit.v_bar for c in without) / len(without)
    assert res.v_bar == pytest.approx(v_bar, abs=1e-15)
    # It draws nothing: every field equals the grid without the cell, except the disclosure.
    alone = secondary.h3(without, h1_pass=False, b=15)
    assert dataclasses.replace(res, incomplete=()) == alone
    # The least-squares path reduces to the balanced estimator (Task 6's) on a full grid.
    bal = {(c.backbone, c.dataset): c.benefit.d for c in full}
    ls = secondary._unbalanced_mean_squares(bal)
    grid = np.array([[bal[(r, c)] for c in cols] for r in rows])
    ems = stats.ems_decomposition(grid, 0.0)
    for k in ("ms_b", "ms_d", "ms_bc", "n_b", "n_d"):
        assert ls[k] == pytest.approx(ems[k], abs=1e-12), k
    assert (ls["coef_b"], ls["coef_d"]) == (ems["n_d"], ems["n_b"])  # k_B = n_D, k_D = n_B
    bal_res = secondary.h3(full, h1_pass=False, b=2)
    assert (bal_res.coef_b, bal_res.coef_d) == (8, 3)


@pytest.mark.parametrize("delta", [1.0, 0.0])
def test_h3_complete_cell_with_zero_s_pooled(delta):
    """Ruling 2: a complete cell whose 8 runs are identical has s_pooled = 0, so d = +inf (or
    0.0 at Δ = 0, G10) and v-bar NaN. It is counted in ``degenerate``, kept out of v-bar and of
    the mean squares, and still draws (it is a complete grid cell, RD-B2). Its label is
    ``unresolvable``, which is what tells it apart from an incomplete cell once NaN is written."""
    d = grid_d(MATCH, BETA, 0.3)
    full = grid_cells(d)
    x = "elecdev__b1"  # the first cell drawn (ts, then cell_id order)
    p = np.full((3, 3), 70.0 + delta)
    s = np.full((5, 3), 70.0)
    cells = [make_input(x, stats.CellRuns(p, s)) if c.cell_id == x else c for c in full]
    ben = cells[0].benefit
    assert ben.complete and ben.s_pooled == 0.0 and math.isnan(ben.v_bar)
    assert ben.d == (math.inf if delta else 0.0) and ben.label == "unresolvable"
    res = secondary.h3(cells, h1_pass=False, b=12)
    assert res.degenerate == (x,) and res.incomplete == ()
    others = [c for c in cells if c.cell_id != x]
    v_bar = math.fsum(c.benefit.v_bar for c in others) / len(others)
    assert res.v_bar == pytest.approx(v_bar, abs=1e-15)
    used = {(c.backbone, c.dataset): c.benefit.d for c in others}
    want = yates_mean_squares(used, ["b1", "b2", "b3"], sorted(BETA), ("b1", "elecdev"))
    got = (res.mean_squares["ms_b"], res.mean_squares["ms_d"], res.mean_squares["ms_bc"])
    assert got == pytest.approx(want, abs=1e-12)
    assert res.n_d == 8
    # It consumed its draws: the others' replicates are those of a stream that resamples it
    # first (hand-sequenced), not those of a grid without it.
    layout = [c.cell_id for c in others]
    shares, discarded, _ = hand_h3(cells, 12, res.v_bar, layout)
    assert res.discarded_replicates == discarded
    assert res.share_ci == pytest.approx(
        (stats.pctl(shares, 2.5), stats.pctl(shares, 97.5)), abs=1e-12
    )
    skipped, _, _ = hand_h3(others, 12, res.v_bar, layout)
    assert res.share_ci != pytest.approx((stats.pctl(skipped, 2.5), stats.pctl(skipped, 97.5)))


def test_rd_b4_cell_listings_in_byte_order():
    """RD-B4: the cells left out are listed by cell_id in byte order, as H1 and H2 list them
    (Task 13), not in the draw order (domain first): TS's forda sorts after tab's adult."""
    d = grid_d(MATCH, BETA, 0.3)
    flat = np.full((3, 3), 70.0), np.full((5, 3), 70.0)  # s_pooled = 0, Δ = 0
    cells = []
    for c in grid_cells(d):
        if c.cell_id in ("forda__b2", "adult__b1"):
            r = runs_for(d[c.cell_id])
            c = make_input(c.cell_id, stats.CellRuns(r.acc_p[:2], r.acc_s))  # incomplete
        elif c.cell_id in ("pendigits__b3", "helena__b1"):
            c = make_input(c.cell_id, stats.CellRuns(*flat))  # degenerate
        cells.append(c)
    res = secondary.h3(cells, h1_pass=False, b=2)
    assert res.incomplete == ("adult__b1", "forda__b2")
    assert res.degenerate == ("helena__b1", "pendigits__b3")
    slopes = {cid: [0.1 * mu_rank(cid)] * 3 for cid in GRID}
    assert secondary.h4(cells, slopes, b=2).incomplete == ("adult__b1", "forda__b2")


# --------------------------------------------------------------------------- anchor OK


def test_anchor_ok_t12():
    """B T12: slopes [0.8, 1.3, 2.1] at analysis_rng(9, 6) give the CI [0.8000000000000002, 2.1]
    (lower bound = the minimum slope: P(all 3 draws are it) = 1/27 > 0.025), so OK."""
    res = secondary.anchor_ok({"cifar100__b1": [0.8, 1.3, 2.1]}, {"cifar100__b1": 6})
    lo, hi = res.ci["cifar100__b1"]
    assert lo == pytest.approx(0.8000000000000002, abs=1e-12)
    assert hi == pytest.approx(2.1, abs=1e-12)
    assert res.ok is True and res.mc_fragile == {"cifar100__b1": False}
    # Both anchor cells must lie above 0; each cell keeps its own stream (position 7 for b3).
    both = secondary.anchor_ok(
        {"cifar100__b1": [0.8, 1.3, 2.1], "cifar100__b3": [-0.2, 0.9, 1.1]},
        {"cifar100__b1": 6, "cifar100__b3": 7},
    )
    assert both.ci["cifar100__b1"] == res.ci["cifar100__b1"]
    assert both.ci["cifar100__b3"][0] <= 0 and both.ok is False
    # "Above 0" is strict (closure Q2): a lower bound of exactly 0 is not OK.
    zero = secondary.anchor_ok({"cifar100__b1": [0.0, 1.3, 2.1]}, {"cifar100__b1": 6})
    assert zero.ci["cifar100__b1"][0] == 0.0 and zero.ok is False
    with pytest.raises(ValueError, match="no anchor cell"):
        secondary.anchor_ok({}, {})
    with pytest.raises(ValueError, match="3 finite"):
        secondary.anchor_ok({"cifar100__b1": [0.8, 1.3]}, {"cifar100__b1": 6})
    # Only the anchor cells (plan.GRID_ANCHORS) are anchors, and each needs its position.
    with pytest.raises(ValueError, match="not anchor cells"):
        secondary.anchor_ok({"adult__b1": [0.8, 1.3, 2.1]}, {"adult__b1": 6})
    with pytest.raises(ValueError, match="no position"):
        secondary.anchor_ok(
            {"cifar100__b1": [0.8, 1.3, 2.1], "cifar100__b3": [0.8, 1.3, 2.1]},
            {"cifar100__b1": 6},
        )


def test_mc_fragile_band():
    """RD-B2: a decisive bound is MC-fragile iff the sorted replicates at the order-statistic
    band's two ranks ([219, 281] at 2.5% for B = 10,000) give different answers to the bound's
    own decision, here "> 0" (L1/L2 fail at <= 0, anchor OK at > 0): s[lo] <= 0 < s[hi].
    Report only."""
    lo, hi = stats.order_band(10_000, 0.025)
    assert (lo, hi) == (219, 281)
    v = np.arange(10_000, dtype=float)
    frag = secondary._mc_fragile
    above = secondary._above_zero
    assert frag(v - v[250], above) is True
    assert frag(v - v[lo], above) is True  # s[lo] = 0 decides "<= 0", s[hi] > 0 does not
    assert frag(v - v[hi - 1], above) is True
    assert frag(v - v[hi], above) is False  # s[hi] = 0: both ends decide "<= 0"
    assert frag(v - v[lo - 1], above) is False
    assert frag(v - v[hi + 1], above) is False
    assert frag(np.zeros(10_000), above) is False  # a degenerate distribution cannot flip
    assert frag(v - v[lo] + 1e-12, above) is True  # RD-B9: s[lo] = 1e-12 ties 0, so "<= 0"
    assert frag(np.array([1.0]), above) is False
    assert frag(np.array([]), above) is False


# --------------------------------------------------------------------------- H4 (RD-B7)


def mu_rank(cid):
    """The 1-based rank of the filed μ within the cell's domain (all distinct)."""
    dom = PRED[cid]["domain"]
    mus = sorted(float(PRED[c]["unstable_count"]) for c in GRID if PRED[c]["domain"] == dom)
    return mus.index(float(PRED[cid]["unstable_count"])) + 1


def h4_case(slope_of, d_of, *, b=30):
    """Grid cells with d = d_of(cid) and seed-constant slopes slope_of(cid)."""
    cells = [make_input(cid, runs_for(d_of(cid))) for cid in GRID]
    slopes = {cid: [slope_of(cid)] * 3 for cid in GRID}
    return secondary.h4(cells, slopes, b=b)


PERM9 = [5, 9, 1, 7, 3, 6, 2, 4, 8]  # rho with 1..9 is -1/30: |rho| < 0.1
PERM6 = [2, 1, 4, 3, 6, 5]  # rho with 1..6 is 29/35 < 0.9
PERM9_SHIFT = [3, 1, 2, 6, 4, 5, 9, 7, 8]  # rho with 1..9 is 0.85 < 0.9


def test_rd_b7_h4_outcomes():
    """RD-B7: pass iff L1 holds in all 3 domains AND mediation holds or is uninformative in every
    domain; L1 fails -> scoping null; L1 holds and L2 fails -> mechanism null; the localizing
    outcome is reported per domain even when the verdict is pass (the tree rows overlap)."""
    rank = mu_rank
    # Pass: slope and d both increase with μ in every domain.
    res = h4_case(lambda c: float(rank(c)), lambda c: 2.0 * rank(c))
    assert res.verdict == "pass"
    assert res.l1 == dict.fromkeys(frozen.DOMAIN_ORDER, "holds")
    assert res.l1_rho == dict.fromkeys(frozen.DOMAIN_ORDER, 1.0)
    assert all(lo > 0 for lo, _ in res.l1_ci.values())
    assert res.mediation == dict.fromkeys(frozen.DOMAIN_ORDER, "holds")
    assert res.localizing == dict.fromkeys(frozen.DOMAIN_ORDER, None)
    assert res.mu_beats_trajectory is False and res.incomplete == ()
    assert res.sign_agree == dict.fromkeys(frozen.DOMAIN_ORDER, True)

    # Scoping null: in TS the slope falls with μ, so L1 fails there.
    res = h4_case(
        lambda c: -float(rank(c)) if PRED[c]["domain"] == "ts" else float(rank(c)),
        lambda c: 2.0 * rank(c),
    )
    assert res.l1["ts"] == "fails" and res.localizing["ts"] == "scoping_null"
    assert res.verdict == "scoping_null"

    # L1 fails on its lower bound alone: TS's datasets are separated in μ (pendigits < elecdev
    # < forda), and the slope rises between datasets but falls within each, so rho = 0.8 >= 0.7
    # while a replicate that picks one dataset 3 times (1/9 > 2.5%) has rho* = -1.
    def slope_within_reversed(c):
        r = rank(c)
        return float(3 * ((r - 1) // 3) + 3 - (r - 1) % 3) if PRED[c]["domain"] == "ts" else r

    res = h4_case(slope_within_reversed, lambda c: 2.0 * rank(c), b=60)
    assert res.l1_rho["ts"] == pytest.approx(0.8, abs=1e-12) and res.l1_ci["ts"][0] <= 0
    assert res.l1["ts"] == "fails" and res.verdict == "scoping_null"

    # Scoping is read before mechanism: TS's L1 fails while tab's holds with L2 failing.
    res = h4_case(
        lambda c: -float(rank(c)) if PRED[c]["domain"] == "ts" else float(rank(c)),
        lambda c: -2.0 * rank(c) if PRED[c]["domain"] == "tab" else 2.0 * rank(c),
    )
    assert res.localizing == {"ts": "scoping_null", "audio": None, "tab": "mechanism_null"}
    assert res.verdict == "scoping_null"

    # Mechanism null: L1 holds in TS but d falls with the slope (L2 fails); audio's slopes are
    # constant, so its L1 is undefined (neither clause) and pass is out of reach.
    res = h4_case(
        lambda c: 0.5 if PRED[c]["domain"] == "audio" else float(rank(c)),
        lambda c: -2.0 * rank(c) if PRED[c]["domain"] == "ts" else 2.0 * rank(c),
    )
    assert res.l1["ts"] == "holds" and res.l2["ts"] == "fails"
    assert res.l1["audio"] == "undefined" and math.isnan(res.l1_rho["audio"])
    # RD-B7: mediation is also undefined when rho(slope, d) is NaN (rho(mu, d) = 1 is informative).
    assert math.isnan(res.l2_rho["audio"]) and res.rho_mu_d["audio"] == pytest.approx(1.0)
    assert res.mediation["audio"] == "undefined"
    assert res.localizing == {"ts": "mechanism_null", "audio": None, "tab": None}
    assert res.verdict == "mechanism_null"

    # Uninformative counts as holding: tab's d is unrelated to μ (|rho(μ, d)| < 0.1).
    def d_unrelated(c):
        r = rank(c)
        return 2.0 * (PERM9[r - 1] if PRED[c]["domain"] == "tab" else r)

    res = h4_case(lambda c: float(rank(c)), d_unrelated)
    assert abs(res.rho_mu_d["tab"]) < 0.1
    assert res.mediation["tab"] == "uninformative" and res.verdict == "pass"
    assert res.localizing["tab"] == "mechanism_null"  # L2 fails there: reported alongside

    # "μ consistently beats the trajectory": mediation fails in every informative domain, with
    # at least 2 informative domains (B R22). The slope ranks are shuffled against μ = d.
    def slope_shuffled(c):
        r, dom = rank(c), PRED[c]["domain"]
        return float(PERM6[r - 1] if dom == "audio" else PERM9_SHIFT[r - 1])

    res = h4_case(slope_shuffled, lambda c: 2.0 * rank(c))
    assert res.mediation == dict.fromkeys(frozen.DOMAIN_ORDER, "fails")
    assert res.mu_beats_trajectory is True and res.verdict != "pass"


def hand_h4_replicate(rng, cells, slopes):
    """Hand-sequenced replicate of ``analysis_rng(5)`` (RD-B2, ids 2/5/6/7): per domain, pick the
    datasets that have a complete cell (byte order; RD-B4/I14, as Task 13's clusters), then each
    copy's complete cells b1, b2, b3, each one ip, jp, iS, jS; the slope* and d* of a cell both
    come from that one ip."""
    out = {}
    for dom in frozen.DOMAIN_ORDER:
        dcells = [c for c in cells if c.domain == dom]
        datasets = sorted({c.dataset for c in dcells if c.benefit.complete}, key=str.encode)
        pick = rng.integers(0, len(datasets), len(datasets)) if datasets else []
        rows = []
        for k in pick:
            for c in sorted(
                (c for c in dcells if c.dataset == datasets[k] and c.benefit.complete),
                key=lambda c: c.backbone,
            ):
                ip = rng.integers(0, 3, 3)
                jp = rng.integers(0, 3, (3, 3))
                i_s = rng.integers(0, 5, 5)
                j_s = rng.integers(0, 3, (5, 3))
                rp = stats.arm_mean(c.runs.acc_p[ip[:, None], jp])
                rs = stats.arm_mean(c.runs.acc_s[i_s[:, None], j_s])
                d = float(stats.cell_d(rp, rs))
                slope = float(np.asarray(slopes[c.cell_id], dtype=float)[ip].mean())
                rows.append((c.cell_id, c.mu, slope, d))
        out[dom] = rows
    return out


def _h4_grid(incomplete=("forda__b2",)):
    """The grid with d rising in μ and seed-varying slopes; each ``incomplete`` cell has lost
    one P run, so it draws nothing (RD-B4)."""
    short = stats.CellRuns(runs_for(1.0).acc_p[:2], runs_for(1.0).acc_s)
    cells = [
        make_input(cid, short if cid in incomplete else runs_for(0.4 * mu_rank(cid)))
        for cid in GRID
    ]
    slopes = {cid: [0.1 * mu_rank(cid) + o for o in (0.0, 0.35, -0.2)] for cid in GRID}
    return cells, slopes


def test_rd_b2_h4_shared_ip():
    """RD-B2 (I11, id 5): in replicate 0 each cell's slope* and d* are recomputed from the same
    ip draw, equal to a hand-sequenced consumption of analysis_rng(5); the incomplete cell draws
    nothing and is not ranked."""
    cells, slopes = _h4_grid()
    layout = secondary._h4_layout(cells[::-1], slopes)
    got = secondary._h4_replicate(stats.analysis_rng(5), layout)
    want = hand_h4_replicate(stats.analysis_rng(5), cells, slopes)
    assert set(got) == set(want) == set(frozen.DOMAIN_ORDER)
    for dom in frozen.DOMAIN_ORDER:
        assert [r[0] for r in got[dom]] == [r[0] for r in want[dom]], dom
        assert np.array([r[1:] for r in got[dom]], dtype=float) == pytest.approx(
            np.array([r[1:] for r in want[dom]], dtype=float), abs=1e-12
        )
    assert all(r[0] != "forda__b2" for r in got["ts"])
    # One replicate through the public function: its CIs are that replicate's correlations.
    res = secondary.h4(cells, slopes, b=1)
    for dom in frozen.DOMAIN_ORDER:
        mu, sl, d = (np.array([r[k] for r in want[dom]]) for k in (1, 2, 3))
        rho = stats.spearman(mu, sl)
        assert res.l1_ci[dom] == pytest.approx((rho, rho), abs=1e-12)
        rho2 = stats.spearman(sl, d)
        assert res.l2_ci[dom] == pytest.approx((rho2, rho2), abs=1e-12)
    assert res.incomplete == ("forda__b2",)


def test_rd_b4_h4_incomplete_cell_draws_nothing():
    """RD-B4: the incomplete cell is dropped from every H4 rank statistic and draws nothing, so
    the result equals the grid without it, except the disclosure."""
    cells, slopes = _h4_grid()
    res = secondary.h4(cells, slopes, b=25)
    without = [c for c in cells if c.cell_id != "forda__b2"]
    alone = secondary.h4(without, slopes, b=25)
    assert dataclasses.replace(res, incomplete=()) == alone


def test_rd_b4_h4_empty_dataset_leaves_resampling():
    """RD-B4/I14 (R-T14a): a dataset whose cells are all incomplete leaves the dataset draw
    before any draw, as in H1 (Task 13's clusters): TS then picks over its 2 other datasets,
    exactly as on the grid without pendigits."""
    gone = ("pendigits__b1", "pendigits__b2", "pendigits__b3")
    cells, slopes = _h4_grid(incomplete=gone)
    without = [c for c in cells if c.cell_id not in gone]
    res = secondary.h4(cells, slopes, b=25)
    assert res.incomplete == gone
    assert dataclasses.replace(res, incomplete=()) == secondary.h4(without, slopes, b=25)
    ts = secondary._h4_layout(cells, slopes)[0]
    assert [ds[0].dataset for ds in ts.datasets] == ["elecdev", "forda"]


def test_h4_undefined_replicates_counted():
    """B R22, 04 §7.5: a replicate whose correlation is undefined is dropped from that
    statistic's percentile and counted. Audio's slopes are constant within each dataset, so a
    replicate that picks the same audio dataset twice has a constant slope* (L1 undefined)."""
    cells = [make_input(cid, runs_for(0.5 * mu_rank(cid))) for cid in GRID]
    slopes = {
        cid: [
            float(PRED[cid]["dataset"] == "sc35")
            if PRED[cid]["domain"] == "audio"
            else float(mu_rank(cid))
        ]
        * 3
        for cid in GRID
    }
    b = 40
    res = secondary.h4(cells, slopes, b=b)
    rng = stats.analysis_rng(5)
    expected = 0
    for _ in range(b):
        rep = hand_h4_replicate(rng, cells, slopes)
        expected += len({r[2] for r in rep["audio"]}) == 1
    assert 0 < expected < b
    assert res.undefined_replicates["l1"]["audio"] == expected
    assert res.undefined_replicates["l1"]["ts"] == res.undefined_replicates["l1"]["tab"] == 0
    assert res.undefined_replicates["l2"]["audio"] == expected
    assert math.isfinite(res.l1_ci["audio"][0])


def test_h4_refuses_bad_slopes():
    cells = [make_input(cid, runs_for(0.5 * mu_rank(cid))) for cid in GRID]
    slopes = {cid: [1.0, 2.0, 3.0] for cid in GRID}
    with pytest.raises(KeyError):
        secondary.h4(cells, {k: v for k, v in slopes.items() if k != "adult__b1"}, b=2)
    with pytest.raises(ValueError, match="3 finite"):
        secondary.h4(cells, {**slopes, "adult__b1": [1.0, math.nan, 2.0]}, b=2)
    with pytest.raises(ValueError, match="3 finite"):
        secondary.h4(cells, {**slopes, "adult__b1": [1.0, 2.0]}, b=2)


# --------------------------------------------------------------------------- RD-B9 (ties)
# Decisive comparisons at exact ties, which raw float comparisons decided wrongly before fix
# round 2 (each fails on the round-1 code): RD-B9 counts |x - θ| <= 1e-9 as x = θ, and the
# prereg's own inequality settles it (>= and <= include a tie, > and < exclude it).
TINY = 1e-12  # far inside RD-B9's 1e-9 band


def test_x10_h3_share_tie_passes():
    """(0.03 + 0.3) / (0.03 + 0.3 + 0.22) = 0.6 exactly, and (a) is ">= 0.60"."""
    comp = {"sigma2_b": 0.03, "sigma2_d": 0.3, "sigma2_bc": 0.22}
    orders = dict.fromkeys(frozen.DOMAIN_ORDER, "match")
    assert secondary._h3_verdict(comp, orders, h1_pass=False) == "pass"


def test_x10_h3_interaction_tie_is_not_dominant():
    """sigma2_BC = 0.8 = 0.1 + 0.7 = sigma2_B + sigma2_D is a tie, and the falsifier is ">"."""
    comp = {"sigma2_b": 0.1, "sigma2_d": 0.7, "sigma2_bc": 0.8}
    orders = dict.fromkeys(frozen.DOMAIN_ORDER, "match")
    assert secondary._h3_verdict(comp, orders, h1_pass=False) == "not_supported"
    assert not secondary._interaction_dominated(comp)  # the one home of the comparison


def test_x10_mediation_tie_holds():
    """|rho(slope, d)| = 0.3 = 0.4 - 0.1 meets ">= |rho(mu, d)| - 0.1" (float: 0.30000000000000004
    blocks pass)."""
    assert secondary._mediation(0.4, 0.3) == "holds"


def test_rd_b9_h3_components_within_band_are_zero():
    """RD-B6's "every component is <= 0" with RD-B9's tie: zeroed components summing to under 1e-9
    are 0, so H3 is not estimable (raw float: a 7/9 share and a pass)."""
    comp = {"sigma2_b": 4e-10, "sigma2_d": 3e-10, "sigma2_bc": 2e-10}
    orders = dict.fromkeys(frozen.DOMAIN_ORDER, "match")
    assert secondary._shares(comp) is None
    assert secondary._h3_verdict(comp, orders, h1_pass=False) == "not_estimable"
    # per component, not on the sum: each of these ties 0 though the sum exceeds TIE_EPS
    for tied in (
        {"sigma2_b": 8e-10, "sigma2_d": 8e-10, "sigma2_bc": 8e-10},
        {"sigma2_b": 9e-10, "sigma2_d": 0.0, "sigma2_bc": 9e-10},
    ):
        assert math.fsum(tied.values()) > frozen.TIE_EPS
        assert secondary._shares(tied) is None
        assert secondary._h3_verdict(tied, orders, h1_pass=False) == "not_estimable"
    assert secondary._shares({"sigma2_b": 2e-9, "sigma2_d": 0.0, "sigma2_bc": 0.0}) is not None


def test_rd_b9_h3b_near_tie_is_mismatch():
    """H3b's order needs each fitted effect strictly above the next: a gap within 1e-9 is a tie,
    and a tie is a mismatch (pr Q5)."""
    beta = {"elecdev": 0.0, "forda": 0.4, "pendigits": -0.3}
    alpha = {"b1": 0.0, "b2": 1.0 + TINY, "b3": 1.0}
    d = {(bb, ds): alpha[bb] + beta[ds] for bb in alpha for ds in beta}
    order, fitted = secondary._backbone_order(d)
    assert 0 < fitted["b2"] - fitted["b3"] < 1e-9
    assert order == "mismatch"


def test_rd_b9_h4_link_and_mediation_ties():
    """L1/L2: fails iff rho < 0.4 or lo <= 0, holds iff rho >= 0.7; mediation is uninformative iff
    |rho(mu, d)| < 0.1. Each at a computed tie."""
    link, med = secondary._link, secondary._mediation
    assert link(0.7 - TINY, 0.5) == "holds"  # >= 0.7 includes the tie
    assert link(0.4 - TINY, 0.5) == "indeterminate"  # < 0.4 excludes it
    assert link(0.8, TINY) == "fails"  # lo <= 0 includes it
    assert link(0.8, -TINY) == "fails"
    assert med(0.1 - TINY, 0.0) == "holds"  # informative: < 0.1 excludes the tie
    assert med(0.1 - 0.01, 0.0) == "uninformative"
    # RD-B7: undefined when rho(mu, d) is NaN, and also when rho(slope, d) is NaN, even where
    # |rho(mu, d)| < 0.1 would otherwise read uninformative (audit #38).
    assert med(0.05, math.nan) == "undefined"
    assert med(math.nan, 0.5) == "undefined"
    assert med(0.5, math.nan) == "undefined"


def test_rd_b9_anchor_bound_tie_is_not_above():
    """Anchor OK is "CI above 0" (closure Q2): a lower bound within 1e-9 of 0 is a tie, not above."""
    res = secondary.anchor_ok({"cifar100__b1": [TINY, 1.3, 2.1]}, {"cifar100__b1": 6})
    assert 0 < res.ci["cifar100__b1"][0] < 1e-9
    assert res.ok is False


def test_x10b_constant_cell_is_degenerate():
    """Ruling 2 on X10b's exact zeros: eight identical runs, with identical probe seeds, at 25.61
    have s_pooled exactly 0, so the cell is degenerate (d = 0.0, v-bar NaN) and stays out of v-bar
    and the mean squares. Under the plain mean, the means of 3 and of 5 equal run means differ
    by an ulp there: the pre-X10 arithmetic (by hand below) gave s_pooled 3.2e-15 and a d of
    about -1.1 out of rounding residue. (30.1 is no such trap: its old s_pooled is already 0.)"""
    v = 25.61
    p, s = np.full((3, 3), v), np.full((5, 3), v)
    rp, rs = p.mean(axis=1), s.mean(axis=1)
    old_ss = ((rp - rp.mean()) ** 2).sum() + ((rs - rs.mean()) ** 2).sum()
    assert old_ss > 0 and rp.mean() != rs.mean()  # the trap X10b closes
    full = grid_cells(grid_d(MATCH, BETA, 0.3))
    x = "adult__b2"
    cells = [make_input(x, stats.CellRuns(p, s)) if c.cell_id == x else c for c in full]
    ben = next(c.benefit for c in cells if c.cell_id == x)
    assert ben.complete and ben.s_pooled == 0.0 and ben.d == 0.0
    assert math.isnan(ben.v_bar) and ben.label == "unresolvable"
    res = secondary.h3(cells, h1_pass=False, b=5)
    assert res.degenerate == (x,) and res.incomplete == ()
    others = [c for c in cells if c.cell_id != x]
    v_bar = math.fsum(c.benefit.v_bar for c in others) / len(others)
    assert res.v_bar == pytest.approx(v_bar, abs=1e-15)


def test_x10c_replicate_d_is_benefit_d():
    """X0.2/X10c: one d. A replicate's (Δ*, s*, d*) come from the cell's run means as ``benefit``
    takes them (``stats.arm_mean``, exact on a run whose probe seeds agree), so on the unresampled
    runs they are bit-identical to the cell's filed Δ, s_pooled and d. At 30.1 the plain mean of
    three equal seeds is 30.100000000000005, and the plain per-run means would break that."""
    v = 30.1
    p = np.repeat(np.array([v, v + 1.0, v + 2.0])[:, None], 3, axis=1)
    s = np.repeat(np.array([v, v, v + 0.5, v + 1.0, v + 1.5])[:, None], 3, axis=1)
    ben = make_input("adult__b1", stats.CellRuns(p, s)).benefit
    assert secondary._parts(stats.CellRuns(p, s)) == (ben.delta, ben.s_pooled, ben.d)
    assert stats.cell_d(p.mean(axis=1), s.mean(axis=1)) != ben.d  # the plain per-run mean
