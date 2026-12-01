"""The confirmatory tests H1 and H2 (plan Task 13).

Spec: prereg §5 (H1 pr:756-780, H2 pr:965-999) and §10.6 (pr:1850-1912); digest B R13-R20,
G1-G4 (RD-B1-RD-B4), G17 and §6 T3, T7, T8, T10, T17; the controller rulings §2, and the parked
controller ruling that H2 counts ``CellBenefit.resolvable``, never ``label``. Every pinned number
is quoted from digest B §6 (or its G2), never re-derived; each test recomputes it through
``jepa_mu.analysis.confirm`` and states its tolerance.

The H1 fixtures carry real per-run accuracies (``stats.CellRuns``), so the bootstrap resamples
them; their benefits come from ``benefit.cell_benefit`` (b = 2: only the point d and ``complete``
matter to H1). The H2 fixtures carry hand-made benefits: H2 reads only the sign call
(``resolvable``), the sign (``delta``, checked against the hybrid interval) and the filed class.
"""

import dataclasses
import math

import numpy as np
import pytest

from jepa_mu.analysis import benefit, confirm, frozen, stats
from jepa_mu.eval.protocol import KNN_KS
from jepa_mu.runner import plan

PRED = {r["cell_id"]: r for r in frozen.load_predictions()}
POS = plan.grid_cell_positions(plan.GRID_CELLS_PRE_G3)
GRID = sorted((c for c, r in PRED.items() if r["role"] == "primary"), key=str.encode)
TOL = 1e-6  # digest B §6 prints 6 decimals
CTX = {
    "flagged_k": 0,
    "delta_fix": None,
    "knn_d": dict.fromkeys(KNN_KS, math.nan),
    "arm_r_floor": None,
    "attentive_delta": None,
}
NAN2 = (math.nan, math.nan)

# Per-run accuracies (points): P runs 70, 71, 72 and S runs 69 ... 73, each read by 3 probe seeds
# at -0.1, 0, +0.1. With every P run shifted by `shift`, Δ = shift and s_pooled = sqrt(12/6), so
# d = shift / sqrt(2): d is monotone in the shift.
_PROBE = np.array([-0.1, 0.0, 0.1])
BASE_P = np.array([70.0, 71.0, 72.0])[:, None] + _PROBE
BASE_S = np.array([69.0, 70.0, 71.0, 72.0, 73.0])[:, None] + _PROBE

# Digest B T4's cell (points), for the "label ok, not resolvable" check.
T4_P = np.array([[71.20, 71.45, 71.05], [72.80, 72.60, 72.95], [70.10, 70.35, 70.00]])
T4_S = np.array(
    [
        [69.00, 69.30, 68.90],
        [70.40, 70.10, 70.55],
        [68.20, 68.45, 68.05],
        [69.90, 70.05, 69.70],
        [67.60, 67.80, 67.55],
    ]
)


def dom_cells(dom):
    """The 24-cell grid's cells of ``dom``, byte-sorted."""
    return [c for c in GRID if PRED[c]["domain"] == dom]


def by_mu(dom):
    """``dom``'s cells in ascending filed μ (all 24 primary counts are distinct, pr §7)."""
    return sorted(dom_cells(dom), key=lambda c: float(PRED[c]["unstable_count"]))


# --------------------------------------------------------------------------- cell fixtures


def make_input(cid, runs, ben, row=None):
    p = PRED[cid]
    return benefit.CellInput(
        cell_id=cid,
        domain=p["domain"],
        dataset=p["dataset"],
        backbone=p["backbone"],
        position=POS[cid],
        mu=float(p["unstable_count"]),
        runs=runs,
        benefit=ben,
        row=p if row is None else row,
    )


def shifted(cid, shift, *, n_p=3):
    """A cell whose P runs are BASE_P + shift (d = shift/sqrt(2)); ``n_p < 3`` is incomplete."""
    runs = stats.CellRuns((BASE_P + shift)[:n_p], BASE_S)
    return make_input(cid, runs, benefit.cell_benefit(runs, POS[cid], cell_id=cid, b=2, **CTX))


def constant(cid):
    """Every run of an arm identical: s_pooled = 0, so d = +inf in the data and in every
    replicate. A domain of these has a constant d: its Spearman is undefined everywhere."""
    runs = stats.CellRuns(np.full((3, 3), 72.0), np.full((5, 3), 70.0))
    return make_input(cid, runs, benefit.cell_benefit(runs, POS[cid], cell_id=cid, b=2, **CTX))


def monotone(dom, sign=1.0):
    """``dom``'s grid cells with d increasing (sign +1) or decreasing (-1) in μ, spaced x2 so the
    seed bootstrap rarely swaps two neighbours."""
    return [shifted(c, sign * 2.0**k) for k, c in enumerate(by_mu(dom))]


def ranked(cells_by_mu, d_ranks):
    """Cells in μ order given the d rank of each."""
    return [shifted(c, 2.0**r) for c, r in zip(cells_by_mu, d_ranks, strict=True)]


def dataset_levels(dom, levels):
    """``dom``'s cells with d rising in μ inside each dataset, from that dataset's base rank in
    ``levels`` (dataset -> base). A dataset resampled alone then still ranks concordantly, so the
    pooled replicates rarely dip below 0 while the full-data ρ is anywhere the levels put it."""
    rank = {}
    for ds, base in levels.items():
        mine = [c for c in by_mu(dom) if PRED[c]["dataset"] == ds]
        rank.update({c: base + k for k, c in enumerate(mine)})
    return [shifted(c, 2.0 ** rank[c]) for c in by_mu(dom)]


def h2_benefit(cid, *, delta, hybrid, resolvable, label="ok", complete=True):
    """A benefit with only what H2 reads filled in (the rest NaN or neutral)."""
    return benefit.CellBenefit(
        cell_id=cid,
        complete=complete,
        label=label,
        delta=delta,
        s_p=1.0,
        s_s=1.0,
        s_pooled=1.0,
        d=delta,
        jd=delta,
        delta_ci=NAN2,
        d_ci=NAN2,
        delta_se=1.0,
        delta_df=4.0,
        delta_hybrid=hybrid,
        resolvable=resolvable,
        var_d_boot=math.nan,
        var_delta_boot=math.nan,
        v_bar=math.nan,
        flagged_k=0,
        delta_fix=None,
        knn_d=dict.fromkeys(KNN_KS, math.nan),
        arm_r_floor=None,
        attentive_delta=None,
    )


# sign +1: resolvable, benefit > 0; -1: resolvable, benefit < 0; 0: digest B T3's unresolvable
# cell, hybrid (-0.5, 2.2) with label "ok" (a defined interval that contains 0).
_SIGNED = {
    1: (2.0, (0.5, 3.5), True),
    -1: (-2.0, (-3.5, -0.5), True),
    0: (0.85, (-0.5, 2.2), False),
}


def h2_cell(cid, sign, pred=None):
    """An H2 cell: ``sign`` as in ``_SIGNED``; ``pred`` overrides the filed class (synthetic)."""
    delta, hybrid, res = _SIGNED[sign]
    row = dict(PRED[cid])
    if pred is not None:
        row["h2_predicted_positive"] = "true" if pred else "false"
    return make_input(
        cid, None, h2_benefit(cid, delta=delta, hybrid=hybrid, resolvable=res), row=row
    )


def filed(cid):
    return PRED[cid]["h2_predicted_positive"] == "true"


def perfect(dom):
    """Every cell of ``dom`` resolvable with the sign its filed class predicts: BA = 1."""
    return [h2_cell(c, 1 if filed(c) else -1) for c in dom_cells(dom)]


# Digest B T3 (TS, filed predictions): elecdev__b3 unresolvable at (-0.5, 2.2); true + are
# elecdev b1, b2 and forda b2, b3 (TP = 3); true - are forda b1 and pendigits b1-b3 (TN = 3).
T3_SIGNS = {
    "elecdev__b1": 1,
    "elecdev__b2": 1,
    "elecdev__b3": 0,
    "forda__b1": -1,
    "forda__b2": 1,
    "forda__b3": 1,
    "pendigits__b1": -1,
    "pendigits__b2": -1,
    "pendigits__b3": -1,
}
# The same structure in tab (4 positives and 4 negatives, 3 hits each; jannis__b3 unresolvable):
# BA = 0.75 with T3's distribution, so its lower bound is <= 0.5 too.
TAB_T3_SIGNS = {
    "adult__b1": 1,
    "adult__b2": 1,
    "adult__b3": -1,
    "helena__b1": 1,
    "helena__b2": -1,
    "helena__b3": -1,
    "jannis__b1": -1,
    "jannis__b2": 1,
    "jannis__b3": 0,
}


def t3_ts():
    return [h2_cell(c, s) for c, s in T3_SIGNS.items()]


def t3_tab():
    return [h2_cell(c, s) for c, s in TAB_T3_SIGNS.items()]


# --------------------------------------------------------------------------- spies


class _Recorder:
    """Wraps a Generator and records each ``integers`` call's result; any other draw fails."""

    def __init__(self, rng):
        self.rng = rng
        self.draws = []

    def integers(self, *args, **kwargs):
        out = self.rng.integers(*args, **kwargs)
        self.draws.append(np.array(out, copy=True))
        return out

    def __getattr__(self, name):
        raise AssertionError(f"unexpected draw through Generator.{name}")


def spy_streams(monkeypatch):
    """Route ``stats.analysis_rng`` through recorders; returns ``[(key, recorder)]``."""
    real = stats.analysis_rng
    opened = []

    def fake(*key):
        rec = _Recorder(real(*key))
        opened.append((key, rec))
        return rec

    monkeypatch.setattr(stats, "analysis_rng", fake)
    return opened


def spy_resampled(monkeypatch, cells):
    """Record which cell each ``stats.resample_cell_draw`` call resamples, by cell id. H1 draws
    through ``stats.domain_draws``, which calls it (review M9); ``resample_cell`` is the same
    draw without its indices."""
    ids = {id(c.runs): c.cell_id for c in cells if c.runs is not None}
    real = stats.resample_cell_draw
    seen = []

    def fake(rng, runs):
        seen.append(ids[id(runs)])
        return real(rng, runs)

    monkeypatch.setattr(stats, "resample_cell_draw", fake)
    return seen


def no_randomness(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a report-only quantity drew randomness")

    monkeypatch.setattr(stats, "analysis_rng", boom)
    monkeypatch.setattr(np.random, "default_rng", boom)
    monkeypatch.setattr(np.random, "SeedSequence", boom)


def same_draws(got, want):
    return len(got) == len(want) and all(
        g.shape == w.shape and np.array_equal(g, w) for g, w in zip(got, want, strict=True)
    )


# --------------------------------------------------------------------------- H1: RD-B4 (B T10)


def test_rd_b4_h1_incomplete_dropped():
    """RD-B4 (B G4, T10): an incomplete cell is dropped from the rank statistic and reported.

    TS μ ranks 1-9 (the filed counts), d ranks [1,3,7,5,6,2,8,4,9]; the 9th cell (forda__b3, μ
    rank 9 and d rank 9) has only 2 Arm P runs. Dropping it gives ρ_TS = 0.380952; keeping it
    would give 0.566667 (hand check: Σd² = 52 both ways, 1 - 312/504 and 1 - 312/720)."""
    ts = by_mu("ts")
    assert ts[-1] == "forda__b3"
    d_ranks = [1, 3, 7, 5, 6, 2, 8, 4, 9]
    cells = ranked(ts[:-1], d_ranks[:-1]) + [shifted("forda__b3", 2.0**9, n_p=2)]
    assert not cells[-1].benefit.complete and cells[-1].benefit.label == "incomplete"

    res = confirm.h1(cells, b=20)
    assert abs(res.rho_dom["ts"] - 0.380952) < TOL
    assert res.incomplete == ("forda__b3",)
    assert res.rho_pooled == res.rho_dom["ts"]  # the only defined domain
    assert res.undefined == ("audio", "tab")

    # The hand check, and the same grid with the cell complete: 0.566667.
    assert abs(stats.spearman(range(1, 10), d_ranks) - 0.566667) < TOL
    full = confirm.h1(ranked(ts, d_ranks), b=20)
    assert abs(full.rho_dom["ts"] - 0.566667) < TOL and full.incomplete == ()

    # "The weights count the cells used": with tab beside it, TS weighs 8, not 9.
    tab = monotone("tab")
    both = confirm.h1(cells + tab, b=20)
    assert both.rho_dom["tab"] == 1.0
    want = (8 * both.rho_dom["ts"] + 9 * 1.0) / 17
    assert abs(both.rho_pooled - want) < 1e-12
    assert abs(both.rho_pooled - (9 * both.rho_dom["ts"] + 9) / 18) > 1e-3


# --------------------------------------------------------------------------- H1: leverage (T7)


def test_h1_leverage_audio(monkeypatch):
    """B T7 (pr:1896-1901): audio's leave-one-dataset-out values lie in {-1, -0.5, 0.5, 1}.

    Report-only and draws nothing. Audio μ order: audiomnist b1, sc35 b1, audiomnist b2, sc35 b2,
    audiomnist b3, sc35 b3; with d ranks [2,5,1,6,4,3], dropping audiomnist leaves sc35's d ranks
    (5,6,3) on μ ranks (2,4,6), ρ = -0.5; dropping sc35 leaves (2,1,4), ρ = 0.5."""
    audio = ranked(by_mu("audio"), [2, 5, 1, 6, 4, 3])
    ts = ranked(by_mu("ts"), [1, 3, 7, 5, 6, 2, 8, 4, 9])
    # RD-B4: an incomplete cell is left out of the leave-one-out ranks too.
    tab = monotone("tab")[:-1] + [shifted(by_mu("tab")[-1], -50.0, n_p=2)]
    no_randomness(monkeypatch)
    lev = confirm.h1_leverage(audio + ts + tab)

    assert set(lev) == set(frozen.DOMAIN_ORDER)
    lo, hi = lev["audio"]
    assert {lo, hi} <= {-1.0, -0.5, 0.5, 1.0}
    assert (lo, hi) == (-0.5, 0.5)

    def loo(cells):
        cells = [c for c in cells if c.benefit.complete]
        vals = [
            stats.spearman(
                [c.mu for c in cells if c.dataset != ds],
                [c.benefit.d for c in cells if c.dataset != ds],
            )
            for ds in sorted({c.dataset for c in cells})
        ]
        return min(vals), max(vals)

    # Spearman sums in another cell order: equal up to rounding.
    assert lev["ts"] == pytest.approx(loo(ts), abs=1e-12)
    assert lev["tab"] == loo(tab) == (1.0, 1.0)


# --------------------------------------------------------------------------- H1: verdicts


def test_h1_verdicts():
    """pr:756-780: pass, falsified (both clauses), not supported; G17's renormalization; with no
    defined domain, not supported."""
    b = 200
    every = [*monotone("ts"), *monotone("audio"), *monotone("tab")]
    res = confirm.h1(every, b=b)
    assert res.verdict == "pass"
    assert dict(res.rho_dom) == {"ts": 1.0, "audio": 1.0, "tab": 1.0} and res.rho_pooled == 1.0
    assert res.ci[0] > 0 and res.undefined == () and res.dropped_replicates == 0
    # The band holds replicate values (Task X10): at order_band(200, 0.025) = ranks (0, 10), which
    # bracket the 2.5% point (index 4.975), both on the "> 0" side, so not fragile.
    assert 0 < res.band[0] <= res.ci[0] <= res.band[1] and res.mc_fragile is False

    # Falsified by "rho_dom <= 0 in >= 2 of 3 domains".
    back = [*monotone("ts", -1), *monotone("audio", -1), *monotone("tab", -1)]
    res = confirm.h1(back, b=b)
    assert res.verdict == "falsified" and dict(res.rho_dom) == dict.fromkeys(
        frozen.DOMAIN_ORDER, -1.0
    )

    # Falsified by the pooled lower bound alone: TS backwards, audio and tab undefined, so only
    # one domain has rho <= 0, but the pooled CI lies below 0.
    flat = {dom: [constant(c) for c in dom_cells(dom)] for dom in ("audio", "tab")}
    res = confirm.h1([*monotone("ts", -1), *flat["audio"], *flat["tab"]], b=b)
    assert res.undefined == ("audio", "tab")
    assert res.rho_pooled == -1.0 and res.ci[1] < 0
    assert res.verdict == "falsified"

    # Not supported: TS alone is defined and strongly positive, so the lower bound is > 0, yet
    # only 1 domain reaches 0.5 (an undefined domain counts toward neither clause).
    res = confirm.h1([*monotone("ts"), *flat["audio"], *flat["tab"]], b=b)
    assert res.rho_pooled == 1.0 and res.ci[0] > 0
    assert res.verdict == "not_supported"
    assert res.dropped_replicates == 0  # audio and tab are dropped inside each replicate

    # G17: an undefined domain is dropped and the weights renormalized, in the point and in every
    # replicate. Tab's d ranks give rho = 0.6 (Σd² = 48), so the pooled point is
    # (9 * 1 + 9 * 0.6) / 18 = 0.8, not (9 + 5.4) / 24.
    tab = ranked(by_mu("tab"), [3, 2, 1, 8, 7, 6, 5, 4, 9])
    res = confirm.h1([*monotone("ts"), *flat["audio"], *tab], b=b)
    assert res.undefined == ("audio",)
    assert abs(res.rho_dom["tab"] - 0.6) < 1e-12
    assert abs(res.rho_pooled - 0.8) < 1e-12
    assert res.rho_pooled == stats.pooled(res.rho_dom, frozen.DOMAIN_WEIGHTS)
    assert res.dropped_replicates == 0

    # Not supported with all three domains defined and positive: rho = (1, 0.2, 0.4833) puts
    # only TS at >= 0.5, and no domain is <= 0, while the pooled lower bound is > 0. Audio:
    # audiomnist ranks 4-6 over sc35's 1-3 (Σd² = 28, 1 - 168/210); tab: adult 7-9, helena 4-6,
    # jannis 1-3 (Σd² = 62, 1 - 372/720).
    audio = dataset_levels("audio", {"audiomnist": 4, "sc35": 1})
    tab = dataset_levels("tab", {"adult": 7, "helena": 4, "jannis": 1})
    res = confirm.h1([*monotone("ts"), *audio, *tab], b=b)
    assert res.undefined == ()
    assert res.rho_dom["ts"] == 1.0
    assert abs(res.rho_dom["audio"] - 0.2) < 1e-12
    assert abs(res.rho_dom["tab"] - (1 - 372 / 720)) < 1e-12
    assert res.ci[0] > 0.2  # 0.311 at the pinned key and b = 200
    assert res.verdict == "not_supported"

    # No defined domain: the pooled point is undefined and H1 is not supported (pr:778-780).
    none = [constant(c) for c in GRID]
    res = confirm.h1(none, b=b)
    assert math.isnan(res.rho_pooled) and res.undefined == frozen.DOMAIN_ORDER
    assert res.verdict == "not_supported"
    assert res.dropped_replicates == b and all(math.isnan(x) for x in res.ci)
    assert all(math.isnan(x) for x in res.band) and res.mc_fragile is False


def test_h1_refuses_bad_input():
    cells = monotone("ts")
    with pytest.raises(ValueError, match="twice"):
        confirm.h1(cells + cells[:1], b=2)
    odd = dataclasses.replace(cells[0], domain="anchor")
    with pytest.raises(ValueError, match="domain"):
        confirm.h1([odd], b=2)
    with pytest.raises(ValueError):
        confirm.h1(cells, b=0)


# --------------------------------------------------------------------------- H1: RD-B2 draw order


# A 3-domain grid with uneven datasets, so a hand sequence that picked the wrong dataset would
# draw a different number of cells. Datasets in byte order, cells in b1, b2, b3 order.
DRAW_GRID = {
    "ts": {"elecdev": ("b1", "b2", "b3"), "forda": ("b1", "b2")},
    "audio": {"audiomnist": ("b1", "b2", "b3"), "sc35": ("b1", "b3")},
    "tab": {"adult": ("b1",), "helena": ("b1", "b2", "b3"), "jannis": ("b2", "b3")},
}


def _draw_grid():
    out = []
    for datasets in DRAW_GRID.values():
        for k, (ds, bbs) in enumerate(datasets.items()):
            out += [shifted(f"{ds}__{bb}", float(3 * k + j)) for j, bb in enumerate(bbs)]
    return out


def _hand_h1(b):
    """RD-B2 for id 2, written out from the filed text: replicates outermost; per replicate the
    domains TS, audio, tab; per domain ``pick = integers(0, n_ds, n_ds)`` over its datasets in
    byte order; per copy in pick order, each of its cells in b1, b2, b3 order draws
    ``integers(0,3,3)``, ``integers(0,3,(3,3))``, ``integers(0,5,5)``, ``integers(0,3,(5,3))``."""
    rng = np.random.default_rng(np.random.SeedSequence([20261118, 900, 2]))
    draws, cells = [], []
    for _ in range(b):
        for dom in ("ts", "audio", "tab"):
            datasets = sorted(DRAW_GRID[dom], key=str.encode)
            n = len(datasets)
            pick = rng.integers(0, n, n)
            draws.append(pick)
            for k in pick:
                for bb in DRAW_GRID[dom][datasets[k]]:
                    cells.append(f"{datasets[k]}__{bb}")
                    draws += [
                        rng.integers(0, 3, 3),
                        rng.integers(0, 3, (3, 3)),
                        rng.integers(0, 5, 5),
                        rng.integers(0, 3, (5, 3)),
                    ]
    return draws, cells


def _record_h1(monkeypatch, cells, b):
    with monkeypatch.context() as mp:
        streams = spy_streams(mp)
        seen = spy_resampled(mp, cells)
        res = confirm.h1(cells, b=b)
    assert [key for key, _ in streams] == [(frozen.AID["h1"],)]  # one stream, [20261118, 900, 2]
    return streams[0][1].draws, seen, res


def test_rd_b2_h1_draw_order(monkeypatch):
    """RD-B2 / RD-B3 (B G2, G3): replicate 0 (and 1) consume analysis_rng(2) exactly as the hand
    sequence does, each resample landing on the hand sequence's cell. I14 / RD-B4: adding an
    incomplete cell, to a drawn dataset or as a dataset of its own, changes no draw."""
    cells = _draw_grid()
    want_draws, want_cells = _hand_h1(2)
    draws, seen, base = _record_h1(monkeypatch, cells, 2)
    assert same_draws(draws, want_draws)
    assert seen == want_cells

    extra = [shifted("forda__b3", 50.0, n_p=2), shifted("pendigits__b1", -50.0, n_p=1)]
    draws2, seen2, res = _record_h1(monkeypatch, cells + extra, 2)
    assert same_draws(draws2, want_draws)
    assert seen2 == want_cells
    assert res.incomplete == ("forda__b3", "pendigits__b1")
    assert res.ci == base.ci and dict(res.rho_dom) == dict(base.rho_dom)


# Uneven datasets with one incomplete cell (forda__b2) and one wholly incomplete dataset
# (pendigits): the complete cells per dataset, byte order, and each cell's P shift. The shifts
# are not monotone in μ, so the domains' ρ* differ and the weights matter.
RW_COMPLETE = {
    "ts": {"elecdev": {"b1": 3.0, "b2": -2.0, "b3": 6.0}, "forda": {"b1": 1.0}},
    "audio": {
        "audiomnist": {"b1": 5.0, "b2": -1.0},
        "sc35": {"b1": 0.5, "b2": 4.0, "b3": -3.0},
    },
    "tab": {
        "adult": {"b1": 2.0},
        "helena": {"b1": -4.0, "b2": 7.0, "b3": 1.5},
        "jannis": {"b1": 0.0, "b3": -2.5},
    },
}
RW_INCOMPLETE = ("forda__b2", "pendigits__b1", "pendigits__b3")


def _hand_replicates(cells, b):
    """H1's replicates by hand, independent of ``confirm``: the RD-B2 draws on
    ``[20261118, 900, 2]`` over ``RW_COMPLETE`` (the wholly incomplete dataset is not a cluster,
    RD-B4), d* from the resampled run means, ρ* by ``scipy.stats.spearmanr``. Returns, per
    replicate, the pooled value with the drawn cell counts as weights, the pooled value with the
    full-data counts (ts 4, audio 5, tab 6) instead, and the drawn counts."""
    from scipy.stats import spearmanr

    by_id = {c.cell_id: c for c in cells}
    full = {dom: sum(len(bbs) for bbs in RW_COMPLETE[dom].values()) for dom in RW_COMPLETE}
    rng = np.random.default_rng(np.random.SeedSequence([20261118, 900, 2]))
    drawn, fixed, counts = [], [], []
    for _ in range(b):
        rho, n = {}, {}
        for dom in ("ts", "audio", "tab"):
            datasets = sorted(RW_COMPLETE[dom], key=str.encode)
            pick = rng.integers(0, len(datasets), len(datasets))
            mus, ds = [], []
            for k in pick:
                for bb in sorted(RW_COMPLETE[dom][datasets[k]]):
                    c = by_id[f"{datasets[k]}__{bb}"]
                    ip, jp = rng.integers(0, 3, 3), rng.integers(0, 3, (3, 3))
                    i_s, j_s = rng.integers(0, 5, 5), rng.integers(0, 3, (5, 3))
                    rp = c.runs.acc_p[ip[:, None], jp].mean(axis=1)
                    rs = c.runs.acc_s[i_s[:, None], j_s].mean(axis=1)
                    ss = ((rp - rp.mean()) ** 2).sum() + ((rs - rs.mean()) ** 2).sum()
                    ds.append((rp.mean() - rs.mean()) / math.sqrt(ss / 6))
                    mus.append(c.mu)
            # A sample with one distinct cell (TS drawing forda twice) has no ranks to correlate:
            # undefined, so it is dropped and the others renormalized (pr:764-780).
            if len(set(mus)) > 1 and len(set(ds)) > 1:
                rho[dom], n[dom] = float(spearmanr(mus, ds).statistic), len(mus)
        assert rho  # the fixture keeps at least one domain defined in every replicate
        drawn.append(sum(n[d] * rho[d] for d in rho) / sum(n.values()))
        fixed.append(sum(full[d] * rho[d] for d in rho) / sum(full[d] for d in rho))
        counts.append(n)
    return drawn, fixed, counts


def test_rd_b4_replicate_weights():
    """RD-B4 (R-T13a): in a bootstrap replicate each domain's weight is the number of complete
    cells that replicate resampled for it, duplicates included, not its full-data count.

    At b = 2 the CI's two bounds are the linear 2.5% and 97.5% points of the two replicates, so
    they pin both replicate values. They match a hand-pooled replicate with the drawn counts, and
    differ from one pooled with the full-data counts (a knife edge moves by ~0.001-0.0045)."""
    cells = [
        shifted(f"{ds}__{bb}", shift)
        for datasets in RW_COMPLETE.values()
        for ds, bbs in datasets.items()
        for bb, shift in bbs.items()
    ]
    cells += [shifted(cid, 9.0, n_p=2) for cid in RW_INCOMPLETE]
    res = confirm.h1(cells, b=2)
    assert res.incomplete == RW_INCOMPLETE and res.dropped_replicates == 0

    drawn, fixed, counts = _hand_replicates(cells, 2)
    full = {"ts": 4, "audio": 5, "tab": 6}
    assert any(n != full for n in counts), counts  # the draws are uneven: the rule is tested

    def ci(reps):
        return tuple(float(np.percentile(reps, q, method="linear")) for q in (2.5, 97.5))

    assert res.ci == pytest.approx(ci(drawn), abs=1e-12)
    assert max(abs(a - b) for a, b in zip(ci(fixed), res.ci, strict=True)) > 1e-3


# --------------------------------------------------------------------------- H1: RD-B9 (X10a)

# Untied permutations of range(n) with an exact Spearman of -0.6 against the identity: n = 6 with
# Σd² = 56 (1 - 56/35) and n = 9 with Σd² = 192 (1 - 192/120).
AUDIO_M06 = (2, 4, 5, 3, 1, 0)
TAB_M06 = (2, 6, 8, 7, 5, 4, 3, 1, 0)


def _fixed_replicates(monkeypatch, value_of):
    """Make every H1 replicate's per-domain ρ* ``value_of(domain)``, with the domain's full cell
    count as its weight: the replicate source (``_replicate_rho``), replaced, draws nothing."""

    def fake(rng, clusters):
        return value_of(clusters[0][0].domain), sum(len(cl) for cl in clusters)

    monkeypatch.setattr(confirm, "_replicate_rho", fake)


def test_rd_b9_h1_verdict_at_exact_zero(monkeypatch):
    """RD-B9 on the confirmatory bound. Every replicate pools ρ*_TS = 1, ρ*_AU = ρ*_TAB = -0.6 (each
    an untied Spearman, through ``stats.spearman``) with weights 9/6/9: exactly 0, computed as
    +3.7e-17 (the Task 29 review). So the pooled lower bound is exactly 0 and H1 is FALSIFIED
    ("<= 0", pr:756-780). Before RD-B9 the raw ``lower > 0`` held, and since all three full-data
    ρ_dom are 1, H1 "passed": the headline verdict flipped on one rounding."""
    rho = {
        "ts": stats.spearman(range(9), range(9)),
        "audio": stats.spearman(range(6), AUDIO_M06),
        "tab": stats.spearman(range(9), TAB_M06),
    }
    assert rho == {"ts": 1.0, "audio": -0.6, "tab": -0.6}
    _fixed_replicates(monkeypatch, rho.__getitem__)
    every = [*monotone("ts"), *monotone("audio"), *monotone("tab")]
    res = confirm.h1(every, b=50)
    assert dict(res.rho_dom) == dict.fromkeys(frozen.DOMAIN_ORDER, 1.0) and res.rho_pooled == 1.0
    lower = res.ci[0]
    assert lower == res.ci[1] == stats.pooled(rho, frozen.DOMAIN_WEIGHTS)
    assert 0.0 < lower < 1e-15  # exact 0, one rounding above
    assert lower > 0 and not lower <= 0  # the raw comparisons: "pass" before RD-B9
    assert res.verdict == "falsified"
    # Every replicate ties 0 on the same side: the band is (lower, lower) and nothing can flip.
    assert res.band == (lower, lower) and res.mc_fragile is False


def test_h1_pass_needs_the_pooled_estimate_above_zero(monkeypatch):
    """pr:732-734 and pr:756-758 (04 §7.6's H1 row): H1 passes only if the pooled estimate is
    > 0 AND its CI's lower bound is > 0. A skewed bootstrap can put the percentile lower bound
    above a point estimate that is <= 0; that is not a pass (Task X102, item A3).

    Full data: ρ_TS = -1, ρ_AU = 19/35 (Σd² = 16), ρ_TAB = 0.6 (Σd² = 48), so two domains reach
    0.5 and ρ_pooled = (-9 + 6·19/35 + 9·0.6)/24 = -0.0143 <= 0. Every replicate is fixed at
    ρ* = 0.5 per domain, so the lower bound is 0.5 > 0. Only one domain is <= 0 and the bound is
    above 0, so neither falsifier holds: not supported."""
    _fixed_replicates(monkeypatch, lambda dom: 0.5)
    audio = ranked(by_mu("audio"), [3, 4, 1, 2, 5, 6])
    tab = ranked(by_mu("tab"), [3, 2, 1, 8, 7, 6, 5, 4, 9])
    res = confirm.h1([*monotone("ts", -1), *audio, *tab], b=50)
    assert res.rho_dom["ts"] == -1.0
    assert abs(res.rho_dom["audio"] - 19 / 35) < 1e-12 and abs(res.rho_dom["tab"] - 0.6) < 1e-12
    assert abs(res.rho_pooled - (-9 + 6 * 19 / 35 + 9 * 0.6) / 24) < 1e-12
    assert res.rho_pooled < 0 and res.ci[0] == 0.5  # lower bound > 0 >= estimate
    assert res.verdict == "not_supported"

    # The verdict rule itself, ties by RD-B9: an estimate tying 0 is not "> 0" either.
    high = {"ts": 1.0, "audio": 1.0, "tab": 1.0}
    assert confirm._h1_verdict(high, 0.2, 0.1) == "pass"
    assert confirm._h1_verdict(high, 1e-17, 0.1) == "not_supported"
    assert confirm._h1_verdict(high, -0.05, 0.1) == "not_supported"
    assert confirm._h1_verdict(high, -0.05, 0.0) == "falsified"  # the bound still falsifies


def test_h1_band_holds_replicate_values(monkeypatch):
    """Task X10 (the Task 29 review's minor): ``band`` is the pair of sorted replicate values at
    ``order_band``'s two ranks, the MC band on the lower bound itself; ``mc_fragile`` compares
    their two answers to "> 0" (RD-B9's ``above``). TS alone is defined, so each replicate's
    pooled value is TS's ρ* pooled by ``stats.pooled``; the ρ* are a known, shuffled sequence."""
    b = 400
    values = np.random.default_rng(0).permutation(np.linspace(-0.02, 0.98, b))
    stream = iter(values)
    _fixed_replicates(monkeypatch, lambda dom: float(next(stream)))
    res = confirm.h1(monotone("ts"), b=b)
    w = {"ts": 9, "audio": 0, "tab": 0}
    reps = np.sort([stats.pooled({"ts": v, "audio": math.nan, "tab": math.nan}, w) for v in values])
    lo, hi = stats.order_band(b, 0.025)
    assert (lo, hi) == (3, 17)
    assert res.band == (float(reps[lo]), float(reps[hi]))
    assert res.band[0] < 0 < res.band[1] and res.mc_fragile is True
    assert res.ci[0] == stats.pctl(reps, 2.5) > 0  # the bound says "> 0"; another stream might not


# --------------------------------------------------------------------------- H2: T3


def test_h2_t3():
    """B T3 on a TS-only input (other domains interleave per replicate and would change TS's
    stream). elecdev__b3 is unresolvable at (-0.5, 2.2): label "ok", not resolvable. TP = 3,
    TN = 3, BA = 0.75; the exact P*(BA* <= 0.5) = 0.11382; at analysis_rng(3) the CI is
    [0.375, 1.0]. The domain counts toward falsification AND meets BA >= 0.75."""
    cells = t3_ts()
    odd = next(c for c in cells if c.cell_id == "elecdev__b3").benefit
    assert odd.label == "ok" and odd.resolvable is False and odd.delta_hybrid == (-0.5, 2.2)

    res = confirm.h2(cells)
    assert res.n_resolvable == 8
    assert dict(res.ba) == {"ts": 0.75}
    lo, hi = res.ci["ts"]
    assert abs(lo - 0.375) < 1e-12 and abs(hi - 1.0) < 1e-12
    assert res.scored == ("ts",) and dict(res.excluded) == {}
    assert lo <= frozen.H2_FALSIFY_LB and res.ba["ts"] >= frozen.H2_BA  # both, hence the order
    assert res.verdict == "underpowered"  # 8 < 12 resolvable, 1 scored domain

    # The same stream, through stats directly: positives (cell_id order) then negatives.
    res_cells = [c for c in cells if c.benefit.resolvable]
    pred = np.array([filed(c.cell_id) for c in res_cells])
    truth = np.array([c.benefit.delta > 0 for c in res_cells])
    assert (pred & truth).sum() == 3 and (~pred & ~truth).sum() == 3
    reps = stats.stratified_ba(stats.analysis_rng(frozen.AID["h2"]), pred, truth, frozen.B_MAIN)
    assert (stats.pctl(reps, 2.5), stats.pctl(reps, 97.5)) == res.ci["ts"]
    # P*(BA* <= 0.5) = P(TP* + TN* <= 4), TP*, TN* ~ Bin(4, 3/4): exact. The MC fraction is
    # deterministic at the pinned key: 1,168 of 10,000 replicates (0.1168, within 1 MC SE of
    # 0.11382), asserted exactly.
    exact = sum(math.comb(8, k) * 0.75**k * 0.25 ** (8 - k) for k in range(5))
    assert abs(exact - 0.11382) < 5e-6
    assert int((reps <= 0.5).sum()) == 1168
    # The band (Task X10): the replicate values at order_band's ranks (219, 281), per scored domain.
    s = np.sort(reps)
    assert dict(res.band) == {"ts": (float(s[219]), float(s[281]))}
    assert dict(res.mc_fragile) == {"ts": False}  # ~1,138 replicates <= 0.5, far past rank 281


def test_h2_counts_resolvable_not_label():
    """Parked controller ruling: n_resolvable = sum(c.benefit.resolvable), never ``label``.

    Digest B T4's real cell has label "ok" and a percentile CI excluding 0, but its hybrid
    interval [-0.269282, 4.973726] contains 0: not resolvable. Put in elecdev__b3's place in T3,
    it changes nothing: still 8 resolvable cells and T3's BA and CI."""
    # Position 9 is T4's key [20261118, 900, 1, 9], so the pinned hybrid reproduces.
    t4 = benefit.cell_benefit(stats.CellRuns(T4_P, T4_S), 9, cell_id="elecdev__b3", **CTX)
    assert t4.label == "ok" and t4.resolvable is False and t4.delta_ci[0] > 0
    assert abs(t4.delta_hybrid[0] - (-0.269282)) < TOL and abs(t4.delta_hybrid[1] - 4.973726) < TOL

    cells = [c for c in t3_ts() if c.cell_id != "elecdev__b3"]
    cells.append(make_input("elecdev__b3", stats.CellRuns(T4_P, T4_S), t4))
    res = confirm.h2(cells)
    assert res.n_resolvable == 8
    t3 = confirm.h2(t3_ts())
    assert dict(res.ba) == dict(t3.ba) == {"ts": 0.75} and dict(res.ci) == dict(t3.ci)

    # Nor does a label "unresolvable" (SE = 0) or "incomplete" cell count; a resolvable cell
    # whose label were anything else would (only `resolvable` is read).
    lab = dataclasses.replace(t4, label="unresolvable")
    inc = dataclasses.replace(t4, label="incomplete", complete=False)
    for b_ in (lab, inc):
        res = confirm.h2([*cells[:-1], make_input("elecdev__b3", None, b_)])
        assert res.n_resolvable == 8


# --------------------------------------------------------------------------- H2: RD-B1 (T8)


def test_rd_b1_true_class_strata():
    """RD-B1 (B G1, T8): the strata are the true classes. Predictions [0,0,1,1,0,0] against true
    signs [1,0,1,1,0,1]: BA = 0.75 and the lower bound is exactly 0.5 (BA* <= 0.5 iff no true
    positive is drawn, P = 0.0625 > 0.025); predicted-class strata would give 0.70.

    And the frozen rule "scored as filed: balanced accuracy 0.5, CI {0.5}" (pr:980-983) comes out
    of the same strata with no special case: 6 resolvable cells all predicted positive (a 7th,
    unresolvable and predicted negative, keeps the domain's filed classes two-sided)."""
    ids = ["elecdev__b1", "elecdev__b2", "elecdev__b3", "forda__b1", "forda__b2", "forda__b3"]
    preds = [0, 0, 1, 1, 0, 0]
    signs = [1, -1, 1, 1, -1, 1]
    cells = [h2_cell(c, s, bool(p)) for c, s, p in zip(ids, signs, preds, strict=True)]
    res = confirm.h2(cells)
    assert res.ba["ts"] == 0.75
    assert res.ci["ts"][0] == 0.5
    assert res.scored == ("ts",)

    one = [h2_cell(c, s, True) for c, s in zip(ids, signs, strict=True)]
    one.append(h2_cell("pendigits__b1", 0, False))
    res = confirm.h2(one)
    assert dict(res.excluded) == {}
    assert res.ba["ts"] == 0.5 and res.ci["ts"] == (0.5, 0.5)
    assert res.scored == ("ts",)  # 6 resolvable: it counts toward falsification and cannot pass
    assert res.ci["ts"][0] <= frozen.H2_FALSIFY_LB and res.ba["ts"] < frozen.H2_BA
    assert dict(res.mc_fragile) == {"ts": False}  # every stream gives 0.5: nothing to flip


# --------------------------------------------------------------------------- H2: RD-B2 (I11)


def _hand_h2(strata, b):
    """RD-B2 for id 3, from the filed text: per replicate, every drawing domain in TS, audio, tab
    order draws its positives ``integers(0, n_pos, n_pos)``, then its negatives."""
    rng = np.random.default_rng(np.random.SeedSequence([20261118, 900, 3]))
    out = []
    for _ in range(b):
        for n_pos, n_neg in strata:
            out += [rng.integers(0, n_pos, n_pos), rng.integers(0, n_neg, n_neg)]
    return out


def _record_h2(monkeypatch, cells, b):
    with monkeypatch.context() as mp:
        streams = spy_streams(mp)
        res = confirm.h2(cells, b=b)
    assert [key for key, _ in streams] == [(frozen.AID["h2"],)]
    return streams[0][1].draws, res


def test_rd_b2_h2_unscored_domain_draws(monkeypatch):
    """RD-B2 (B G2, I11; id 3): a domain whose BA is defined draws, scored or not; an excluded
    domain draws nothing.

    TS has 5 resolvable cells (3 +, 2 -): BA defined, unscored (< 6). Audio has 6 (3 +, 3 -),
    scored. Tab is one-sided (synthetic: every filed class positive), excluded. The draws follow
    the hand sequence TS, audio per replicate."""
    ts_signs = {
        "elecdev__b1": 1,
        "elecdev__b2": 1,
        "forda__b2": 1,
        "pendigits__b1": -1,
        "pendigits__b3": -1,
    }
    ts = [h2_cell(c, ts_signs.get(c, 0)) for c in dom_cells("ts")]
    audio = perfect("audio")
    tab = [h2_cell(c, 1 if k % 2 else -1, True) for k, c in enumerate(dom_cells("tab"))]
    b = 3
    draws, res = _record_h2(monkeypatch, ts + audio + tab, b)
    assert res.scored == ("audio",) and set(res.ba) == {"ts", "audio"}
    assert dict(res.excluded) == {"tab": "one_sided"}
    assert same_draws(draws, _hand_h2([(3, 2), (3, 3)], b))

    # Removing TS from scoring (here by raising the scored minimum, with its cells unchanged)
    # leaves audio's draws and CI unchanged; removing TS from the input changes them.
    ts6 = [h2_cell(c, ts_signs.get(c, -1 if c == "forda__b1" else 0)) for c in dom_cells("ts")]
    draws6, scored = _record_h2(monkeypatch, ts6 + audio, b)
    assert scored.scored == ("ts", "audio")
    monkeypatch.setattr(confirm, "H2_MIN_SCORED", 7)
    draws7, unscored = _record_h2(monkeypatch, ts6 + audio, b)
    monkeypatch.undo()
    assert unscored.scored == () and set(unscored.ba) == {"ts", "audio"}
    assert same_draws(draws7, draws6)  # TS still draws (3 +, 3 -) before audio, every replicate
    assert dict(unscored.ci) == dict(scored.ci)
    alone, alone_res = _record_h2(monkeypatch, audio, b)
    assert same_draws(alone, _hand_h2([(3, 3)], b))
    # Audio's replicate-0 indices: after TS's two draws with TS present, first without it.
    assert not same_draws(alone[:2], draws6[2:4])
    assert alone_res.ci["audio"] == (1.0, 1.0)  # perfect predictions: every replicate is 1


def test_rd_b2_h2_mc_fragile_g2():
    """RD-B2's report-only band (B G2's H2 example): n_pos = 1 with TP = 1 and n_neg = 8 with
    TN = 3, BA = 0.6875. The exact P*(BA* <= 0.5) is 0.02328, so the bound reaches 0.5 only if at
    least 251 of 10,000 replicates do; the pinned key gives 233 such replicates, a lower bound of
    0.5625. 233 lies inside the band [219, 281]: MC-fragile, reported and never decided on.

    TS-only, synthetic classes: the 8 negatives are the first 8 TS cells (cell_id order), the
    first 3 predicted negative (the hits); the positive, pendigits__b3, predicted positive."""
    ts = dom_cells("ts")
    cells = [h2_cell(c, -1, k >= 3) for k, c in enumerate(ts[:-1])]
    cells.append(h2_cell(ts[-1], 1, True))
    res = confirm.h2(cells)
    assert res.ba["ts"] == 0.6875
    assert res.ci["ts"][0] == 0.5625
    assert stats.order_band(frozen.B_MAIN, 0.025) == (219, 281)
    assert dict(res.mc_fragile) == {"ts": True}

    pred = np.array([k >= 3 for k in range(8)] + [True])
    truth = np.array([False] * 8 + [True])
    reps = stats.stratified_ba(stats.analysis_rng(frozen.AID["h2"]), pred, truth, frozen.B_MAIN)
    assert int((reps <= 0.5).sum()) == 233
    s = np.sort(reps)
    assert s[219] <= 0.5 < s[281]  # the band straddles the decision "lower bound <= 0.5"
    # The band holds those two replicate values (Task X10), the MC band on the bound itself.
    assert dict(res.band) == {"ts": (float(s[219]), float(s[281]))}


# --------------------------------------------------------------------------- H2: T17


def test_h2_one_sided_exclusion_never_fires():
    """B T17: after any gate-3 tabular drop, tab's filed classes stay two-sided, so the one-sided
    exclusion (pr:974-980, over all of the domain's grid cells) never fires. Dropping adult leaves
    [F,F,F,F,T,T]; helena, [T,T,T,F,T,T]; jannis, [T,T,T,F,F,F]."""
    pinned = {
        "adult": [False, False, False, False, True, True],
        "helena": [True, True, True, False, True, True],
        "jannis": [True, True, True, False, False, False],
    }
    tab = dom_cells("tab")
    for dropped, want in pinned.items():
        kept = [c for c in tab if PRED[c]["dataset"] != dropped]
        assert [filed(c) for c in kept] == want
        # Both true signs among the resolvable cells, so the edge rule stays quiet too.
        cells = [h2_cell(c, 1 if k % 2 else -1) for k, c in enumerate(kept)]
        res = confirm.h2(cells, b=50)
        assert dict(res.excluded) == {}, dropped
        assert res.scored == ("tab",)

    # The full grid is two-sided in every domain.
    res = confirm.h2([h2_cell(c, 1 if k % 2 else -1) for k, c in enumerate(GRID)], b=50)
    assert dict(res.excluded) == {}
    # The exclusion can fire: every filed class positive (synthetic), even with an unresolvable
    # or incomplete cell among them (it counts over all grid cells, resolvable or not).
    cells = [h2_cell(c, 1 if k % 2 else -1, True) for k, c in enumerate(tab)]
    cells[0] = dataclasses.replace(
        cells[0],
        benefit=h2_benefit(
            tab[0], delta=0.1, hybrid=NAN2, resolvable=False, label="incomplete", complete=False
        ),
    )
    res = confirm.h2(cells, b=50)
    assert dict(res.excluded) == {"tab": "one_sided"} and res.n_resolvable == 8


def test_h2_edge_rule_is_checked_before_one_sided():
    """pr:972-983 numbers the edge rule 3 and the one-sided exclusion 4, and 04 §7.3 applies
    "the existing rules first and unchanged" (the edge rule), then the one-sided check. When
    both apply, the reason reported is "edge"; the domain is excluded either way, so only the
    printed reason can differ, never the verdict (Task X102, item A4)."""
    tab = dom_cells("tab")
    rest = [*perfect("ts"), *perfect("audio")]
    both = {
        # every filed class positive AND every resolvable cell one true sign
        "one_true_sign": [h2_cell(c, 1, True) for c in tab],
        # every filed class positive AND no resolvable cell at all
        "none_resolvable": [h2_cell(c, 0, True) for c in tab],
    }
    # Control: one-sided only (both true signs among the resolvable cells).
    one_sided = [h2_cell(c, 1 if k % 2 else -1, True) for k, c in enumerate(tab)]
    ref = confirm.h2([*rest, *one_sided], b=50)
    assert dict(ref.excluded) == {"tab": "one_sided"}
    for case, cells in both.items():
        res = confirm.h2([*rest, *cells], b=50)
        assert dict(res.excluded) == {"tab": "edge"}, case
        assert "tab" not in res.ba and "tab" not in res.ci, case
        # The verdict and what it rests on are those of the one-sided exclusion.
        assert (res.verdict, res.scored, dict(res.ba)) == (ref.verdict, ref.scored, dict(ref.ba))
        assert res.verdict == "pass" and res.scored == ("ts", "audio")


# --------------------------------------------------------------------------- H2: verdict order


def test_h2_verdict_order():
    """pr:986-999, checked in order, the first that applies reported: underpowered, falsified,
    pass, not supported. The 12 is absolute and an excluded domain's resolvable cells count."""
    b = 300
    # 1a. Underpowered: 11 resolvable cells (TS's 9 and 2 of audio's).
    audio2 = [h2_cell(c, 0) for c in dom_cells("audio")]
    audio2[0] = h2_cell(dom_cells("audio")[0], 1 if filed(dom_cells("audio")[0]) else -1)
    audio2[1] = h2_cell(dom_cells("audio")[1], 1 if filed(dom_cells("audio")[1]) else -1)
    res = confirm.h2([*perfect("ts"), *audio2], b=b)
    assert res.n_resolvable == 11 and res.verdict == "underpowered"

    # 1b. Underpowered with 15 >= 12 resolvable: tab's 6 resolvable cells are all one true sign
    # (edge rule, excluded) but still count toward the 12; only TS is scored.
    tab_edge = [h2_cell(c, 1 if k < 6 else 0) for k, c in enumerate(dom_cells("tab"))]
    res = confirm.h2([*perfect("ts"), *tab_edge], b=b)
    assert dict(res.excluded) == {"tab": "edge"} and "tab" not in res.ba
    assert res.n_resolvable == 15 and res.scored == ("ts",)
    assert res.verdict == "underpowered"

    # 2. Falsified: TS and tab each have BA = 0.75 (so "pass" would hold) but a lower bound
    # <= 0.5, in 2 scored domains; falsification is checked first.
    res = confirm.h2([*t3_ts(), *perfect("audio"), *t3_tab()], b=b)
    assert res.ba["ts"] == res.ba["tab"] == 0.75 and res.ba["audio"] == 1.0
    assert res.ci["ts"][0] <= 0.5 and res.ci["tab"][0] <= 0.5
    assert res.n_resolvable == 22 and res.scored == ("ts", "audio", "tab")
    assert res.verdict == "falsified"

    # 3. Pass: every scored domain predicted perfectly.
    res = confirm.h2([*perfect("ts"), *perfect("audio"), *perfect("tab")], b=b)
    assert dict(res.ba) == {"ts": 1.0, "audio": 1.0, "tab": 1.0}
    assert all(res.ci[d] == (1.0, 1.0) for d in frozen.DOMAIN_ORDER)
    assert res.verdict == "pass" and not any(res.mc_fragile.values())

    # 4. Not supported: tab's BA is 0.675 < 0.75 (TP 3/4, TN 3/5) and only tab's lower bound
    # can be <= 0.5, so neither falsified nor pass.
    tab = {
        "adult__b1": 1,
        "adult__b2": 1,
        "adult__b3": -1,
        "helena__b1": -1,
        "helena__b2": -1,
        "helena__b3": 1,
        "jannis__b1": -1,
        "jannis__b2": 1,
        "jannis__b3": -1,
    }
    res = confirm.h2(
        [*perfect("ts"), *perfect("audio"), *[h2_cell(c, s) for c, s in tab.items()]], b=b
    )
    assert abs(res.ba["tab"] - 0.675) < 1e-12
    assert res.verdict == "not_supported"


def test_h2_refuses_bad_input():
    cells = perfect("ts")
    unfiled = dataclasses.replace(cells[0], row={**cells[0].row, "h2_predicted_positive": ""})
    with pytest.raises(ValueError, match="h2_predicted_positive"):
        confirm.h2([unfiled, *cells[1:]], b=2)
    # A resolvable cell whose sign disagrees with its own hybrid interval is refused.
    bad = dataclasses.replace(
        cells[0],
        benefit=dataclasses.replace(cells[0].benefit, delta_hybrid=(-3.5, -0.5), delta=2.0),
    )
    with pytest.raises(ValueError, match="hybrid"):
        confirm.h2([bad, *cells[1:]], b=2)
    with pytest.raises(ValueError, match="twice"):
        confirm.h2(cells + cells[:1], b=2)
