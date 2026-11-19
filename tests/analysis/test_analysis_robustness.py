"""H5, the global gate and ``frac_unstable_eq`` (plan Task 29).

Spec: prereg §8 (the H5 test, the paired drop, C3 by m, C4 constant in audio) and §10.6 (the
global gate, ``frac_unstable_eq``, analysis ids 6 and 7); digest B R23-R25, G2 (RD-B2), G4
(RD-B4), G8 (RD-B8), §6 T13. The only pinned numbers are T13's, quoted from digest B §6; every
other expectation is recomputed by hand from the ``stats`` primitives, consuming the analysis
stream in RD-B2's order, so a change of draw order or of the paired-drop rule fails here.

The grids use the real primary cell ids, positions, μ and filed controls (``predictions-v1.csv``)
with synthetic runs; ``ordered_grid`` overrides μ to build verdicts known by construction.
"""

import dataclasses
import math
from fractions import Fraction

import numpy as np
import pytest

from jepa_mu.analysis import benefit, frozen, robustness, stats
from jepa_mu.eval.protocol import KNN_KS
from jepa_mu.runner import plan

PRED = {r["cell_id"]: r for r in frozen.load_predictions()}
POS = plan.grid_cell_positions(plan.GRID_CELLS_PRE_G3)
GRID = tuple(sorted(c for c, r in PRED.items() if r["role"] == "primary"))
CONTROLS = ("C1", "C2", "C3", "C4", "C5", "C6")
CTX = {
    "flagged_k": 0,
    "delta_fix": None,
    "knn_d": dict.fromkeys(KNN_KS, math.nan),
    "arm_r_floor": None,
    "attentive_delta": None,
}
TOL = 1e-12  # hand recomputations use the same primitives in the same order


# --------------------------------------------------------------------------- fixtures


def make_cell(cid: str, runs: stats.CellRuns, mu: float | None = None) -> benefit.CellInput:
    """A grid cell with ``runs``; its benefit is ``cell_benefit``'s (b = 2: d is exact)."""
    p = PRED[cid]
    ben = benefit.cell_benefit(runs, POS[cid], cell_id=cid, b=2, **CTX)
    return benefit.CellInput(
        cell_id=cid,
        domain=p["domain"],
        dataset=p["dataset"],
        backbone=p["backbone"],
        position=POS[cid],
        mu=float(p["unstable_count"]) if mu is None else float(mu),
        runs=runs,
        benefit=ben,
        row=p,
    )


def noisy_runs(g: np.random.Generator, delta: float, n_p: int = 3) -> stats.CellRuns:
    acc_p = 70.0 + delta + g.normal(size=(3, 1)) + 0.1 * g.normal(size=(3, 3))
    acc_s = 70.0 + g.normal(size=(5, 1)) + 0.1 * g.normal(size=(5, 3))
    return stats.CellRuns(acc_p[:n_p], acc_s)


def random_grid(seed: int, cells=GRID, incomplete=()) -> list[benefit.CellInput]:
    g = np.random.default_rng(seed)
    return [make_cell(c, noisy_runs(g, g.normal(0, 2), 2 if c in incomplete else 3)) for c in cells]


def random_c6(seed: int, cells=GRID) -> dict[str, list[float]]:
    """Per-run one-epoch slopes that differ a lot across a cell's 3 runs, so which ``ip`` C6
    is resampled with changes its value."""
    g = np.random.default_rng(seed)
    return {c: list(g.normal(size=3) * np.array([1.0, 10.0, 100.0])) for c in cells}


def by_domain(cells):
    return {
        dom: sorted((c for c in cells if c.domain == dom), key=lambda c: (c.dataset, c.backbone))
        for dom in frozen.DOMAIN_ORDER
    }


def hand_replicate(rng, cells, *, empty_clusters=False):
    """One replicate consumed by hand in RD-B2's order (ids 6 and 7).

    Per domain (TS, audio, tab), ``pick = integers(0, n_ds, n_ds)`` over its datasets in byte
    order, then each picked copy's cells in b1, b2, b3 order through ``resample_cell_draw``.
    RD-B4, as H1: an incomplete cell draws nothing, and only datasets with a complete cell are
    picked; a domain with none draws nothing. ``empty_clusters=True`` replays the rejected
    reading (every dataset with a grid cell stays in the pick), for contrast only.
    Returns ``({dom: [(cell, d*, draw)]}, {dom: pick})``.
    """
    copies, picks = {}, {}
    for dom, in_dom in by_domain(cells).items():
        pool = in_dom if empty_clusters else [c for c in in_dom if c.benefit.complete]
        if not pool:
            continue
        datasets = sorted({c.dataset for c in pool})
        pick = rng.integers(0, len(datasets), len(datasets))
        picks[dom] = pick
        out = []
        for k in pick:
            for c in (c for c in in_dom if c.dataset == datasets[k]):
                if not c.benefit.complete:
                    continue
                boot, draw = stats.resample_cell_draw(rng, c.runs)
                # d* as the module defines it: cell_d on the per-run means (arm_mean, exact
                # where a run's resampled probe seeds agree, X10b).
                d = stats.cell_d(stats.arm_mean(boot.acc_p), stats.arm_mean(boot.acc_s))
                out.append((c, float(d), draw))
        copies[dom] = out
    return copies, picks


def hand_delta(copies, value):
    """Δρ = ρ_pooled(μ) − |ρ_pooled(c)| over the domains defined for both (the paired drop);
    None when no domain is (a discarded replicate). ``value(cell, draw)`` is the control."""
    rmu, rc, w = {}, {}, {}
    for dom, xs in copies.items():
        d = [x[1] for x in xs]
        rmu[dom] = stats.spearman([x[0].mu for x in xs], d)
        rc[dom] = stats.spearman([value(x[0], x[2]) for x in xs], d)
        w[dom] = len(xs)
    kept = [k for k in rmu if not (math.isnan(rmu[k]) or math.isnan(rc[k]))]
    if not kept:
        return None
    ww = {k: w[k] for k in kept}
    return stats.pooled({k: rmu[k] for k in kept}, ww) - abs(
        stats.pooled({k: rc[k] for k in kept}, ww)
    )


def control_value(controls, c6):
    """``value(name)(cell, draw)``: C1-C5 fixed per cell; C6 the mean of the per-run slopes of
    the resampled Arm P runs, ``draw.ip``, the same indices d* was built from (RD-B2)."""

    def value(name):
        if name == "C6":
            return lambda cell, draw: float(np.mean(np.asarray(c6[cell.cell_id])[draw.ip]))
        return lambda cell, draw: controls[name][cell.cell_id]

    return value


class Spy:
    """Records every ``stats.analysis_rng`` call and forwards it."""

    def __init__(self):
        self.calls = []
        self.real = stats.analysis_rng

    def __call__(self, *args):
        self.calls.append(args)
        return self.real(*args)


def no_randomness(monkeypatch) -> Spy:
    spy = Spy()
    monkeypatch.setattr(stats, "analysis_rng", spy)

    def boom(*a, **k):
        raise AssertionError("drew randomness")

    monkeypatch.setattr(np.random, "default_rng", boom)
    monkeypatch.setattr(np.random, "SeedSequence", boom)
    return spy


def same(a, b) -> bool:
    """Equality that treats NaN as equal to NaN (results carry NaN for undefined values)."""
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if hasattr(a, "keys") and hasattr(b, "keys"):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def close(got: float, want: float | None) -> bool:
    """``got`` within TOL of ``want``; a discarded replicate (``want`` None) leaves NaN."""
    return math.isnan(got) if want is None else abs(got - want) < TOL


def same_result(a, b) -> bool:
    return all(same(getattr(a, f.name), getattr(b, f.name)) for f in dataclasses.fields(a))


# --------------------------------------------------------------------------- H5: paired drop


def test_h5_paired_drop_c4_audio():
    """pr §8: C4 (``data_side_only``) is 1,024 in every audio cell, so audio is dropped for
    both μ and C4 in that comparison: (9 ρ_TS + 9 ρ_TAB)/18, or (9 ρ_TS + 6 ρ_TAB)/15 after a
    tabular drop. μ's comparisons with the other controls keep audio, (9, 6, 9)/24."""
    cells = random_grid(1)
    controls = robustness.filed_controls(cells)
    # The filed C4 values pr §8 quotes; C3 enters through m (``c3_mst_slope``), never d.
    c4 = {c.dataset: controls["C4"][c.cell_id] for c in cells}
    assert c4 == {
        "audiomnist": 1024.0,
        "sc35": 1024.0,
        "pendigits": 16.0,
        "elecdev": 96.0,
        "forda": 496.0,
        "helena": 21.0,
        "jannis": 49.0,
        "adult": 81.0,
    }
    for c in cells:
        assert controls["C3"][c.cell_id] == float(PRED[c.cell_id]["c3_mst_slope"])
        assert controls["C1"][c.cell_id] == float(PRED[c.cell_id]["c1_log_size"])
    c6 = random_c6(2)
    res = robustness.h5(cells, controls, c6, b=20)
    assert res.dropped == {"C1": (), "C2": (), "C3": (), "C4": ("audio",), "C5": (), "C6": ()}

    dom = by_domain(cells)

    def rho(name, cs):
        d = [c.benefit.d for c in cs]
        rmu = stats.spearman([c.mu for c in cs], d)
        if name == "C6":  # the per-cell value: the mean over the cell's 3 pretrain seeds
            xs = [float(np.mean(c6[c.cell_id])) for c in cs]
        else:
            xs = [controls[name][c.cell_id] for c in cs]
        return rmu, stats.spearman(xs, d)

    r = {n: {k: rho(n, cs) for k, cs in dom.items()} for n in CONTROLS}
    assert math.isnan(r["C4"]["audio"][1]) and not math.isnan(r["C4"]["audio"][0])
    want_c4 = (9 * r["C4"]["ts"][0] + 9 * r["C4"]["tab"][0]) / 18 - abs(
        (9 * r["C4"]["ts"][1] + 9 * r["C4"]["tab"][1]) / 18
    )
    assert abs(res.delta_rho["C4"] - want_c4) < TOL
    for n in ("C1", "C2", "C3", "C5", "C6"):
        mu = (9 * r[n]["ts"][0] + 6 * r[n]["audio"][0] + 9 * r[n]["tab"][0]) / 24
        cc = (9 * r[n]["ts"][1] + 6 * r[n]["audio"][1] + 9 * r[n]["tab"][1]) / 24
        assert abs(res.delta_rho[n] - (mu - abs(cc))) < TOL, n

    # After a gate-3 tabular drop (jannis), C4's comparison runs on 9 TS + 6 tab cells.
    kept = [c for c in cells if c.dataset != "jannis"]
    res21 = robustness.h5(kept, robustness.filed_controls(kept), c6, b=20)
    tab = by_domain(kept)["tab"]
    rt = rho("C4", tab)
    want21 = (9 * r["C4"]["ts"][0] + 6 * rt[0]) / 15 - abs((9 * r["C4"]["ts"][1] + 6 * rt[1]) / 15)
    assert abs(res21.delta_rho["C4"] - want21) < TOL
    assert res21.dropped["C4"] == ("audio",)


# --------------------------------------------------------------------------- H5: discards


def test_h5_discarded_replicates_counted():
    """Audio's C1-C3 take 2 distinct values (one per dataset), so a replicate that draws one
    audio dataset twice has them constant: audio drops from those comparisons. With audio
    alone nothing is left, so the replicate is discarded and counted (controller ruling R-a);
    the CI uses the rest. C4 is constant in audio on the full data and in every replicate."""
    cells = [c for c in random_grid(3) if c.domain == "audio"]
    controls = robustness.filed_controls(cells)
    assert len({controls["C1"][c.cell_id] for c in cells}) == 2
    c6 = random_c6(4)
    b = 400
    res = robustness.h5(cells, controls, c6, b=b)

    rng = stats.analysis_rng(frozen.AID["h5"])
    value = control_value(controls, c6)
    twice, kept_c1 = 0, []
    for _ in range(b):
        copies, picks = hand_replicate(rng, cells)
        twice += int(picks["audio"][0] == picks["audio"][1])
        got = hand_delta(copies, value("C1"))
        if got is not None:
            kept_c1.append(got)
    assert 0 < twice < b
    for n in ("C1", "C2", "C3"):
        assert res.discarded_replicates[n] == twice, n
    assert res.discarded_replicates["C4"] == b  # never defined in audio
    assert res.discarded_replicates["C5"] == 0 and res.discarded_replicates["C6"] == 0
    assert res.dropped["C4"] == ("audio",) and res.dropped["C1"] == ()
    assert math.isnan(res.delta_rho["C4"]) and math.isnan(res.bound["C4"])
    assert len(kept_c1) == b - twice
    assert res.bound["C1"] == stats.pctl(kept_c1, 10.0)  # over the remaining replicates


def test_h5_discards_on_the_full_grid():
    """On the full grid a dataset-level control is undefined in a domain whose pick repeats one
    dataset. A replicate is discarded only when that happens in every domain at once; audio
    alone repeating (about half the replicates) only drops audio. C4 is never defined in
    audio, so its replicates are discarded whenever TS and tab both repeat."""
    cells = random_grid(5)
    controls = robustness.filed_controls(cells)
    b = 1000
    res = robustness.h5(cells, controls, random_c6(6), b=b)

    rng = stats.analysis_rng(frozen.AID["h5"])
    one = {"all": 0, "ts_tab": 0, "audio": 0}
    for _ in range(b):
        _, picks = hand_replicate(rng, cells)
        rep = {dom: len(set(p.tolist())) == 1 for dom, p in picks.items()}
        one["all"] += int(all(rep.values()))
        one["ts_tab"] += int(rep["ts"] and rep["tab"])
        one["audio"] += int(rep["audio"])
    assert 0 < one["all"] < one["ts_tab"] and one["audio"] > 10 * one["all"]
    for n in ("C1", "C2", "C3"):
        assert res.discarded_replicates[n] == one["all"], n
    assert res.discarded_replicates["C4"] == one["ts_tab"]
    assert res.discarded_replicates["C5"] == 0 and res.discarded_replicates["C6"] == 0


# --------------------------------------------------------------------------- H5: verdicts


# Permutations with Spearman ~0 against the identity (0 for n = 9, 0.0286 for n = 6).
ORTHO = {9: (0, 2, 6, 8, 7, 5, 4, 3, 1), 6: (0, 3, 5, 4, 2, 1)}


def ordered_grid():
    """μ = the cell's index i within its domain ((dataset, backbone) order) and Δ = 30**i, so d
    rises with μ by a factor of about 30 per step: ρ(μ, d) = 1 on the full data, and the order
    survives resampling. The orthogonal controls have ρ ≈ 0 with d."""
    g = np.random.default_rng(11)
    cells, index = [], {}
    for dom in frozen.DOMAIN_ORDER:
        ids = sorted(
            (c for c in GRID if PRED[c]["domain"] == dom),
            key=lambda c: (PRED[c]["dataset"], PRED[c]["backbone"]),
        )
        for i, cid in enumerate(ids):
            cells.append(make_cell(cid, noisy_runs(g, 30.0**i), mu=i))
            index[cid] = (i, len(ids))
    ortho = {cid: float(ORTHO[n][i]) for cid, (i, n) in index.items()}
    controls = {n: dict(ortho) for n in ("C1", "C2", "C3", "C4", "C5")}
    c6 = {cid: [v + 0.01 * g.normal() for _ in range(3)] for cid, v in ortho.items()}
    return cells, controls, c6, index


def test_h5_verdicts():
    cells, controls, c6, index = ordered_grid()
    b = 300

    ok = robustness.h5(cells, controls, c6, b=b)
    assert ok.verdict == "pass", ok
    assert all(ok.delta_rho[n] >= frozen.H5_MARGIN and ok.bound[n] > 0 for n in CONTROLS)

    # Falsified: an inverse control (C2 = -μ) ties μ in every replicate, because the absolute
    # value is taken (pr §8: a practitioner flips a control's sign for free), so the bound is 0.
    inverse = {**controls, "C2": {cid: -float(i) for cid, (i, _) in index.items()}}
    bad = robustness.h5(cells, inverse, c6, b=b)
    assert bad.verdict == "falsified"
    assert bad.delta_rho["C2"] == 0.0 and bad.bound["C2"] == 0.0
    assert bad.mc_fragile["C2"] is False  # every replicate is exactly 0: no stream changes it

    # Not supported: C2 = μ with b1 and b2 swapped in every dataset. μ beats it in at least 90%
    # of the replicates (bound > 0), but by less than 0.10 on the full data: ρ_C2 is 0.95 (n = 9)
    # and 0.885714 (n = 6), so Δρ̂ = 1 - 0.933929 = 0.066071.
    swap = {0: 1, 1: 0, 2: 2}
    near = {
        cid: float(3 * (i // 3) + swap[i % 3]) for cid, (i, _) in index.items()
    }  # backbone b1, b2, b3 is i % 3 in (dataset, backbone) order
    mid = robustness.h5(cells, {**controls, "C2": near}, c6, b=b)
    assert abs(mid.delta_rho["C2"] - (1 - (9 * 0.95 + 6 * (1 - 24 / 210) + 9 * 0.95) / 24)) < TOL
    assert mid.delta_rho["C2"] < frozen.H5_MARGIN and mid.bound["C2"] > 0
    assert all(mid.bound[n] > 0 for n in CONTROLS)
    assert mid.verdict == "not_supported"


def test_h5_bound_band_and_fragility_by_hand():
    """Every replicate by hand: the bound is the 10th percentile of the kept Δρ*, the band is
    the sorted kept Δρ* at ``order_band(n_kept, 0.10)`` (RD-B2, report only), and MC-fragile
    means the band straddles the decision boundary: its low end <= 0 < its high end."""
    cells, controls, c6, index = ordered_grid()
    # C2 = μ with b1 and b2 swapped in elecdev (TS) and adult (tab) only: it ties μ exactly
    # (Δρ* = 0) in a replicate that draws neither, P = (2/3)^6 = 0.088, and loses to μ in the
    # rest, so the 10% bound sits at that edge and its band straddles 0: MC-fragile. The
    # orthogonal controls are far above 0: not fragile.
    controls["C2"] = {
        cid: float({0: 1, 1: 0}.get(i, i)) if PRED[cid]["dataset"] in ("elecdev", "adult") else i
        for cid, (i, _) in index.items()
    }
    b = 120
    res = robustness.h5(cells, controls, c6, b=b)

    rng = stats.analysis_rng(frozen.AID["h5"])
    value = control_value(controls, c6)
    kept = {n: [] for n in CONTROLS}
    for _ in range(b):
        copies, _ = hand_replicate(rng, cells)
        for n in CONTROLS:
            got = hand_delta(copies, value(n))
            if got is not None:
                kept[n].append(got)
    fragile = {}
    for n in CONTROLS:
        assert res.discarded_replicates[n] == b - len(kept[n]), n
        assert abs(res.bound[n] - stats.pctl(kept[n], 10.0)) < TOL, n
        s = np.sort(kept[n])
        lo, hi = stats.order_band(len(s), 0.10)
        lo, hi = max(lo, 0), min(hi, len(s) - 1)
        assert same(res.band[n], (float(s[lo]), float(s[hi]))), n
        fragile[n] = bool(s[lo] <= 0 < s[hi])
        assert res.mc_fragile[n] is fragile[n], n
    assert fragile["C2"] and not all(fragile.values())


# --------------------------------------------------------------------------- RD-B2 / RD-B4


def test_rd_b2_h5_shared_ip(monkeypatch):
    """I11, id 6: in replicate 0, C6 and d come from the same ``ip`` (RD-B2), equal to a
    hand-sequenced consumption of ``analysis_rng(6)``; with b = 1 the bound is that replicate's
    Δρ*. An incomplete cell (RD-B4) draws nothing, so the other cells' draws are unchanged."""
    keep = ("elecdev", "forda", "audiomnist", "sc35", "adult", "helena")
    ids = [c for c in GRID if PRED[c]["dataset"] in keep]
    cells = random_grid(31, cells=ids)
    controls = robustness.filed_controls(cells)
    c6 = random_c6(32, cells=ids)

    spy = Spy()
    monkeypatch.setattr(stats, "analysis_rng", spy)
    res = robustness.h5(cells, controls, c6, b=1)
    assert spy.calls == [(frozen.AID["h5"],)]
    monkeypatch.undo()

    copies, picks = hand_replicate(stats.analysis_rng(frozen.AID["h5"]), cells)
    value = control_value(controls, c6)
    for n in CONTROLS:
        assert close(res.bound[n], hand_delta(copies, value(n))), n
    # Discriminating: C6 averaged over any other index triple of the same replicate (here the
    # first P slot's probe seeds) gives another value, so the match above pins ip itself.
    wrong = hand_delta(
        copies, lambda c, draw: float(np.mean(np.asarray(c6[c.cell_id])[draw.jp[0]]))
    )
    assert abs(res.bound["C6"] - wrong) > 1e-9

    # The b2 cell of the first TS dataset replicate 0 draws, made incomplete (2 P runs): it is
    # dropped and draws nothing, so the result equals the result without the cell, and the
    # hand sequence that skips it.
    victim = f"{sorted(('elecdev', 'forda'))[picks['ts'][0]]}__b2"
    inc = [
        make_cell(c.cell_id, stats.CellRuns(c.runs.acc_p[:2], c.runs.acc_s))
        if c.cell_id == victim
        else c
        for c in cells
    ]
    assert not next(c for c in inc if c.cell_id == victim).benefit.complete
    res_inc = robustness.h5(inc, controls, c6, b=1)
    res_abs = robustness.h5([c for c in cells if c.cell_id != victim], controls, c6, b=1)
    assert same_result(res_inc, res_abs)
    copies_inc, _ = hand_replicate(stats.analysis_rng(frozen.AID["h5"]), inc)
    assert all(c.cell_id != victim for xs in copies_inc.values() for c, _, _ in xs)
    for n in CONTROLS:
        assert close(res_inc.bound[n], hand_delta(copies_inc, value(n))), n
    # Not vacuous: complete, the victim draws, which shifts every draw after it (the b3 cell of
    # its own copy first).
    d_full = [(c.cell_id, d) for xs in copies.values() for c, d, _ in xs if c.cell_id != victim]
    d_inc = [(c.cell_id, d) for xs in copies_inc.values() for c, d, _ in xs]
    assert d_full[:1] == d_inc[:1] and d_full[1] != d_inc[1]


def test_rd_b4_wholly_incomplete_dataset_leaves_the_pick():
    """RD-B4, exactly as H1 (``confirm._clusters``; Task 13's ``pendigits`` case): a dataset whose
    cells are all incomplete is not a resampling unit. It leaves the pick, so TS draws
    ``integers(0, 2, 2)`` instead of ``integers(0, 3, 3)``, and every result equals the one on
    the grid without those cells. A domain with no complete cell does not draw at all."""
    base = random_grid(91)

    def incomplete(c):
        return make_cell(c.cell_id, stats.CellRuns(c.runs.acc_p[:2], c.runs.acc_s))

    cells = [incomplete(c) if c.dataset == "pendigits" else c for c in base]
    absent = [c for c in base if c.dataset != "pendigits"]
    controls, c6 = robustness.filed_controls(cells), random_c6(92)
    res = robustness.h5(cells, controls, c6, b=1)

    copies, picks = hand_replicate(stats.analysis_rng(frozen.AID["h5"]), cells)
    assert picks["ts"].shape == (2,) and set(picks["ts"].tolist()) <= {0, 1}  # n_ds = 2
    assert all(c.dataset != "pendigits" for c, _, _ in copies["ts"])
    value = control_value(controls, c6)
    for n in CONTROLS:
        assert close(res.bound[n], hand_delta(copies, value(n))), n
    assert same_result(res, robustness.h5(absent, robustness.filed_controls(absent), c6, b=1))
    fe = robustness.frac_eq(cells, b=1)
    assert same_result(fe, robustness.frac_eq(absent, b=1))
    # Not vacuous: keeping pendigits as an empty cluster (n_ds = 3) consumes another stream.
    old, old_picks = hand_replicate(
        stats.analysis_rng(frozen.AID["h5"]), cells, empty_clusters=True
    )
    assert old_picks["ts"].shape == (3,)
    assert not all(close(res.bound[n], hand_delta(old, value(n))) for n in CONTROLS)

    # A wholly incomplete domain (audio) draws nothing and is in no statistic: no paired drop
    # to report for C4, and the results equal the grid without audio.
    no_audio = [incomplete(c) if c.domain == "audio" else c for c in base]
    without = [c for c in base if c.domain != "audio"]
    _, picks_na = hand_replicate(stats.analysis_rng(frozen.AID["h5"]), no_audio)
    assert "audio" not in picks_na
    got = robustness.h5(no_audio, robustness.filed_controls(no_audio), c6, b=1)
    assert same_result(got, robustness.h5(without, robustness.filed_controls(without), c6, b=1))
    assert got.dropped["C4"] == ()
    assert set(robustness.frac_eq(no_audio, b=1).rho) == {"ts", "tab"}


# --------------------------------------------------------------------------- float ties (X10a)

# Permutations of range(n) with a given Σ(p_i - i)², so Spearman with d (rising in i) is exactly
# 1 - 6S/(n(n² - 1)): n = 9 gives 1 - S/120, n = 6 gives 1 - S/35.
PERM_S = {
    (9, 0): tuple(range(9)),
    (9, 12): (0, 1, 2, 3, 4, 6, 7, 8, 5),
    (9, 44): (0, 1, 2, 4, 6, 8, 7, 5, 3),
    (9, 48): (0, 1, 2, 4, 7, 8, 6, 5, 3),
    (9, 64): (0, 1, 2, 6, 8, 7, 5, 4, 3),
    (6, 2): (0, 1, 2, 3, 5, 4),
    (6, 14): (0, 1, 3, 5, 4, 2),
    (6, 16): (0, 1, 4, 5, 2, 3),
}


def exact_rho(n: int, s: int) -> Fraction:
    assert sum((a - i) ** 2 for i, a in enumerate(PERM_S[(n, s)])) == s
    return 1 - Fraction(6 * s, n * (n * n - 1))


def tie_grid(monkeypatch, mu_s, c2_s):
    """``ordered_grid`` (d rising in the index i) with μ and C2 set to the permutations of
    ``PERM_S`` whose distances are ``mu_s`` and ``c2_s`` per domain, and a degenerate bootstrap
    whose every replicate is the full data (each cell itself, ip = 0, 1, 2). Every Δρ* then
    equals Δρ̂, so the bound is Δρ̂ and a tie built into the full data reaches the decision
    exactly. The other controls are the orthogonal ones (Δρ̂ ≈ 0.59 or more)."""
    cells, controls, c6, index = ordered_grid()

    def perm(s_by_dom, cid):
        i, n = index[cid]
        return float(PERM_S[(n, s_by_dom[PRED[cid]["domain"]])][i])

    cells = [dataclasses.replace(c, mu=perm(mu_s, c.cell_id)) for c in cells]
    controls["C2"] = {cid: perm(c2_s, cid) for cid in index}

    def same_data(rng, layout):
        return {
            dom.name: [robustness._Copy(c, c.benefit.d, np.arange(3)) for c in dom.cells]
            for dom in layout
        }

    monkeypatch.setattr(robustness, "_replicate", same_data)
    return cells, controls, c6


def pooled_exact(s_by_dom) -> Fraction:
    n = {"ts": 9, "audio": 6, "tab": 9}
    return sum(n[k] * exact_rho(n[k], s) for k, s in s_by_dom.items()) / 24


def test_h5_exact_margin_tie_passes(monkeypatch):
    """RD-B9 (X10a): Δρ̂ = ρ_pooled(μ) − |ρ_pooled(C2)| = 3/5 − 1/2 = 1/10 exactly, which floats
    compute as 0.09999999999999998. The prereg's ">= 0.10" holds at a tie, so H5 passes."""
    mu_s = {"ts": 48, "audio": 14, "tab": 48}
    c2_s = {"ts": 64, "audio": 14, "tab": 64}
    assert pooled_exact(mu_s) - pooled_exact(c2_s) == Fraction(1, 10)
    cells, controls, c6 = tie_grid(monkeypatch, mu_s, c2_s)
    res = robustness.h5(cells, controls, c6, b=20)
    assert abs(res.delta_rho["C2"] - 0.1) < 1e-15 and res.bound["C2"] == res.delta_rho["C2"]
    assert res.delta_rho["C2"] < frozen.H5_MARGIN  # the raw ">=" would miss it: the tie bites
    assert res.verdict == "pass"


def test_h5_exact_zero_bound_falsifies(monkeypatch):
    """RD-B9 (X10a): μ and C2 differ per domain but pool to 95/112 both, so every Δρ* is exactly
    0, which floats compute as about 1.1e-16. The prereg's "bound <= 0" holds at a tie, so H5 is
    falsified, and the band (both ends the same value) is not fragile."""
    mu_s = {"ts": 0, "audio": 16, "tab": 12}
    c2_s = {"ts": 0, "audio": 2, "tab": 44}
    assert pooled_exact(mu_s) == pooled_exact(c2_s) == Fraction(95, 112)
    cells, controls, c6 = tie_grid(monkeypatch, mu_s, c2_s)
    res = robustness.h5(cells, controls, c6, b=20)
    assert abs(res.bound["C2"]) < 1e-15
    assert res.bound["C2"] > 0.0  # the raw "<= 0" would miss it: the tie bites
    assert res.verdict == "falsified" and res.mc_fragile["C2"] is False


def test_rd_b9_global_gate_ties(monkeypatch):
    """RD-B9 on the global gate. R̂ "> 0" and |ρ_dis| "> 1" exclude a tie: an R̂ of ~2e-12 is not
    estimable, a |ρ_dis| 1e-12 above 1 is not flagged (the raw comparisons said otherwise).
    ρ_global ">= 0.7" includes one: a ρ_global computed 1e-12 below 0.7 passes."""
    r_bar = 1e-12
    assert stats.spearman_brown(r_bar) > 0.0
    assert robustness.disattenuate(0.5, r_bar) == (None, None, False)
    r_hat = stats.spearman_brown(0.55)
    r_hat_out, rho_dis, flagged = robustness.disattenuate(math.sqrt(r_hat) * (1 + 1e-12), 0.55)
    assert r_hat_out == r_hat and rho_dis > 1.0 and flagged is False
    _, rho_dis, flagged = robustness.disattenuate(-math.sqrt(r_hat) * (1 + 1e-12), 0.55)
    assert rho_dis < -1.0 and flagged is False

    cells = random_grid(61)
    real = stats.spearman
    calls = []

    def first_low(x, y):  # the gate's first Spearman is ρ_global (μ with d); the splits follow
        calls.append(None)
        return frozen.GLOBAL_RHO - 1e-12 if len(calls) == 1 else real(x, y)

    monkeypatch.setattr(stats, "spearman", first_low)
    gate = robustness.global_gate(cells)
    assert gate.rho_global < frozen.GLOBAL_RHO and gate.passed is True
    assert len(calls) == 1 + len(stats.SPLITS)


def test_dstar_inf_is_ranked_not_discarded():
    """G10: a cell with no within-cell spread has s = 0, so d = +inf on the full data and in
    every replicate. Ranks handle ±inf, so nothing refuses it and no replicate is discarded for
    it; only an undefined (constant) correlation is."""
    cells = random_grid(42)
    flat = stats.CellRuns(np.full((3, 3), 75.0), np.full((5, 3), 70.0))
    cells = [make_cell(c.cell_id, flat) if c.cell_id == "forda__b3" else c for c in cells]
    assert next(c for c in cells if c.cell_id == "forda__b3").benefit.d == math.inf
    res = robustness.h5(cells, robustness.filed_controls(cells), random_c6(43), b=30)
    assert res.discarded_replicates["C5"] == 0 and res.discarded_replicates["C6"] == 0
    assert all(math.isfinite(res.bound[n]) for n in ("C5", "C6"))
    fe = robustness.frac_eq(cells, b=30)
    assert fe.discarded == {"ts": 0, "audio": 0, "tab": 0, "pooled": 0}
    ts = by_domain(cells)["ts"]
    want = stats.spearman([float(c.row["frac_unstable_eq"]) for c in ts], [c.benefit.d for c in ts])
    assert fe.rho["ts"] == want
    gate = robustness.global_gate(cells)
    assert math.isfinite(gate.rho_global)


def test_h5_refuses_bad_inputs():
    cells = random_grid(51, cells=GRID[:6])
    controls = robustness.filed_controls(cells)
    c6 = random_c6(52, cells=GRID[:6])
    with pytest.raises(ValueError, match="C1"):
        robustness.h5(cells, {k: v for k, v in controls.items() if k != "C1"}, c6, b=1)
    with pytest.raises(ValueError, match="C6"):
        robustness.h5(cells, {**controls, "C6": controls["C1"]}, c6, b=1)
    with pytest.raises(ValueError, match="3"):
        robustness.h5(cells, controls, {**c6, GRID[0]: [0.1, 0.2]}, b=1)
    with pytest.raises(KeyError):
        robustness.h5(cells, controls, {k: v for k, v in c6.items() if k != GRID[0]}, b=1)
    with pytest.raises(ValueError, match="twice"):
        robustness.h5([*cells, cells[0]], controls, c6, b=1)
    with pytest.raises(ValueError, match="finite"):
        robustness.h5(cells, {**controls, "C2": {**controls["C2"], GRID[0]: math.nan}}, c6, b=1)


# --------------------------------------------------------------------------- global gate


def test_global_gate_disattenuation():
    """B T13: r̄ 0.55 -> R̂ 0.709677 -> ρ_dis 0.593526 at ρ_obs 0.5 (6 dp). R̂ <= 0 means
    "not estimable" (None); |ρ_dis| > 1 is reported as is and flagged."""
    r_hat, rho_dis, flagged = robustness.disattenuate(0.5, 0.55)
    assert abs(r_hat - 0.709677) < 1e-6 and abs(rho_dis - 0.593526) < 1e-6 and not flagged
    assert robustness.disattenuate(0.5, 0.0) == (None, None, False)
    assert robustness.disattenuate(0.5, -0.3) == (None, None, False)
    r_hat, rho_dis, flagged = robustness.disattenuate(0.9, 0.5)
    assert rho_dis == 0.9 / math.sqrt(2 / 3) and rho_dis > 1 and flagged

    # End to end: two cells whose order flips between the halves of every split with P seed 0
    # alone in half A (ρ = -1), and ties in half B of the other 20 splits (undefined: those
    # splits are discarded and counted). r̄ = -1, so R̂ = -inf <= 0: not estimable.
    s = np.repeat(np.arange(5.0)[:, None], 3, axis=1)
    x = make_cell("forda__b1", stats.CellRuns(np.array([[10.0] * 3, [0.0] * 3, [0.0] * 3]), s))
    y = make_cell("forda__b2", stats.CellRuns(np.array([[0.0] * 3, [10.0] * 3, [10.0] * 3]), s))
    gate = robustness.global_gate([x, y])
    assert gate.r_hat is None and gate.rho_dis is None and gate.flagged is False
    assert gate.discarded_splits == 20
    assert gate.rho_global == 1.0 and gate.passed  # μ and d both rise from b1 to b2


def test_rd_b4_global_gate_by_hand(monkeypatch):
    """ρ_global over the complete cells (RD-B4), ≥ 0.7 to pass; R̂ from the 30 pinned splits'
    half-grid Spearman (``half_d`` per half); nothing is drawn."""
    cells = random_grid(61, incomplete=("helena__b2",))
    spy = no_randomness(monkeypatch)
    gate = robustness.global_gate(cells)
    assert spy.calls == []
    full = [c for c in cells if c.benefit.complete]
    assert len(full) == 23
    rho = stats.spearman([c.mu for c in full], [c.benefit.d for c in full])
    rs = []
    for a_p, a_s, b_p, b_s in stats.SPLITS:
        per = [(stats.arm_mean(c.runs.acc_p), stats.arm_mean(c.runs.acc_s)) for c in full]
        da = [stats.half_d(p[list(a_p)], q[list(a_s)]) for p, q in per]
        db = [stats.half_d(p[list(b_p)], q[list(b_s)]) for p, q in per]
        rs.append(stats.spearman(da, db))
    assert not any(math.isnan(r) for r in rs) and gate.discarded_splits == 0
    r_bar = math.fsum(rs) / len(rs)
    assert gate.rho_global == rho and gate.passed is (rho >= frozen.GLOBAL_RHO)
    want = robustness.disattenuate(rho, r_bar)
    assert (gate.r_hat, gate.rho_dis, gate.flagged) == want

    assert rho < frozen.GLOBAL_RHO and not gate.passed  # random d against the filed μ
    rising = [dataclasses.replace(c, mu=c.benefit.d) for c in cells]
    assert robustness.global_gate(rising).rho_global == 1.0
    assert robustness.global_gate(rising).passed


# --------------------------------------------------------------------------- frac_unstable_eq


def test_rd_b8_frac_eq_no_threshold():
    """RD-B8: the per-domain Spearman of ``frac_unstable_eq`` with d and the pooled 9/6/9
    value, each with a CI; no verdict, no threshold."""
    names = {f.name for f in dataclasses.fields(robustness.FracEq)}
    assert not names & {"verdict", "passed", "pass_", "threshold"}
    cells = random_grid(71)
    res = robustness.frac_eq(cells, b=50)
    rho = {}
    for dom, cs in by_domain(cells).items():
        fe = [float(c.row["frac_unstable_eq"]) for c in cs]
        rho[dom] = stats.spearman(fe, [c.benefit.d for c in cs])
        assert res.rho[dom] == rho[dom]
    want = (9 * rho["ts"] + 6 * rho["audio"] + 9 * rho["tab"]) / 24
    assert abs(res.pooled - want) < TOL
    assert set(res.ci) == {"ts", "audio", "tab", "pooled"}
    assert all(lo <= hi for lo, hi in res.ci.values())


def test_rd_b2_frac_eq_order(monkeypatch):
    """Id 7: replicate 0 follows RD-B2's order on ``analysis_rng(7)`` (b = 1: each CI is that
    replicate's ρ*); an incomplete cell draws nothing and the weights count the cells used."""
    cells = random_grid(81, incomplete=("sc35__b1",))
    spy = Spy()
    monkeypatch.setattr(stats, "analysis_rng", spy)
    res = robustness.frac_eq(cells, b=1)
    assert spy.calls == [(frozen.AID["frac_eq"],)]
    monkeypatch.undo()

    copies, _ = hand_replicate(stats.analysis_rng(frozen.AID["frac_eq"]), cells)
    rho, w = {}, {}
    for dom, xs in copies.items():
        rho[dom] = stats.spearman(
            [float(c.row["frac_unstable_eq"]) for c, _, _ in xs], [d for _, d, _ in xs]
        )
        w[dom] = len(xs)
        assert res.ci[dom] == (rho[dom], rho[dom]), dom
    pooled = stats.pooled(rho, w)
    assert res.ci["pooled"] == (pooled, pooled)
    # The point weights count the complete cells: audio has 5 here.
    full = by_domain([c for c in cells if c.benefit.complete])
    pt = {
        dom: stats.spearman(
            [float(c.row["frac_unstable_eq"]) for c in cs], [c.benefit.d for c in cs]
        )
        for dom, cs in full.items()
    }
    assert abs(res.pooled - (9 * pt["ts"] + 5 * pt["audio"] + 9 * pt["tab"]) / 23) < TOL
