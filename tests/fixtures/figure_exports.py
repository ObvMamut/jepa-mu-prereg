"""Synthetic scorecard exports, verdicts and smoke trajectories for the figure tests.

The figure pipeline (``jepa_mu.analysis.figures``) reads the three derived exports the scorecard
writes (``grid.csv``, ``benefit.csv``, ``predictors.csv``, 04 §7.8) and, optionally, the
scorecard's in-memory ``Verdicts``. Its tests must never read a real result (the fleet rules: no
``results/results.csv``, no interim, no ``runs/``), so everything here is made up, and every
header comes from the package's own column constants, never retyped:

* ``grid.csv`` columns are ``benefit.GRID_COLUMNS``;
* ``benefit.csv`` columns are ``scorecard.BENEFIT_CSV_COLUMNS``;
* ``predictors.csv`` columns are ``scorecard.PREDICTOR_COLUMNS``.

The values are small and hand-chosen, with one of each special case the figures must keep and
mark: a flagged cell (``elecdev__b2``, ``flagged_k = 1``), an incomplete cell (``helena__b3``: 2
Arm P runs, every CI empty), a complete cell whose hybrid interval is undefined (``adult__b2``,
label ``unresolvable``), a cell with an infinite CI bound (``sc35__b1``, G10), a complete cell
whose arms are constant so d = +inf (``helena__b2``, G10: s_pooled = 0), a gate-3-dropped row in
``predictors.csv`` (``jannis__b1``, ``in_grid=false``) and the two anchors. The domains
are smaller than the real 9/6/9 on purpose: ts 6 cells, audio 3, tab 6.

Δ in ``benefit.csv`` is computed here from the same accuracies ``grid.csv`` holds, so the figure
code's cross-check (Arm P mean minus Arm S mean equals the exported Δ) passes; d, its CIs and the
hybrid bounds are synthetic numbers with the right shape, not a bootstrap.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jepa_mu.analysis import benefit, scorecard
from jepa_mu.analysis.confirm import H1Result, H2Result
from jepa_mu.analysis.frozen import THETA_STAR
from jepa_mu.analysis.robustness import CONTROLS, FracEq, GlobalGate, H5Result
from jepa_mu.analysis.secondary import COMPONENTS, AnchorResult, H3Result, H4Result
from jepa_mu.eval.protocol import KNN_KS
from jepa_mu.mediators.snapshots import Snapshot
from jepa_mu.utils.log import encode_csv_line, format_cell

DOMAINS = MappingProxyType(
    {"ts": ("forda", "elecdev"), "audio": ("sc35",), "tab": ("adult", "helena")}
)
BACKBONES = ("b1", "b2", "b3")
ANCHORS = ("cifar100__b1", "cifar100__b3")
DROPPED = "jannis__b1"
FLAGGED = "elecdev__b2"
INCOMPLETE = "helena__b3"
UNRESOLVABLE = "adult__b2"
INF_CI = "sc35__b1"
INF_D = "helena__b2"  # constant arms: s_pooled = 0, d = +inf (G10), and it still ranks

# frac_unstable per grid cell. The filed H2 class is "frac_unstable >= θ*_dom" (07 D13's
# rule) with the frozen θ* (frozen.THETA_STAR: ts 0.98465, audio 0.99923, tab 0.87421), so these
# values straddle it; two ts cells tie at 1.0 to exercise the tie order.
FRAC = MappingProxyType(
    {
        "forda__b1": 0.80,
        "forda__b2": 0.90,
        "forda__b3": 1.0,
        "elecdev__b1": 0.85,
        "elecdev__b2": 1.0,
        "elecdev__b3": 0.99,
        "sc35__b1": 0.97,
        "sc35__b2": 0.9995,
        "sc35__b3": 1.0,
        "adult__b1": 0.70,
        "adult__b2": 0.80,
        "adult__b3": 0.90,
        "helena__b1": 0.75,
        "helena__b2": 0.88,
        "helena__b3": 0.95,
    }
)
# Arm P minus Arm S, points, before the seed noise; signs mixed in every domain.
SHIFT = MappingProxyType(
    {
        "forda__b1": -2.0,
        "forda__b2": 1.0,
        "forda__b3": 3.0,
        "elecdev__b1": -1.0,
        "elecdev__b2": 2.5,
        "elecdev__b3": 0.5,
        "sc35__b1": -1.5,
        "sc35__b2": 1.5,
        "sc35__b3": 4.0,
        "adult__b1": -3.0,
        "adult__b2": 0.0,
        "adult__b3": 2.0,
        "helena__b1": -0.5,
        "helena__b2": 1.2,
        "helena__b3": 2.2,
    }
)
_P_NOISE = (-0.4, 0.1, 0.3)
_S_NOISE = (-0.8, -0.3, 0.0, 0.4, 0.7)
_R_NOISE = (-0.2, 0.0, 0.2)
_PROBE = (-0.05, 0.0, 0.05)  # centred, so a run's mean is its designed value


def grid_cells() -> tuple[str, ...]:
    return tuple(f"{ds}__{b}" for dss in DOMAINS.values() for ds in dss for b in BACKBONES)


def domain_of(cell_id: str) -> str:
    if cell_id in ANCHORS:
        return "anchor"
    ds = cell_id.split("__")[0]
    if cell_id == DROPPED:
        return "tab"
    return next(d for d, dss in DOMAINS.items() if ds in dss)


def positions() -> dict[str, int]:
    """cells.csv's positions: every row (grid, anchors, the dropped slot) in byte order."""
    every = sorted((*grid_cells(), *ANCHORS, DROPPED), key=str.encode)
    return {c: i for i, c in enumerate(every)}


def _base(cell_id: str) -> float:
    """A cell's Arm S level in points: distinct per dataset and backbone."""
    ds, b = cell_id.split("__")
    return 40.0 + 7.0 * (sum(map(ord, ds)) % 7) + 2.0 * BACKBONES.index(b)


def arm_runs(cell_id: str) -> dict[str, list[list[float]]]:
    """Per arm, each run's test top-1 per probe seed, in points."""
    base = _base(cell_id)
    n_p = 2 if cell_id == INCOMPLETE else 3
    noise_p, noise_s = (0.0,) * 3, (0.0,) * 5  # INF_D: every run of an arm alike
    if cell_id != INF_D:
        noise_p, noise_s = _P_NOISE, _S_NOISE
    p = [[base + SHIFT[cell_id] + e + q for q in _PROBE] for e in noise_p[:n_p]]
    s = [[base + e + q for q in _PROBE] for e in noise_s]
    r = [[12.0 + 0.5 * BACKBONES.index(cell_id[-2:]) + e + q for q in _PROBE] for e in _R_NOISE]
    return {"jepa": p, "sup": s, "rand": r}


def _row(columns: tuple[str, ...], values: Mapping[str, object]) -> bytes:
    if set(values) != set(columns):
        raise AssertionError(f"fixture row keys {sorted(set(values) ^ set(columns))} mismatch")
    return encode_csv_line([format_cell(values[c]) for c in columns])


def _csv(columns: tuple[str, ...], rows: list[Mapping[str, object]]) -> bytes:
    return encode_csv_line(columns) + b"".join(_row(columns, r) for r in rows)


def grid_rows() -> list[dict]:
    """grid.csv: the linear primary rows of every arm, plus rows the figures must ignore (a kNN
    row per run and Arm P seed 0's hfix rows)."""
    rows = []
    for cell in grid_cells():
        dom = domain_of(cell)
        ds, bb = cell.split("__")
        for arm, runs in arm_runs(cell).items():
            for seed, vals in enumerate(runs):
                entries = [("primary", "linear", k, v / benefit.POINTS) for k, v in enumerate(vals)]
                entries.append(("primary", f"knn{KNN_KS[0]}", -1, 0.33))
                if arm == "jepa" and seed == 0:
                    entries += [("hfix", "linear", k, 0.99) for k in range(3)]
                flagged = cell == FLAGGED and arm == "jepa" and seed == 1
                for checkpoint, endpoint, probe_seed, acc in entries:
                    rows.append(
                        {
                            "cell_id": cell,
                            "domain": dom,
                            "dataset": ds,
                            "backbone": bb,
                            "arm": arm,
                            "train_seed": seed,
                            "run_id": f"p9-{ds}-{bb}-{arm}-s{seed}",
                            "checkpoint": checkpoint,
                            "endpoint": endpoint,
                            "probe_seed": probe_seed,
                            "probe_lr": "0.001",
                            "top1_acc": acc,
                            "status": "flagged_degenerate" if flagged else "ok",
                            "note": "",
                        }
                    )
    return rows


def _mean(x) -> float:
    return float(np.mean(np.asarray(x, dtype=np.float64)))


def benefit_rows() -> list[dict]:
    pos = positions()
    rows = []
    for cell in sorted(grid_cells(), key=pos.__getitem__):
        runs = arm_runs(cell)
        rp = [_mean(r) for r in runs["jepa"]]
        rs = [_mean(r) for r in runs["sup"]]
        delta = _mean(rp) - _mean(rs)
        n_p, n_s = len(rp), len(rs)
        s_p, s_s = float(np.std(rp, ddof=1)), float(np.std(rs, ddof=1))
        s_pooled = math.sqrt(((n_p - 1) * s_p**2 + (n_s - 1) * s_s**2) / (n_p + n_s - 2))
        d = delta / s_pooled if s_pooled > 0 else math.copysign(math.inf, delta)
        complete = cell != INCOMPLETE
        label = "ok" if complete else "incomplete"
        nan = math.nan
        d_ci = (d - 1.0, d + 1.0) if complete else (nan, nan)
        hybrid = (delta - 2.0, delta + 2.0) if complete else (nan, nan)
        if cell == UNRESOLVABLE:
            label, hybrid = "unresolvable", (nan, nan)
        if cell == INF_CI:
            d_ci = (d - 1.0, math.inf)
        resolvable = bool(hybrid[0] > 0 or hybrid[1] < 0)
        flagged_k = 1 if cell == FLAGGED else 0
        ds, bb = cell.split("__")
        rows.append(
            {
                "position": pos[cell],
                "cell_id": cell,
                "domain": domain_of(cell),
                "dataset": ds,
                "backbone": bb,
                "mu": float(100 + 10 * pos[cell]),
                "complete": complete,
                "label": label,
                "flagged_k": flagged_k,
                "flagged": flagged_k >= 1,
                "delta": delta,
                "s_p": s_p,
                "s_s": s_s,
                "s_pooled": s_pooled,
                "d": d,
                "jd": 0.8686 * d,
                "delta_ci_lo": delta - 1.5 if complete else nan,
                "delta_ci_hi": delta + 1.5 if complete else nan,
                "d_ci_lo": d_ci[0],
                "d_ci_hi": d_ci[1],
                "delta_se": 0.8 if complete else nan,
                "delta_df": 5.5 if complete else nan,
                "delta_hybrid_lo": hybrid[0],
                "delta_hybrid_hi": hybrid[1],
                "resolvable": resolvable,
                "var_d_boot": 0.1 if complete else nan,
                "var_delta_boot": 0.2 if complete else nan,
                "v_bar": 0.05 if complete else nan,
                **{f"knn{k}_d": 0.5 for k in KNN_KS},
                "attentive_delta": None,
                "arm_r_floor": _mean([_mean(r) for r in runs["rand"]]),
                "delta_fix": None,
                "delta_fix_status": "absent: no seed-0 continuation (ladder item 3)",
                "arm_r_n": 3,
                # Every Arm S seed plateaued, except on the incomplete cell: there a seed has no
                # rows and the rest hit the cap, so its flag is undetermined and exports empty
                # (fix round 1, I1); the figures read that empty value too.
                **dict.fromkeys(scorecard.BUDGET_CENSORED, None if cell == INCOMPLETE else False),
            }
        )
    return rows


def predictor_rows() -> list[dict]:
    pos = positions()
    rows = []
    for cell in sorted(pos, key=pos.__getitem__):
        ds, bb = cell.split("__")
        in_grid = cell not in ANCHORS and cell != DROPPED
        mu = 100 + 10 * pos[cell]
        rows.append(
            {
                "position": pos[cell],
                "cell_id": cell,
                "domain": domain_of(cell),
                "dataset": ds,
                "backbone": bb,
                "in_grid": "true" if in_grid else "false",
                "unstable_count": str(mu),  # filed as an int string; benefit.csv has its float
                "mu_max": "3.5",
                "frac_unstable": repr(FRAC.get(cell, 0.9)),
                "frac_unstable_eq": "0.5",
                "c1_log_size": "9.1",
                "c2_spectral_slope": "-1.2",
                "c3_mst_slope": "0.4",
                "data_side_only": "1024",
                "pred_side_only": "77",
                "c6_one_epoch_slope": 0.1 * pos[cell] if in_grid or cell in ANCHORS else None,
                # a cell without its 3 Arm P slopes exports an empty slope (secondary.seed_mean)
                "early_rank_slope": None if cell == INCOMPLETE else 0.5 + 0.01 * mu,
                # the realized counts (A2): like the slope, empty without the 3 Arm P logs
                **dict.fromkeys(scorecard.REALIZED, None if cell == INCOMPLETE else 1.0),
            }
        )
    return rows


def predictions() -> list[dict[str, str]]:
    """The filed columns F4 reads (``frac_unstable``, ``theta_star_domain``,
    ``h2_predicted_positive``), made up with 07 D13's rule over this fixture's cells and the
    frozen θ*_dom (``frozen.THETA_STAR``, written as predictions-v1.csv writes it)."""
    out = []
    for dom, dss in DOMAINS.items():
        theta = THETA_STAR[dom]
        for c in (f"{ds}__{b}" for ds in dss for b in BACKBONES):
            out.append(
                {
                    "cell_id": c,
                    "domain": dom,
                    "frac_unstable": repr(FRAC[c]),
                    "theta_star_domain": repr(theta),
                    "h2_predicted_positive": "true" if FRAC[c] >= theta else "false",
                }
            )
    return out


def export_bytes() -> dict[str, bytes]:
    return {
        "grid.csv": _csv(benefit.GRID_COLUMNS, grid_rows()),
        "benefit.csv": _csv(scorecard.BENEFIT_CSV_COLUMNS, benefit_rows()),
        "predictors.csv": _csv(scorecard.PREDICTOR_COLUMNS, predictor_rows()),
    }


def write_exports(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in export_bytes().items():
        (directory / name).write_bytes(data)
    return directory


# --------------------------------------------------------------------------- verdicts


def _per_domain(values) -> Mapping:
    return MappingProxyType(dict(zip(("ts", "audio", "tab"), values, strict=True)))


def verdicts() -> scorecard.Verdicts:
    """A made-up ``scorecard.Verdicts``: every field filled, with one undefined value and one
    excluded domain so the figures' special paths run."""
    nan = math.nan
    h1 = H1Result(
        rho_dom=_per_domain((0.6, nan, 0.3)),
        rho_pooled=0.42,
        ci=(0.05, 0.71),
        verdict="not_supported",
        undefined=("audio",),
        dropped_replicates=3,
        incomplete=(INCOMPLETE,),
        band=(0.04, 0.06),
        mc_fragile=False,
    )
    h2 = H2Result(
        ba=MappingProxyType({"ts": 0.83, "tab": 0.5}),
        ci=MappingProxyType({"ts": (0.6, 1.0), "tab": (0.5, 0.5)}),
        scored=("ts",),
        excluded=MappingProxyType({"audio": "one_sided"}),
        n_resolvable=9,
        verdict="underpowered",
        band=MappingProxyType({"ts": (0.58, 0.62)}),
        mc_fragile=MappingProxyType({"ts": False}),
    )
    shares = MappingProxyType(dict(zip(COMPONENTS, (0.2, 0.5, 0.3), strict=True)))
    h3 = H3Result(
        components=MappingProxyType(dict(zip(COMPONENTS, (0.4, 1.0, 0.6), strict=True))),
        raw=MappingProxyType(dict(zip(COMPONENTS, (0.4, 1.0, 0.6), strict=True))),
        zeroed=(),
        mean_squares=MappingProxyType({"ms_b": 2.0, "ms_d": 3.0, "ms_bc": 1.0}),
        n_b=3,
        n_d=5,
        coef_b=5.0,
        coef_d=3.0,
        v_bar=0.05,
        share=0.7,
        share_ci=(0.45, 0.88),
        shares=shares,
        shares_ci=MappingProxyType(
            dict(zip(COMPONENTS, ((0.05, 0.4), (0.3, 0.7), (0.1, 0.5)), strict=True))
        ),
        order_match=_per_domain((True, False, False)),
        order_undefined=("tab",),
        alpha=_per_domain(
            (
                MappingProxyType({"b1": -0.8, "b2": 0.5, "b3": 0.3}),
                MappingProxyType({"b1": 0.2, "b2": -0.4, "b3": 0.2}),
                MappingProxyType({"b1": nan, "b2": nan, "b3": nan}),
            )
        ),
        order_match_rate=_per_domain((0.7, 0.2, nan)),
        incomplete=(INCOMPLETE,),
        degenerate=(),
        discarded_replicates=0,
        undefined_share_replicates=0,
        interaction_dominated=False,
        verdict="pass",
    )
    h4 = H4Result(
        l1=_per_domain(("holds", "indeterminate", "fails")),
        l1_rho=_per_domain((0.8, 0.5, 0.1)),
        l1_ci=_per_domain(((0.5, 0.95), (-0.2, 0.9), (-0.5, 0.6))),
        l2=_per_domain(("fails", "undefined", "holds")),
        l2_rho=_per_domain((0.2, nan, 0.75)),
        l2_ci=_per_domain(((-0.3, 0.6), (nan, nan), (0.4, 0.9))),
        rho_mu_d=_per_domain((0.6, 0.05, 0.3)),
        mediation=_per_domain(("fails", "uninformative", "holds")),
        mediation_gap=_per_domain((-0.4, nan, 0.45)),
        mediation_gap_ci=_per_domain(((-0.8, 0.0), (nan, nan), (0.1, 0.8))),
        sign_agree=_per_domain((True, None, True)),
        localizing=_per_domain(("mechanism_null", None, "scoping_null")),
        mu_beats_trajectory=False,
        mc_fragile=MappingProxyType(
            {"l1": _per_domain((False,) * 3), "l2": _per_domain((False,) * 3)}
        ),
        undefined_replicates=MappingProxyType(
            {s: _per_domain((0, 0, 0)) for s in ("l1", "l2", "mediation_gap")}
        ),
        incomplete=(INCOMPLETE,),
        verdict="scoping_null",
    )
    anchor = AnchorResult(
        ci=MappingProxyType({ANCHORS[0]: (1.2, 2.3), ANCHORS[1]: (-0.1, 2.4)}),
        ok=False,
        mc_fragile=MappingProxyType(dict.fromkeys(ANCHORS, False)),
    )
    h5 = H5Result(
        delta_rho=MappingProxyType(dict(zip(CONTROLS, (0.3, 0.12, 0.05, nan, -0.1, 0.2)))),
        bound=MappingProxyType(dict(zip(CONTROLS, (0.1, 0.02, -0.1, nan, -0.3, 0.05)))),
        dropped=MappingProxyType(
            {c: (("audio",) if c == "C4" else ()) for c in CONTROLS},
        ),
        discarded_replicates=MappingProxyType(dict.fromkeys(CONTROLS, 0)),
        band=MappingProxyType(dict.fromkeys(CONTROLS, (0.0, 0.0))),
        mc_fragile=MappingProxyType(dict.fromkeys(CONTROLS, False)),
        verdict="falsified",
    )
    return scorecard.Verdicts(
        h1=h1,
        h1_leverage=_per_domain(((0.4, 0.8), (nan, nan), (-0.2, 0.5))),
        h2=h2,
        h3=h3,
        h4=h4,
        anchor=anchor,
        anchor_notes=(),
        h5=h5,
        global_gate=GlobalGate(
            rho_global=0.4, passed=False, r_hat=0.8, rho_dis=0.45, flagged=False, discarded_splits=0
        ),
        frac_eq=FracEq(
            rho=_per_domain((0.1, 0.2, 0.3)),
            pooled=0.2,
            ci=MappingProxyType(
                {k: (-0.1, 0.5) for k in ("ts", "audio", "tab", "pooled")},
            ),
            discarded=MappingProxyType({k: 0 for k in ("ts", "audio", "tab", "pooled")}),
        ),
    )


# --------------------------------------------------------------------------- smoke pair


def smoke() -> dict[str, list[Snapshot]]:
    """Two made-up runs' snapshots (spe 4, epochs 0-5), logged out of step order and with one
    duplicate step, as a cadence snapshot and a primary can land on the same step."""
    out = {}
    for label, slope in (("mulo", -3.0), ("muhi", 2.0)):
        snaps = []
        steps = (*range(20, -1, -1), 8)  # the trailing 8 is the duplicate: logged second, ignored
        for i, step in enumerate(steps):
            snaps.append(
                Snapshot(
                    step=step,
                    epoch_frac=step / 4,
                    roles=("cadence",),
                    sv=(2.0, 1.0),
                    sv_c=(1.5, 0.5),
                    rankme=60.0 + slope * step / 4,
                    rankme_c=50.0 + slope * step / 4 + (0.25 if i == len(steps) - 1 else 0.0),
                    n_rows=512,
                    probe_set_hash="0" * 64,
                )
            )
        out[label] = snaps
    return out
