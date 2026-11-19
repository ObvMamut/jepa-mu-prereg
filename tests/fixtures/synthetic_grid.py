"""A synthetic full grid whose scorecard verdicts are known by construction (plan Task 20).

The controller rulings (§4) ask for "an end-to-end ``scorecard`` run on a synthetic full grid
whose verdicts are known by construction". :func:`write` lays out a ``--root`` (plan R21) the
way the real pipeline leaves it after P7, so the scorecard reads it exactly as it reads the real
one:

* ``results/cells.csv``: the 26 rows (24 grid cells and the 2 anchors, ``in_grid=false``), byte
  order, ``position`` = row index (RD-D5), the D G-20 columns, then the μ and control columns
  copied from ``predictions-v1.csv`` as filed (B C4);
* ``configs/runs/{run_id}.yaml`` and its byte copy ``runs/{run_id}/config.yaml`` for every run:
  Arm P seeds 0-2, Arm S seeds 0-4 and Arm R seeds 0-2 per grid cell (TS in p2, audio in p3,
  tabular in p4), and Arm P seeds 0-2 per anchor (p6); typed through the real resolver;
* ``runs/{run_id}/train_summary.json`` (``spe``, ``hfix_path``) for the trained runs,
  ``runs/{run_id}/mediators.jsonl`` for the Arm P runs, and ``runs/{run_id}/eval/primary.json``
  (the attentive probe's ``n_params``, G-A15) for the seed-0 grid primaries;
* ``results/results.csv``: every expected row (``results_io.expected_rows``), 198 per grid cell
  (189 for the diverged-continuation cell: R15's 6 empty hfix rows replace 15) and 66 per
  anchor, 4,875 in all, which ``results_io.read_results`` accepts.

It is deterministic. The one random ingredient, the probe-seed jitter, comes from a generator
seeded by ``design.seed`` and is centred, so a run's accuracy (the mean over its probe seeds) is
the designed value.

How :data:`POSITIVE` makes every verdict known
---------------------------------------------
Every cell's accuracies are built so that its effect size is exactly ``design.d[cell]``: Arm P's
3 runs are ``50 + Δ + 0.2·(-1, 0, 1)`` points and Arm S's 5 runs ``50 + (-2..2)/√2.5``, so
s_P = 0.2, s_S = 1, s_pooled = √((2·0.04 + 4)/6) and Δ = d·s_pooled. With Arm P nearly constant
the hybrid interval's half-width is about 1.5·s_pooled, and every |d| here is >= 2, so all 24
cells are sign-resolvable (with margin) and their true signs are the signs of d.

* **d** is additive within each domain, d = a_dataset + c_backbone. In TS and audio the backbone
  effects are b1 0 < b3 6 < b2 11, T_b's own descending order b2 > b3 > b1, so H3b matches there;
  tabular instead follows μ exactly (b1 < b2 < b3, mismatch). One mismatch does not falsify H3,
  two matches pass (b), and the dataset effects make the main-effect share about 0.9 (>= 0.6).
  (H3b can match only where d departs from μ inside a dataset: the filed μ is b1 < b2 < b3 in
  every dataset, while T_b orders b2 > b3 > b1. So a grid with d increasing in μ in every
  domain, ρ_dom = 1 throughout, has H3 falsified by (b) whenever H1 passes.)
* **H1**: within-domain ρ(μ, d) = 13/15 (TS), 19/35 (audio) and 1 (tabular), all >= 0.5, and the
  pooled bootstrap bound is far above 0.
* **H2**: the sign thresholds sit where the filed classes best allow: TS d < 0 at pendigits b1
  and b3 (BA 6/7), audio d < 0 at the b1 and b3 cells (BA 7/8), tabular d < 0 below jannis b2
  (BA 1). All three domains are scored with 6 or 9 resolvable cells, every BA >= 0.75.
* **H4**: every Arm P run's early-rank slope ranks like μ within its domain, so L1's ρ = 1 in each
  domain (holds) and ρ(slope, d) = ρ(μ, d), which makes the mediation inequality hold with
  equality and L2 not fail (TS and tabular hold, audio is indeterminate: 19/35 is in [0.4, 0.7)).
* **H5**: the one-epoch slope (C6) is a fixed permutation of each domain's d ranks with
  Spearman 0 (TS, tabular) or 1/35 (audio). C1-C5 are the filed values; against this d the
  closest one is C4, Δρ̂ = (13/15 + 1)/2 - ρ_C4 = 0.143 (audio dropped: C4 is 1,024 there).
* **Anchor OK**: both anchors' 3 slopes are > 0.
* One Arm P run, ``forda__b2`` seed 1, has a flagged retrieval audit (``flagged_k = 1``, RD-A3),
  and ``helena__b1``'s seed 0 diverged in the continuation (RD-C2: R15's empty hfix rows,
  Δ_fix missing). Neither moves a statistic.

So H1-H5 all pass and the one tree row is "H1+H2 pass, H5 passes". The bootstrap bounds are the
only numbers not fixed by ranks alone; the test asserts them against the real streams.

Import as ``from fixtures.synthetic_grid import ...`` (``tests/`` is on ``sys.path``). Plan
Task 26 extends this module.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from fixtures.grid_root import ANCHOR_E, _horizon, make_root

from jepa_mu.analysis import frozen
from jepa_mu.analysis import results_io as rio
from jepa_mu.analysis.p1 import _read_snapshots
from jepa_mu.eval.lr_select import select_lr
from jepa_mu.eval.protocol import KNN_KS, LAYER, PROBE_LRS, PROBE_SEEDS
from jepa_mu.mediators.snapshots import Snapshot, trajectory_summary
from jepa_mu.models.recipes import strict_yaml_load
from jepa_mu.runner.budget import TABULAR_CAP_FLOOR
from jepa_mu.runner.plan import GRID_ANCHORS, GRID_CELLS_PRE_G3, parse_run_id, seed_cell_int
from jepa_mu.runner.resolve import config_hash, dump_yaml, from_dict, resolve_dict, to_dict
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.log import encode_csv_line, format_cell, jsonable

PRED = MappingProxyType({r["cell_id"]: r for r in frozen.load_predictions()})
GRID = tuple(c for c in sorted(GRID_CELLS_PRE_G3) if c not in GRID_ANCHORS)
PHASE = MappingProxyType({"ts": "p2", "audio": "p3", "tab": "p4", "anchor": "p6"})
SEEDS = MappingProxyType({"jepa": (0, 1, 2), "sup": (0, 1, 2, 3, 4), "rand": (0, 1, 2)})
SPE = 4  # steps per epoch: the 20 quarter snapshots of epochs 0-5 are steps 1..20
TS = "2026-11-19T01:02:03.456Z"
N_VAL, N_TEST, N_MED = 3241, 2000, 2048
VAL = {3e-4: (2101, 2099, 2110), 1e-3: (2161, 2170, 2158), 3e-3: (2150, 2149, 2160)}
CHOSEN_LR = repr(select_lr(VAL))
S_P, S_S, BASE = 0.2, 1.0, 50.0  # points: Arm P's and Arm S's per-run SDs, Arm S's mean
_ZP = np.array([-1.0, 0.0, 1.0])  # sample SD 1
_ZS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) / math.sqrt(2.5)  # sample SD 1
_JITTER = 0.02  # points: the probe seeds' spread around a run's accuracy (centred)
N_PARAMS = MappingProxyType({"b1": 84_771, "b2": 101_234, "b3": 150_003})
# results/cells.csv: D G-20's columns, then the μ, secondary and control columns of
# predictions-v1.csv, copied as filed (05:152-155).
CELLS_HEAD = (
    "position",
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "in_grid",
    "n_test",
    "epoch_cap",
    "micro_batch_P",
    "micro_batch_S",
    "planned_gpu_h_P",
    "planned_gpu_h_S",
)
CELLS_COPIED = (
    "unstable_count",
    "mu_max",
    "frac_unstable",
    "frac_unstable_eq",
    "data_side_only",
    "pred_side_only",
    "c1_log_size",
    "c2_spectral_slope",
    "c3_mst_slope",
)


@dataclass(frozen=True)
class Design:
    """What :func:`write` builds, per grid cell (anchors take ``anchor_slope``)."""

    d: Mapping[str, float]  # the cell's effect size, exactly
    slope: Mapping[str, float]  # every Arm P run's early-rank slope (epochs 0-5), H4
    c6: Mapping[str, float]  # every Arm P run's one-epoch slope (epochs 0-1), H5's C6
    anchor_slope: float  # the anchors' early-rank slope (anchor OK iff > 0)
    flagged: frozenset[tuple[str, int]]  # (cell, Arm P seed) with a flagged audit (RD-A3)
    hfix_diverged: frozenset[str]  # cells whose P seed 0 diverged in the continuation (RD-C2)
    seed: int  # the probe-jitter generator


def _additive(a: Mapping[str, float], c: Mapping[str, float]) -> dict[str, float]:
    return {f"{ds}__{bb}": a[ds] + c[bb] for ds in a for bb in c}


def _mu_rank_slopes() -> dict[str, float]:
    """0.1 x (rank of μ in the cell's domain) + 0.05: ranks exactly like the filed μ."""
    out = {}
    for dom in ("ts", "audio", "tab"):
        cells = sorted(
            (c for c in GRID if PRED[c]["domain"] == dom),
            key=lambda c: float(PRED[c]["unstable_count"]),
        )
        out.update({c: 0.1 * (k + 1) + 0.05 for k, c in enumerate(cells)})
    return out


# The one-epoch slope's rank within each domain: a permutation of the d ranks with Spearman 0
# (TS, tab) or 1/35 (audio, where 0 is impossible for n = 6), found by exhaustive search.
_C6_RANK = {
    "elecdev__b1": 1,
    "elecdev__b2": 2,
    "elecdev__b3": 4,
    "forda__b1": 3,
    "forda__b2": 6,
    "forda__b3": 8,
    "pendigits__b1": 5,
    "pendigits__b2": 7,
    "pendigits__b3": 9,
    "audiomnist__b1": 2,
    "audiomnist__b2": 3,
    "audiomnist__b3": 6,
    "sc35__b1": 5,
    "sc35__b2": 4,
    "sc35__b3": 1,
    "adult__b1": 1,
    "adult__b2": 2,
    "adult__b3": 4,
    "helena__b1": 3,
    "helena__b2": 6,
    "helena__b3": 8,
    "jannis__b1": 5,
    "jannis__b2": 7,
    "jannis__b3": 9,
}

_TS_AUDIO_C = {"b1": 0.0, "b2": 11.0, "b3": 6.0}  # T_b's order b2 > b3 > b1 (H3b match)
POSITIVE = Design(
    d=MappingProxyType(
        {
            **_additive({"pendigits": -8.5, "elecdev": 2.2, "forda": 7.7}, _TS_AUDIO_C),
            **_additive({"audiomnist": -9.0, "sc35": -8.0}, _TS_AUDIO_C),
            # tabular follows μ exactly: b1 < b2 < b3, the sign change below jannis b2
            **_additive(
                {"helena": -14.35, "jannis": -3.15, "adult": 2.8},
                {"b1": 0.0, "b2": 5.6, "b3": 11.9},
            ),
        }
    ),
    slope=MappingProxyType(_mu_rank_slopes()),
    c6=MappingProxyType({c: 0.05 * r for c, r in _C6_RANK.items()}),
    anchor_slope=0.3,
    flagged=frozenset({("forda__b2", 1)}),
    hfix_diverged=frozenset({"helena__b1"}),
    seed=20261119,
)
assert set(POSITIVE.d) == set(GRID) == set(POSITIVE.slope) == set(POSITIVE.c6)


class GridPaths(NamedTuple):
    root: Path
    results_csv: Path
    cells_csv: Path
    runs_root: Path
    configs: Path


# --------------------------------------------------------------------------- cells.csv


def _write_cells(path: Path) -> None:
    rows = []
    for pos, cell in enumerate(sorted(GRID_CELLS_PRE_G3, key=str.encode)):
        p = PRED[cell]
        rows.append(
            [
                str(pos),
                cell,
                p["domain"],
                p["dataset"],
                p["backbone"],
                "false" if cell in GRID_ANCHORS else "true",
                str(N_TEST),
                "",  # epoch_cap: synthetic, not read by the scorecard
                "256",
                "256",
                "1.0",
                "1.0",
                *(p[c] for c in CELLS_COPIED),
            ]
        )
    data = encode_csv_line(CELLS_HEAD + CELLS_COPIED) + b"".join(map(encode_csv_line, rows))
    path.write_bytes(data)


# --------------------------------------------------------------------------- configs


def _config(root: Path, run_id: str) -> Path:
    """``run_id``'s frozen layer under ``root/configs/runs``, as ``grid_root.grid_config`` writes
    it, except that a tabular dataset (E null) takes the time-cap floor as its schedule."""
    rid = parse_run_id(run_id)
    kind = "rand" if rid.arm == "rand" else "anchor" if rid.phase == "p6" else "final"
    configs = root / "configs"
    dataset = strict_yaml_load(configs / "datasets" / f"{rid.dataset}.yaml")["dataset"]
    e = ANCHOR_E if kind == "anchor" else dataset["epoch_cap"] or TABULAR_CAP_FLOOR
    schedule, max_epochs, plateau, hfix = _horizon(kind, rid.arm, rid.seed, e)
    cells_csv = root / "results" / "cells.csv"
    fields = {
        "run": {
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
            "cell_int": seed_cell_int(rid, cells_csv=cells_csv),
            "pred_init_gain": 1.0,
            "amendment": 1,
        },
        "lr": 1e-3 if kind == "anchor" else None,
        "compute_cap_gpu_s": None,
        "horizon": {
            "schedule_epochs": schedule,
            "max_epochs": max_epochs,
            "max_steps": None,
            "plateau_stop": plateau,
            "hfix": hfix,
        },
    }
    cfg = from_dict(resolve_dict(fields, configs), cells_csv=cells_csv)
    path = configs / "runs" / f"{run_id}.yaml"
    path.write_text(dump_yaml(to_dict(cfg)), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- mediators


def _snapshots(early: float, one_epoch: float) -> list[Snapshot]:
    """Steps 0..20 (epochs 0-5) whose centred RankMe has OLS slope ``early`` over all 21 points
    and ``one_epoch`` over the first 5 (epochs 0-1).

    y_k = 40 + early·x_k + δ_k with δ_k = α(x_k - 1/2) + α/16 on x_k <= 1 (else 0), α =
    one_epoch - early: δ has slope α on the first 5 points and is orthogonal to x - x̄ over 21.
    """
    alpha = one_epoch - early
    out = []
    for k in range(5 * SPE + 1):
        x = k / SPE
        y = 40.0 + early * x + (alpha * (x - 0.5) + alpha / 16 if k <= SPE else 0.0)
        sv_c = (4.0 + 0.1 * k, 2.0, 1.0, 0.5)
        out.append(
            Snapshot(
                step=k,
                epoch_frac=x,
                roles=("init",) if k == 0 else ("quarter",),
                sv=tuple(v * 1.5 for v in sv_c),
                sv_c=sv_c,
                rankme=y + 1.0,
                rankme_c=y,
                n_rows=N_MED,
                probe_set_hash="0" * 64,
            )
        )
    return out


def _write_mediators(run_dir: Path, early: float, one_epoch: float) -> dict[str, str]:
    """Write ``mediators.jsonl`` the way the training loop does (canonical JSON, online encoder)
    and return the four mediator cells (G-A16) read back from it: ``rank_slope_e1`` is
    ``one_epoch_slope`` of the file, exactly as the scorecard recomputes it."""
    path = run_dir / "mediators.jsonl"
    lines = [
        canonical_json(jsonable({**asdict(s), "encoder": "online"})).encode("utf-8")
        for s in _snapshots(early, one_epoch)
    ]
    path.write_bytes(b"".join(lines))
    snaps = _read_snapshots(path)
    summary = trajectory_summary(snaps, SPE)
    return {
        "rank_slope_e1": format_cell(summary["one_epoch_slope"]),
        "rankme_final": format_cell(snaps[-1].rankme),
        "rankme_c_final": format_cell(snaps[-1].rankme_c),
        "realized_unstable_count": format_cell(summary["realized_unstable_count"]),
    }


# --------------------------------------------------------------------------- results rows


class _Rows:
    """The rows of one (run, checkpoint): the run facts shared, one ``add`` per slot."""

    def __init__(self, run_id: str, checkpoint: str, facts: Mapping[str, str], **flags: str):
        run = parse_run_id(run_id)
        self.common = {
            "timestamp_utc": TS,
            "phase": run.phase,
            "run_id": run_id,
            "cell_id": run.cell_id,
            "domain": PRED[run.cell_id]["domain"],
            "dataset": run.dataset,
            "backbone": run.backbone,
            "arm": run.arm,
            "train_seed": str(run.seed),
            "layer": LAYER,
            "checkpoint": checkpoint,
            "status": "ok",
            "note": "",
            **facts,
            **flags,
        }
        self.rows: list[dict[str, str]] = []

    def add(self, endpoint, probe_seed, metric, probe_lr, value, n) -> None:
        row = {
            **self.common,
            "endpoint": endpoint,
            "probe_seed": str(probe_seed),
            "metric": metric,
            "probe_lr": probe_lr,
            "value": value,
            "n_test": str(n),
        }
        row["row_id"] = rio.row_id(row)
        self.rows.append({c: row[c] for c in rio.COLUMNS})

    def probe(self, endpoint: str, test_points) -> None:
        """9 val rows + 3 test rows at the chosen LR; ``test_points`` per probe seed (points)."""
        for lr in PROBE_LRS:
            for s in PROBE_SEEDS:
                self.add(endpoint, s, "val_top1_acc", repr(lr), repr(VAL[lr][s] / N_VAL), N_VAL)
        for s, v in zip(PROBE_SEEDS, test_points, strict=True):
            self.add(endpoint, s, "top1_acc", CHOSEN_LR, repr(float(v) / 100.0), N_TEST)

    def knn(self, points: float) -> None:
        for off, k in zip((1.0, 1.5, 3.0), KNN_KS, strict=True):
            self.add(f"knn{k}", -1, "top1_acc", "", repr(float(points - off) / 100.0), N_TEST)


def _facts(cfg_hash: str, *, epochs: int, stopped_by: str, gpu_h: float, mediators) -> dict:
    return {
        "epochs_trained": str(epochs),
        "stopped_by": stopped_by,
        "train_gpu_h": repr(gpu_h),
        "peak_vram_gib": repr(1.5),
        "throttle_pct": repr(0.0),
        "median_sm_clock_mhz": "1740",
        **mediators,
        "config_hash": cfg_hash,
        "code_commit": "abcdef0",
        "env_fingerprint": "ba9876543210",
    }


_NO_MEDIATORS = dict.fromkeys(rio.MEDIATOR_COLUMNS, "")


def _probe_points(rng: np.random.Generator, acc: float) -> np.ndarray:
    j = rng.uniform(-_JITTER, _JITTER, len(PROBE_SEEDS))
    return acc + (j - j.mean())


def _jepa_rows(
    rng, run_id: str, cfg_hash: str, acc: float, mediators, *, design: Design, hfix: bool
) -> list[dict]:
    run = parse_run_id(run_id)
    flagged = (run.cell_id, run.seed) in design.flagged
    flags = {"status": "flagged_degenerate", "note": "retrieval_flag"} if flagged else {}
    facts = _facts(cfg_hash, epochs=40, stopped_by="plateau", gpu_h=0.25, mediators=mediators)
    prim = _Rows(run_id, "primary", facts, **flags)
    prim.probe("linear", _probe_points(rng, acc))
    prim.knn(acc)
    prim.add("retrieval", -1, "mrr", "", repr(0.4375), N_MED)
    prim.add("retrieval", -1, "top1_acc", "", repr(0.25), N_MED)
    if run.seed == 0 and run.cell_id not in GRID_ANCHORS:
        prim.probe("attentive", _probe_points(rng, acc + 1.5))
    rows = prim.rows
    if not hfix:
        return rows
    if run.cell_id in design.hfix_diverged:  # RD-C2 / R15: 6 empty rows, no val rows
        over = {"note": "hfix_diverged"}
        div = _Rows(
            run_id,
            "hfix",
            _facts(cfg_hash, epochs=70, stopped_by="diverged", gpu_h=0.5, mediators=_NO_MEDIATORS),
            **over,
        )
        for s in PROBE_SEEDS:
            div.add("linear", s, "top1_acc", "", "", N_TEST)
        for k in KNN_KS:
            div.add(f"knn{k}", -1, "top1_acc", "", "", N_TEST)
        return rows + div.rows
    cont = _Rows(
        run_id,
        "hfix",
        _facts(cfg_hash, epochs=100, stopped_by="epoch_cap", gpu_h=0.5, mediators=mediators),
    )
    cont.probe("linear", _probe_points(rng, acc + 0.5))
    cont.knn(acc + 0.5)
    return rows + cont.rows


def _plain_rows(rng, run_id: str, cfg_hash: str, acc: float) -> list[dict]:
    """Arm S (trained, plateau) or Arm R (trains nothing, R2): linear + kNN at the primary."""
    rand = parse_run_id(run_id).arm == "rand"
    facts = _facts(
        cfg_hash,
        epochs=0 if rand else 60,
        stopped_by="" if rand else "plateau",
        gpu_h=0.0 if rand else 0.3,
        mediators=_NO_MEDIATORS,
    )
    out = _Rows(run_id, "primary", facts)
    out.probe("linear", _probe_points(rng, acc))
    out.knn(acc)
    return out.rows


# --------------------------------------------------------------------------- the grid


def _accuracies(d: float) -> dict[str, np.ndarray]:
    """Per-run accuracies (points) with effect size exactly ``d`` (module docstring)."""
    s_pooled = math.sqrt((2 * S_P**2 + 4 * S_S**2) / 6)
    return {
        "jepa": BASE + d * s_pooled + S_P * _ZP,
        "sup": BASE + S_S * _ZS,
        "rand": np.array([10.0, 10.5, 11.0]),
    }


def _run(root: Path, run_id: str) -> tuple[Path, str]:
    """Write the run's config and its byte copy in ``runs/{run_id}``; ``(run_dir, hash)``."""
    cfg = _config(root, run_id)
    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True)
    shutil.copyfile(cfg, run_dir / "config.yaml")
    return run_dir, config_hash(run_dir / "config.yaml")


def _summary(run_dir: Path, *, hfix_path: str | None) -> None:
    (run_dir / "train_summary.json").write_text(
        canonical_json({"spe": SPE, "hfix_path": hfix_path}), encoding="utf-8"
    )


def write(root: Path, *, design: Design) -> GridPaths:
    """Lay out the synthetic ``--root`` at ``root`` (a new directory) and return its paths."""
    root = make_root(Path(root))
    (root / "runs").mkdir()
    cells_csv = root / "results" / "cells.csv"
    _write_cells(cells_csv)
    rng = np.random.default_rng(design.seed)
    rows: list[dict[str, str]] = []
    for cell in sorted(GRID_CELLS_PRE_G3, key=str.encode):
        dom = PRED[cell]["domain"]
        ds, bb = cell.split("__")
        anchor = cell in GRID_ANCHORS
        acc = _accuracies(0.0 if anchor else design.d[cell])
        for arm in ("jepa",) if anchor else ("jepa", "sup", "rand"):
            for seed in SEEDS[arm]:
                run_id = f"{PHASE[dom]}-{ds}-{bb}-{arm}-s{seed}"
                run_dir, h = _run(root, run_id)
                if arm == "jepa":
                    hfix = seed == 0  # amendment 1 freezes the seed-0 continuation on
                    diverged = hfix and cell in design.hfix_diverged
                    _summary(run_dir, hfix_path=None if diverged or not hfix else rio.HFIX_FILE)
                    off = 0.01 * (seed - 1)  # distinct seeds, the designed cell mean
                    early = design.anchor_slope if anchor else design.slope[cell]
                    one = design.anchor_slope if anchor else design.c6[cell]
                    med = _write_mediators(run_dir, early + off, one + off / 2)
                    rows += _jepa_rows(
                        rng, run_id, h, float(acc[arm][seed]), med, design=design, hfix=hfix
                    )
                    if seed == 0 and not anchor:
                        (run_dir / "eval").mkdir()
                        (run_dir / "eval" / "primary.json").write_text(
                            canonical_json({"attentive": {"n_params": N_PARAMS[bb]}}),
                            encoding="utf-8",
                        )
                else:
                    if arm == "sup":
                        _summary(run_dir, hfix_path=None)
                    rows += _plain_rows(rng, run_id, h, float(acc[arm][seed]))
    results_csv = root / "results" / "results.csv"
    results_csv.write_bytes(
        encode_csv_line(rio.COLUMNS)
        + b"".join(encode_csv_line([r[c] for c in rio.COLUMNS]) for r in rows)
    )
    return GridPaths(root, results_csv, cells_csv, root / "runs", root / "configs")


def read_csv(path: Path) -> list[dict[str, str]]:
    """A CSV's rows as dicts of strings (for tests that edit a written file)."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Rewrite ``path`` with ``rows`` (the header is the first row's keys)."""
    head = list(rows[0])
    Path(path).write_bytes(
        encode_csv_line(head) + b"".join(encode_csv_line([r[c] for c in head]) for r in rows)
    )


def snapshot_lines(path: Path) -> list[dict]:
    """``mediators.jsonl``'s rows, parsed (for tests that edit one)."""
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
