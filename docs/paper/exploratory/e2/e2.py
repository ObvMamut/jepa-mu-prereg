"""E2 (docs/paper/exploratory-plan.md §4): where Arm P's primary checkpoint e* sits, and whether
H4's L2 and H5's Δρ(|U|, C6) ride on it (referee review r2, item W3; threat I2).

Exploratory (pre-declared 2026-11-30); never a verdict.

Written and tested on synthetic fixtures on 2026-12-03, before any final result existed
(``tests/exploratory/test_e2.py``). It enters no H1-H5 verdict and no tree row: it only fixes how
H4's and H5's verdicts may be worded.

E2a, the e* table (§4.1): design-blind engineering, no reading rule
--------------------------------------------------------------------
One row per final run of the 24 grid cells: Arm P (``jepa``, seeds 0-2) and, as the companion
table the plan asks for, Arm S (``sup``, seeds 0-4; its e* is its best validation top-1 epoch).

* ``e_star`` = ``best_epoch`` of ``runs/{run_id}/train_summary.json``;
* ``e_stop`` = ``plateau_epoch`` if ``primary_stopped_by`` is ``plateau``, else
  ``epochs_trained`` (same file). The plan says this equals ``results.csv``'s ``epochs_trained`` on
  the run's primary rows (``eval/rows.py``'s rule), so the script checks exactly that, and the
  rows' ``stopped_by`` against ``primary_stopped_by``, and refuses a run where either differs;
* ``w_ep`` = ``train.optim.warmup_epochs(spe, horizon.schedule_epochs)``: the stopper's own call
  (``train/loop.py``), with ``spe`` from the summary and the schedule from
  ``configs/runs/{run_id}.yaml``; ``patience`` = ``train.stopping.patience_for(schedule)`` is
  printed beside it, since under a plateau stop e_stop = max(e*, W_ep) + patience;
* ``e_cap`` = ``results/cells.csv``'s ``epoch_cap``: amendment 1's per-cell E, the dataset's cap or,
  for tabular, the gate-3 time-cap (adult 399, helena 206, jannis 91). Where the run config carries
  a dataset ``epoch_cap`` (every non-tabular dataset) it must agree;
* ``e_star_over_e_stop``, ``e_star_over_e_cap``, ``e_star_minus_w_ep`` (<= 0: inside or at the
  end of warm-up), and ``early_e_star`` iff e* <= W_ep, compared through ``stats.at_most``
  (plan §2, RD-B9; on integer epochs the 1e-9 tie band changes nothing).

Per cell and arm: each seed's values and their median; a cell is counted with >= 1 flagged seed
and with every planned seed flagged (3 of 3 for Arm P, 5 of 5 for Arm S).

E2b, L2 and Δρ(|U|, C6) re-read at the fixed horizon (§4.2)
-----------------------------------------------------------
* Δ_fix is the scorecard's ``benefit.delta_fix`` (``benefit.csv`` column ``delta_fix``, missing
  with the reason in ``delta_fix_status``).
* Δ_0, the matched comparator, is ``benefit.delta_fix`` itself, called on the cell's rows with
  Arm P seed 0's linear *primary* rows put in place of its ``hfix`` rows: the selected probe LR's
  test top-1, the mean over the 3 probe seeds, minus the same mean of the Arm S primaries, points.
* The predictors are the scorecard's: ``early_rank_slope`` and ``c6_one_epoch_slope``, each the
  mean over the cell's 3 Arm P seeds (``secondary.seed_mean``, as ``predictors.csv`` writes them).
* The cells are those whose Δ_fix is present (and that have Δ_0 and both predictors); Δ_0 is read
  on the same set. Per domain: L2 = Spearman(slope, ·) and ρ(|U|, ·), both through H4's own
  ``secondary._h4_stats``, and ρ(C6, ·) = ``stats.spearman``; δ_L2 = L2_0 − L2_fix. Pooled:
  Δρ = ρ_pooled(|U|, ·) − |ρ_pooled(C6, ·)| through H5's own ``robustness._paired`` (a domain
  whose |U| or C6 Spearman is undefined is dropped for both, the weights, its cells, renormalized
  by ``stats.pooled``); δ_C6 = Δρ_fix − Δρ_0. Each endpoint gets its own paired drop, so if
  the two drops differ, Δρ_fix and Δρ_0 pool different domains and ``domain_sets_differ`` is
  true (the values and the reading code are unchanged; the flag is for whoever reads them).
  Point estimates only: no interval, no stream.
* Reading rule (fixed by the plan): margin 0.10 (``frozen.H5_MARGIN``, also H4's mediation
  margin); δ >= 0.10, strictly between, or <= −0.10, ties within 1e-9 settled by
  ``stats.at_least`` / ``at_most`` (RD-B9). If no cell has Δ_fix, E2b is "not computable" and
  E2a is still reported.

The faithfulness check, before anything is reported
---------------------------------------------------
E2b's statistic is first run on the primary d over the complete cells, the scorecard's own cell
set, and must reproduce the scorecard's ``secondary.h4`` ``l2_rho`` and ``rho_mu_d`` and
``robustness.h5`` ``delta_rho["C6"]`` and its paired drop, bit for bit. H4 and H5 are called with
b = 1 only to read their full-data point estimates: the one replicate each draws from its frozen
stream is discarded, and no E2 number depends on any draw. On a mismatch nothing is written and
the exit code is 3. Before that, ``benefit.csv``'s Δ_fix and status and ``predictors.csv``'s two
slopes must string-equal what the scorecard's loader recomputes from the inputs (they are the
final scorecard's exports of these inputs), or the script refuses.

Reads (under ``--root``; read-only)
-----------------------------------
``results/results.csv``, ``results/cells.csv`` and ``runs/*/`` (``config.yaml``,
``train_summary.json``, ``mediators.jsonl``, ``eval/primary.json``) through
``scorecard.load_inputs``; ``results/benefit.csv`` and ``results/predictors.csv`` (written by the
final scorecard); ``configs/`` and ``configs/runs/{run_id}.yaml``; and, through
``frozen.load_predictions``, the repository's sha256-checked ``prereg/predictions-v1.csv``.

Writes (into ``--out``, never inside ``--root``'s inputs)
---------------------------------------------------------
``e2a_runs.csv``, ``e2a_cells.csv``, ``e2b_cells.csv``, ``e2_summary.json`` (canonical JSON,
``utils.hashing.canonical_json``: floats at 12 significant digits, an undefined value is null; the
CSVs keep every float exactly, ``utils.log.format_cell``) and ``digest.txt`` (the sha256 of each,
``sha256sum`` format). The summary's ``inputs`` pins every input file E2 read (the prereg
manifest that checks ``predictions-v1.csv`` aside): ``results.csv``,
``cells.csv``, ``benefit.csv``, ``predictors.csv`` and ``predictions-v1.csv`` by their sha256,
and four families of files by ``n_files`` and the sha256 of their ``sha256sum``-format
manifest (``utils.hashing.write_sha256_manifest``'s lines and digest, computed in memory):
``train_summaries`` and ``run_configs`` (E2a's ``runs/{run_id}/train_summary.json`` and
``configs/runs/{run_id}.yaml``), ``loader_run_files`` (every file the scorecard's loader read
under ``runs/``) and ``backbone_recipes`` (``configs/backbones/{bb}.yaml``, against which
``read_run_config`` checks every run config). Files are named by their path under
``--root``, even behind a symlink. No timestamp and no absolute path enters an output, so
the same inputs give the same bytes.

Exit codes: 0 written; 2 a required input is missing or ``--out`` points into the inputs; 3 the
faithfulness check failed (nothing written); an inconsistent input raises (exit 1, traceback).

Run: ``uv run --frozen --offline --no-sync python -I docs/paper/exploratory/e2/e2.py --root <repo-root>
--out <dir>``, after the final scorecard has written its exports.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from jepa_mu.analysis import benefit, frozen, robustness, scorecard, secondary, stats
from jepa_mu.analysis.benefit import CellInput
from jepa_mu.analysis.frozen import DOMAIN_ORDER
from jepa_mu.analysis.g3_cost import P_SEEDS, S_SEEDS
from jepa_mu.runner.plan import parse_run_id
from jepa_mu.runner.resolve import read_run_config
from jepa_mu.train.optim import warmup_epochs
from jepa_mu.train.stopping import patience_for
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import atomic_write_bytes, encode_csv_line, format_cell

LABEL = "Exploratory (pre-declared 2026-11-30); never a verdict"
PLAN = "docs/paper/exploratory-plan.md §4 (E2a §4.1, E2b §4.2)"
MARGIN = frozen.H5_MARGIN  # "the prereg's own margin for H4's mediation inequality and for H5"
FAITH_B = 1  # H4/H5 are called only for their full-data point estimates (module docstring)
ARMS: Mapping[str, tuple[int, ...]] = MappingProxyType({"jepa": P_SEEDS, "sup": S_SEEDS})
EARLY_RULE = "e* <= W_ep"
REQUIRED = (
    "results/results.csv",
    "results/cells.csv",
    "results/benefit.csv",
    "results/predictors.csv",
    "runs",
    "configs",
)
OUTPUTS = ("e2_summary.json", "e2a_cells.csv", "e2a_runs.csv", "e2b_cells.csv")
DIGEST = "digest.txt"
SUMMARY_KEYS = ("best_epoch", "primary_stopped_by", "plateau_epoch", "epochs_trained", "spe")

# The plan's reading rule (§4.2), verbatim; the code is the branch, the text what it is read as.
READING_L2: Mapping[str, str] = MappingProxyType(
    {
        "ge_margin": "Consistent with the e* coupling inflating L2 in that domain.",
        "within": "No sign, at this resolution, that the coupling drives L2 there.",
        "le_minus_margin": (
            "The fixed horizon reads a stronger link. The coupling does not explain L2 there."
        ),
        "undefined": "Undefined: L2 is undefined on Δ_fix or on Δ_0 in that domain.",
    }
)
READING_C6: Mapping[str, str] = MappingProxyType(
    {
        "ge_margin": (
            "Consistent with the coupling biasing H5's C6 comparison against |U|. This is W3's "
            "predicted direction: C6 looks stronger at the early endpoint."
        ),
        "within": "No sign of that bias at this resolution.",
        "le_minus_margin": "The opposite: C6 looks stronger at the fixed horizon.",
        "undefined": "Undefined: Δρ(|U|, C6) has no defined domain on Δ_fix or on Δ_0.",
    }
)

E2A_VALUES = (
    "e_star",
    "e_stop",
    "w_ep",
    "e_cap",
    "e_star_over_e_stop",
    "e_star_over_e_cap",
    "e_star_minus_w_ep",
)
E2A_RUN_COLUMNS = (
    "position",
    "cell_id",
    "domain",
    "arm",
    "seed",
    "run_id",
    "e_star",
    "e_stop",
    "primary_stopped_by",
    "spe",
    "schedule_epochs",
    "w_ep",
    "patience",
    "e_cap",
    "e_star_over_e_stop",
    "e_star_over_e_cap",
    "e_star_minus_w_ep",
    "early_e_star",
)
E2A_CELL_COLUMNS = (
    "position",
    "cell_id",
    "domain",
    "arm",
    "n_runs",
    "seeds",
    *(f"{k}_by_seed" for k in E2A_VALUES),
    *(f"median_{k}" for k in E2A_VALUES),
    "n_early",
    "early_any",
    "early_all",
)
E2B_CELL_COLUMNS = (
    "position",
    "cell_id",
    "domain",
    "label",
    "unstable_count",
    "early_rank_slope",
    "c6_one_epoch_slope",
    "delta_fix",
    "delta_fix_status",
    "delta_0",
    "in_e2b",
    "excluded_reason",
    "p_s0_e_star",
    "p_s0_e_star_minus_w_ep",
    "p_s0_early",
    "p_n_early",
)


class MissingInput(Exception):
    """A required input file is absent (exit 2)."""


# --------------------------------------------------------------------------- small helpers


def _num(x: float | None) -> float | None:
    """A number for canonical JSON: an undefined (NaN) or absent value is null."""
    if x is None:
        return None
    if isinstance(x, (bool, int)):
        return x
    x = float(x)
    return None if math.isnan(x) else x


def _same(a: float, b: float) -> bool:
    """Bit for bit, NaN equal to NaN (an undefined statistic on both paths)."""
    return (math.isnan(a) and math.isnan(b)) or a == b


def _int(x: object, what: str, *, none: bool = False) -> int | None:
    if x is None and none:
        return None
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError(f"{what} must be an int{' or null' if none else ''}, got {x!r}")
    return x


def _join(values: Iterable[object]) -> str:
    return ";".join(format_cell(v) for v in values)


def _csv(columns: Sequence[str], rows: Sequence[Mapping[str, object]]) -> bytes:
    return encode_csv_line(columns) + b"".join(
        encode_csv_line([format_cell(r[c]) for c in columns]) for r in rows
    )


def _seed_mean(by_cell: Mapping[str, Sequence[float]], cell_id: str) -> float | None:
    """The scorecard's ``predictors.csv`` value: ``secondary.seed_mean`` of the cell's 3 Arm P
    seeds (H4's own mean), None without them (``scorecard._seed_mean``)."""
    return secondary.seed_mean(by_cell[cell_id], cell_id) if cell_id in by_cell else None


def reading(delta: float) -> str:
    """The plan's three-way reading of δ_L2 or δ_C6 at the 0.10 margin, ties by RD-B9."""
    if delta is None or math.isnan(delta):
        return "undefined"
    if stats.at_least(delta, MARGIN):
        return "ge_margin"
    if stats.at_most(delta, -MARGIN):
        return "le_minus_margin"
    return "within"


# --------------------------------------------------------------------------- inputs


def load(root: Path) -> scorecard.Inputs:
    """The scorecard's own reader and checks over ``root`` (the final scorecard's ``--root``)."""
    root = Path(root)
    results = root / "results"
    return scorecard.load_inputs(
        results_csv=results / "results.csv",
        cells_csv=results / "cells.csv",
        runs_root=root / "runs",
        configs=root / "configs",
    )


def _keyed(path: Path, columns: Sequence[str]) -> dict[str, dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = list(reader.fieldnames or ())
    if lacking := [c for c in columns if c not in header]:
        raise ValueError(f"{path.name}: no column(s) {lacking}; not the final scorecard's export")
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        if r["cell_id"] in out:
            raise ValueError(f"{path.name}: {r['cell_id']} appears twice")
        out[r["cell_id"]] = r
    return out


def check_exports(inputs: scorecard.Inputs, results_dir: Path) -> None:
    """``benefit.csv``'s ``delta_fix``/``delta_fix_status`` and ``predictors.csv``'s
    ``early_rank_slope``/``c6_one_epoch_slope`` must string-equal what the scorecard's loader
    recomputes from the inputs, cell by cell (they are its exports of these inputs)."""
    results_dir = Path(results_dir)
    ben = _keyed(results_dir / "benefit.csv", ("cell_id", "delta_fix", "delta_fix_status"))
    pred = _keyed(
        results_dir / "predictors.csv", ("cell_id", "early_rank_slope", "c6_one_epoch_slope")
    )
    for c in inputs.cells:
        cid = c.cell_id
        wants = (
            (
                "benefit.csv",
                ben,
                {
                    "delta_fix": format_cell(c.benefit.delta_fix),
                    "delta_fix_status": inputs.delta_fix_status[cid],
                },
            ),
            (
                "predictors.csv",
                pred,
                {
                    "early_rank_slope": format_cell(_seed_mean(inputs.slopes, cid)),
                    "c6_one_epoch_slope": format_cell(_seed_mean(inputs.c6, cid)),
                },
            ),
        )
        for name, table, want in wants:
            if cid not in table:
                raise ValueError(f"{name}: no row for grid cell {cid}")
            for col, value in want.items():
                if table[cid][col] != value:
                    raise ValueError(
                        f"{name} {cid} {col} {table[cid][col]!r} is not {value!r}, the value the "
                        "scorecard recomputes from these inputs: not the final scorecard's export"
                    )


# --------------------------------------------------------------------------- E2a


def _run_row(
    state: scorecard.RunState,
    cell: CellInput,
    cells_row: Mapping[str, str],
    primary_rows: Sequence[Mapping[str, str]],
    *,
    root: Path,
) -> dict:
    """One run of the e* table (module docstring, E2a)."""
    configs, cells_csv = root / "configs", root / "results" / "cells.csv"
    summary_path = root / "runs" / state.run_id / "train_summary.json"
    config_path = configs / "runs" / f"{state.run_id}.yaml"
    for path in (summary_path, config_path):
        if not path.is_file():
            raise MissingInput(f"{path} (E2a reads it, exploratory-plan.md §4.1)")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    where = f"{state.run_id}: train_summary.json"
    if lacking := [k for k in SUMMARY_KEYS if k not in summary]:
        raise ValueError(f"{where} lacks {lacking}")
    cfg = read_run_config(config_path, root=configs, cells_csv=cells_csv)
    if cfg.run.run_id != state.run_id:
        raise ValueError(f"{config_path}: is run {cfg.run.run_id!r}, not {state.run_id!r}")

    e_star = _int(summary["best_epoch"], f"{where} best_epoch", none=True)
    stop = summary["primary_stopped_by"]
    if not isinstance(stop, str) or not stop:
        raise ValueError(f"{where} primary_stopped_by is {stop!r}")
    stop_field = "plateau_epoch" if stop == "plateau" else "epochs_trained"
    e_stop = _int(summary[stop_field], f"{where} {stop_field}")
    # The plan: e_stop "equals results.csv epochs_trained on the run's primary rows (eval/rows.py's
    # rule)". Checked, with the rows' stop reason, so the table reads the facts the rows carry.
    filed = sorted({r["epochs_trained"] for r in primary_rows})
    if filed != [str(e_stop)]:
        raise ValueError(
            f"{state.run_id}: e_stop {e_stop} ({stop_field}), but its primary rows carry "
            f"epochs_trained {filed} (eval/rows.py's rule)"
        )
    if state.stopped_by != stop:
        raise ValueError(
            f"{state.run_id}: primary_stopped_by {stop!r}, but its primary rows say "
            f"{state.stopped_by!r}"
        )
    spe = _int(summary["spe"], f"{where} spe")
    if spe < 1:
        raise ValueError(f"{where} spe {spe} < 1")
    sched = cfg.horizon.schedule_epochs
    w_ep = warmup_epochs(spe, sched)  # the stopper's own call (train/loop.py)
    cap = cells_row["epoch_cap"]
    if not cap.isdigit() or int(cap) < 1:
        raise ValueError(f"cells.csv {cell.cell_id}: epoch_cap {cap!r} is not a positive int")
    e_cap = int(cap)
    if cfg.dataset.epoch_cap is not None and cfg.dataset.epoch_cap != e_cap:
        raise ValueError(
            f"{state.run_id}: dataset epoch_cap {cfg.dataset.epoch_cap} != cells.csv {e_cap}"
        )
    known = e_star is not None
    return {
        "position": cell.position,
        "cell_id": cell.cell_id,
        "domain": cell.domain,
        "arm": state.arm,
        "seed": state.seed,
        "run_id": state.run_id,
        "e_star": e_star,
        "e_stop": e_stop,
        "primary_stopped_by": stop,
        "spe": spe,
        "schedule_epochs": sched,
        "w_ep": w_ep,
        "patience": patience_for(sched),
        "e_cap": e_cap,
        "e_star_over_e_stop": e_star / e_stop if known and e_stop > 0 else None,
        "e_star_over_e_cap": e_star / e_cap if known else None,
        "e_star_minus_w_ep": e_star - w_ep if known else None,
        "early_e_star": stats.at_most(e_star, w_ep) if known else None,  # RD-B9 (plan §2)
    }


def e2a(inputs: scorecard.Inputs, root: Path) -> list[dict]:
    """E2a's rows: every final Arm P and Arm S run of the grid cells, in cell position, then arm
    (P, S), then seed order."""
    root = Path(root)
    grid = {c.cell_id: c for c in inputs.cells}
    cells_rows = {r["cell_id"]: r for r in inputs.cells_rows}
    primary: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for r in inputs.results:
        if r["checkpoint"] == "primary":
            primary[r["run_id"]].append(r)
    arms = list(ARMS)
    states = sorted(
        (
            s
            for s in inputs.runs.values()
            if s.kind == "final" and s.arm in ARMS and s.cell_id in grid
        ),
        key=lambda s: (grid[s.cell_id].position, arms.index(s.arm), s.seed),
    )
    return [
        _run_row(s, grid[s.cell_id], cells_rows[s.cell_id], primary[s.run_id], root=root)
        for s in states
    ]


def e2a_cells(runs: Sequence[Mapping]) -> list[dict]:
    """Per cell and arm: each seed's values, their median (over the defined ones) and the flags."""
    groups: dict[tuple[str, str], list[Mapping]] = {}
    for r in runs:
        groups.setdefault((r["cell_id"], r["arm"]), []).append(r)
    out = []
    for (cid, arm), rs in groups.items():
        row = {
            "position": rs[0]["position"],
            "cell_id": cid,
            "domain": rs[0]["domain"],
            "arm": arm,
            "n_runs": len(rs),
            "seeds": _join(r["seed"] for r in rs),
        }
        for k in E2A_VALUES:
            values = [r[k] for r in rs]
            defined = [v for v in values if v is not None]
            row[f"{k}_by_seed"] = _join(values)
            row[f"median_{k}"] = float(np.median(defined)) if defined else None
        flagged = {r["seed"] for r in rs if r["early_e_star"] is True}
        row["n_early"] = len(flagged)
        row["early_any"] = bool(flagged)
        row["early_all"] = flagged == set(ARMS[arm])  # every planned seed present and flagged
        out.append(row)
    return out


def _e2a_counts(runs: Sequence[Mapping], cells: Sequence[Mapping]) -> dict:
    return {
        "n_runs": len(runs),
        "n_early": sum(r["early_e_star"] is True for r in runs),
        "n_cells_any_early": sum(c["early_any"] for c in cells),
        "n_cells_all_early": sum(c["early_all"] for c in cells),
    }


def e2a_summary(runs: Sequence[Mapping], cells: Sequence[Mapping]) -> dict:
    out: dict = {"early_rule": EARLY_RULE}
    for arm in ARMS:
        rs = [r for r in runs if r["arm"] == arm]
        cs = [c for c in cells if c["arm"] == arm]
        out[arm] = {
            **_e2a_counts(rs, cs),
            "n_e_star_undefined": sum(r["e_star"] is None for r in rs),
            "n_cells": len(cs),
            "cells_any_early": [c["cell_id"] for c in cs if c["early_any"]],
            "cells_all_early": [c["cell_id"] for c in cs if c["early_all"]],
            "by_domain": {
                dom: _e2a_counts(
                    [r for r in rs if r["domain"] == dom], [c for c in cs if c["domain"] == dom]
                )
                for dom in DOMAIN_ORDER
            },
        }
    return out


# --------------------------------------------------------------------------- E2b


def delta_0(results: Sequence[Mapping[str, str]], cell_id: str) -> float | None:
    """Δ_0: ``benefit.delta_fix``'s arithmetic with Arm P seed 0's linear *primary* rows in place
    of its ``hfix`` rows (exploratory-plan.md §4.2), by calling ``benefit.delta_fix`` itself on the
    cell's rows so relabelled. None where seed 0 or Arm S has no linear primary rows."""
    own = [r for r in results if r["cell_id"] == cell_id]
    seed0 = [
        {**r, "checkpoint": "hfix"}
        for r in own
        if (r["arm"], r["train_seed"], r["checkpoint"], r["endpoint"])
        == ("jepa", "0", "primary", "linear")
    ]
    rest = [r for r in own if r["checkpoint"] != "hfix"]
    return benefit.delta_fix([*rest, *seed0], cell_id)


@dataclass(frozen=True)
class Reads:
    """One endpoint's E2b statistics over a cell set (per domain present, ``DOMAIN_ORDER``)."""

    n: Mapping[str, int]  # cells used per domain (H5's weights)
    l2: Mapping[str, float]  # Spearman(slope, y): H4's L2 on this endpoint
    rho_u: Mapping[str, float]  # Spearman(|U|, y)
    rho_c6: Mapping[str, float]  # Spearman(C6, y)
    delta_rho: float  # ρ_pooled(|U|, y) − |ρ_pooled(C6, y)|, NaN with no defined domain
    dropped: tuple[str, ...]  # H5's paired drop


def endpoint_reads(
    cells: Sequence[CellInput],
    slopes: Mapping[str, Sequence[float]],
    c6: Mapping[str, Sequence[float]],
    endpoint: Mapping[str, float],
) -> Reads:
    """L2, ρ(|U|, ·), ρ(C6, ·) per domain and Δρ(|U|, C6) pooled, with ``endpoint`` (a cell's
    value) in place of d, over ``cells``. The per-domain statistic is H4's ``_h4_stats``; the
    paired drop and pooling are H5's ``_paired``; a cell's slope and C6 are the means of its 3 Arm
    P seeds (``secondary.seed_mean``). Cells within a domain are in H4's order (cell_id)."""
    n: dict[str, int] = {}
    l2: dict[str, float] = {}
    rho_u: dict[str, float] = {}
    rho_c6: dict[str, float] = {}
    for dom in DOMAIN_ORDER:
        group = sorted((c for c in cells if c.domain == dom), key=lambda c: c.cell_id)
        if not group:
            continue
        y = [float(endpoint[c.cell_id]) for c in group]
        rows = [
            (c.cell_id, float(c.mu), secondary.seed_mean(slopes[c.cell_id], c.cell_id), v)
            for c, v in zip(group, y, strict=True)
        ]
        h4 = secondary._h4_stats(rows)  # H4's own per-domain statistic: l2 and mu_d
        l2[dom], rho_u[dom] = h4["l2"], h4["mu_d"]
        rho_c6[dom] = stats.spearman(
            [secondary.seed_mean(c6[c.cell_id], c.cell_id) for c in group], y
        )
        n[dom] = len(group)
    delta, dropped = robustness._paired(rho_u, rho_c6, n)  # H5's paired drop and pooling
    return Reads(
        n=MappingProxyType(n),
        l2=MappingProxyType(l2),
        rho_u=MappingProxyType(rho_u),
        rho_c6=MappingProxyType(rho_c6),
        delta_rho=math.nan if delta is None else float(delta),
        dropped=tuple(dropped),
    )


def faithfulness(inputs: scorecard.Inputs) -> dict:
    """E2b's statistic on the primary d over the complete cells against the scorecard's own H4
    and H5 (called as ``scorecard.evaluate`` calls them, at b = 1 for the point estimates)."""
    grid = list(inputs.cells)
    complete = [c for c in grid if c.benefit.complete]
    own = endpoint_reads(
        complete, inputs.slopes, inputs.c6, {c.cell_id: c.benefit.d for c in complete}
    )
    h4 = secondary.h4(grid, inputs.slopes, b=FAITH_B)
    h5 = robustness.h5(grid, robustness.filed_controls(grid), inputs.c6, b=FAITH_B)
    pairs: dict[str, tuple[float, float]] = {}
    for dom in DOMAIN_ORDER:
        pairs[f"l2_rho[{dom}]"] = (own.l2.get(dom, math.nan), h4.l2_rho[dom])
        pairs[f"rho_mu_d[{dom}]"] = (own.rho_u.get(dom, math.nan), h4.rho_mu_d[dom])
    pairs["delta_rho[C6]"] = (own.delta_rho, h5.delta_rho["C6"])
    passed = all(_same(a, b) for a, b in pairs.values()) and own.dropped == tuple(h5.dropped["C6"])
    return {
        "passed": passed,
        "b": FAITH_B,
        "n_cells": len(complete),
        "values": {k: {"e2": _num(a), "scorecard": _num(b)} for k, (a, b) in pairs.items()},
        "dropped_c6": {"e2": list(own.dropped), "scorecard": list(h5.dropped["C6"])},
    }


def _domain_part(
    dom: str, fix: Reads, zero: Reads, ids: Sequence[str], s0: Mapping, n_early: Mapping
) -> dict:
    l2_fix, l2_0 = fix.l2.get(dom, math.nan), zero.l2.get(dom, math.nan)
    delta = l2_0 - l2_fix
    code = reading(delta)
    return {
        "n": fix.n.get(dom, 0),
        "cells": list(ids),
        "l2_fix": _num(l2_fix),
        "l2_0": _num(l2_0),
        "delta_l2": _num(delta),
        "reading_l2": {"code": code, "text": READING_L2[code]},
        "rho_u_fix": _num(fix.rho_u.get(dom)),
        "rho_u_0": _num(zero.rho_u.get(dom)),
        "rho_c6_fix": _num(fix.rho_c6.get(dom)),
        "rho_c6_0": _num(zero.rho_c6.get(dom)),
        # W3's pattern, reported and not tested (§4.2): the early-e* cells among E2b's cells.
        "n_cells_early_any": sum(n_early.get(i, 0) >= 1 for i in ids),
        "n_cells_early_s0": sum(s0[i]["early_e_star"] is True for i in ids if i in s0),
    }


def e2b(inputs: scorecard.Inputs, runs: Sequence[Mapping]) -> tuple[dict, list[dict]]:
    """E2b's summary part and its per-cell rows (every grid cell, in position order)."""
    p_runs = [r for r in runs if r["arm"] == "jepa"]
    s0 = {r["cell_id"]: r for r in p_runs if r["seed"] == 0}
    n_early: dict[str, int] = defaultdict(int)
    for r in p_runs:
        n_early[r["cell_id"]] += r["early_e_star"] is True
    fix: dict[str, float] = {}
    zero: dict[str, float] = {}
    excluded: dict[str, str] = {}
    rows = []
    for c in inputs.cells:
        cid = c.cell_id
        status = inputs.delta_fix_status[cid]
        f, z = c.benefit.delta_fix, delta_0(inputs.results, cid)
        slope, one = _seed_mean(inputs.slopes, cid), _seed_mean(inputs.c6, cid)
        if f is None:
            reason = f"no Δ_fix: {status}"
        elif z is None:
            reason = "no Δ_0: Arm P seed 0 or Arm S has no linear primary rows"
        elif slope is None or one is None:
            reason = "no 3-seed early-rank slope or C6 (empty in predictors.csv)"
        else:
            reason = None
            fix[cid], zero[cid] = f, z
        if reason is not None:
            excluded[cid] = reason
        first = s0.get(cid)
        rows.append(
            {
                "position": c.position,
                "cell_id": cid,
                "domain": c.domain,
                "label": c.benefit.label,
                "unstable_count": c.row["unstable_count"],
                "early_rank_slope": slope,
                "c6_one_epoch_slope": one,
                "delta_fix": f,
                "delta_fix_status": status,
                "delta_0": z,
                "in_e2b": reason is None,
                "excluded_reason": reason,
                "p_s0_e_star": None if first is None else first["e_star"],
                "p_s0_e_star_minus_w_ep": None if first is None else first["e_star_minus_w_ep"],
                "p_s0_early": None if first is None else first["early_e_star"],
                "p_n_early": n_early.get(cid, 0),
            }
        )
    used = [c for c in inputs.cells if c.cell_id in fix]
    part: dict = {
        "status": "computed",
        "reason": None,
        "n_cells": len(used),
        "cells": [c.cell_id for c in used],
        "excluded": excluded,
        "per_domain": None,
        "pooled": None,
    }
    if not used:
        why = (
            "Δ_fix is absent in every grid cell (ladder item 3, prereg §12.2 / 05 §5.6)"
            if all(c.benefit.delta_fix is None for c in inputs.cells)
            else "no cell has Δ_fix, Δ_0 and both predictors"
        )
        return {**part, "status": "not_computable", "reason": why}, rows
    r_fix = endpoint_reads(used, inputs.slopes, inputs.c6, fix)
    r_0 = endpoint_reads(used, inputs.slopes, inputs.c6, zero)
    part["per_domain"] = {
        dom: _domain_part(
            dom, r_fix, r_0, [c.cell_id for c in used if c.domain == dom], s0, n_early
        )
        for dom in DOMAIN_ORDER
    }
    delta_c6 = r_fix.delta_rho - r_0.delta_rho
    code = reading(delta_c6)
    part["pooled"] = {
        "delta_rho_fix": _num(r_fix.delta_rho),
        "delta_rho_0": _num(r_0.delta_rho),
        "delta_c6": _num(delta_c6),
        "reading_c6": {"code": code, "text": READING_C6[code]},
        "dropped_fix": list(r_fix.dropped),
        "dropped_0": list(r_0.dropped),
        "domain_sets_differ": list(r_fix.dropped) != list(r_0.dropped),
        "weights_fix": {d: k for d, k in r_fix.n.items() if d not in r_fix.dropped},
        "weights_0": {d: k for d, k in r_0.n.items() if d not in r_0.dropped},
    }
    return part, rows


# --------------------------------------------------------------------------- CLI


def _manifest(paths: Iterable[Path], root: Path) -> dict:
    """One fingerprint for a family of files: ``n_files`` and the sha256 of their
    ``sha256sum``-format manifest (``<sha256>  <path relative to root>`` lines sorted by path,
    duplicates collapsed), the lines and digest ``utils.hashing.write_sha256_manifest`` gives,
    computed in memory. Names are lexical paths under ``root`` (every path is built from it):
    a symlinked ``runs/`` or file is named where E2 read it, never where it resolves to."""
    rel = {Path(p).relative_to(root).as_posix(): Path(p) for p in paths}
    text = "".join(f"{sha256_file(rel[name])}  {name}\n" for name in sorted(rel))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {"n_files": len(rel), "manifest_sha256": digest}


def _inside_inputs(out: Path, root: Path) -> bool:
    """``out`` is ``root`` itself or lies in its ``results/``, ``runs/`` or ``configs/``."""
    inputs = [root / d for d in ("results", "runs", "configs")]
    return out == root or any(out == p or p in out.parents for p in inputs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -I docs/paper/exploratory/e2/e2.py",
        description=f"E2 ({PLAN}). {LABEL}.",
    )
    parser.add_argument("--root", type=Path, required=True, help="holds results/, runs/, configs/")
    parser.add_argument("--out", type=Path, required=True, help="the output directory")
    args = parser.parse_args(argv)
    root, out = args.root.resolve(), args.out.resolve()
    missing = [name for name in REQUIRED if not (root / name).exists()]
    if missing:
        for name in missing:
            print(f"e2: required input missing: {root / name}", file=sys.stderr)
        return 2
    if _inside_inputs(out, root):
        print(f"e2: --out {out} is inside --root's inputs; refused", file=sys.stderr)
        return 2
    try:
        inputs = load(root)
        scorecard._require_complete_runs(inputs)  # a missing Δ_fix then means what its status says
        check_exports(inputs, root / "results")
        check = faithfulness(inputs)  # before any Δ_fix is read (exploratory-plan.md §4.2)
        if not check["passed"]:
            print(
                "e2: faithfulness check failed: E2's statistic does not reproduce the "
                f"scorecard's L2 / ρ(|U|, d) / Δρ̂_C6 on the primary d ({check['values']}, "
                f"{check['dropped_c6']}); E2 is not reported",
                file=sys.stderr,
            )
            return 3
        runs = e2a(inputs, root)
        cells_a = e2a_cells(runs)
        part_b, rows_b = e2b(inputs, runs)
    except (MissingInput, FileNotFoundError) as e:
        print(f"e2: required input missing: {e}", file=sys.stderr)
        return 2
    named = ("results.csv", "cells.csv", "benefit.csv", "predictors.csv")
    sources = [*(root / "results" / n for n in named), frozen.PREDICTIONS]
    runs_dir, ids = root / "runs", [r["run_id"] for r in runs]
    # every run config read (the loader's and E2a's) is checked against its frozen recipe
    recipes = sorted({parse_run_id(i).backbone for i in (*inputs.runs, *ids)})
    summary = {
        "analysis": "E2",
        "label": LABEL,
        "plan": PLAN,
        "margin": MARGIN,
        "inputs": {
            **{p.name: sha256_file(p) for p in sources},
            "train_summaries": _manifest((runs_dir / i / "train_summary.json" for i in ids), root),
            "run_configs": _manifest((root / "configs" / "runs" / f"{i}.yaml" for i in ids), root),
            "loader_run_files": _manifest(
                (q for q in inputs.sources if runs_dir in Path(q).parents), root
            ),
            "backbone_recipes": _manifest(
                (root / "configs" / "backbones" / f"{b}.yaml" for b in recipes), root
            ),
        },
        "faithfulness": check,
        "e2a": e2a_summary(runs, cells_a),
        "e2b": part_b,
    }
    data = {
        "e2_summary.json": canonical_json(summary).encode("utf-8"),
        "e2a_runs.csv": _csv(E2A_RUN_COLUMNS, runs),
        "e2a_cells.csv": _csv(E2A_CELL_COLUMNS, cells_a),
        "e2b_cells.csv": _csv(E2B_CELL_COLUMNS, rows_b),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name in OUTPUTS:
        atomic_write_bytes(out / name, data[name])
    digest = "".join(f"{sha256_file(out / name)}  {name}\n" for name in sorted(OUTPUTS))
    atomic_write_bytes(out / DIGEST, digest.encode("utf-8"))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
