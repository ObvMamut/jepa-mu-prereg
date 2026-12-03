"""The scorecard: where H1-H5, the global gate and the secondaries become the study's reported
verdicts, and where the decision tree is resolved (plan Task 20).

Spec: 05 §8.1 (the tree, 05:1311-1327, and ``--interim``, 05:1316-1318), 04 §7.6-§7.8 (the
threshold table and the deliverables), prereg §5 and §10.6; digest B R3, R28, R29, C4, C9, G9,
G14, G16; digest A G-A16; digest D G-20; the controller rulings §4 (the synthetic full grid) and
the parked Task-20 rulings 1-5.

Assembly only
-------------
Every statistic, CI and verdict here belongs to another module and is computed there exactly
once (X0.2): the per-cell benefit, Δ_fix, the kNN and attentive context to ``benefit``; H1 and
H2 to ``confirm``; H3, H4 and anchor OK to ``secondary``; H5, the global gate and
``frac_unstable_eq`` to ``robustness``. This module reads the inputs, checks that they are what
those functions assume, calls them, resolves the tree from their results and writes the report.
Its verdicts and the tree compare no statistic with a threshold (RD-B10); only the ◆ export does.

What it reads, and the checks on the way in
-------------------------------------------
"Only ``results.csv``, ``cells.csv``, ``mediators.jsonl`` and the frozen thresholds" (05:1313,
B R3), plus what those need to be read correctly: each run's ``config.yaml`` and
``train_summary.json`` (which rows a run must have, and its steps per epoch) and the attentive
probe's ``eval/primary.json`` (its parameter count, G-A15).

* **μ comes from ``predictions-v1.csv``** (pr:1890), read through ``frozen.load_predictions``
  (sha256-checked). ``cells.csv`` also carries copies of μ and the controls (05:162-165); the two
  sources must not disagree silently, so every copied column must be **string-equal** to the
  filed one (B C4), or the scorecard refuses. String, not numeric: "9216.0" for a filed "9216"
  means the copy was re-serialized, and the file is then not the one G3 froze.
* **Expected rows.** Every run with rows must have all of ``results_io.expected_rows`` for its
  config (its kind, its ``horizon.hfix``, whether seed 0's continuation diverged, and its
  ``eval.attentive``). The final scorecard and the exports refuse a partial run (parked ruling
  1): only then does a missing Δ_fix mean what its status says, "diverged" or "no
  continuation" (ladder item 3), rather than "not evaluated yet". The interim allows partial
  runs; their cells are simply not complete.
* **The attentive n_params.** A run with attentive rows must have an ``attentive`` block with
  ``n_params`` in its ``eval/primary.json``, or the scorecard refuses. Ladder item 2 (RD-C6)
  re-emits a P seed-0 final with ``eval.attentive: false``: it has no attentive rows and no
  block, its sidecar is not read for one, and attentive rows on it are refused.
* **Slopes.** H4's early-rank slope is not a ``results.csv`` column, so it is recomputed from
  ``runs/{id}/mediators.jsonl`` with ``trajectory_summary`` (B R3), read by
  ``analysis.p1.read_snapshots`` (as P1 and the eval stage read it); an Arm P run with rows but
  no ``mediators.jsonl`` is refused. The same call gives the one-epoch slope, H5's C6, and that
  one *is* a column (``rank_slope_e1``, G-A16): every Arm P row must carry exactly its
  ``format_cell`` spelling, or the scorecard refuses, because the slopes the verdicts use would
  then not be the ones the rows were written from.

The tree (RD-B7, RD-B10)
------------------------
05:1320-1327's rows overlap, and RD-B7 reads them as "report every row whose condition holds", in
the table's order. RD-B10 reads each row's condition off the owners' verdict fields:

1. *L1 fails in >= 1 domain (anchor OK)*: some domain's H4 localizing call is the scoping null
   (its L1 fails) AND anchor OK is true (05:1321). Anchor OK shows that the pipeline reproduces
   the theory's home-regime behaviour: early-rank-slope CIs above 0 on the CIFAR-100 anchors,
   the image setting of the source paper's I-JEPA experiments. That reduces, but does not rule out,
   an implementation fault behind a failing L1 in another domain (the paper's reading: outline
   B3, Methods §4.1.1; Task X102, C4). Without anchor OK even that is missing, so the row does
   not apply and a note says why (anchor OK false, or not evaluable).
2. *L1 holds, L2 fails*: some domain's localizing call is the mechanism null.
3. *H1+H2 pass, H5 passes*.
4. *H1+H2 pass, H5 fails*: H5's verdict is not ``pass``, falsified **or** not supported. 05's rows
   split H1+H2-pass on whether H5 passes, and a not-supported H5 means μ did not beat the
   controls; so every H1+H2-pass outcome reaches exactly one of rows 3 and 4. 05's label adds
   "(1-epoch diagnostic ties μ)", which is true of only one way to get here, so the printed
   label is :func:`row4_outcome`'s (Task X102, B3): it names the control(s) that decided the
   non-pass (``robustness.deciding_controls``) and keeps 05's parenthetical only when C6 ties or
   beats μ. Under the table a note gives those controls' Δρ̂ and bounds.
5. *Mixed / tabular unresolvable*: not both H1 and H2 pass (pr:1944: the abstract claims a
   positive result only if both pass, and "everything else is reported as mixed").
6. *H3 interaction-dominated*: ``H3Result.interaction_dominated`` (σ²_BC > σ²_B + σ²_D, H3's own
   first falsifier). It is not "H3 falsified": an ordering mismatch also falsifies H3.

Which anchors anchor OK reads (RD-B10): an anchor cell with no rows at all is read as dropped
by ladder item 1, which drops only the b3 anchor (05:1330), and the scorecard says so; a final
scorecard without b1 rows is refused, whatever b3 does (no ladder item drops b1). An anchor with
rows but without its 3 Arm P slopes makes anchor OK not evaluable (``None``): row 1 cannot hold,
and the scorecard prints why.

``--interim`` (B G14)
---------------------
Only at P2 and P3 (05:1162; ``INTERIM_PHASES``, which the gate ledger reads too), and over the
cells whose expected rows are complete: the per-cell benefit table (the
cell streams are keyed by position, so these CIs are the final ones), the sign and resolvability
table, and ρ_dom for every domain whose cells are all complete. It evaluates **no** H1-H5 verdict
and no tree, writes no export, and writes only ``results/interim/{phase}-{utc}.md``, stamped at
the top and the bottom "READ-ONLY INTERIM — thresholds frozen at prereg-v1" (05:1316-1318). An
interim peek must stay powerless (05:999-1001), so the CLI refuses ``--interim`` with an output
named ``scorecard.md`` (exit 2). Any ``--out`` must be a ``.md`` file that is neither an input
nor an export.

Exports (B C9)
--------------
``results/grid.csv``, ``benefit.csv`` and ``predictors.csv`` (04 §7.8) are derived: regenerated
atomically on every final run, never read back (no input path names them); so is
``diamond_fields.json`` (final run only): the template's ◆ fields, the owners' thresholds re-applied
through the RD-B9 helpers, export only. ``benefit.csv`` is ``benefit.BENEFIT_COLUMNS`` (both
bootstrap variances, RD-B5) plus ``delta_fix_status`` and ``arm_r_n`` (the Arm R runs the floor
averages, parked ruling 2). ``predictors.csv`` is per cell: μ, the secondaries (``mu_max``,
``frac_unstable``, ``frac_unstable_eq``), C1-C5 as filed, C6 and H4's slope as Arm P seed means.

The header pins what makes the numbers reproducible: the stream keys, B, RD-B2's draw order and
the MC bands, and RD-B9's tie rule, the last two quoted from ``frozen.READINGS`` (never copied);
the tree section quotes RD-B10 the same way.

Run it as ``python -I -m jepa_mu.analysis.scorecard [--interim PHASE] [--root DIR] [--out PATH]``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from jepa_mu.analysis import benefit, confirm, frozen, robustness, secondary, stats
from jepa_mu.analysis import results_io as rio
from jepa_mu.analysis.benefit import AttentiveDelta, CellInput
from jepa_mu.analysis.confirm import H1Result, H2Result
from jepa_mu.analysis.frozen import DOMAIN_ORDER, H1_RHO_DOM, H2_BA, H2_FALSIFY_LB, H5_MARGIN
from jepa_mu.analysis.g3_cost import P_SEEDS, R_SEEDS, S_SEEDS
from jepa_mu.analysis.p1 import read_snapshots
from jepa_mu.analysis.robustness import CONTROL_COLUMNS, CONTROLS, FracEq, GlobalGate, H5Result
from jepa_mu.analysis.secondary import COMPONENTS, AnchorResult, H3Result, H4Result
from jepa_mu.eval.protocol import ANALYSIS_NS, KNN_KS
from jepa_mu.mediators.snapshots import trajectory_summary
from jepa_mu.runner.plan import GRID_ANCHORS, REPO_ROOT, parse_run_id, read_cell_positions
from jepa_mu.runner.resolve import CONFIGS, read_run_config
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import atomic_write_bytes, encode_csv_line, format_cell

SCORECARD = "scorecard.md"
EXPORTS = ("grid.csv", "benefit.csv", "predictors.csv")
INTERIM_DIR = "interim"
INTERIM_STAMP = "READ-ONLY INTERIM — thresholds frozen at prereg-v1"
MU_COLUMN = "unstable_count"  # μ as filed (pr:1890); cells.csv must carry its copy
CONFIG, SUMMARY, MEDIATORS = "config.yaml", "train_summary.json", "mediators.jsonl"
SIDECAR = Path("eval") / "primary.json"  # G-A15: the attentive probe's n_params lives here
_ARM_SEEDS = {"jepa": P_SEEDS, "sup": S_SEEDS, "rand": R_SEEDS}  # a cell's 11 runs (05 §5)
_ARM_R_FULL = len(R_SEEDS)
# 05:1162 (05 §5.5 item 7): the read-only interim peeks are P2's and P3's. The one home:
# ``analysis.gate_blocks`` imports it for the phase-gate blocks.
INTERIM_PHASES = ("p2", "p3")
ANCHOR_B1, ANCHOR_B3 = GRID_ANCHORS  # ladder item 1 can drop only the b3 anchor (05:1330)
ANCHOR_B3_DROPPED = "b3 anchor: no rows (read as dropped by ladder item 1; 05:1330)"

# Why Δ_fix is or is not there (parked ruling 1): None alone cannot say which.
DELTA_FIX_OK = "ok"
DELTA_FIX_DIVERGED = "diverged: seed 0 left no hfix.pt (RD-C2)"
DELTA_FIX_NO_CONTINUATION = "absent: no seed-0 continuation (ladder item 3)"
DELTA_FIX_NO_SEED0 = "absent: no Arm P seed-0 run"
DELTA_FIX_PARTIAL = "absent: Arm P seed 0's expected rows are incomplete"
DELTA_FIX_NO_S = "absent: no Arm S run"

# Task X102, A1: "a cell where every S seed hits the cap is flagged as budget-censored"
# (pr:2031-2032), "flagged in the analysis export" (02 §2.2). The text names cap_S's stop,
# `compute_cap`; whether Arm S's runaway guard, `hard_ceiling`, also counts as "the cap" it does
# not settle, so both readings are exported, never one chosen silently. Disclosure only.
BUDGET_CENSORED: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "budget_censored_cap": frozenset({"compute_cap"}),
        "budget_censored_cap_or_ceiling": frozenset({"compute_cap", "hard_ceiling"}),
    }
)
BENEFIT_CSV_COLUMNS = (
    *benefit.BENEFIT_COLUMNS,
    "delta_fix_status",
    "arm_r_n",
    *BUDGET_CENSORED,
)
_FILED_PREDICTORS = (MU_COLUMN, "mu_max", "frac_unstable", "frac_unstable_eq")
# Task X102, A2: prereg §10.5 (pr:1835-1839, 04 §5): the realized unstable-mode count
# #{i : s_i(t) > κ·s_i(0)} on the centred spectrum, κ = 1 at t = the end of epoch 5, per cell the
# mean over the 3 Arm P seeds (A48), and the pre-listed secondaries κ = 2 and t = epoch 2:
# "reported and never promoted". The keys are trajectory_summary's; its fourth count (κ = 2 at
# t = 2) is not pre-listed, so it is not reported.
REALIZED: Mapping[str, str] = MappingProxyType(
    {
        "realized_unstable_count": "κ = 1, t = epoch 5 (primary)",
        "realized_unstable_count_k2_t5": "κ = 2, t = epoch 5",
        "realized_unstable_count_k1_t2": "κ = 1, t = epoch 2",
    }
)
PREDICTOR_COLUMNS = (
    "position",
    "cell_id",
    "domain",
    "dataset",
    "backbone",
    "in_grid",
    *_FILED_PREDICTORS,
    *CONTROL_COLUMNS.values(),  # C1-C5 as filed (C3 by m, pr:1603)
    "c6_one_epoch_slope",  # C6: the mean over the cell's Arm P seeds (mediators.jsonl)
    "early_rank_slope",  # H4's mediator: the same mean, epochs 0-5
    *REALIZED,  # the realized counts: the same mean (A48), reported, never promoted (A2)
)


class TreeRow(NamedTuple):
    outcome: str
    framing: str
    consequence: str


# 05:1320-1327, in the table's order (the framing is bound by research-question §5).
TREE_ROWS: tuple[TreeRow, ...] = (
    TreeRow(
        "L1 fails in ≥ 1 domain (anchor OK)",
        "theory-scoping null",
        "no new runs; optional reserve spend only on *verifying* the failure (re-run flagged "
        "cells' probes), never on rescuing it",
    ),
    TreeRow(
        "L1 holds, L2 fails",
        "mechanism-level null",
        # 05's cell reads "same": spelled out, since this row may be printed alone.
        "same as the theory-scoping null: no new runs; optional reserve spend only on "
        "*verifying* the failure, never on rescuing it",
    ),
    TreeRow(
        "H1+H2 pass, H5 passes",
        "full positive",
        "*optional*: pre-registered 2-dataset held-out confirmation from the ≤ 10 h reserve (new "
        "amendment: datasets named from the pre-listed alternates with filed predictions, before "
        "their first GPU run)",
    ),
    TreeRow(
        # RD-B10's condition. 05's label, "H1+H2 pass, H5 fails (1-epoch diagnostic ties μ)",
        # is true only when C6 ties or beats μ, so the printed label is row4_outcome's
        # (Task X102, B3).
        "H1+H2 pass, H5 does not pass",
        "honest demotion: mediator chain is the headline",
        "no new runs",
    ),
    TreeRow("Mixed / tabular unresolvable", "scoped-validity map", "no new runs"),
    TreeRow("H3 interaction-dominated", "theory-native structural negative", "no new runs"),
)


# --------------------------------------------------------------------------- types


@dataclass(frozen=True)
class RunState:
    """One run with rows in ``results.csv``: what its config says it must have, and how much
    of that is missing."""

    run_id: str
    cell_id: str
    arm: str
    seed: int
    kind: str
    hfix: bool  # the config's horizon.hfix (False at seed 0: ladder item 3)
    hfix_diverged: bool  # RD-C2: hfix configured, but train_summary records no hfix.pt
    attentive: bool  # the config's eval.attentive (RD-C6: False once ladder item 2 dropped it)
    missing: int  # expected rows (results_io.expected_rows) not in results.csv
    stopped_by: str | None  # the primary rows' stop reason (05 §6.2 col 18); None: no such row


@dataclass(frozen=True)
class Inputs:
    """Everything the verdicts and the report are computed from, read once."""

    results: tuple[Mapping[str, str], ...]  # results_io.read_results, every status
    cells_rows: tuple[Mapping[str, str], ...]  # results/cells.csv, all 26 rows
    cells: tuple[CellInput, ...]  # the in-grid cells, benefit.cell_inputs, position order
    runs: Mapping[str, RunState]
    slopes: Mapping[str, tuple[float, ...]]  # early-rank slope per Arm P seed (H4, anchor OK)
    c6: Mapping[str, tuple[float, ...]]  # one-epoch slope per Arm P seed (H5's C6)
    # REALIZED key -> per Arm P seed count (None: undefined), cells with all 3 seeds' logs
    realized: Mapping[str, Mapping[str, tuple[int | None, ...]]]
    sidecars: Mapping[str, Mapping]  # run_id -> eval/primary.json, the attentive runs
    delta_fix_status: Mapping[str, str]  # in-grid cell -> one of the DELTA_FIX_* strings
    arm_r_n: Mapping[str, int]  # in-grid cell -> Arm R runs with linear primary rows
    complete: frozenset[str]  # in-grid cells whose 11 runs all have every expected row
    digests: Mapping[str, str]  # file name -> sha256-12, for the header
    sources: tuple[Path, ...]  # every file read (never an export, B C9)


@dataclass(frozen=True)
class Verdicts:
    h1: H1Result
    h1_leverage: Mapping[str, tuple[float, float]]
    h2: H2Result
    h3: H3Result
    h4: H4Result
    anchor: AnchorResult | None  # None: not evaluable (an anchor with rows lacks its 3 slopes)
    anchor_notes: tuple[str, ...]  # which anchors were read, and why anchor OK is None if it is
    h5: H5Result
    global_gate: GlobalGate
    frac_eq: FracEq


# --------------------------------------------------------------------------- reading


def _read_cells(cells_csv: Path, predictions: Sequence[Mapping[str, str]]) -> list[dict]:
    """cells.csv's rows, positions checked (RD-D5), each copied μ/control column string-equal
    to ``predictions-v1.csv`` (B C4)."""
    read_cell_positions(cells_csv)  # 26 rows, byte order, position = row index
    with Path(cells_csv).open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = list(reader.fieldnames or ())
    filed = {p["cell_id"]: p for p in predictions}
    copied = [c for c in header if c in next(iter(filed.values()))]
    if MU_COLUMN not in copied:
        raise ValueError(f"{cells_csv}: no {MU_COLUMN} column, the copy of μ (05:162-165)")
    for row in rows:
        p = filed.get(row["cell_id"])
        if p is None:
            raise ValueError(f"{cells_csv}: {row['cell_id']} is not a predictions-v1.csv cell")
        for col in copied:
            if row[col] != p[col]:
                raise ValueError(
                    f"{cells_csv}: {row['cell_id']} {col} {row[col]!r} is not the filed "
                    f"{p[col]!r} (B C4: μ and the controls are read from predictions-v1.csv, "
                    "and cells.csv's copies must be string-equal)"
                )
    return rows


def _run_state(
    run_id: str,
    rows: Sequence[Mapping[str, str]],
    *,
    runs_root: Path,
    configs: Path,
    cells_csv: Path,
    sources: list[Path],
) -> tuple[RunState, dict | None]:
    """The run's expected-row state and, for an Arm P run, its trajectory summary, with
    ``rank_slope_e1`` and ``realized_unstable_count`` checked against it (G-A16; X102 M2)."""
    run_dir = runs_root / run_id
    cfg = read_run_config(run_dir / CONFIG, root=configs, cells_csv=cells_csv)
    sources.append(run_dir / CONFIG)
    if cfg.run.run_id != run_id:
        raise ValueError(f"{run_dir}: config.yaml is run {cfg.run.run_id!r}, not {run_id!r}")
    rid = parse_run_id(run_id)
    summary = None
    if rid.arm == "jepa":  # the Arm P runs: hfix state and steps per epoch
        summary = json.loads((run_dir / SUMMARY).read_text(encoding="utf-8"))
        sources.append(run_dir / SUMMARY)
    diverged = rio.hfix_diverged(cfg, summary) if cfg.horizon.hfix else False
    expected = rio.expected_rows(
        run_id,
        kind=cfg.run.kind,
        hfix=cfg.horizon.hfix,
        hfix_diverged=diverged,
        attentive=cfg.attentive,  # RD-C6
    )
    state = RunState(
        run_id=run_id,
        cell_id=rid.cell_id,
        arm=rid.arm,
        seed=rid.seed,
        kind=cfg.run.kind,
        hfix=cfg.horizon.hfix,
        hfix_diverged=diverged,
        attentive=cfg.attentive,
        missing=len(rio.missing_rows(rows, expected)),
        stopped_by=_primary_stop(run_id, rows),
    )
    if summary is None:
        return state, None
    path = run_dir / MEDIATORS
    if not path.is_file():  # read_snapshots would read a missing file as no snapshots
        raise ValueError(f"{run_id}: rows in results.csv but no {path} (B R3: the slopes' source)")
    traj = trajectory_summary(read_snapshots(path), int(summary["spe"]))
    sources.append(path)
    # The run-level mediators the rows carry, against the same call recomputed (the eval stage
    # writes both from it): the slope, and the realized count the exports report (X102 M2).
    want = {
        "rank_slope_e1": (format_cell(traj["one_epoch_slope"]), "one_epoch_slope", "B R3"),
        "realized_unstable_count": (
            format_cell(traj["realized_unstable_count"]),
            "realized_unstable_count",
            "pr:1835-1839",
        ),
    }
    for r in rows:
        # R15's empty hfix rows carry no mediators (RD-C2); every other Arm P row does.
        if r["note"] == "hfix_diverged":
            continue
        for col, (value, name, where) in want.items():
            if r[col] != value:
                raise ValueError(
                    f"{run_id}: {col} {r[col]!r} on its {r['checkpoint']} rows, but {name} "
                    f"recomputed from {path} is {value!r} ({where}, A G-A16)"
                )
    return state, traj


def _primary_stop(run_id: str, rows: Sequence[Mapping[str, str]]) -> str | None:
    """The run's stop reason on its primary rows: one value per (run, checkpoint), as
    ``results_io`` checks on the way in; None when the run has no primary row."""
    stops = {r["stopped_by"] for r in rows if r["checkpoint"] == "primary"}
    if len(stops) > 1:
        raise ValueError(f"{run_id}: primary rows disagree on stopped_by: {sorted(stops)}")
    return next(iter(stops), None)


def _per_seed(by_seed: Mapping[int, float]) -> tuple[float, ...] | None:
    seeds = _ARM_SEEDS["jepa"]
    return tuple(by_seed[s] for s in seeds) if set(by_seed) == set(seeds) else None


def _delta_fix_status(cell: CellInput, p0: RunState | None) -> str:
    """Parked ruling 1: why Δ_fix is present or missing, from the seed-0 run's config."""
    value = cell.benefit.delta_fix
    if value is not None:
        if p0 is None or not p0.hfix or p0.hfix_diverged:
            raise ValueError(f"{cell.cell_id}: Δ_fix {value!r} without seed 0's hfix weights")
        return DELTA_FIX_OK
    if p0 is None:
        return DELTA_FIX_NO_SEED0
    if not p0.hfix:
        return DELTA_FIX_NO_CONTINUATION
    if p0.hfix_diverged:
        return DELTA_FIX_DIVERGED
    if p0.missing:
        return DELTA_FIX_PARTIAL
    return DELTA_FIX_NO_S


def load_inputs(
    *, results_csv: Path, cells_csv: Path, runs_root: Path, configs: Path = CONFIGS
) -> Inputs:
    """Read and check every input (module docstring); refuse anything inconsistent.

    ``configs`` is the config-layer root the run configs are typed against (``--root``'s
    ``configs/``). The cheap refusals (cells.csv, configs, slopes) come before the per-cell
    bootstraps of ``benefit.cell_inputs``.
    """
    results_csv, cells_csv, runs_root = Path(results_csv), Path(cells_csv), Path(runs_root)
    results = rio.read_results(results_csv)
    predictions = frozen.load_predictions()
    cells_rows = _read_cells(cells_csv, predictions)
    sources = [results_csv, cells_csv, frozen.PREDICTIONS]

    by_run: dict[str, list[Mapping[str, str]]] = defaultdict(list)
    for r in results:
        by_run[r["run_id"]].append(r)
    runs: dict[str, RunState] = {}
    slot: dict[tuple[str, str, int], RunState] = {}
    early: dict[str, dict[int, float]] = defaultdict(dict)
    one_epoch: dict[str, dict[int, float]] = defaultdict(dict)
    counts: dict[str, dict[int, Mapping]] = defaultdict(dict)
    for run_id in sorted(by_run):
        state, traj = _run_state(
            run_id,
            by_run[run_id],
            runs_root=runs_root,
            configs=configs,
            cells_csv=cells_csv,
            sources=sources,
        )
        key = (state.cell_id, state.arm, state.seed)
        if key in slot:
            raise ValueError(f"{key}: rows under two run ids ({slot[key].run_id}, {run_id})")
        runs[run_id] = slot[key] = state
        if traj is not None:
            early[state.cell_id][state.seed] = traj["early_rank_slope"]
            one_epoch[state.cell_id][state.seed] = traj["one_epoch_slope"]
            counts[state.cell_id][state.seed] = traj

    cells: list[CellInput] = []
    for row in cells_rows:
        try:
            cells += benefit.cell_inputs(results, [row], predictions)
        except ValueError as e:  # parked ruling 2: name the cell a bad row came from
            where = f"cells.csv {row['cell_id']}: "
            raise ValueError(str(e) if str(e).startswith(where) else where + str(e)) from e
    complete = frozenset(
        c.cell_id
        for c in cells
        if all(
            (c.cell_id, arm, s) in slot and not slot[(c.cell_id, arm, s)].missing
            for arm, seeds in _ARM_SEEDS.items()
            for s in seeds
        )
    )
    arm_r = defaultdict(set)
    for r in results:
        if (r["arm"], r["endpoint"], r["checkpoint"], r["metric"]) == (
            "rand",
            "linear",
            "primary",
            "top1_acc",
        ):
            arm_r[r["cell_id"]].add(r["run_id"])
    attentive_runs = sorted(
        {r["run_id"] for r in results if r["endpoint"] == "attentive" and r["metric"] == "top1_acc"}
    )
    sidecars = {}
    for run_id in attentive_runs:
        # RD-C6: a run whose eval.attentive is false fits no attentive probe, so it has no
        # attentive rows and its sidecar no attentive block: neither is read for it. Rows it
        # should not have are refused; a run with the probe needs the block's n_params (G-A15).
        if not runs[run_id].attentive:
            raise ValueError(
                f"{run_id}: attentive rows in {results_csv}, but its config's eval.attentive is "
                "false (ladder item 2 dropped its attentive probe, RD-C6)"
            )
        path = runs_root / run_id / SIDECAR
        side = json.loads(path.read_text(encoding="utf-8"))
        block = side.get("attentive") if isinstance(side, Mapping) else None
        if not isinstance(block, Mapping) or "n_params" not in block:
            raise ValueError(
                f"{run_id}: attentive rows in {results_csv}, but {path} has no attentive n_params "
                "(G-A15: the GPU stage records it with the fit)"
            )
        sidecars[run_id] = MappingProxyType(side)
        sources.append(path)
    slopes = {c: s for c, by in early.items() if (s := _per_seed(by)) is not None}
    c6 = {c: s for c, by in one_epoch.items() if (s := _per_seed(by)) is not None}
    realized = {
        c: MappingProxyType({k: tuple(by[s][k] for s in _ARM_SEEDS["jepa"]) for k in REALIZED})
        for c, by in counts.items()
        if set(by) == set(_ARM_SEEDS["jepa"])
    }
    digests = {p.name: sha256_file(p)[:12] for p in (results_csv, cells_csv) if p.exists()}
    return Inputs(
        results=tuple(MappingProxyType(r) for r in results),
        cells_rows=tuple(MappingProxyType(r) for r in cells_rows),
        cells=tuple(cells),
        runs=MappingProxyType(runs),
        slopes=MappingProxyType(slopes),
        c6=MappingProxyType(c6),
        realized=MappingProxyType(realized),
        sidecars=MappingProxyType(sidecars),
        delta_fix_status=MappingProxyType(
            {c.cell_id: _delta_fix_status(c, slot.get((c.cell_id, "jepa", 0))) for c in cells}
        ),
        arm_r_n=MappingProxyType({c.cell_id: len(arm_r[c.cell_id]) for c in cells}),
        complete=complete,
        digests=MappingProxyType(digests),
        sources=tuple(sources),
    )


def _require_complete_runs(inputs: Inputs) -> None:
    """Parked ruling 1: every run with rows has all of its expected rows."""
    partial = [r for r in inputs.runs.values() if r.missing]
    if partial:
        listed = ", ".join(f"{r.run_id} ({r.missing} missing)" for r in partial[:10])
        more = f" and {len(partial) - 10} more" if len(partial) > 10 else ""
        raise ValueError(
            f"{len(partial)} run(s) lack expected rows (results_io.expected_rows): {listed}{more}. "
            "The final scorecard and its exports need every run complete, or a missing Δ_fix "
            "would not say why."
        )


# --------------------------------------------------------------------------- verdicts


def anchor_selection(inputs: Inputs) -> tuple[AnchorResult | None, tuple[str, ...]]:
    """Anchor OK over the anchors in the study, and the notes that say which those are.

    RD-B10: an anchor cell with no rows at all is read as dropped, which only ladder item 1
    does, and only to the b3 anchor (05:1330); without b1 rows the final scorecard is refused,
    whatever b3 does. An anchor with rows but without its 3 Arm P slopes leaves anchor OK not
    evaluable (``None``), so tree row 1 cannot hold."""
    with_rows = {r.cell_id for r in inputs.runs.values()} & set(GRID_ANCHORS)
    if ANCHOR_B1 not in with_rows:
        raise ValueError(
            f"{ANCHOR_B1}: no rows; no ladder item drops the b1 anchor (05:1330), so a final "
            "scorecard needs it (RD-B10)"
        )
    notes = () if ANCHOR_B3 in with_rows else (ANCHOR_B3_DROPPED,)
    lacking = sorted(c for c in with_rows if c not in inputs.slopes)
    if lacking:
        return None, (
            *notes,
            (
                f"{', '.join(lacking)}: rows, but not the 3 Arm P early-rank slopes, so anchor OK is "
                "not evaluable."
            ),
        )
    positions = {r["cell_id"]: int(r["position"]) for r in inputs.cells_rows}
    picked = {c: inputs.slopes[c] for c in GRID_ANCHORS if c in with_rows}
    return secondary.anchor_ok(picked, positions), notes


def evaluate(inputs: Inputs, *, b: int | None = None) -> Verdicts:
    """H1-H5, the anchors, the global gate and ``frac_unstable_eq``, each by its own module.

    ``b`` overrides every bootstrap's replicate count (its owner's frozen B when None, the only
    value ``main`` uses); a test passes a small one for a fast end-to-end run."""
    grid = list(inputs.cells)
    kw = {} if b is None else {"b": b}
    h1 = confirm.h1(grid, **kw)
    anchor, anchor_notes = anchor_selection(inputs)
    return Verdicts(
        h1=h1,
        h1_leverage=confirm.h1_leverage(grid),
        h2=confirm.h2(grid, **kw),
        h3=secondary.h3(grid, h1_pass=h1.verdict == "pass", **kw),
        h4=secondary.h4(grid, inputs.slopes, **kw),
        anchor=anchor,
        anchor_notes=anchor_notes,
        h5=robustness.h5(grid, robustness.filed_controls(grid), inputs.c6, **kw),
        global_gate=robustness.global_gate(grid),
        frac_eq=robustness.frac_eq(grid, **kw),
    )


def tree_paths(v: Verdicts) -> list[str]:
    """RD-B10 (with RD-B7's overlap): every row of 05:1320-1327 whose condition holds, in the
    table's order, each read off its owner's verdict fields (module docstring)."""
    h12 = v.h1.verdict == "pass" and v.h2.verdict == "pass"
    holds = (
        any(loc == "scoping_null" for loc in v.h4.localizing.values())
        and v.anchor is not None
        and v.anchor.ok,
        any(loc == "mechanism_null" for loc in v.h4.localizing.values()),
        h12 and v.h5.verdict == "pass",
        h12 and v.h5.verdict != "pass",
        not h12,  # pr:1944: "everything else is reported as mixed"
        v.h3.interaction_dominated,
    )
    return [row.outcome for row, ok in zip(TREE_ROWS, holds, strict=True) if ok]


C6_TIES = "1-epoch diagnostic ties μ"  # 05:1325's parenthetical, kept where it is true


def _tie(names: Sequence[str], *, also: bool) -> str:
    verb = "ties or beats" if len(names) == 1 else "tie or beat"
    return f"{', '.join(names)} {'also ' if also else ''}{verb} μ"


def row4_outcome(h5: H5Result) -> str:
    """Tree row 4's printed label, true of ``h5`` (Task X102, B3).

    The row holds for any H5 that does not pass (RD-B10); 05's label, "H1+H2 pass, H5 fails
    (1-epoch diagnostic ties μ)", says why only for one of the ways. So the label names the
    control(s) that decided the non-pass (``robustness.deciding_controls``):

    * **falsified**: the controls that tie or beat μ (one-sided bound <= 0, pr:1591). The
      parenthetical "1-epoch diagnostic ties μ" is printed iff C6 is among them, alone as 05
      words it, with any other such control after it;
    * **not supported**: no control's bound is <= 0, so nothing ties μ; the label names the
      controls whose Δρ̂ is below the margin (their bounds are > 0) and those whose comparison
      is undefined (a NaN Δρ̂ or bound), and says "no control ties μ" only when every bound is
      defined.

    Raises ``ValueError`` on a pass: row 4 never holds then."""
    if h5.verdict == "pass":
        raise ValueError("row 4 holds only when H5 does not pass")
    decided = robustness.deciding_controls(h5)
    if h5.verdict == "falsified":
        c6 = "C6" in decided
        others = [n for n in decided if n != "C6"]
        parts = [C6_TIES] if c6 else []
        if others:
            parts.append(_tie(others, also=c6))
        return f"H1+H2 pass, H5 fails ({'; '.join(parts)})"
    undefined = [n for n in decided if math.isnan(h5.delta_rho[n]) or math.isnan(h5.bound[n])]
    short = [n for n in decided if n not in undefined]
    parts = []
    if not any(math.isnan(h5.bound[n]) for n in CONTROLS):
        parts.append("no control ties μ")
    if short:
        parts.append(f"Δρ̂ below the {H5_MARGIN:.2f} margin against {', '.join(short)}")
    if undefined:
        parts.append(f"comparison undefined for {', '.join(undefined)}")
    return f"H1+H2 pass, H5 not supported ({'; '.join(parts)})"


# --------------------------------------------------------------------------- formatting


def fmt(x: object, nd: int = 4) -> str:
    """A number for the report: "undefined" for NaN (never a blank or a number), "—" for None."""
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    x = float(x)  # type: ignore[arg-type]
    if math.isnan(x):
        return "undefined"
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return f"{x:.{nd}f}"


def _ci(t: Sequence[float]) -> str:
    return f"[{fmt(t[0])}, {fmt(t[1])}]"


def _word(verdict: str) -> str:
    return verdict.replace("_", " ")


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _ids(ids: Sequence[str]) -> str:
    return ", ".join(ids) if ids else "none"


AS_IMPLEMENTED = (
    (
        "**#29, H3b ties** (`secondary._backbone_order`): the descending order of the backbone "
        "effects is compared with `stats.above`, so a gap <= 1e-9 between two backbone effects is a "
        "tie, and a tie is a mismatch. That applies RD-B9 beyond its scope (a statistic against a "
        "frozen threshold); the prereg says only that exact float ties are a mismatch."
    ),
    (
        "**#33, H3 degenerate cells** (`secondary.h3`): a complete cell whose pooled SD is exactly 0 "
        "has no d scale and is left out of the mean squares and of v-bar; a bootstrap replicate in "
        "which a resampled layout cell has pooled SD 0 is discarded and counted. Both rest on the "
        "controller ruling of Task 14, not on a frozen reading."
    ),
    (
        "**#56, the mediator slope** (`snapshots.trajectory_summary`, its `window`): a snapshot whose "
        "centred RankMe is not finite (a fully collapsed embedding) is skipped, and the slope uses "
        "the remaining points; `early_rank_n_points` logs the count but this report does not "
        "print it."
    ),
    (
        "**N4, a fourth realized-count combination** (`snapshots.trajectory_summary`, "
        "`realized_unstable_count_k2_t2`): kappa = 2 at t = 2 is computed beside the pre-listed "
        "secondaries (kappa = 2 at t = 5, kappa = 1 at t = 2) but is not pre-listed, and this report "
        "does not print it. If it is ever reported it is exploratory, never promoted; no verdict "
        "reads it."
    ),
)


def _header(inputs: Inputs) -> list[str]:
    aid = frozen.AID
    lo = stats.order_band(frozen.B_MAIN, 0.025)
    h5 = stats.order_band(frozen.B_MAIN, 0.10)
    files = ", ".join(f"`{name}` sha256 `{h}`" for name, h in inputs.digests.items())
    return [
        "## Frozen analysis keys",
        "",
        f"- **Streams** (prereg §10.6): `default_rng(SeedSequence([{stats.ANALYSIS_ROOT}, "
        f"{ANALYSIS_NS}, analysis_id, *extra]))`, one per analysis id: "
        + ", ".join(f"{k} {n}" for k, n in aid.items())
        + ". Ids 1 and 9 add the cell's `cells.csv` position, so a cell's draws do not depend "
        "on which other cells exist.",
        (
            f"- **Replicates**: B = {frozen.B_MAIN:,} for every bootstrap except H3's (id "
            f"{aid['h3']}), which has B = {frozen.B_H3:,}."
        ),
        f"- **RD-B2, the draw order inside a replicate**: {frozen.READINGS['RD-B2'].reading}",
        (
            f"- **MC bands** (RD-B2, report only): `order_band({frozen.B_MAIN:,}, 0.025)` = "
            f"[{lo[0]}, {lo[1]}] around every 2.5% bound and `order_band({frozen.B_MAIN:,}, 0.10)`"
            f" = [{h5[0]}, {h5[1]}] around H5's 10% bounds. A bound whose decision differs at the "
            "band's two ends is flagged MC-fragile; nothing is decided on the flag."
        ),
        f"- **RD-B9, ties at a threshold**: {frozen.READINGS['RD-B9'].reading}",
        (
            "- **As-implemented rules (disclosure only; no verdict changes)**: rules the code "
            "applies that the prereg and RD-* readings do not state. No verdict reads this list."
        ),
        *(f"  - {line}" for line in AS_IMPLEMENTED),
        (
            f"- **Inputs**: {files}; `prereg/predictions-v1.csv` (μ and C1-C5, sha256-checked "
            "against the frozen manifest); `runs/*/mediators.jsonl` (the slopes and C6)."
        ),
        "",
    ]


def _closest_control(h5: H5Result) -> str:
    """The control with the lowest (decisive) bound; an undefined bound sorts last."""
    return min(CONTROLS, key=lambda n: (math.isnan(h5.bound[n]), h5.bound[n]))


def _verdict_table(v: Verdicts) -> list[str]:
    h1, h2, h3, h4, h5 = v.h1, v.h2, v.h3, v.h4, v.h5
    doms = DOMAIN_ORDER
    closest = _closest_control(h5)
    rows = [
        [
            "H1",
            "confirmatory",
            f"**{_word(h1.verdict)}**",
            f"ρ_pooled {fmt(h1.rho_pooled)}, 95% CI {_ci(h1.ci)}; ρ_dom "
            + ", ".join(f"{d} {fmt(h1.rho_dom[d])}" for d in doms),
        ],
        [
            "H2",
            "confirmatory",
            f"**{_word(h2.verdict)}**",
            f"{h2.n_resolvable} resolvable cells; scored {_ids(h2.scored)}; BA "
            + ", ".join(f"{d} {fmt(h2.ba[d])} {_ci(h2.ci[d])}" for d in h2.scored),
        ],
        [
            "H3",
            "secondary",
            f"**{_word(h3.verdict)}**",
            f"main-effect share {fmt(h3.share)}, 95% CI {_ci(h3.share_ci)}; H3b match "
            + ", ".join(f"{d} {fmt(h3.order_match[d])}" for d in doms),
        ],
        [
            "H4",
            "secondary",
            f"**{_word(h4.verdict)}**",
            "L1 "
            + ", ".join(f"{d} {h4.l1[d]}" for d in doms)
            + "; L2 "
            + ", ".join(f"{d} {h4.l2[d]}" for d in doms),
        ],
        [
            "H5",
            "secondary",
            f"**{_word(h5.verdict)}**",
            (
                f"closest control {closest}: one-sided 90% bound {fmt(h5.bound[closest])}, Δρ̂ "
                f"{fmt(h5.delta_rho[closest])}"
            ),
        ],
        [
            "global gate",
            "secondary (demoted)",
            "≥ 0.7" if v.global_gate.passed else "below 0.7",
            f"ρ_global {fmt(v.global_gate.rho_global)}; disattenuated {fmt(v.global_gate.rho_dis)}",
        ],
        [
            "anchor OK",
            "qualifier (05 §8.1)",
            "not evaluable" if v.anchor is None else fmt(v.anchor.ok),
            "—"
            if v.anchor is None
            else "; ".join(f"{c} {_ci(ci)}" for c, ci in v.anchor.ci.items()),
        ],
        [
            "frac_unstable_eq",
            "exploratory",
            "no verdict",
            f"pooled ρ {fmt(v.frac_eq.pooled)}, 95% CI {_ci(v.frac_eq.ci['pooled'])}",
        ],
    ]
    return [
        "## Verdicts",
        "",
        *_table(("Hypothesis", "Family", "Verdict", "On"), rows),
        "",
        (
            "The confirmatory family is exactly {H1, H2}; the abstract claims a positive result only "
            "if both pass, and everything else is reported as mixed (pr:1933-1944). H3-H5 are "
            "secondary and cannot rescue a failed confirmatory family (04 §7.7)."
        ),
        "",
    ]


def _tree(v: Verdicts) -> list[str]:
    paths = set(tree_paths(v))
    row4 = TREE_ROWS[3].outcome
    # Task X102, B3: row 4's printed label is row4_outcome's, true of the H5 at hand.
    label = {row4: row4_outcome(v.h5)} if row4 in paths else {}
    rows = [
        [label.get(r.outcome, r.outcome), r.framing, r.consequence]
        for r in TREE_ROWS
        if r.outcome in paths
    ]
    out = [
        "## Tree path",
        "",
        (
            "05 §8.1, evaluated once after P7. RD-B7: every row whose condition holds, in the "
            "table's order."
        ),
        "",
        f"RD-B10 (how each row's condition is read): {frozen.READINGS['RD-B10'].reading}",
        "",
        *_table(("Tree outcome", "Paper framing", "Execution consequence"), rows),
    ]
    if not rows:
        out.append("| (no row holds) | | |")
    notes = list(v.anchor_notes)
    if row4 in paths:  # RD-B10: name what decided H5's non-pass, with its numbers
        h5 = v.h5
        decided = robustness.deciding_controls(h5)
        notes.append(
            f"Under “{label[row4]}”: H5 is {_word(h5.verdict)}, decided by "
            + "; ".join(
                f"{n} (Δρ̂ {fmt(h5.delta_rho[n])}, one-sided 90% bound {fmt(h5.bound[n])})"
                for n in decided
            )
            + "."
        )
    scoping = [d for d in DOMAIN_ORDER if v.h4.localizing[d] == "scoping_null"]
    if scoping and not (v.anchor is not None and v.anchor.ok):
        why = "is not evaluable" if v.anchor is None else "is false"
        notes.append(
            f"L1 fails in {', '.join(scoping)}, but anchor OK {why}, so the scoping-null row "
            "does not apply: the anchors do not vouch for the code (05:1321)."
        )
    if v.h3.verdict == "falsified" and not v.h3.interaction_dominated:
        notes.append(
            "H3 is falsified by its ordering clause (H3b), not by an interaction-dominated grid."
        )
    if notes:
        out += ["", *(f"- {n}" for n in notes)]
    return [*out, ""]


def _h_sections(v: Verdicts) -> list[str]:
    doms = DOMAIN_ORDER
    h1, h2, h3, h4, h5 = v.h1, v.h2, v.h3, v.h4, v.h5
    out = [
        "## H1 — within-domain rank transport (confirmatory)",
        "",
        (
            f"Verdict: {_word(h1.verdict)}. ρ_pooled = {fmt(h1.rho_pooled)}, 95% CI {_ci(h1.ci)} "
            f"(analysis id {frozen.AID['h1']}; {h1.dropped_replicates} replicates without a defined "
            f"domain discarded). MC band on the lower bound {_ci(h1.band)}, MC-fragile "
            f"{fmt(h1.mc_fragile)}."
        ),
        "",
        *_table(
            ("Domain", "ρ_dom (μ, d)", "Leave-one-dataset-out range (report only)"),
            [[d, fmt(h1.rho_dom[d]), _ci(v.h1_leverage[d])] for d in doms],
        ),
        "",
        (
            f"Undefined domains: {_ids(h1.undefined)}. Incomplete cells (RD-B4, out of the ranks): "
            f"{_ids(h1.incomplete)}."
        ),
        "",
        "## H2 — balanced sign prediction (confirmatory)",
        "",
        (
            f"Verdict: {_word(h2.verdict)}. {h2.n_resolvable} sign-resolvable cells (12 needed); "
            f"scored domains: {_ids(h2.scored)} (2 needed)."
        ),
        "",
    ]
    rows = []
    for d in doms:
        if d in h2.excluded:
            # pr:1234: a one-sided domain is "untestable after G3"; the edge rule keeps its reason.
            status = (
                "untestable after G3"
                if h2.excluded[d] == "one_sided"
                else f"excluded ({h2.excluded[d]})"
            )
        elif d in h2.scored:
            status = "scored"
        elif d in h2.ba:
            status = "not scored (< 6 resolvable)"
        else:
            status = "no cell"
        rows.append(
            [
                d,
                status,
                fmt(h2.ba.get(d)),
                _ci(h2.ci[d]) if d in h2.ci else "—",
                _ci(h2.band[d]) if d in h2.band else "—",
                fmt(h2.mc_fragile.get(d)),
            ]
        )
    out += _table(("Domain", "Status", "BA", "95% CI", "MC band", "MC-fragile"), rows)
    out += [
        "",
        "## H3 — variance decomposition (secondary)",
        "",
        (
            f"Verdict: {_word(h3.verdict)}. Main-effect share {fmt(h3.share)}, 95% CI "
            f"{_ci(h3.share_ci)} (analysis id {frozen.AID['h3']}, B = {frozen.B_H3:,}; "
            f"{h3.discarded_replicates} replicates discarded for s* = 0, "
            f"{h3.undefined_share_replicates} with every component 0). v̄ = {fmt(h3.v_bar)} (RD-B5); "
            f"{h3.n_b} backbones x {h3.n_d} datasets, EMS coefficients k_B {fmt(h3.coef_b)}, k_D "
            f"{fmt(h3.coef_d)}."
        ),
        "",
        *_table(
            ("Component", "Value (negatives zeroed)", "Raw", "Share", "Share 95% CI"),
            [
                [
                    k,
                    fmt(h3.components[k]),
                    fmt(h3.raw[k]),
                    fmt(h3.shares[k]),
                    _ci(h3.shares_ci[k]),
                ]
                for k in COMPONENTS
            ],
        ),
        "",
        *_table(
            ("Domain", "H3b order (T_b: b2 > b3 > b1)", "α̂_b1", "α̂_b2", "α̂_b3", "Match rate"),
            [
                [
                    d,
                    "undefined"
                    if d in h3.order_undefined
                    else "match"
                    if h3.order_match[d]
                    else "mismatch",
                    *(fmt(h3.alpha[d].get(b)) for b in ("b1", "b2", "b3")),
                    fmt(h3.order_match_rate[d]),
                ]
                for d in doms
            ],
        ),
        "",
        (
            f"Zeroed components: {_ids(h3.zeroed)}. Incomplete cells: {_ids(h3.incomplete)}. "
            f"Degenerate cells (s_pooled = 0): {_ids(h3.degenerate)}."
        ),
        "",
        "## H4 — early-rank links (secondary, localizing)",
        "",
        (
            f"Verdict: {_word(h4.verdict)}. μ consistently beats its trajectory (exploratory flag, B "
            f"R22): {fmt(h4.mu_beats_trajectory)}. Incomplete cells: {_ids(h4.incomplete)}."
        ),
        "",
        *_table(
            (
                "Domain",
                "L1 ρ(μ, slope)",
                "L1 95% CI",
                "L1",
                "L2 ρ(slope, d)",
                "L2 95% CI",
                "L2",
                "ρ(μ, d)",
                "Mediation",
                "Gap",
                "Gap 95% CI",
                "Signs agree",
                "Localizing",
            ),
            [
                [
                    d,
                    fmt(h4.l1_rho[d]),
                    _ci(h4.l1_ci[d]),
                    h4.l1[d],
                    fmt(h4.l2_rho[d]),
                    _ci(h4.l2_ci[d]),
                    h4.l2[d],
                    fmt(h4.rho_mu_d[d]),
                    h4.mediation[d],
                    fmt(h4.mediation_gap[d]),
                    _ci(h4.mediation_gap_ci[d]),
                    fmt(h4.sign_agree[d]),
                    _word(h4.localizing[d]) if h4.localizing[d] else "—",
                ]
                for d in doms
            ],
        ),
        "",
        "MC-fragile bounds: "
        + "; ".join(
            f"{s.upper()} {', '.join(d for d in doms if h4.mc_fragile[s][d]) or 'none'}"
            for s in ("l1", "l2")
        )
        + ". Undefined replicates: "
        + "; ".join(
            f"{s} " + ", ".join(f"{d} {n}" for d, n in per.items())
            for s, per in h4.undefined_replicates.items()
        )
        + ".",
        "",
        "### Anchor OK",
        "",
    ]
    out += [*(f"- {n}" for n in v.anchor_notes), ""] if v.anchor_notes else []
    if v.anchor is None:
        out.append("Anchor OK is not evaluable, so the scoping-null row cannot hold.")
    else:
        out += _table(
            ("Anchor", "Early-rank slope 95% CI", "MC-fragile"),
            [[c, _ci(ci), fmt(v.anchor.mc_fragile[c])] for c, ci in v.anchor.ci.items()],
        )
        out += ["", f"Anchor OK: {fmt(v.anchor.ok)} (every lower bound above 0)."]
    out += [
        "",
        "## H5 — μ against the trivial controls (secondary)",
        "",
        (
            f"Verdict: {_word(h5.verdict)}. Δρ = ρ_pooled(μ) − |ρ_pooled(control)|, paired "
            f"bootstrap (analysis id {frozen.AID['h5']}); the bound is the 10th percentile. C6 is the "
            "one-epoch RankMe slope from `mediators.jsonl`."
        ),
        "",
        *_table(
            ("Control", "Δρ̂", "90% bound", "MC band", "MC-fragile", "Dropped", "Discarded"),
            [
                [
                    n,
                    fmt(h5.delta_rho[n]),
                    fmt(h5.bound[n]),
                    _ci(h5.band[n]),
                    fmt(h5.mc_fragile[n]),
                    _ids(h5.dropped[n]),
                    str(h5.discarded_replicates[n]),
                ]
                for n in CONTROLS
            ],
        ),
        "",
        "## Global gate (secondary, demoted) and frac_unstable_eq (exploratory)",
        "",
        (
            f"ρ_global = {fmt(v.global_gate.rho_global)} (≥ 0.7: {fmt(v.global_gate.passed)}); "
            f"R̂ = {fmt(v.global_gate.r_hat)}, ρ_dis = {fmt(v.global_gate.rho_dis)}, |ρ_dis| > 1 "
            f"flagged: {fmt(v.global_gate.flagged)}; {v.global_gate.discarded_splits} of 30 splits "
            "discarded. It never falsifies the headline on its own."
        ),
        "",
        *_table(
            ("frac_unstable_eq", "ρ with d", "95% CI", "Discarded replicates"),
            [
                [k, fmt(val), _ci(v.frac_eq.ci[k]), str(v.frac_eq.discarded[k])]
                for k, val in (*v.frac_eq.rho.items(), ("pooled", v.frac_eq.pooled))
            ],
        ),
        "",
        "No threshold and no verdict: it enters no H1-H5 decision and is never promoted (RD-B8).",
        "",
    ]
    return out


def _sign_table(cells: Sequence[CellInput]) -> list[str]:
    rows = []
    for c in cells:
        b = c.benefit
        rows.append(
            [
                c.cell_id,
                c.domain,
                "+" if confirm.predicted(c) else "−",
                fmt(b.delta),
                _ci(b.delta_hybrid),
                fmt(b.resolvable),
                ("+" if confirm.true_sign(c) else "−") if b.resolvable else "unresolved",
            ]
        )
    counts = [
        f"{d} {sum(c.benefit.resolvable for c in cells if c.domain == d)} of "
        f"{sum(c.domain == d for c in cells)}"
        for d in DOMAIN_ORDER
    ]
    return [
        "## Signs and resolvability",
        "",
        (
            "The filed class (`h2_predicted_positive`, pr:965-967) next to the cell's Δ and its "
            "hybrid interval; a cell is sign-resolvable iff that interval excludes 0 (pr:1793-1805)."
        ),
        "",
        *_table(
            ("Cell", "Domain", "Filed class", "Δ (pts)", "Hybrid 95%", "Resolvable", "Sign"),
            rows,
        ),
        "",
        f"Resolvable: {'; '.join(counts)}.",
        "",
    ]


def _benefit_table(inputs: Inputs, cells: Sequence[CellInput]) -> list[str]:
    rows = []
    for c in cells:
        b = c.benefit
        status = inputs.delta_fix_status[c.cell_id]
        n_r = inputs.arm_r_n[c.cell_id]
        floor = "—" if b.arm_r_floor is None else f"{fmt(b.arm_r_floor)} over {n_r} runs"
        if b.arm_r_floor is not None and n_r < _ARM_R_FULL:
            floor += f" (< {_ARM_R_FULL})"
        rows.append(
            [
                str(c.position),
                c.cell_id,
                c.domain,
                c.row[MU_COLUMN],
                b.label,
                fmt(b.delta),
                fmt(b.d),
                _ci(b.d_ci),
                fmt(b.resolvable),
                f"{b.flagged_k}/3",
                fmt(b.delta_fix) + ("" if status == DELTA_FIX_OK else f" ({status})"),
                floor,
                *(fmt(b.knn_d[k]) for k in KNN_KS),
            ]
        )
    return [
        "## Per-cell benefit",
        "",
        (
            "Δ and d in points and effect-size units (pr:1782-1789); the full columns, both "
            "bootstrap variances included, are in `benefit.csv`. Flagged cells stay in every "
            "statistic (04:972)."
        ),
        "",
        *_table(
            (
                "Pos",
                "Cell",
                "Domain",
                "μ",
                "Label",
                "Δ (pts)",
                "d",
                "d 95% CI",
                "Resolvable",
                "Flagged",
                "Δ_fix (pts)",
                "Arm R floor (pts)",
                *(f"knn{k} d" for k in KNN_KS),
            ),
            rows,
        ),
        "",
    ]


def s_stops(inputs: Inputs) -> dict[str, dict[int, str | None]]:
    """Per in-grid cell, ``{seed: primary stop reason}`` over its Arm S runs with rows; a
    planned seed with no rows is absent (Task X102, A1)."""
    by_cell: dict[str, dict[int, str | None]] = defaultdict(dict)
    for r in inputs.runs.values():
        if r.arm == "sup":
            by_cell[r.cell_id][r.seed] = r.stopped_by
    return {c.cell_id: dict(sorted(by_cell[c.cell_id].items())) for c in inputs.cells}


def budget_censored(stops: Mapping[int, str | None]) -> dict[str, bool | None]:
    """The budget-censored flag under each reading of :data:`BUDGET_CENSORED`, over a cell's
    ``{seed: stop}`` (from :func:`s_stops`). pr:2031 asks whether *every* S seed hit the cap, and
    the frozen design plans ``S_SEEDS`` (fix round 1, I1):

    * False as soon as one seed stopped at a stop the reading does not count as the cap: that
      decides it, whatever the missing seeds did;
    * True only when every planned seed has a stop and each counts as the cap;
    * otherwise None, undetermined: some planned seed has no rows (or no primary row, which
      ``results_io`` makes unreachable for Arm S), and every stop present counts as the cap.
      Exported empty and printed "—", never a silent False; a cell with no Arm S run is None.

    Disclosure only: no verdict and no statistic reads it (pr:2031-2032; Task X102, A1)."""
    known = {seed: s for seed, s in stops.items() if s is not None}
    whole = set(_ARM_SEEDS["sup"]) <= set(known)
    return {
        col: (False if any(s not in caps for s in known.values()) else True if whole else None)
        for col, caps in BUDGET_CENSORED.items()
    }


def _tally(stops: Mapping[int, str | None]) -> str:
    """``stops`` counted, in ``results_io.STOPPED_BY``'s order, then the planned Arm S seeds
    with no rows: "plateau 1, compute_cap 3, no rows 1"."""
    counts = defaultdict(int)
    for s in stops.values():
        counts[s] += 1
    order = [s for s in rio.STOPPED_BY if s in counts] + ([None] if None in counts else [])
    parts = [f"{s or 'no primary row'} {counts[s]}" for s in order]
    if missing := len(set(_ARM_SEEDS["sup"]) - set(stops)):
        parts.append(f"no rows {missing}")
    return ", ".join(parts)


def _censoring(inputs: Inputs) -> list[str]:
    stops = s_stops(inputs)
    caps = {col: ", ".join(f"`{s}`" for s in sorted(c)) for col, c in BUDGET_CENSORED.items()}
    rows = []
    flags = {c.cell_id: budget_censored(stops[c.cell_id]) for c in inputs.cells}
    for c in inputs.cells:
        f = flags[c.cell_id]
        rows.append([c.cell_id, c.domain, _tally(stops[c.cell_id]), *map(fmt, f.values())])

    def cells_at(want: bool | None) -> str:
        return "; ".join(
            f"`{col}` {_ids([c.cell_id for c in inputs.cells if flags[c.cell_id][col] is want])}"
            for col in BUDGET_CENSORED
        )

    n = len(_ARM_SEEDS["sup"])
    return [
        "## Arm S stops and budget censoring (disclosure; enters no verdict)",
        "",
        (
            "A cell where every Arm S seed hits the cap is flagged as budget-censored "
            "(pr:2031-2032; 02 §2.2): its benefit is measured against an Arm S that the compute "
            "match stopped, not one that plateaued. The text names cap_S's stop; whether Arm S's "
            "runaway guard, `hard_ceiling` (3 x the Arm P epoch cap), also counts as the cap it "
            "does not settle, so both readings are reported (Task X102, A1): "
            + "; ".join(f"`{col}` counts {caps[col]}" for col in BUDGET_CENSORED)
            + f". A flag is yes only when all {n} planned Arm S seeds have a stop and each counts "
            "as the cap, and no as soon as one seed stopped otherwise; while a planned seed has "
            "no rows and every stop present counts, it is undetermined (—, empty in the export), "
            "never yes and never no. Both are in `benefit.csv`. No statistic and no verdict "
            "reads them."
        ),
        "",
        *_table(
            (
                "Cell",
                "Domain",
                "Arm S stops",
                *(f"Budget-censored ({' or '.join(sorted(c))})" for c in BUDGET_CENSORED.values()),
            ),
            rows,
        ),
        "",
        f"Flagged: {cells_at(True)}.",
        "",
        f"Undetermined (an Arm S seed has no rows): {cells_at(None)}.",
        "",
    ]


def _context(inputs: Inputs, cells: Sequence[CellInput]) -> list[str]:
    """B G9: point estimates, no draws; context only, never an input to H1-H5."""
    ids = {c.cell_id for c in cells}
    results = [r for r in inputs.results if r["cell_id"] in ids]
    att: Mapping[str, AttentiveDelta] = benefit.attentive_delta(results, inputs.sidecars)
    knn = benefit.knn_rho(cells)
    out = [
        "## Context (never an input to H1–H5)",
        "",
        "### Attentive delta per domain",
        "",
        (
            "The domain mean of (attentive − linear) test top-1 at Arm P seed 0's primary (04 §3.2), "
            "with each probe's parameter count, since probe capacity is itself a confounder."
        ),
        "",
    ]
    if att:
        out += _table(
            ("Domain", "Δ_att (pts)", "Cells", "n_params"),
            [
                [
                    a.domain,
                    fmt(a.delta),
                    str(a.n_cells),
                    ", ".join(f"{c} {n}" for c, n in sorted(a.n_params.items())),
                ]
                for a in att.values()
            ],
        )
    else:
        out.append("No attentive rows (ladder item 2, or not evaluated yet).")
    out += [
        "",
        "### kNN",
        "",
        (
            "Ranks only (04 §3.1): the within-domain Spearman of each kNN d against the linear d, "
            "over the complete cells; the per-cell kNN d are the `knn{k} d` columns above."
        ),
        "",
        *_table(
            ("Domain", *(f"knn{k} ρ" for k in KNN_KS)),
            [[d, *(fmt(knn[(d, k)]) for k in KNN_KS)] for d in DOMAIN_ORDER],
        ),
        "",
    ]
    return out


def _interim_rho(inputs: Inputs) -> list[str]:
    rows = []
    for d in DOMAIN_ORDER:
        cells = [c for c in inputs.cells if c.domain == d]
        done = [c for c in cells if c.cell_id in inputs.complete]
        whole = len(done) == len(cells) >= 2
        # confirm's own ρ_dom (Spearman of the filed μ with d), not a second implementation.
        rows.append(
            [d, f"{len(done)} of {len(cells)}", fmt(confirm.rho_dom(done)) if whole else "pending"]
        )
    return [
        "## Within-domain Spearman (interim, not a verdict)",
        "",
        "ρ_dom = Spearman(μ, d) for every domain whose cells are all complete (B G14).",
        "",
        *_table(("Domain", "Complete cells", "ρ_dom (μ, d)"), rows),
        "",
    ]


def render(v: Verdicts | None, tables: Inputs, *, interim: str | None) -> str:
    """The report: the final scorecard (``v`` given, ``interim`` None) or the interim peek
    (``interim`` the phase; ``v`` must be None: an interim evaluates no verdict)."""
    inputs = tables
    if (v is None) == (interim is None):
        raise ValueError("render: a final scorecard needs its verdicts; an interim has none")
    if interim is None:
        out = [
            "# Scorecard",
            "",
            (
                "Generated by `python -I -m jepa_mu.analysis.scorecard`; never edited by hand. "
                "`grid.csv`, `benefit.csv` and `predictors.csv` are regenerated with it and never "
                "read back (B C9)."
            ),
            "",
            *_header(inputs),
            *_verdict_table(v),
            *_tree(v),
            *_h_sections(v),
            *_realized(inputs),
            *_sign_table(inputs.cells),
            *_benefit_table(inputs, inputs.cells),
            *_censoring(inputs),
            *_context(inputs, inputs.cells),
        ]
        return "\n".join(out).rstrip("\n") + "\n"
    done = [c for c in inputs.cells if c.cell_id in inputs.complete]
    pending = [c.cell_id for c in inputs.cells if c.cell_id not in inputs.complete]
    out = [
        f"# {INTERIM_STAMP}",
        "",
        f"# Scorecard interim, phase {interim}",
        "",
        (
            "An interim peek (05:1316-1318, B G14) over the cells whose expected rows are all in "
            "`results.csv`: no hypothesis is evaluated, nothing here may change anything downstream "
            "(05:999-1001), and the cell CIs are already the final ones (each cell has its own "
            "stream)."
        ),
        "",
        *_header(inputs),
        *_interim_rho(inputs),
        *_sign_table(done),
        *_benefit_table(inputs, done),
        f"Cells not complete yet: {_ids(pending)}.",
        "",
        *_context(inputs, done),
        f"# {INTERIM_STAMP}",
    ]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- exports


def _csv(columns: Sequence[str], rows: Sequence[Mapping[str, object]]) -> bytes:
    return encode_csv_line(columns) + b"".join(
        encode_csv_line([format_cell(r[c]) for c in columns]) for r in rows
    )


def realized_means(inputs: Inputs, cell_id: str) -> dict[str, float | None]:
    """A cell's realized counts (:data:`REALIZED`), each the mean over its 3 Arm P seeds, a float
    (A48); None when a seed's count is undefined (its run stopped before epoch t, or a spectrum is
    non-finite: ``trajectory_summary``) or the cell lacks a seed's log. Reported, never promoted:
    no verdict reads them (pr:1835-1839; Task X102, A2)."""
    per = inputs.realized.get(cell_id)
    out: dict[str, float | None] = {}
    for k in REALIZED:
        seeds = None if per is None else per[k]
        ok = seeds is not None and all(n is not None for n in seeds)
        out[k] = math.fsum(seeds) / len(seeds) if ok else None
    return out


def _realized(inputs: Inputs) -> list[str]:
    rows = [
        [
            c.cell_id,
            c.domain,
            c.row[MU_COLUMN],
            *map(fmt, realized_means(inputs, c.cell_id).values()),
        ]
        for c in inputs.cells
    ]
    return [
        "## Realized unstable-mode count (pre-listed secondary; reported, never promoted)",
        "",
        (
            "The count #{i : s_i(t) > κ·s_i(0)} on the centred medprobe spectrum, i over the "
            "descending singular values, per cell the mean over its 3 Arm P seeds (prereg §10.5, "
            "A48), "
            "recomputed from `mediators.jsonl` by `trajectory_summary`. κ = 1 at the end of "
            "epoch 5 is the count; κ = 2 and t = epoch 2 are its pre-listed secondaries. "
            "Reported and never promoted (pr:1835-1839): no verdict reads them. The full "
            "columns are in `predictors.csv`. — : a seed's count is undefined (its run stopped "
            "before epoch t, or a spectrum is non-finite), so the cell's mean is not formed."
        ),
        "",
        *_table(("Cell", "Domain", "μ (filed)", *REALIZED.values()), rows),
        "",
    ]


def _seed_mean(by_cell: Mapping[str, Sequence[float]], cell_id: str) -> float | None:
    """H4's own mean of a cell's 3 Arm P slopes (``secondary.seed_mean``); None without them."""
    return secondary.seed_mean(by_cell[cell_id], cell_id) if cell_id in by_cell else None


def exports(inputs: Inputs, out_dir: Path) -> list[Path]:
    """Write ``grid.csv``, ``benefit.csv`` and ``predictors.csv`` into ``out_dir`` atomically and
    return their paths (B C9: derived, regenerated every run, never read back).

    It refuses a run with missing expected rows (parked ruling 1). A cell's slope means go through
    ``secondary.seed_mean``, which refuses a non-finite slope: that stops the exports on purpose
    (N3), since a NaN or infinite slope means a broken ``mediators.jsonl`` record to investigate,
    not a value to export as blank."""
    _require_complete_runs(inputs)  # parked ruling 1, before Δ_fix is exported
    out_dir = Path(out_dir)
    stops = s_stops(inputs)
    ben = [
        {
            **row,
            "delta_fix_status": inputs.delta_fix_status[row["cell_id"]],
            "arm_r_n": inputs.arm_r_n[row["cell_id"]],
            **budget_censored(stops[row["cell_id"]]),
        }
        for row in benefit.benefit_table(inputs.cells)
    ]
    filed = {p["cell_id"]: p for p in frozen.load_predictions()}
    pred = [
        {
            "position": int(r["position"]),
            **{k: r[k] for k in ("cell_id", "domain", "dataset", "backbone", "in_grid")},
            **{k: filed[r["cell_id"]][k] for k in (*_FILED_PREDICTORS, *CONTROL_COLUMNS.values())},
            "c6_one_epoch_slope": _seed_mean(inputs.c6, r["cell_id"]),
            "early_rank_slope": _seed_mean(inputs.slopes, r["cell_id"]),
            **realized_means(inputs, r["cell_id"]),
        }
        for r in inputs.cells_rows
    ]
    data = {
        "grid.csv": _csv(benefit.GRID_COLUMNS, benefit.grid_table(inputs.results)),
        "benefit.csv": _csv(BENEFIT_CSV_COLUMNS, ben),
        "predictors.csv": _csv(PREDICTOR_COLUMNS, pred),
    }
    paths = []
    for name in EXPORTS:
        atomic_write_bytes(out_dir / name, data[name])
        paths.append(out_dir / name)
    return paths


# The fourth derived file (D11): the results template's ◆ fields, which the verdicts compute
# internally or which follow from the printed tables. It is not in EXPORTS: figures.py asserts
# that its EXPORT_COLUMNS name exactly the three CSVs, and no figure reads this file.
DIAMOND = "diamond_fields.json"
# H1's falsifier "rho_dom <= 0" (pr:756-760). confirm._h1_verdict writes the literal 0.0 and has no
# constant to import; a test pins this copy to that function's behaviour.
_H1_FALSIFY_RHO = 0.0


def diamond_fields(v: Verdicts, inputs: Inputs) -> dict:
    """The results template's ◆ fields (§1.2), keyed by the template's names without the ◆.

    Export only: every value is read from the objects the scorecard already holds, and none feeds
    a verdict or a printed byte. Each rule is the template's §1.2 rule, through the same tie
    helpers and thresholds the verdict uses (RD-B9), applied to the full-precision values. An
    undefined (NaN) value meets no threshold, so it counts nowhere. Domain lists keep
    ``DOMAIN_ORDER``. ``deciding_controls`` is filed with H5's verdict, since the list means "the
    controls that falsify it" under a falsified H5 and "the controls not beaten" under a not
    supported one."""
    h1, h2, h3, h4, h5 = v.h1, v.h2, v.h3, v.h4, v.h5
    doms = DOMAIN_ORDER
    # H1 (confirm._h1_verdict): rho_dom >= H1_RHO_DOM, and rho_dom <= 0 (the prereg's falsifier).
    low = [d for d in doms if stats.at_most(h1.rho_dom[d], _H1_FALSIFY_RHO)]
    # H2: a scored domain's sign-resolvable cells (the "Signs and resolvability" table's rows
    # with Resolvable = yes), and whether the filed class is one and the same on all of them.
    resolvable = {
        d: [c for c in inputs.cells if c.domain == d and c.benefit.resolvable] for d in doms
    }
    as_filed = {
        d: d in h2.scored and len({confirm.predicted(c) for c in resolvable[d]}) == 1 for d in doms
    }
    # H3b (secondary.h3): "undefined" is neither a match nor a mismatch.
    mismatch = [d for d in doms if d not in h3.order_undefined and not h3.order_match[d]]
    # The review trigger's own strict ">" (gate_blocks.phase_block: `sd > SD_REVIEW_PTS`); imported
    # here because gate_blocks imports this module. NaN is never above.
    from jepa_mu.analysis.gate_blocks import SD_REVIEW_PTS

    n_sd_above = sum(
        c.benefit.s_p > SD_REVIEW_PTS or c.benefit.s_s > SD_REVIEW_PTS for c in inputs.cells
    )
    return {
        "h1.n_high": sum(stats.at_least(h1.rho_dom[d], H1_RHO_DOM) for d in doms),
        "h1.n_low": len(low),
        "h1.low_domains": low,
        "h2.n_scored": len(h2.scored),
        "h2.res": {d: len(resolvable[d]) for d in doms},
        "h2.fals_domains": [d for d in h2.scored if stats.at_most(h2.ci[d][0], H2_FALSIFY_LB)],
        "h2.below_domains": [d for d in h2.scored if stats.below(h2.ba[d], H2_BA)],
        "h2.as_filed": as_filed,
        "h3.n_match": sum(h3.order_match[d] for d in doms),
        "h3.n_mismatch": len(mismatch),
        "h4.not_holding": [d for d in doms if h4.l1[d] in ("indeterminate", "undefined")],
        "h4.med_failing": [d for d in doms if h4.mediation[d] in ("fails", "undefined")],
        "deciding_controls": {
            "h5": h5.verdict,
            "controls": list(robustness.deciding_controls(h5)),
        },
        "n_sd_above": int(n_sd_above),
    }


# --------------------------------------------------------------------------- CLI


def _taken(inputs: Inputs, results: Path) -> set[Path]:
    """The paths ``--out`` may not take: every input the scorecard read and every file it
    derives (the three exports and the ◆ fields)."""
    return {p.resolve() for p in (*inputs.sources, *(results / n for n in (*EXPORTS, DIAMOND)))}


def _refuse_out(out: Path, inputs: Inputs, results: Path) -> str | None:
    """Why ``--out`` may not be written, or None: it must be a ``.md`` file that is neither an
    input the scorecard read nor one of its exports."""
    if out.suffix != ".md":
        return f"--out {out} is not a .md file"
    if out.resolve() in _taken(inputs, results):
        return f"--out {out} is an input or an export of the scorecard"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -I -m jepa_mu.analysis.scorecard",
        description="The final scorecard (results/scorecard.md and the derived exports) or, with "
        "--interim, a read-only interim peek (results/interim/{phase}-{utc}.md).",
    )
    parser.add_argument("--interim", metavar="PHASE", choices=INTERIM_PHASES, default=None)
    parser.add_argument(
        "--root", type=Path, default=REPO_ROOT, help="holds results/, runs/, configs/"
    )
    parser.add_argument("--out", type=Path, default=None, help="the report's path")
    args = parser.parse_args(argv)
    if args.interim is not None and args.out is not None and args.out.name == SCORECARD:
        print(
            f"scorecard: --interim never writes {SCORECARD} (B G14: an interim peek is powerless)",
            file=sys.stderr,
        )
        return 2
    if args.out is not None and args.out.suffix != ".md":
        print(f"scorecard: --out {args.out} is not a .md file", file=sys.stderr)
        return 2
    root = args.root
    results = root / "results"
    inputs = load_inputs(
        results_csv=results / "results.csv",
        cells_csv=results / "cells.csv",
        runs_root=root / "runs",
        configs=root / "configs",
    )
    if args.out is not None and (why := _refuse_out(args.out, inputs, results)):
        print(f"scorecard: {why}", file=sys.stderr)
        return 2
    if args.interim is not None:
        out = args.out
        if out is None:
            utc = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            (results / INTERIM_DIR).mkdir(exist_ok=True)
            out = results / INTERIM_DIR / f"{args.interim}-{utc}.md"
        atomic_write_bytes(out, render(None, inputs, interim=args.interim).encode("utf-8"))
        print(out)
        return 0
    _require_complete_runs(inputs)
    verdicts = evaluate(inputs)
    report = render(verdicts, inputs, interim=None)
    fields = canonical_json(diamond_fields(verdicts, inputs)).encode("utf-8")  # before any write
    written = exports(inputs, results)
    diamond = results / DIAMOND  # final only: an interim peek is powerless (B G14)
    atomic_write_bytes(diamond, fields)
    out = args.out if args.out is not None else results / SCORECARD
    atomic_write_bytes(out, report.encode("utf-8"))
    for p in (*written, diamond, out):
        print(p)
    return 0


if __name__ == "__main__":
    # diamond_fields' lazy gate_blocks import re-imports this module by name; alias the running one
    sys.modules.setdefault("jepa_mu.analysis.scorecard", sys.modules[__name__])
    raise SystemExit(main())
