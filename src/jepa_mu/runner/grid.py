"""The grid generator: G3's choice becomes every P2-P7 config, queue and manifest (plan Task 23).

Gate 3 (``analysis.g3``) decides the grid's scale once, from P1's measurements: which candidate
fills each slot, the SC variant, the sweep grid, the L1 drop, the micro-batch of each (cell, arm)
and the tabular time-caps. This module turns that record (``g3.json``) into files, and decides
nothing: every value is G3's, a pinned constant, or a layer file's.

What it writes (Stage B of the freeze, prereg section 1; 05 section 2.4, D G-12, G-14, G-20):

* ``results/cells.csv``: the 26 cells (:func:`cells_rows`).
* ``configs/runs/p{2..6}-*.yaml``: the frozen layer of every grid run (:func:`grid_runs`).
* ``configs/queues/p{2..7}a.csv``: one queue per phase (:func:`queue_rows`).
* ``configs/runs/MANIFEST-p{2..6}.sha256``: the per-phase pins PF07 checks. P7 has none
  (R-T23f): it has no config, only its bench row, and an empty manifest fails ``sha256sum -c``.
* ``results/g3/amendment-1-draft/``: the amendment-1 draft and its draft manifest
  (:func:`draft_amendment`, R16), final bytes. The draft manifest pins ``results/g3/g3.json``
  too (R-T23h), so the record's exact figures stay frozen behind the text's 3-decimal display.
  It never writes ``prereg/``. The user approves the draft (the A07 ledger line), then the
  controller files it and tags ``prereg-v1.1``.

**cells.csv (RD-D5, R19, G-20).** One row per cell of the post-swap, pre-drop 26-row list, sorted
by ``cell_id`` in byte order. ``position`` is the row index, stated explicitly. An L1-dropped
slot keeps its three rows with ``in_grid=false``, so no later position moves. The anchors are the
rows with ``domain == "anchor"``, also ``in_grid=false`` (05 P6). ``in_grid`` is written as exactly
``true`` or ``false``, the spelling ``budget`` reads (``format_cell`` would write ``True``).
G3's per-cell figures follow, then every column of the frozen predictions that cells.csv does
not already have, copied as filed (05 section 2.4: the join is never made by hand).

**Configs.** Phases follow 05 section 5: P2 time series, P3 AudioMNIST, P4 SpeechCommands, P5
tabular, P6 the anchors. P7 trains nothing. With E the cell's epoch cap (the datasets layer's,
or G3's time-cap for a tabular slot), each in-grid cell gets the following, all frozen under
amendment 1 (D G-21) with the cell's micro-batch for that arm:

* P sweep points ``lrA``/``lrB`` (``lrC`` on the 3-point grid): ``max_epochs = ceil(E/4)``.
* P finals at seeds 0-2: ``max_epochs = E``. Seed 0 continues to the cap (``hfix``).
* S sweep points: ``max_epochs = 3E``.
* S finals at seeds 0-4: ``max_epochs = 3E``.
* Arm R at seeds 0-2: an eval-only child, 0 epochs (R2).

Each anchor (cifar100 b1 and b3) gets 3 seeds of kind ``anchor`` in P6, at lr 1e-3.

RD-C4 [frozen reading]: the values G3 already knows sit in the frozen layer, which is a sweep
point's ``lr`` (``SWEEP_LRS``) and the anchor's 1e-3. Only the mid-grid values are null there,
for the derived layer to supply: a final's ``lr`` and Arm S's ``compute_cap_gpu_s`` (R20).

**Queues (D G-12, 05 P2).** The phase order comes first. It has 05's six steps: the Arm P sweep
with its selection row, the P finals, the cap row, the Arm S sweep with its selection row, the
S finals, and Arm R. Within a step, rows go by cell position, then by point (``lrA < lrB < lrC``)
or seed. Dependencies are run ids (R11):

* a ``lrsel`` row depends on its points;
* the finals depend on their ``lrsel`` row;
* ``cap`` depends on the 3 P finals;
* the S points depend on ``cap``;
* Arm R depends on nothing.

The ``lrsel``, ``cap`` and ``p7-reeval`` rows run on the CPU and are never charged (X1, R10), so
their category is ``uncharged``. P7 is that one ``p7-reeval`` row (R4). ``max_resumes`` is 1 for
a bench row and 3 for a train row (06 section 8.1). The categories are ``budget.category_for``'s.

**Writing (C3, ruling 3, R-T23b).** :func:`write_grid` is all or nothing. It checks
``cells.csv``, types every config through ``from_dict`` against the bytes ``cells.csv`` holds
(so a swapped-in cell such as ``sc35b`` keys on its post-swap position), and plans all six
phases with ``genset.plan_set`` against the disk as it was before the call: every refusal,
``read_queue``'s of each queue included, comes before the first write. The grid's ids and
manifest prefixes are disjoint per phase, so no plan depends on another's writes. Only then does
it write ``cells.csv`` and apply the plans, p2 to p7. A crash part-way leaves a prefix that a
re-run completes byte for byte; a repeated call with the same record is a no-op.

**Re-emits under a later amendment (ruling 4).** Two amendments change configs that are already
committed, under the same run ids. Both go through ``genset.write_set``'s supersede, which needs
an amendment number above the original's and moves the old bytes to
``configs/runs/superseded/amendment-{N}/``. Each redrafts amendment N's prereg manifest
(``MANIFEST-v1.N.sha256.draft``): the per-phase manifest it changed is pinned by the filed
prereg manifest, so PF05 refuses every queue row until amendment N is filed and tagged
(``prereg-v1.N``). The draft lacks one pin, amendment N's own .md, which the executor adds
before filing (N2). Amendments are filed in order: N is refused while a lower amendment that
has records under ``superseded/`` is unfiled (N1). A supersede interrupted by a crash resumes
when the same call runs again.

One unfiled amendment N carries every ladder item one gate activates (ruling R-X12a; 05 makes
a ladder activation one numbered amendment), in any order: items 2 and 3 on one phase, items
1 and 3 on P6. N records each config and per-phase manifest once, at its first change to it
(``genset.recorded``), and a later change under N starts from the live bytes. Once N is filed,
the next change needs N + 1. A crash inside such a later change resumes too (ruling R-X12c):
the configs it wrote match neither their live pin nor N's record. :func:`_phase_set` accepts
a config off its pin only when undoing the rerun call's own edit gives the pinned bytes (ruling
R-X12e: item 3's ``horizon.hfix`` back to true, item 2's ``eval`` block dropped, RD-C5's
``trainer.micro_batch`` back to the record's value or a fallback above the call's), and the
rerun re-pins it. Any other drift is refused ("if a ladder call crashed, rerun it with its
amendment; otherwise restore it"):
a hand edit, even to another ladder field's target, and the edit of another call that crashed.
Only a byte-exact copy of this call's own edit is indistinguishable from its crash, and it is
what the call writes anyway.

* RD-C5 [frozen reading], :func:`micro_batch_override`: an OOM that recurs at the G3 micro-batch
  re-runs the *whole* (cell, arm) set, sweep included, at a lower micro-batch. It returns the
  set's runs that already have a run directory. Retiring them (A09: ``runs/{id}`` becomes
  ``runs/{id}.failed.{n}``) is the executor's job, and it must come first: a ``done`` row is
  never relaunched, so a finished run at the old micro-batch would otherwise sit beside re-runs
  at the new one, which RD-C5 forbids.
* C G-15, ladder item 3, :func:`drop_continuation`: the named phases' seed-0 P runs lose the
  continuation. A run that has already started keeps its config, because nothing changes
  mid-run.
* RD-C6 [frozen reading], ladder item 2, :func:`drop_attentive`: the named phases' Arm P
  seed-0 finals not yet started are re-emitted with ``eval.attentive: false`` (the resolver
  admits it from amendment 2 on), so they fit no attentive probe. A started run keeps its
  config.
* RD-C6, ladder item 1, :func:`drop_anchor_b3`: every ``cifar100__b3`` row leaves
  ``p6a.csv``. Its configs, the old queue and the old ``MANIFEST-p6`` are moved to the record
  (``genset.plan_set``'s ``remove``), never deleted, and the draft re-pins the new queue, which
  the filed prereg manifest pins as it was. Refused once any b3 run has started: RD-B10 reads a
  b3 anchor with no rows as dropped, and one with rows but no slopes as not evaluable.

Each ladder executor leaves its activation in the configs and the queues, which is where
``budget.phase_projection`` reads it (never a flag file), so a projection after it no longer
counts what it dropped.

Runner modules that a run child imports never import this one: it is a generator, run at G3 by
``tools/gen_configs.py``.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from jepa_mu.analysis.frozen import READINGS, load_predictions
from jepa_mu.analysis.g3 import G3_JSON, G3Cell, G3Result, g3_json_bytes, sc_record_lines
from jepa_mu.analysis.g3_cost import P_SEEDS, R_SEEDS, S_SEEDS
from jepa_mu.models.recipes import strict_yaml_load
from jepa_mu.runner import genset
from jepa_mu.runner.budget import (
    ANCHOR_LADDER_CELL,
    SC_DATASETS,
    SWEEP_SUFFIXES,
    UNCHARGED,
    category_for,
    started,
)
from jepa_mu.runner.p1 import MB_VALUES, UsageRefusal
from jepa_mu.runner.plan import GRID_ANCHORS, GRID_CELLS_PRE_G3, parse_run_id
from jepa_mu.runner.resolve import (
    ANCHOR_LR,
    ANCHOR_PHASE,
    CONFIGS,
    REPO_ROOT,
    SWEEP_LRS,
    RunConfig,
    dump_yaml,
    from_dict,
    repo_path,
    resolve_dict,
    to_dict,
)
from jepa_mu.train.stopping import p_sweep_epochs
from jepa_mu.utils.log import atomic_write_bytes, encode_csv_line, format_cell

GRID_PHASES = ("p2", "p3", "p4", "p5", "p6", "p7")
TRAIN_PHASES = GRID_PHASES[:-1]  # P7 trains nothing (R4)
AMENDMENT = 1  # the gate-3 grid freeze (D G-21)
S_CEILING = 3  # Arm S's ceiling: 3 x the P cap (C G-11; resolve's "S final" / "S sweep" rules)
TRAIN_MAX_RESUMES, BENCH_MAX_RESUMES = 3, 1  # 06 section 8.1 (I3)
REEVAL_ID = "p7-reeval"  # P7's one row: the CPU stage for every done run with missing rows (R4)

# G-20's columns, as G3 publishes them (analysis.g3.G3Cell), behind the identity columns.
CELL_COLUMNS = (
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
    "planned_sweep_point_h_P",
    "planned_sweep_point_h_S",
    "planned_eval_ckpt_h",
    "planned_att_h",
)
# Every prereg/predictions-v1.csv column that cells.csv does not already have, in the file's
# order: the mu and control columns, copied as filed (05 section 2.4). A test pins it to the
# file's header.
PREDICTION_COLUMNS = (
    "role",
    "unstable_count",
    "unstable_count_sd",
    "unstable_count_min",
    "unstable_count_max",
    "unstable_count_eps_lo",
    "unstable_count_eps_hi",
    "mu_max",
    "frac_unstable",
    "data_side_only",
    "pred_side_only",
    "pred_factor_scalar",
    "c1_log_size",
    "c2_spectral_slope",
    "c3_mst_id",
    "n_modes",
    "n_excluded",
    "decoupling_residual",
    "mu_subsample_sha256",
    "mask_moments_sha256",
    "frac_unstable_eq",
    "unstable_count_eq",
    "mu_max_eq",
    "pred_init_gain",
    "theta_star_domain",
    "h2_predicted_positive",
    "c3_mst_slope",
)
CELLS_COLUMNS = CELL_COLUMNS + PREDICTION_COLUMNS

DRAFT_DIR = Path("g3/amendment-1-draft")  # under the results directory (R16)
AMENDMENT_FILE = "amendment-1-g3-grid-freeze.md"
AMENDMENT_PATH = f"prereg/{AMENDMENT_FILE}"  # where the approved amendment is filed (D G-14)
DRAFT_MANIFEST = "MANIFEST-v1.1.sha256.draft"
PREREG = REPO_ROOT / "prereg"
MANIFEST_V1 = PREREG / "MANIFEST-v1.sha256"

_SPEC_RE = re.compile(r"([a-z0-9]+__b[123]):(jepa|sup):(\d+)")


# --------------------------------------------------------------------------- cells.csv


def _cells(g3: G3Result) -> list[G3Cell]:
    """``g3.cells`` in byte order of ``cell_id``, checked against the rest of the record: 26
    distinct cells (R19), exactly the pre-G3 list with ``g3.swaps`` applied, and out of the grid
    exactly the two anchors (05 P6) and the dropped slot's three cells."""
    cells = sorted(g3.cells, key=lambda c: c.cell_id.encode())
    ids = [c.cell_id for c in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"g3.cells lists a cell twice: {sorted({i for i in ids if ids.count(i) > 1})}"
        )
    if len(cells) != len(GRID_CELLS_PRE_G3):
        raise ValueError(
            f"g3.cells has {len(cells)} cells, want {len(GRID_CELLS_PRE_G3)}: the post-swap, "
            "pre-drop list (R19)"
        )
    want = set()
    for cell_id in GRID_CELLS_PRE_G3:
        dataset, backbone = cell_id.split("__")
        want.add(f"{g3.swaps.get(dataset, dataset)}__{backbone}")
    if set(ids) != want:
        raise ValueError(
            f"g3.cells is not the pre-G3 list under swaps {dict(g3.swaps)}: extra "
            f"{sorted(set(ids) - want)}, missing {sorted(want - set(ids))}"
        )
    dropped = {f"{g3.dropped}__b{k}" for k in (1, 2, 3)} if g3.dropped else set()
    if not dropped <= set(ids) or dropped & set(GRID_ANCHORS):
        raise ValueError(f"g3.dropped {g3.dropped!r} is not a grid slot of g3.cells")
    out = {c.cell_id for c in cells if not c.in_grid}
    if out != set(GRID_ANCHORS) | dropped:
        raise ValueError(
            f"g3.cells has {sorted(out)} out of the grid, want the anchors {list(GRID_ANCHORS)} "
            f"and the dropped slot's cells {sorted(dropped)}"
        )
    return cells


def cells_rows(g3: G3Result) -> list[dict[str, str]]:
    """``results/cells.csv``'s rows (module docstring), ``CELLS_COLUMNS`` keys, text values.

    RD-D5 [frozen reading] (X3; D G-5 over C G-1): ``position`` is the 0-based row index over the
    26 cells after G3's swaps and before any drop, sorted by ``cell_id`` in byte order
    (pr:2071-2074). A swapped-in dataset re-sorts with the rest (adult -> higgs puts
    ``higgs__b1`` at 14); it never inherits the replaced slot's position. ``plan.seed_cell_int``
    reads it back through ``read_cell_positions``."""
    filed = {r["cell_id"]: r for r in load_predictions()}
    rows = []
    for position, cell in enumerate(_cells(g3)):
        pred = filed.get(cell.cell_id)
        if pred is None:
            raise ValueError(f"{cell.cell_id}: no filed prediction in predictions-v1.csv")
        row = {
            "position": str(position),
            "cell_id": cell.cell_id,
            "domain": pred["domain"],
            "dataset": pred["dataset"],
            "backbone": pred["backbone"],
            "in_grid": "true" if cell.in_grid else "false",  # ruling 1: never format_cell's
        }
        for name in CELL_COLUMNS[6:10]:
            row[name] = format_cell(int(getattr(cell, name)))
        for name in CELL_COLUMNS[10:]:
            row[name] = format_cell(float(getattr(cell, name)))  # repr: exact round trip
        row.update({name: pred[name] for name in PREDICTION_COLUMNS})
        rows.append(row)
    return rows


def cells_csv_bytes(g3: G3Result) -> bytes:
    """``results/cells.csv`` exactly as :func:`write_grid` writes it."""
    return encode_csv_line(CELLS_COLUMNS) + b"".join(
        encode_csv_line([row[c] for c in CELLS_COLUMNS]) for row in cells_rows(g3)
    )


# --------------------------------------------------------------------------- configs


def cell_phase(domain: str, dataset: str) -> str:
    """The grid phase a cell trains in (05 section 5): P2 TS, P3 AudioMNIST, P4 SC, P5 tabular,
    P6 the anchors."""
    if domain == "audio":
        if dataset == "audiomnist":
            return "p3"
        if dataset in SC_DATASETS:
            return "p4"
    phase = {"ts": "p2", "tab": "p5", "anchor": "p6"}.get(domain)
    if phase is None:
        raise ValueError(f"no grid phase for dataset {dataset!r} of domain {domain!r}")
    return phase


def _layer(layers_root: Path, dataset: str) -> dict:
    return strict_yaml_load(repo_path(layers_root) / "datasets" / f"{dataset}.yaml")["dataset"]


def _epoch_cap(cell: G3Cell, layer: Mapping, g3: G3Result) -> int:
    """E: the datasets layer's ``epoch_cap``, or G3's time-cap for a tabular slot (null in the
    layer). G3 read the same layer (R22), so its record must agree."""
    dataset = cell.cell_id.split("__")[0]
    if layer["epoch_cap"] is None:
        cap = g3.caps.get(dataset)
        if cap is None or cap != cell.epoch_cap:
            raise ValueError(
                f"{cell.cell_id}: tabular time-cap {cap!r} in g3.caps, {cell.epoch_cap} in its cell"
            )
        return cap
    if layer["epoch_cap"] != cell.epoch_cap:
        raise ValueError(
            f"{cell.cell_id}: the datasets layer says epoch_cap {layer['epoch_cap']}, the G3 "
            f"record {cell.epoch_cap}: G3 and the generator must read the same layer (R22)"
        )
    return cell.epoch_cap


def _horizon(schedule: int, max_epochs: int, plateau: bool, hfix: bool) -> dict:
    return {
        "schedule_epochs": schedule,
        "max_epochs": max_epochs,
        "max_steps": None,
        "plateau_stop": plateau,
        "hfix": hfix,
    }


def _cell_runs(phase: str, cell: G3Cell, e: int, suffixes: Sequence[str]) -> list[tuple]:
    """``(arm, seed, suffix, kind, lr, horizon, micro_batch)`` per run of one cell (module
    docstring, "Configs"); ``micro_batch`` None keeps base.yaml's (Arm R trains nothing)."""
    mb_p, mb_s = cell.micro_batch_P, cell.micro_batch_S
    if phase == "p6":
        return [
            ("jepa", s, None, "anchor", ANCHOR_LR, _horizon(e, e, True, s == 0), mb_p)
            for s in P_SEEDS
        ]
    s_max = S_CEILING * e
    # RD-C4 [frozen reading]: a sweep point's lr is its G3-known grid value, in the frozen
    # layer; a final's lr (and Arm S's cap_S) are null here, for the derived layer (R20).
    return [
        *(
            (
                "jepa",
                0,
                x,
                "sweep",
                SWEEP_LRS[x],
                _horizon(e, p_sweep_epochs(e), False, False),
                mb_p,
            )
            for x in suffixes
        ),
        *(("jepa", s, None, "final", None, _horizon(e, e, True, s == 0), mb_p) for s in P_SEEDS),
        *(
            ("sup", 0, x, "sweep", SWEEP_LRS[x], _horizon(e, s_max, False, False), mb_s)
            for x in suffixes
        ),
        *(("sup", s, None, "final", None, _horizon(e, s_max, True, False), mb_s) for s in S_SEEDS),
        *(("rand", s, None, "rand", None, _horizon(e, 0, False, False), None) for s in R_SEEDS),
    ]


def grid_runs(g3: G3Result, *, layers_root: Path = CONFIGS) -> dict[str, dict[str, dict]]:
    """``{phase: {run_id: config}}`` for p2-p6 (module docstring, "Configs"), every config
    ``resolve.to_dict`` output, typed by ``from_dict`` against a scratch copy of the cells.csv
    this record gives (so a swapped-in cell's position is its own). ``layers_root`` holds
    ``base.yaml`` and the datasets, backbones and arms layers (R22: the rehearsal's scratch
    datasets layer). Every run is frozen under amendment 1."""
    if g3.sweep_points not in (2, 3):
        raise ValueError(f"g3.sweep_points {g3.sweep_points!r}: want 2 or 3 (pr:2036)")
    suffixes = SWEEP_SUFFIXES[: g3.sweep_points]  # C G-9: the 2-point grid is lrA and lrB
    out: dict[str, dict[str, dict]] = {phase: {} for phase in TRAIN_PHASES}
    with tempfile.TemporaryDirectory(prefix="grid-cells-") as tmp:
        cells_csv = Path(tmp) / "cells.csv"
        cells_csv.write_bytes(cells_csv_bytes(g3))
        for position, cell in enumerate(_cells(g3)):
            if not (cell.in_grid or cell.cell_id in GRID_ANCHORS):
                continue  # an L1-dropped slot: its rows stay in cells.csv, it has no runs
            dataset, backbone = cell.cell_id.split("__")
            layer = _layer(layers_root, dataset)
            e = _epoch_cap(cell, layer, g3)
            phase = cell_phase(layer["domain"], dataset)
            for arm, seed, suffix, kind, lr, horizon, mb in _cell_runs(phase, cell, e, suffixes):
                run_id = f"{phase}-{dataset}-{backbone}-{arm}-s{seed}" + (
                    f"-{suffix}" if suffix else ""
                )
                fields = {
                    "run": {
                        "run_id": run_id,
                        "phase": phase,
                        "kind": kind,
                        "dataset": dataset,
                        "pool_slug": dataset,
                        "mu_cell": cell.cell_id,
                        "backbone": backbone,
                        "arm": arm,
                        "seed": seed,
                        "suffix": suffix,
                        "cell_int": position,  # RD-D5: the cells.csv row index
                        "pred_init_gain": 1.0,
                        "amendment": AMENDMENT,
                    },
                    "lr": lr,
                    "compute_cap_gpu_s": None,
                    "horizon": horizon,
                }
                if mb is not None:
                    fields["trainer"] = {"micro_batch": mb}
                cfg = from_dict(resolve_dict(fields, layers_root), cells_csv=cells_csv)
                out[phase][run_id] = to_dict(cfg)
    return out


# --------------------------------------------------------------------------- queues

# The queue's steps (05 P2): P sweep, P lrsel, P finals, cap, S sweep, S lrsel, S finals, rand.
_P_SWEEP, _P_LRSEL, _P_FINAL, _CAP, _S_SWEEP, _S_LRSEL, _S_FINAL, _RAND = range(8)


def _row(run_id: str, kind: str, deps: Sequence[str], category: str) -> dict[str, str]:
    resumes = TRAIN_MAX_RESUMES if kind == "train" else BENCH_MAX_RESUMES
    return {
        "run_id": run_id,
        "kind": kind,
        "depends_on": ";".join(deps),
        "max_resumes": str(resumes),
        "budget_category": category,
    }


def queue_rows(phase: str, runs: Mapping[str, dict]) -> list[dict[str, str]]:
    """``phase``'s queue rows (``genset.ROW_FIELDS``, no ``order``) for ``runs``, its
    ``{run_id: config}`` from :func:`grid_runs` (module docstring, "Queues"). The cell
    position is each config's ``run.cell_int`` (RD-D5). P7, with no runs, is ``p7-reeval``.
    Raises ``ValueError`` on a run of another phase or a cell whose run set is incomplete."""
    if phase not in GRID_PHASES:
        raise ValueError(f"phase {phase!r}: want one of {GRID_PHASES}")
    if phase == "p7":
        if runs:
            raise ValueError(f"p7 trains nothing; got {sorted(runs)[:3]}...")
        return [_row(REEVAL_ID, "bench", (), UNCHARGED)]
    cells: dict[str, dict] = {}
    for run_id, cfg in runs.items():
        rid = parse_run_id(run_id)
        run, kind = cfg["run"], cfg["run"]["kind"]
        if rid.phase != phase or run["run_id"] != run_id:
            raise ValueError(f"{phase}: config {run_id!r} is not a {phase} run of that id")
        if (kind == "anchor") != (phase == "p6"):
            raise ValueError(f"{run_id}: kind {kind!r} in {phase} (P6 is the anchors only)")
        c = cells.setdefault(
            rid.cell_id,
            {"position": run["cell_int"], "domain": cfg["dataset"]["domain"], "steps": {}},
        )
        if kind == "sweep":
            step, sub = (
                (_P_SWEEP if rid.arm == "jepa" else _S_SWEEP),
                SWEEP_SUFFIXES.index(rid.suffix),
            )
        elif kind == "rand":
            step, sub = _RAND, rid.seed
        else:
            step, sub = (_P_FINAL if rid.arm == "jepa" else _S_FINAL), rid.seed
        category = category_for(kind, rid.arm, c["domain"], rid.dataset)
        c["steps"].setdefault(step, []).append((sub, run_id, category))
    entries = []
    for cell_id, c in cells.items():
        dataset, backbone = cell_id.split("__")
        got = {s: [rid for _, rid, _ in sorted(v)] for s, v in c["steps"].items()}
        want = {_P_FINAL} if phase == "p6" else {_P_SWEEP, _P_FINAL, _S_SWEEP, _S_FINAL, _RAND}
        if set(got) != want:
            raise ValueError(f"{phase} {cell_id}: an incomplete run set ({sorted(got)})")
        bench = {}
        if phase != "p6":
            p_sel, s_sel = (f"{phase}-lrsel-{dataset}-{backbone}-{arm}" for arm in ("jepa", "sup"))
            cap = f"{phase}-cap-{dataset}-{backbone}"
            bench = {
                _P_LRSEL: (p_sel, got[_P_SWEEP]),
                _CAP: (cap, got[_P_FINAL]),
                _S_LRSEL: (s_sel, got[_S_SWEEP]),
            }
        train_deps = {
            _P_SWEEP: (),
            _P_FINAL: (bench[_P_LRSEL][0],) if bench else (),
            _S_SWEEP: (bench[_CAP][0],) if bench else (),
            _S_FINAL: (bench[_S_LRSEL][0],) if bench else (),
            _RAND: (),
        }
        for step, items in c["steps"].items():
            for sub, run_id, category in items:
                row = _row(run_id, "train", train_deps[step], category)
                entries.append((step, c["position"], sub, row))
        for step, (bench_id, deps) in bench.items():
            entries.append((step, c["position"], 0, _row(bench_id, "bench", deps, UNCHARGED)))
    entries.sort(key=lambda e: e[:3])
    return [row for *_, row in entries]


# --------------------------------------------------------------------------- writing


def _manifest_name(phase: str) -> str:
    return f"MANIFEST-{phase}.sha256"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_grid(
    g3: G3Result,
    *,
    out_root: Path,
    layers_root: Path = CONFIGS,
    results_root: Path = REPO_ROOT / "results",
) -> list[Path]:
    """Write G3's grid, all or nothing (module docstring, "Writing"); return the files written
    now, cells.csv first. ``out_root`` is the configs directory written to (``runs/``,
    ``queues/``), ``layers_root`` the one the layers are read from, ``results_root`` where
    ``cells.csv`` goes. Every refusal comes before the first write: ``FileExistsError`` for a
    file that exists with other bytes, ``ValueError`` for anything ``genset.plan_set`` refuses
    (a queue ``read_queue`` would refuse included)."""
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    cells_csv, cells_bytes = results_root / "cells.csv", cells_csv_bytes(g3)
    if cells_csv.exists() and cells_csv.read_bytes() != cells_bytes:
        raise FileExistsError(
            f"{cells_csv} exists with other bytes: the grid is frozen once, at G3 (refusing)"
        )
    runs = grid_runs(g3, layers_root=layers_root)
    with tempfile.TemporaryDirectory(prefix="grid-c3-") as tmp:
        typing_csv = Path(tmp) / "cells.csv"  # the bytes cells.csv holds once written (C3)
        typing_csv.write_bytes(cells_bytes)
        for phase_runs in runs.values():
            for run_id, cfg in phase_runs.items():
                if to_dict(from_dict(cfg, cells_csv=typing_csv)) != cfg:
                    raise ValueError(f"{run_id}: does not round-trip through from_dict")
    plans = [  # R-T23b: every phase planned against the disk as it was before the call
        genset.plan_set(
            f"{phase}a",
            runs.get(phase, {}),
            queue_rows(phase, runs.get(phase, {})),
            out_root=out_root,
            manifest=_manifest_name(phase),
        )
        for phase in GRID_PHASES
    ]
    written: list[Path] = []
    if not cells_csv.exists():
        cells_csv.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(cells_csv, cells_bytes)
        written.append(cells_csv)
    for plan in plans:  # p2 to p7: a crash leaves a prefix that a re-run completes
        written += genset.apply_set(plan)
    return written


# --------------------------------------------------------------------------- re-emits (ruling 4)


@dataclass(frozen=True)
class Reemit:
    """What a re-emit under amendment ``amendment`` did.

    ``written``: the files written now (``genset.apply_set``'s). ``started``: for
    :func:`micro_batch_override`, the re-emitted set's runs that have a run directory, which the
    executor must retire before the set re-runs (A09); for :func:`drop_continuation` and
    :func:`drop_attentive`, the runs that kept their config because they had started (never any
    for :func:`drop_anchor_b3`, which refuses then). ``draft``: amendment N's draft prereg
    manifest. ``removed``: the runs :func:`drop_anchor_b3` took out of the queue."""

    amendment: int
    written: tuple[Path, ...]
    started: tuple[str, ...]
    draft: Path
    removed: tuple[str, ...] = ()

    @property
    def pf05(self) -> str:
        n = self.amendment
        return (
            f"PF05 refuses every queue row until amendment {n} is filed and tagged (prereg-v1.{n})"
        )

    @property
    def filing(self) -> str:
        """The executor's step before filing (N2): the draft holds every pin but amendment N's
        own text, which the tool never writes."""
        n = self.amendment
        return (
            f"before filing, the executor adds the sha256 line of amendment {n}'s .md "
            f"(prereg/amendment-{n}-*.md) to {self.draft}, after the last re-emit of amendment {n} "
            f"(each one rewrites the draft), and files the result as prereg/MANIFEST-v1.{n}.sha256"
        )


_FILED_RE = re.compile(r"MANIFEST-v1((?:\.\d+)*)\.sha256")


def _filed(prereg_root: Path) -> list[tuple[tuple[int, ...], Path]]:
    """The filed prereg manifests, oldest first: ``MANIFEST-v1`` is (), ``-v1.0.1`` (0, 1),
    ``-v1.1`` (1,). The first number of the suffix is the amendment's (prereg:364-381)."""
    out = []
    for path in repo_path(prereg_root).glob("MANIFEST-v1*.sha256"):
        if m := _FILED_RE.fullmatch(path.name):
            out.append((tuple(int(x) for x in m.group(1).split(".")[1:]), path))
    return sorted(out)


def _check_unfiled(amendment: object, *, out_root: Path, prereg_root: Path) -> int:
    """A re-emit's amendment number: at least 2, above every amendment already filed, and next
    in filing order (N1): no lower amendment M that has records under
    ``out_root/runs/superseded/`` may still be unfiled (no ``prereg_root/MANIFEST-v1.M.sha256``).
    N's draft builds on the newest filed manifest, so it would leave M's pins out, and M's own
    draft would go stale under N's writes."""
    if type(amendment) is not int or amendment < 2:
        raise UsageRefusal(f"amendment {amendment!r}: want a number >= 2 (amendment 1 is G3's)")
    if filed := [p.name for v, p in _filed(prereg_root) if v and v[0] >= amendment]:
        raise UsageRefusal(
            f"amendment {amendment} is not above the amendments already filed ({filed}): a new "
            "change needs a new number"
        )
    prereg = repo_path(prereg_root)
    if unfiled := [
        m
        for m in genset.record_dirs(out_root)
        if m < amendment and not (prereg / f"MANIFEST-v1.{m}.sha256").is_file()
    ]:
        raise UsageRefusal(
            f"amendment {amendment}: amendment(s) {unfiled} have records under "
            f"{repo_path(out_root) / 'runs' / genset.SUPERSEDED} but are not filed "
            f"({', '.join(f'MANIFEST-v1.{m}.sha256' for m in unfiled)} is not in {prereg}): "
            "file and tag them first, in order"
        )
    return amendment


def _manifest_bytes(base: Mapping[str, str], new: Mapping[str, str], *, replace: bool) -> bytes:
    """A prereg manifest: ``base`` with ``new``'s lines, sorted by path, ``sha256sum`` format.
    Without ``replace`` a path of ``new`` that ``base`` already pins is refused."""
    if not replace and (clash := sorted(set(new) & set(base))):
        raise ValueError(f"{clash} are already pinned by the base manifest")
    entries = {**base, **new}
    return "".join(f"{entries[r]}  {r}\n" for r in sorted(entries)).encode("utf-8")


def draft_manifest(
    amendment: int,
    *,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
    prereg_root: Path = PREREG,
) -> Path:
    """Write amendment N's draft prereg manifest; return its path,
    ``results_root/amendment-{N}-draft/MANIFEST-v1.{N}.sha256.draft`` (R-T23d).

    It is the newest filed prereg manifest with the current pin of every per-phase grid manifest
    (``configs/runs/MANIFEST-p{2..6}.sha256``), of every record amendment N keeps
    (``configs/runs/superseded/amendment-{N}/``) and of every queue whose old bytes are among
    them (``configs/queues/{name}.csv``: ladder item 1 rewrote it, RD-C6), paths relative to the
    directory that holds ``out_root``. Amendment N is not filed yet, and may still grow (a ladder
    drop over two phases is two re-emits), so the draft is rewritten from the files each time.
    The executor files it, with amendment N's own text pinned in it, as
    ``prereg/MANIFEST-v1.{N}.sha256``."""
    _check_unfiled(amendment, out_root=out_root, prereg_root=prereg_root)
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    base = out_root.parent
    filed = _filed(prereg_root)
    if not filed:
        raise ValueError(f"{prereg_root}: no filed prereg manifest to build on")
    new = {}
    for phase in TRAIN_PHASES:
        if (path := out_root / "runs" / _manifest_name(phase)).is_file():
            new[path.relative_to(base).as_posix()] = _sha(path)
    records = out_root / "runs" / genset.SUPERSEDED / f"amendment-{amendment}"
    for path in sorted(records.iterdir()) if records.is_dir() else []:
        new[path.relative_to(base).as_posix()] = _sha(path)
        if path.suffix == ".csv":  # RD-C6: a queue amendment N rewrote, pinned as it is now
            live = out_root / "queues" / path.name
            new[live.relative_to(base).as_posix()] = _sha(live)
    data = _manifest_bytes(genset.read_manifest(filed[-1][1]), new, replace=True)
    path = results_root / f"amendment-{amendment}-draft" / f"MANIFEST-v1.{amendment}.sha256.draft"
    if not path.exists() or path.read_bytes() != data:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(path, data)
    return path


# Ruling R-X12e: one ladder call's own edit, undone. From a live config (as parsed) and amendment
# N's record of it, the configs that call's edit could have turned into it, ``run.amendment``
# aside; none when the live config does not hold that call's edit, or holds it on a run the call
# never edits.
Undo = Callable[[Mapping, Mapping], list[dict]]


def _undoes_to_pin(doc: Mapping, record: Path, pin: str | None, undo: Undo) -> bool:
    """Ruling R-X12e: undoing this call's own edit of ``doc`` gives the bytes ``pin`` pins, as
    :func:`dump_yaml` (the one emitter) writes them. The call also set ``run.amendment: N``, so
    the pinned bytes state N already (a later change of N to the config) or the amendment of
    N's record (N's first change, whose record holds the pinned bytes)."""
    old = strict_yaml_load(record)
    for before in undo(doc, old):
        for frozen in (doc["run"]["amendment"], old["run"]["amendment"]):
            text = dump_yaml({**before, "run": {**before["run"], "amendment": frozen}})
            if hashlib.sha256(text.encode()).hexdigest() == pin:
                return True
    return False


def _phase_set(
    phase: str, out_root: Path, cells_csv: Path, amendment: int, *, undo: Undo | None
) -> tuple[dict[str, dict], list[dict[str, str]]]:
    """A written phase's configs (typed, canonical) and queue rows (no ``order``). Every config
    must match its pin: a re-emit starts from the committed bytes, never from an edit. The
    exception is the calling ladder executor's own interrupted supersede under amendment
    ``amendment`` (a crash after a config write, before the manifest was rewritten), which the
    rerun of that call resumes and re-pins (ruling R-X12e). Such a config states N, N's record
    of it is under ``superseded/amendment-{N}/``, and ``undo`` (this call's edit, undone; None
    for a call that edits no config) gives its pinned bytes (:func:`_undoes_to_pin`): N's
    record itself at N's first change to it, N's earlier change at a later one (R-X12a).

    Anything else is refused: a hand edit (unless it is byte for byte this call's own edit of a
    run it edits, which is what the call writes anyway) and the edit of another ladder call
    that crashed, which only that call's rerun may resume."""
    queue = out_root / "queues" / f"{phase}a.csv"
    if not queue.exists():
        raise UsageRefusal(f"{queue} does not exist: generate the grid first (--phase grid)")
    rows = [{k: r[k] for k in genset.ROW_FIELDS} for r in genset.read_queue_rows(queue)]
    pins = genset.read_manifest(out_root / "runs" / _manifest_name(phase))
    records = out_root / "runs" / genset.SUPERSEDED / f"amendment-{amendment}"
    configs = {}
    for r in rows:
        if r["kind"] != "train":
            continue
        path = out_root / "runs" / f"{r['run_id']}.yaml"
        pin = pins.get(path.relative_to(out_root.parent).as_posix())
        doc = strict_yaml_load(path)
        if pin != _sha(path):
            record = records / path.name
            if not (
                undo is not None
                and record.is_file()
                and doc["run"].get("amendment") == amendment
                and _undoes_to_pin(doc, record, pin, undo)
            ):
                raise ValueError(
                    f"{path} is not pinned as it is in {_manifest_name(phase)}, and undoing this "
                    f"call's edit under amendment {amendment} does not give its pinned bytes "
                    "(R-X12e): if a ladder call crashed, rerun it with its amendment; otherwise "
                    "restore it"
                )
        configs[r["run_id"]] = to_dict(from_dict(doc, cells_csv=cells_csv))
    return configs, rows


def _plan_reemit(
    phase: str,
    configs: Mapping[str, dict],
    rows: list[dict[str, str]],
    changed: Mapping[str, dict],
    *,
    amendment: int,
    out_root: Path,
    cells_csv: Path,
) -> genset.SetPlan:
    new = dict(configs)
    for run_id, cfg in changed.items():
        new[run_id] = to_dict(from_dict(cfg, cells_csv=cells_csv))  # the resolver's last word
    return genset.plan_set(
        f"{phase}a",
        new,
        rows,
        out_root=out_root,
        manifest=_manifest_name(phase),
        supersede=set(changed),
        amendment=amendment,
    )


def _check_amendment(
    amendment: int, configs: Mapping[str, dict], ids: Sequence[str], *, out_root: Path, phase: str
) -> None:
    """Amendment N must be above the amendment each of ``ids`` was frozen under, or be the
    unfiled amendment that already changed it (R-X12a: ``genset.recorded``; one amendment
    carries every ladder item a gate activates)."""
    manifest = _manifest_name(phase)

    def ok(i: str) -> bool:
        frozen = configs[i]["run"]["amendment"]
        return frozen < amendment or (
            frozen == amendment and genset.recorded(out_root, amendment, manifest, i)
        )

    if low := [i for i in ids if not ok(i)]:
        frozen = sorted({configs[i]["run"]["amendment"] for i in low})
        raise UsageRefusal(
            f"amendment {amendment} must be above the amendment(s) {frozen} that froze {low[:3]}"
        )


def micro_batch_override(
    spec: str,
    *,
    amendment: int,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
    runs_root: Path = REPO_ROOT / "runs",
    prereg_root: Path = PREREG,
) -> Reemit:
    """RD-C5 [frozen reading]: ``CELL:ARM:N`` (e.g. ``forda__b1:sup:128``) re-emits the WHOLE
    (cell, arm) set, its sweep points and every final (an anchor's three runs), at micro-batch
    N, under amendment ``amendment``. An OOM that recurs at the G3 micro-batch is answered for
    every seed at once, never for the failing seed only: seeds at different micro-batches are
    not one protocol (pr:1968). N is a fallback below the current micro-batch (``MB_VALUES``);
    the amendment must exceed each config's and every filed one. A repeat is a no-op, and a
    repeat after a crash finishes the supersede.

    ``Reemit.started`` lists the set's runs that already have a run directory under
    ``runs_root``. Retiring them is the executor's job, before the set re-runs (A09:
    ``runs/{id}`` becomes ``runs/{id}.failed.{n}``): a ``done`` row is never relaunched, so a
    finished run at the old micro-batch would sit beside re-runs at N, the mix RD-C5 forbids.
    Argument errors raise ``UsageRefusal``."""
    m = _SPEC_RE.fullmatch(spec)
    if m is None:
        raise UsageRefusal(
            f"--micro-batch-override {spec!r}: want CELL:ARM:N, e.g. forda__b1:sup:128"
        )
    cell_id, arm, n = m.group(1), m.group(2), int(m.group(3))
    if n not in MB_VALUES:
        raise UsageRefusal(f"{spec}: micro-batch {n}, want a lower fallback, one of {MB_VALUES}")
    _check_unfiled(amendment, out_root=out_root, prereg_root=prereg_root)
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    cells_csv = results_root / "cells.csv"

    def undo(doc: Mapping, old: Mapping) -> list[dict]:  # R-X12e: this call's edit, undone
        run, trainer = parse_run_id(old["run"]["run_id"]), doc.get("trainer")
        if (run.cell_id, run.arm) != (cell_id, arm) or not isinstance(trainer, Mapping):
            return []  # not a run of the set
        if type(trainer.get("micro_batch")) is not int or trainer["micro_batch"] != n:
            return []  # not at this call's micro-batch
        # back to the record's micro-batch (N's first change) or a fallback above N (a later one)
        froms = {old["trainer"]["micro_batch"], *(m for m in MB_VALUES if m > n)}
        return [{**doc, "trainer": {**trainer, "micro_batch": m}} for m in sorted(froms)]

    for phase in TRAIN_PHASES:
        if not (out_root / "queues" / f"{phase}a.csv").exists():
            continue
        configs, rows = _phase_set(phase, out_root, cells_csv, amendment, undo=undo)
        ids = [
            i for i in configs if parse_run_id(i).cell_id == cell_id and parse_run_id(i).arm == arm
        ]
        if ids:
            break
    else:
        raise UsageRefusal(f"{spec}: no ({cell_id}, {arm}) runs in any grid queue under {out_root}")
    target = {}
    for i in ids:
        cfg = to_dict(from_dict(configs[i], cells_csv=cells_csv))
        cfg["trainer"]["micro_batch"], cfg["run"]["amendment"] = n, amendment
        target[i] = cfg
    pending = [i for i in ids if configs[i] != target[i]]  # not yet at (N, this amendment)
    current = sorted({configs[i]["trainer"]["micro_batch"] for i in pending})
    if any(not n < mb for mb in current):
        raise UsageRefusal(f"{spec}: {n} is not lower than the set's micro-batch {current}")
    _check_amendment(amendment, configs, pending, out_root=out_root, phase=phase)
    plan = _plan_reemit(
        phase, configs, rows, target, amendment=amendment, out_root=out_root, cells_csv=cells_csv
    )
    written = genset.apply_set(plan)
    with_dirs = tuple(i for i in ids if (repo_path(runs_root) / i).exists())
    draft = draft_manifest(
        amendment, out_root=out_root, results_root=results_root, prereg_root=prereg_root
    )
    return Reemit(amendment, tuple(written), with_dirs, draft)


def _reemit_seed0(
    phases: Sequence[str],
    pick: Callable[[RunConfig], bool],
    edit: Callable[[dict], None],
    undo: Undo,
    *,
    amendment: int,
    out_root: Path,
    results_root: Path,
    runs_root: Path,
    prereg_root: Path,
) -> Reemit:
    """Ladder items 2 and 3, one re-emit: in each of ``phases`` (p2-p6), every config ``pick``
    selects (typed) that has not :func:`budget.started` under ``runs_root`` is re-emitted with
    ``edit`` applied to its canonical dict and ``run.amendment: N``. A started run keeps its
    config (nothing changes mid-run; they are ``Reemit.started``), and so does every other run.
    A config the same unfiled amendment already changed may change again (R-X12a). Every phase
    is planned before the first write. ``undo`` is ``edit`` undone, for the rerun after a crash
    (R-X12e). It counts only on a run that ``pick`` selects as N's record holds it (the bytes
    before N, a valid config; ``pick`` reads only the run and the field its own item changes),
    so a hand edit of a run this call never edits is no resume."""
    if not phases or set(phases) - set(TRAIN_PHASES):
        raise UsageRefusal(f"phases {list(phases)}: want grid phases from {TRAIN_PHASES}")
    _check_unfiled(amendment, out_root=out_root, prereg_root=prereg_root)
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    runs_root, cells_csv = repo_path(runs_root), results_root / "cells.csv"

    def undo_picked(doc: Mapping, old: Mapping) -> list[dict]:
        return undo(doc, old) if pick(from_dict(old, cells_csv=cells_csv)) else []

    plans, kept = [], []
    for phase in dict.fromkeys(phases):
        configs, rows = _phase_set(phase, out_root, cells_csv, amendment, undo=undo_picked)
        picked = [i for i, doc in configs.items() if pick(from_dict(doc, cells_csv=cells_csv))]
        kept += [i for i in picked if started(runs_root, i)]
        ids = [i for i in picked if not started(runs_root, i)]
        _check_amendment(amendment, configs, ids, out_root=out_root, phase=phase)
        changed = {}
        for i in ids:
            cfg = to_dict(from_dict(configs[i], cells_csv=cells_csv))
            edit(cfg)
            cfg["run"]["amendment"] = amendment
            changed[i] = cfg
        plans.append(
            _plan_reemit(
                phase,
                configs,
                rows,
                changed,
                amendment=amendment,
                out_root=out_root,
                cells_csv=cells_csv,
            )
        )
    written = [path for plan in plans for path in genset.apply_set(plan)]
    draft = draft_manifest(
        amendment, out_root=out_root, results_root=results_root, prereg_root=prereg_root
    )
    return Reemit(amendment, tuple(written), tuple(kept), draft)


def _continues(cfg: RunConfig) -> bool:
    return cfg.horizon.hfix  # a P seed-0 final or an anchor seed 0


def _no_continuation(cfg: dict) -> None:
    cfg["horizon"]["hfix"] = False


def _continues_again(doc: Mapping, old: Mapping) -> list[dict]:
    """Item 3's edit undone (R-X12e): ``hfix`` back to true."""
    horizon = doc.get("horizon")
    if not isinstance(horizon, Mapping) or horizon.get("hfix") is not False:
        return []
    return [{**doc, "horizon": {**horizon, "hfix": True}}]


def drop_continuation(
    phases: Sequence[str],
    *,
    amendment: int,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
    runs_root: Path = REPO_ROOT / "runs",
    prereg_root: Path = PREREG,
) -> Reemit:
    """Ladder item 3 (C G-15; 05 section 5.6): in each of ``phases`` (p2-p6), every seed-0 P run
    that still continues (a P final or an anchor with ``hfix: true``) is re-emitted with
    ``hfix: false`` under amendment ``amendment``, so seed 0 stops at its plateau like seeds 1-2.
    A run already started under ``runs_root`` keeps its config (nothing changes mid-run; they
    are ``Reemit.started``), and so does every phase not named (:func:`_reemit_seed0`)."""
    return _reemit_seed0(
        phases,
        _continues,
        _no_continuation,
        _continues_again,
        amendment=amendment,
        out_root=out_root,
        results_root=results_root,
        runs_root=runs_root,
        prereg_root=prereg_root,
    )


def _fits_attentive(cfg: RunConfig) -> bool:
    r = cfg.run
    return (r.kind, r.arm, r.seed) == ("final", "jepa", 0) and cfg.attentive


def _no_attentive(cfg: dict) -> None:
    cfg["eval"] = {"attentive": False}


def _attentive_again(doc: Mapping, old: Mapping) -> list[dict]:
    """Item 2's edit undone (R-X12e): no eval block (absent reads as attentive, RD-C6)."""
    ev = doc.get("eval")
    if not (isinstance(ev, Mapping) and set(ev) == {"attentive"} and ev["attentive"] is False):
        return []
    return [{k: v for k, v in doc.items() if k != "eval"}]


def drop_attentive(
    phases: Sequence[str],
    *,
    amendment: int,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
    runs_root: Path = REPO_ROOT / "runs",
    prereg_root: Path = PREREG,
) -> Reemit:
    """Ladder item 2 (05 section 5.6), RD-C6 [frozen reading]: in each of ``phases`` (p2-p6),
    every Arm P seed-0 final whose ``eval.attentive`` is still true and that has not started under
    ``runs_root`` is re-emitted with ``eval.attentive: false`` under amendment ``amendment``, so
    it fits no attentive probe and expects no attentive rows. A started run keeps its config
    (nothing changes mid-run; they are ``Reemit.started``), and so does every other run. A phase
    with none left to re-emit (all re-emitted or started, or P6, which has no P final) re-emits
    nothing: an empty ``Reemit``, as :func:`drop_continuation` gives (:func:`_reemit_seed0`)."""
    return _reemit_seed0(
        phases,
        _fits_attentive,
        _no_attentive,
        _attentive_again,
        amendment=amendment,
        out_root=out_root,
        results_root=results_root,
        runs_root=runs_root,
        prereg_root=prereg_root,
    )


def _check_filed(
    paths: Sequence[Path], *, amendment: int, out_root: Path, prereg_root: Path
) -> None:
    """Each of ``paths`` (live files under ``out_root``) holds the bytes the newest filed prereg
    manifest pins. Where amendment N's record already holds the file (the resume of an
    interrupted call, or an earlier ladder item of the same amendment, R-X12a), the record is
    what N found, and it is checked instead. Before amendment 1 (the grid freeze) is filed,
    nothing pins the grid's files, so there is nothing to compare (a rehearsal on a copy).
    Raises ``ValueError``."""
    filed = _filed(prereg_root)
    if not filed or not filed[-1][0] or filed[-1][0][0] < AMENDMENT:
        return
    newest = filed[-1][1]
    pins, base = genset.read_manifest(newest), out_root.parent
    record_dir = out_root / "runs" / genset.SUPERSEDED / f"amendment-{amendment}"
    bad = []
    for path in paths:
        held = record_dir / path.name if (record_dir / path.name).is_file() else path
        rel = path.relative_to(base).as_posix()
        if pins.get(rel) != _sha(held):
            bad.append(f"{rel} (read from {held.relative_to(base).as_posix()})")
    if bad:
        raise ValueError(
            f"{bad} do not hold the bytes {newest.name} pins: amendment {amendment} rewrites them "
            "from their filed bytes only; restore them"
        )


def drop_anchor_b3(
    *,
    amendment: int,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
    runs_root: Path = REPO_ROOT / "runs",
    prereg_root: Path = PREREG,
) -> Reemit:
    """Ladder item 1 (05 section 5.6), RD-C6 [frozen reading]: every ``cifar100__b3``
    (``budget.ANCHOR_LADDER_CELL``) row leaves ``p6a.csv`` under amendment ``amendment``. Its
    configs, the old queue and the old ``MANIFEST-p6`` are moved to
    ``configs/runs/superseded/amendment-{N}/`` (``genset.plan_set``'s ``remove``: never
    deleted), the live manifest pins the b1 anchor only, and ``genset.verify_record`` checks
    the old one.

    Refused (``UsageRefusal``) once any b3 run has started under ``runs_root`` (a run directory,
    or a retired ``.failed.{n}``): RD-B10 reads a b3 anchor with no rows as dropped and one with
    rows but missing slopes as not evaluable, so a partial drop would turn row 1's anchor check
    into "not evaluable". The b3 runs are those of the queue, the manifest and the live configs,
    so a call interrupted by a crash resumes byte for byte. A repeat under the same amendment is
    a no-op; under another, the anchor is already dropped (refused). The live ``p6a.csv`` and
    ``MANIFEST-p6`` must hold their filed bytes (:func:`_check_filed`), since the queue this
    call writes keeps every other row as it finds it."""
    _check_unfiled(amendment, out_root=out_root, prereg_root=prereg_root)
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    runs_root, cells_csv = repo_path(runs_root), results_root / "cells.csv"
    phase, runs_dir = ANCHOR_PHASE, out_root / "runs"
    configs, rows = _phase_set(phase, out_root, cells_csv, amendment, undo=None)  # edits none

    def b3(run_id: str) -> bool:
        return parse_run_id(run_id).cell_id == ANCHOR_LADDER_CELL

    pins = genset.read_manifest(runs_dir / _manifest_name(phase))
    ids = sorted(
        {r["run_id"] for r in rows if b3(r["run_id"])}
        | {Path(rel).stem for rel in pins if b3(Path(rel).stem)}
        | {p.stem for p in runs_dir.glob(f"{phase}-*.yaml") if b3(p.stem)}
    )
    if not ids:  # done: the amendment whose record holds the old queue removed them
        done = [
            n for n, d in genset.record_dirs(out_root).items() if (d / f"{phase}a.csv").is_file()
        ]
        if not done:
            raise ValueError(
                f"{out_root}: no {ANCHOR_LADDER_CELL} run in {phase}a.csv, its manifest or "
                f"{runs_dir}, and no amendment's record holds the queue they were in"
            )
        if done[-1] != amendment:
            raise UsageRefusal(
                f"{ANCHOR_LADDER_CELL} is already dropped under amendment {done[-1]} "
                f"(ladder item 1): nothing for amendment {amendment} to do"
            )
        draft = draft_manifest(
            amendment, out_root=out_root, results_root=results_root, prereg_root=prereg_root
        )
        return Reemit(amendment, (), (), draft)
    if begun := [i for i in ids if started(runs_root, i)]:
        raise UsageRefusal(
            f"ladder item 1 is refused: the {ANCHOR_LADDER_CELL} anchor has started ({begun} "
            f"under {runs_root}). RD-C6: RD-B10 reads a b3 anchor with no rows as dropped and "
            "one with rows but no slopes as not evaluable, so it is dropped whole or not at all"
        )
    _check_filed(
        (out_root / "queues" / f"{phase}a.csv", runs_dir / _manifest_name(phase)),
        amendment=amendment,
        out_root=out_root,
        prereg_root=prereg_root,
    )
    _check_amendment(
        amendment, configs, [i for i in ids if i in configs], out_root=out_root, phase=phase
    )
    plan = genset.plan_set(
        f"{phase}a",
        {i: cfg for i, cfg in configs.items() if not b3(i)},
        [r for r in rows if not b3(r["run_id"])],
        out_root=out_root,
        manifest=_manifest_name(phase),
        amendment=amendment,
        remove=ids,
    )
    written = genset.apply_set(plan)
    draft = draft_manifest(
        amendment, out_root=out_root, results_root=results_root, prereg_root=prereg_root
    )
    return Reemit(amendment, tuple(written), (), draft, removed=tuple(ids))


# --------------------------------------------------------------------------- amendment 1


_CELL_TABLE = (
    "position",
    "cell_id",
    "domain",
    "in_grid",
    "epoch_cap",
    "micro_batch_P",
    "micro_batch_S",
    "planned_gpu_h_P",
    "planned_gpu_h_S",
)  # the amendment's cells table: a view of cells.csv, which carries the rest


def _num(v: float) -> str:
    return format_cell(float(v))


def _table(columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> list[str]:
    return [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
        *("| " + " | ".join(r[c] for c in columns) + " |" for r in rows),
    ]


def amendment_text(g3: G3Result, *, files: Sequence[tuple[str, str]] = ()) -> str:
    """Amendment 1's markdown, final bytes (R16, R-T23c; prereg section 2, 05 section 4.4): what
    G3 changed, the rule that authorized it, the record as ``g3.json`` holds it, every frozen
    reading verbatim from ``analysis.frozen.READINGS`` (X0.3) and the files it freezes
    (``(path, sha256)`` pairs). Nothing is left to fill in: the approval is the user's A07
    ledger line, never an edit of this file, whose sha256 MANIFEST-v1.1 pins. No timestamp."""
    rows = cells_rows(g3)
    swaps = ", ".join(f"{a} -> {b}" for a, b in sorted(g3.swaps.items())) or "none"
    caps = ", ".join(f"{s} {c}" for s, c in sorted(g3.caps.items())) or "none"
    one = ", ".join(g3.one_class_domains) or "none"
    lrs = ", ".join(f"{x} = {SWEEP_LRS[x]!r}" for x in SWEEP_SUFFIXES[: g3.sweep_points])
    sweep_3pt = "not recorded" if g3.sweep_3pt_h is None else f"{_num(g3.sweep_3pt_h)} GPU-h"
    out = [
        "# Amendment 1: the gate-3 grid freeze",
        "",
        (
            "Generated by `tools/gen_configs.py --phase grid` from `results/g3/g3.json`. It takes "
            "effect once the user approves it: the approval is its own ledger line (date, "
            "approver, amendment number; A07), never an edit of this file, whose bytes "
            f"`MANIFEST-v1.1` pins. The controller then files it as `{AMENDMENT_PATH}`, files "
            f"`{DRAFT_MANIFEST}` as `prereg/MANIFEST-v1.1.sha256`, and tags `prereg-v1.1` "
            "(D G-14). It changes no Stage A file."
        ),
        "",
        "## What changed (Stage B, prereg section 1)",
        "",
        f"- Combination chosen: **{g3.choice}**.",
        f"- Sweep grid: {g3.sweep_points} points, {lrs}.",
        f"- Dropped slot (L1): {g3.dropped or 'none'}.",
        f"- Swaps: {swaps}.",
        f"- Tabular time-caps (epochs): {caps}.",
        f"- One-class domains: {one}; H2 scores at most {g3.h2_domains_max} domains.",
        f"- Thermal discount D: {_num(g3.d_factor)}.",
        f"- Longest measured epoch of a grid run: {_num(g3.longest_epoch_s)} s.",
        f"- Remaining phase smokes (P2-P6, G-18): {_num(g3.smoke_h)} GPU-h.",
        f"- L0-A's 3-point sweep estimate (the 25 h cut): {sweep_3pt}.",
        "",
        "### Every combination tried (pr:2338-2342)",
        "",
        "| combination | (i) GPU-h | (ii) GPU-h | passes |",
        "|---|---|---|---|",
        *(
            f"| {r.combo} | {_num(r.test_i_h)} | {_num(r.test_ii_h)} | {r.passed} |"
            for r in g3.rows
        ),
        "",
        "### Slot costs (pr:2313-2318)",
        "",
        "| slot | GPU-h |",
        "|---|---|",
        *(f"| {s} | {_num(v)} |" for s, v in sorted(g3.slot_costs.items())),
        "",
        "### TAB ID (05:678-720)",
        "",
        "| slot | feasible | reason |",
        "|---|---|---|",
        *(f"| {t.slot} | {t.feasible} | {t.reason} |" for t in g3.tab),
        "",
        "### The 26 cells (`results/cells.csv`; positions per RD-D5)",
        "",
        *_table(_CELL_TABLE, rows),
        "",
        '### The SpeechCommands record (prereg, "the gate-3 record")',
        "",
        *sc_record_lines(g3),  # the one renderer, shared with the G3 gate block (X0.2)
        "",
        "## Why, and which pre-listed rule authorized it",
        "",
        (
            "The gate-3 rule (prereg section 12.2; 05 G3), applied to P1's measurements only: "
            "the micro-batches, TAB ID, the sweep cut, the L1 drop and the walk, first "
            "combination passing (i) <= 180 h and (ii) <= 240 h."
        ),
        "",
        "## What had already been observed at the time",
        "",
        ("P1's measurements and nothing else: no grid run has started, so no benefit data exists."),
        "",
        f"## The frozen readings ({len(READINGS)} frozen readings; X0.2, X0.3)",
        "",
        (
            "Each is implemented as its one recommended reading, with no switch. The text is "
            "`analysis.frozen.READINGS`, verbatim."
        ),
        "",
    ]
    for r in READINGS.values():
        sup = f"; superseded by {r.superseded_by}" if r.superseded_by else ""
        owners = ", ".join(f"`{o}`" for o in r.owners) or "none"
        out += [
            f"### {r.rid} ({r.gap}; stakes: {r.stakes}{sup})",
            "",
            f"Owners: {owners}.",
            "",
            f"**Question.** {r.question}",
            "",
            f"**Reading.** {r.reading}",
            "",
        ]
    out += [
        "## The files this amendment freezes",
        "",
        (
            "Besides everything `prereg/MANIFEST-v1.sha256` pins, `MANIFEST-v1.1` pins this file "
            "and the files below. P7 has no manifest: it has no config, only its bench row "
            "(R-T23f)."
        ),
        "",
        "```",
        *(f"{digest}  {rel}" for rel, digest in files),
        "```",
        "",
    ]
    return "\n".join(out)


def check_g3_json(g3: G3Result, results_root: Path) -> Path:
    """``results_root/g3/g3.json``, the file the amendment-1 draft pins (R-T23h); return its path.
    It must exist and hold exactly ``g3`` (``g3_json_bytes``), or ``ValueError``. Grid mode checks
    it before writing anything, so a ``--g3`` that is not that record never leaves a written grid
    whose draft is then refused."""
    g3_json = repo_path(results_root) / G3_JSON
    if not g3_json.exists():
        raise ValueError(f"{g3_json} is missing: the draft pins G3's record (analysis.g3.write_g3)")
    if g3_json.read_bytes() != g3_json_bytes(g3):
        raise ValueError(f"{g3_json} is not this G3 record (g3_json_bytes): use that file as --g3")
    return g3_json


def amendment_draft_bytes(g3: G3Result, *, files: Sequence[tuple[str, str]]) -> tuple[bytes, bytes]:
    """Amendment 1's two draft files: the markdown, and MANIFEST-v1.1, which is every line of
    ``prereg/MANIFEST-v1.sha256`` plus the markdown (pinned at ``prereg/``, where it is filed)
    and ``files``, sorted by path. Pure: no file is written."""
    text = amendment_text(g3, files=files).encode("utf-8")
    new = {AMENDMENT_PATH: hashlib.sha256(text).hexdigest(), **dict(files)}
    return text, _manifest_bytes(genset.read_manifest(MANIFEST_V1), new, replace=False)


def draft_amendment(
    g3: G3Result,
    *,
    out_dir: Path,
    out_root: Path = CONFIGS,
    results_root: Path = REPO_ROOT / "results",
) -> Path:
    """R16 (D G-14): write ``out_dir/amendment-1-g3-grid-freeze.md`` and
    ``out_dir/MANIFEST-v1.1.sha256.draft`` (:func:`amendment_draft_bytes`); return the
    amendment's path. ``files`` are ``results/g3/g3.json``, ``results/cells.csv``,
    ``configs/queues/p{2..7}a.csv`` and ``configs/runs/MANIFEST-p{2..6}.sha256`` (P7 has none,
    R-T23f), relative to the directory that holds ``out_root``. ``out_dir`` may never be under
    ``prereg/``. ``g3.json`` must hold exactly this record (``g3_json_bytes``; R-T23h): pinned,
    it keeps the exact figures behind the draft's 3-decimal display. ``cells.csv`` must be this
    record's too, and every grid file must exist (``write_grid`` first). A repeat is a no-op;
    other bytes are refused, both files checked before either is written."""
    out_dir, out_root = repo_path(out_dir), repo_path(out_root)
    for prereg in (PREREG, out_root.parent / "prereg"):  # the repository's, or a copy's
        if out_dir.resolve().is_relative_to(prereg.resolve()):
            raise ValueError(f"{out_dir}: the draft never goes under prereg/ (R16)")
    results_root = repo_path(results_root)
    base = out_root.parent
    g3_json = check_g3_json(g3, results_root)
    cells_csv = results_root / "cells.csv"
    if not cells_csv.exists() or cells_csv.read_bytes() != cells_csv_bytes(g3):
        raise ValueError(f"{cells_csv} is not this G3 record's cells.csv: run write_grid first")
    paths = [
        g3_json,
        cells_csv,
        *(out_root / "queues" / f"{p}a.csv" for p in GRID_PHASES),
        *(out_root / "runs" / _manifest_name(p) for p in TRAIN_PHASES),
    ]
    files = []
    for path in paths:
        if not path.exists():
            raise ValueError(f"{path} is missing: run write_grid first")
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"{path} is not under {base}, the manifest's root")
        files.append((path.resolve().relative_to(base.resolve()).as_posix(), _sha(path)))
    text, manifest = amendment_draft_bytes(g3, files=files)
    md = out_dir / AMENDMENT_FILE
    pairs = ((md, text), (out_dir / DRAFT_MANIFEST, manifest))
    for path, data in pairs:  # both checked before either is written
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"{path} exists with other bytes; refusing to overwrite it")
    for path, data in pairs:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(path, data)
    return md
