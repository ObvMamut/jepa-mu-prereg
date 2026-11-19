"""The grid generator: G3's choice becomes every P2-P7 config, queue and manifest (plan Task 23).

Gate 3 (``analysis.g3``) decides the grid's scale once, from P1's measurements: which candidate
fills each slot, the SC variant, the sweep grid, the L1 drop, the micro-batch of each (cell, arm)
and the tabular time-caps. This module turns that record (``g3.json``) into files, and decides
nothing: every value is G3's, a pinned constant, or a layer file's.

What it writes (Stage B of the freeze, prereg section 1; 05 section 2.4, D G-12, G-14, G-20):

* ``results/cells.csv``: the 26 cells (:func:`cells_rows`).
* ``configs/runs/p{2..6}-*.yaml``: the frozen layer of every grid run (:func:`grid_runs`).
* ``configs/queues/p{2..7}a.csv``: one queue per phase (:func:`queue_rows`).
* ``configs/runs/MANIFEST-p{2..7}.sha256``: the per-phase pins PF07 checks.
* ``results/g3/amendment-1-draft/``: the amendment-1 draft and its draft manifest
  (:func:`draft_amendment`, R16). It never writes ``prereg/``. The user approves the draft, then
  the controller files it and tags ``prereg-v1.1``.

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

**Writing (C3, ruling 3).** :func:`write_grid` validates every phase's queue text with
``queue.read_queue`` before writing anything. It then writes ``cells.csv`` first and types every
config through ``from_dict`` against that file, so a swapped-in cell such as ``sc35b`` keys on
its post-swap position. Each phase then goes through ``genset.write_set``, which refuses any
changed byte. A refusal in one phase leaves the phases already written complete and pinned; a
repeated call with the same record is a no-op.

**Re-emits under a later amendment (ruling 4).** Two amendments change configs that are already
committed, under the same run ids. Both go through ``genset.write_set``'s supersede, which needs
an amendment number above the original's and moves the old bytes to
``configs/runs/superseded/amendment-{N}/``.

* RD-C5 [frozen reading], :func:`micro_batch_override`: an OOM that recurs at the G3 micro-batch
  re-runs the *whole* (cell, arm) set, sweep included, at a lower micro-batch. Retiring the old
  run directories for the re-execution is the queue's job, not this module's.
* C G-15, ladder item 3, :func:`drop_continuation`: the named phases' seed-0 P runs lose the
  continuation. A run that has already started keeps its config, because nothing changes
  mid-run.

Runner modules that a run child imports never import this one: it is a generator, run at G3 by
``tools/gen_configs.py``.
"""

from __future__ import annotations

import hashlib
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from jepa_mu.analysis.frozen import READINGS, load_predictions
from jepa_mu.analysis.g3 import G3Cell, G3Result
from jepa_mu.analysis.g3_cost import P_SEEDS, R_SEEDS, S_SEEDS
from jepa_mu.models.recipes import strict_yaml_load
from jepa_mu.runner import genset
from jepa_mu.runner.budget import SC_DATASETS, SWEEP_SUFFIXES, UNCHARGED, category_for
from jepa_mu.runner.p1 import MB_VALUES, UsageRefusal
from jepa_mu.runner.plan import GRID_ANCHORS, GRID_CELLS_PRE_G3, parse_run_id
from jepa_mu.runner.resolve import (
    ANCHOR_LR,
    CONFIGS,
    REPO_ROOT,
    SWEEP_LRS,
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
    """``g3.cells`` in byte order of ``cell_id``, checked: 26 distinct cells (R19), both anchors
    present and out of the grid (05 P6)."""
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
    for anchor in GRID_ANCHORS:
        cell = next((c for c in cells if c.cell_id == anchor), None)
        if cell is None or cell.in_grid:
            raise ValueError(f"anchor {anchor} must be one of the 26 cells, with in_grid false")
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


def write_grid(
    g3: G3Result,
    *,
    out_root: Path,
    layers_root: Path = CONFIGS,
    results_root: Path = REPO_ROOT / "results",
) -> list[Path]:
    """Write G3's grid (module docstring, "Writing"); return the files written now, cells.csv
    first. ``out_root`` is the configs directory written to (``runs/``, ``queues/``),
    ``layers_root`` the one the layers are read from, ``results_root`` where ``cells.csv`` goes.
    Refuses any changed byte (``FileExistsError``) and any queue ``read_queue`` would refuse
    (``ValueError``), the latter before anything is written."""
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    cells_bytes = cells_csv_bytes(g3)
    runs = grid_runs(g3, layers_root=layers_root)
    queues = {phase: queue_rows(phase, runs.get(phase, {})) for phase in GRID_PHASES}
    for phase, rows in queues.items():  # ruling 3, for every phase before the first write
        genset.check_queue_text(genset.queue_text(rows), out_root / "queues" / f"{phase}a.csv")
    cells_csv = results_root / "cells.csv"
    written: list[Path] = []
    if cells_csv.exists():
        if cells_csv.read_bytes() != cells_bytes:
            raise FileExistsError(
                f"{cells_csv} exists with other bytes: the grid is frozen once, at G3 (refusing)"
            )
    else:
        cells_csv.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(cells_csv, cells_bytes)
        written.append(cells_csv)
    for phase, phase_runs in runs.items():  # C3: typed against the file just written
        for run_id, cfg in phase_runs.items():
            if to_dict(from_dict(cfg, cells_csv=cells_csv)) != cfg:
                raise ValueError(f"{run_id}: does not round-trip through from_dict")
    for phase in GRID_PHASES:
        written += genset.write_set(
            f"{phase}a",
            runs.get(phase, {}),
            queues[phase],
            out_root=out_root,
            manifest=_manifest_name(phase),
        )
    return written


# --------------------------------------------------------------------------- re-emits (ruling 4)


def _phase_set(
    phase: str, out_root: Path, cells_csv: Path
) -> tuple[dict[str, dict], list[dict[str, str]]]:
    """A written phase's configs (typed, canonical) and queue rows (no ``order``). Every config
    must match its pin: a re-emit starts from the committed bytes, never from an edit."""
    queue = out_root / "queues" / f"{phase}a.csv"
    if not queue.exists():
        raise UsageRefusal(f"{queue} does not exist: generate the grid first (--phase grid)")
    rows = [{k: r[k] for k in genset.ROW_FIELDS} for r in genset.read_queue_rows(queue)]
    pins = genset.read_manifest(out_root / "runs" / _manifest_name(phase))
    configs = {}
    for r in rows:
        if r["kind"] != "train":
            continue
        path = out_root / "runs" / f"{r['run_id']}.yaml"
        rel = path.relative_to(out_root.parent).as_posix()
        data = path.read_bytes()
        if pins.get(rel) != hashlib.sha256(data).hexdigest():
            raise ValueError(f"{path} is not pinned as it is in {_manifest_name(phase)}")
        configs[r["run_id"]] = to_dict(from_dict(strict_yaml_load(path), cells_csv=cells_csv))
    return configs, rows


def _reemit(
    phase: str,
    configs: dict[str, dict],
    rows: list[dict[str, str]],
    changed: Mapping[str, dict],
    *,
    amendment: int,
    out_root: Path,
    cells_csv: Path,
) -> list[Path]:
    new = dict(configs)
    for run_id, cfg in changed.items():
        new[run_id] = to_dict(from_dict(cfg, cells_csv=cells_csv))  # the resolver's last word
    return genset.write_set(
        f"{phase}a",
        new,
        rows,
        out_root=out_root,
        manifest=_manifest_name(phase),
        supersede=set(changed),
        amendment=amendment,
    )


def _check_amendment(amendment: object, configs: Mapping[str, dict], ids: Sequence[str]) -> int:
    if type(amendment) is not int or amendment < 2:
        raise UsageRefusal(f"amendment {amendment!r}: want a number >= 2 (amendment 1 is G3's)")
    if low := [i for i in ids if not configs[i]["run"]["amendment"] < amendment]:
        frozen = sorted({configs[i]["run"]["amendment"] for i in low})
        raise UsageRefusal(
            f"amendment {amendment} must be above the amendment(s) {frozen} that froze {low[:3]}"
        )
    return amendment


def micro_batch_override(
    spec: str,
    *,
    amendment: int,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
) -> list[Path]:
    """RD-C5 [frozen reading]: ``CELL:ARM:N`` (e.g. ``forda__b1:sup:128``) re-emits the WHOLE
    (cell, arm) set, its sweep points and every final (an anchor's three runs), at micro-batch
    N, under amendment ``amendment``. An OOM that recurs at the G3 micro-batch is answered for
    every seed at once, never for the failing seed only: seeds at different micro-batches are
    not one protocol (pr:1968). N is a fallback below the current micro-batch (``MB_VALUES``);
    the amendment must exceed each config's. Returns the files written (``genset.write_set``);
    a repeat of an applied override is a no-op. Argument errors raise ``UsageRefusal``."""
    m = _SPEC_RE.fullmatch(spec)
    if m is None:
        raise UsageRefusal(
            f"--micro-batch-override {spec!r}: want CELL:ARM:N, e.g. forda__b1:sup:128"
        )
    cell_id, arm, n = m.group(1), m.group(2), int(m.group(3))
    if n not in MB_VALUES:
        raise UsageRefusal(f"{spec}: micro-batch {n}, want a lower fallback, one of {MB_VALUES}")
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    cells_csv = results_root / "cells.csv"
    for phase in TRAIN_PHASES:
        if not (out_root / "queues" / f"{phase}a.csv").exists():
            continue
        configs, rows = _phase_set(phase, out_root, cells_csv)
        ids = [
            i for i in configs if parse_run_id(i).cell_id == cell_id and parse_run_id(i).arm == arm
        ]
        if ids:
            break
    else:
        raise UsageRefusal(f"{spec}: no ({cell_id}, {arm}) runs in any grid queue under {out_root}")
    current = {configs[i]["trainer"]["micro_batch"] for i in ids}
    applied = current == {n} and {configs[i]["run"]["amendment"] for i in ids} == {amendment}
    if applied:
        return []  # this override is already in place: nothing to supersede
    if any(not n < mb for mb in current):
        raise UsageRefusal(f"{spec}: {n} is not lower than the set's micro-batch {sorted(current)}")
    _check_amendment(amendment, configs, ids)
    changed = {}
    for i in ids:
        cfg = to_dict(from_dict(configs[i], cells_csv=cells_csv))
        cfg["trainer"]["micro_batch"], cfg["run"]["amendment"] = n, amendment
        changed[i] = cfg
    return _reemit(
        phase, configs, rows, changed, amendment=amendment, out_root=out_root, cells_csv=cells_csv
    )


def _started(runs_root: Path, run_id: str) -> bool:
    """A run has started once its directory exists, or a retired one (``.failed.{n}``)."""
    return (runs_root / run_id).exists() or any(runs_root.glob(f"{run_id}.failed.*"))


def drop_continuation(
    phases: Sequence[str],
    *,
    amendment: int,
    out_root: Path,
    results_root: Path = REPO_ROOT / "results",
    runs_root: Path = REPO_ROOT / "runs",
) -> list[Path]:
    """Ladder item 3 (C G-15; 05 section 5.6): in each of ``phases`` (p2-p6), every seed-0 P run
    that still continues (a P final or an anchor with ``hfix: true``) is re-emitted with
    ``hfix: false`` under amendment ``amendment``, so seed 0 stops at its plateau like seeds 1-2.
    A run already started under ``runs_root`` keeps its config (nothing changes mid-run), and so
    does every phase not named. Returns the files written."""
    if not phases or set(phases) - set(TRAIN_PHASES):
        raise UsageRefusal(f"phases {list(phases)}: want grid phases from {TRAIN_PHASES}")
    if type(amendment) is not int or amendment < 2:
        raise UsageRefusal(f"amendment {amendment!r}: want a number >= 2 (amendment 1 is G3's)")
    out_root, results_root = repo_path(out_root), repo_path(results_root)
    runs_root, cells_csv = repo_path(runs_root), results_root / "cells.csv"
    sets = {phase: _phase_set(phase, out_root, cells_csv) for phase in dict.fromkeys(phases)}
    written: list[Path] = []
    for phase, (configs, rows) in sets.items():
        ids = [
            i for i, cfg in configs.items() if cfg["horizon"]["hfix"] and not _started(runs_root, i)
        ]
        if not ids:
            continue
        _check_amendment(amendment, configs, ids)
        changed = {}
        for i in ids:
            cfg = to_dict(from_dict(configs[i], cells_csv=cells_csv))
            cfg["horizon"]["hfix"], cfg["run"]["amendment"] = False, amendment
            changed[i] = cfg
        written += _reemit(
            phase,
            configs,
            rows,
            changed,
            amendment=amendment,
            out_root=out_root,
            cells_csv=cells_csv,
        )
    return written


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


def amendment_text(g3: G3Result, *, files: Sequence[tuple[str, str]] = ()) -> str:
    """The amendment-1 draft's markdown (R16; prereg section 2, 05 section 4.4): what G3
    changed, the rule that authorized it, the record, every frozen reading verbatim from
    ``analysis.frozen.READINGS`` (X0.3), the files it freezes (``(path, sha256)`` pairs) and the
    lines left to the executor and the user. No timestamp: the bytes are the record's."""
    filed = {r["cell_id"]: r for r in load_predictions()}
    rows = cells_rows(g3)
    sc = g3.swaps.get("sc35", "sc35")
    swaps = ", ".join(f"{a} -> {b}" for a, b in sorted(g3.swaps.items())) or "none"
    caps = ", ".join(f"{s} {c}" for s, c in sorted(g3.caps.items())) or "none"
    one = ", ".join(g3.one_class_domains) or "none"
    out = [
        "# Amendment 1: the gate-3 grid freeze (DRAFT)",
        "",
        (
            "**Status: DRAFT.** Generated by `tools/gen_configs.py --phase grid` from "
            "`results/g3/g3.json`. It takes effect only after the user approves it in writing, "
            "as its own ledger line (date, approver, amendment number; A07). The controller then "
            f"files it as `{AMENDMENT_PATH}`, files `{DRAFT_MANIFEST}` as "
            "`prereg/MANIFEST-v1.1.sha256`, and tags `prereg-v1.1` (D G-14). It changes no "
            "Stage A file."
        ),
        "",
        "## What changed (Stage B, prereg section 1)",
        "",
        f"- Combination chosen: **{g3.choice}**.",
        f"- Sweep grid: {g3.sweep_points} points, "
        + ", ".join(f"{x} = {SWEEP_LRS[x]!r}" for x in SWEEP_SUFFIXES[: g3.sweep_points])
        + ".",
        f"- Dropped slot (L1): {g3.dropped or 'none'}.",
        f"- Swaps: {swaps}.",
        f"- Tabular time-caps (epochs): {caps}.",
        f"- One-class domains: {one}; H2 scores at most {g3.h2_domains_max} domains.",
        f"- Thermal discount D: {_num(g3.d_factor)}.",
        f"- Longest measured epoch of a grid run: {_num(g3.longest_epoch_s)} s.",
        f"- Remaining phase smokes (P2-P6, G-18): {_num(g3.smoke_h)} GPU-h.",
        "- L0-A's 3-point sweep estimate (the 25 h cut): "
        + ("not recorded" if g3.sweep_3pt_h is None else f"{_num(g3.sweep_3pt_h)} GPU-h")
        + ".",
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
        "### TAB ID (05:637-679)",
        "",
        "| slot | feasible | reason |",
        "|---|---|---|",
        *(f"| {t.slot} | {t.feasible} | {t.reason} |" for t in g3.tab),
        "",
        "### The 26 cells (`results/cells.csv`; positions per RD-D5)",
        "",
        "| " + " | ".join(_CELL_TABLE) + " |",
        "|" + "---|" * len(_CELL_TABLE),
        *("| " + " | ".join(r[c] for c in _CELL_TABLE) + " |" for r in rows),
        "",
        '### The SpeechCommands record (prereg, "the gate-3 record")',
        "",
        (
            f"The chosen candidate is `{sc}`. Its already-filed mu values (predictions-v1.csv) "
            "are *the* audio predictions:"
        ),
        "",
        "| cell_id | unstable_count | frac_unstable | h2_predicted_positive |",
        "|---|---|---|---|",
        *(
            f"| {cid} | {filed[cid]['unstable_count']} | {filed[cid]['frac_unstable']} "
            f"| {filed[cid]['h2_predicted_positive']} |"
            for cid in (f"{sc}__b{k}" for k in (1, 2, 3))
        ),
        "",
        "TODO(executor): the measured s/epoch and the projected block cost, from the G3 report.",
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
        (
            "TODO(executor): state it. At G3 that is P1's measurements and nothing else: no grid "
            "run has started, so no benefit data exists."
        ),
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
        "Besides everything `prereg/MANIFEST-v1.sha256` pins, `MANIFEST-v1.1` pins this file and:",
        "",
        "```",
        *(f"{digest}  {rel}" for rel, digest in files),
        "```",
        "",
        "## Approval",
        "",
        "TODO(user): approved by ________ on ________ (the ledger line, A07).",
        "",
    ]
    return "\n".join(out)


def _write_once(path: Path, data: bytes) -> None:
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path} exists with other bytes; refusing to overwrite it")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, data)


def draft_amendment(
    g3: G3Result,
    *,
    out_dir: Path,
    out_root: Path = CONFIGS,
    results_root: Path = REPO_ROOT / "results",
) -> Path:
    """R16 (D G-14): write ``out_dir/amendment-1-g3-grid-freeze.md`` and
    ``out_dir/MANIFEST-v1.1.sha256.draft``; return the amendment's path. The draft manifest is
    every line of ``prereg/MANIFEST-v1.sha256``, plus the amendment (at ``prereg/``, where it
    is filed once approved), ``results/cells.csv``, ``configs/queues/p{2..7}a.csv`` and
    ``configs/runs/MANIFEST-p{2..7}.sha256``. It is sorted by path, with paths relative to the
    directory that holds ``out_root``. ``out_dir`` may never be under ``prereg/``. ``cells.csv``
    must be this record's, and every grid file must exist (``write_grid`` first). A repeat is a
    no-op; other bytes are refused."""
    out_dir, out_root = repo_path(out_dir), repo_path(out_root)
    for prereg in (PREREG, out_root.parent / "prereg"):  # the repository's, or a copy's
        if out_dir.resolve().is_relative_to(prereg.resolve()):
            raise ValueError(f"{out_dir}: the draft never goes under prereg/ (R16)")
    results_root = repo_path(results_root)
    base = out_root.parent
    cells_csv = results_root / "cells.csv"
    if not cells_csv.exists() or cells_csv.read_bytes() != cells_csv_bytes(g3):
        raise ValueError(f"{cells_csv} is not this G3 record's cells.csv: run write_grid first")
    paths = [
        cells_csv,
        *(out_root / "queues" / f"{p}a.csv" for p in GRID_PHASES),
        *(out_root / "runs" / _manifest_name(p) for p in GRID_PHASES),
    ]
    files = []
    for path in paths:
        if not path.exists():
            raise ValueError(f"{path} is missing: run write_grid first")
        if not path.resolve().is_relative_to(base.resolve()):
            raise ValueError(f"{path} is not under {base}, the manifest's root")
        rel = path.resolve().relative_to(base.resolve()).as_posix()
        files.append((rel, hashlib.sha256(path.read_bytes()).hexdigest()))
    text = amendment_text(g3, files=files).encode("utf-8")
    entries = genset.read_manifest(MANIFEST_V1)
    new = {AMENDMENT_PATH: hashlib.sha256(text).hexdigest(), **dict(files)}
    if clash := sorted(set(new) & set(entries)):
        raise ValueError(f"{clash} are already pinned by {MANIFEST_V1.name}")
    entries |= new
    manifest = "".join(f"{entries[r]}  {r}\n" for r in sorted(entries)).encode("utf-8")
    md = out_dir / AMENDMENT_FILE
    pairs = ((md, text), (out_dir / DRAFT_MANIFEST, manifest))
    for path, data in pairs:  # both checked before either is written
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"{path} exists with other bytes; refusing to overwrite it")
    for path, data in pairs:
        _write_once(path, data)
    return md
