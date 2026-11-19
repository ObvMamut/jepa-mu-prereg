"""Sweep LR selection, cap_S and the derived layer's records (plan Task 15).

Spec: pr:2036-2043 (the sweep), pr:2024-2032 (cap_S), pr:2083-2089 (the two config layers);
digest C G-3 (RD-C3), G-4 (RD-C4), G-8, G-9, G-10, §6 items 10-11; digest D G-11, G-12, G-15;
controller ruling X9; plan rulings R3, R11, R12, R20, R21.

Where this sits in a grid phase
-------------------------------
Per cell, in this order (pr:2040, A02)::

    P sweep (seed 0, lrA..lrC)  -> lrsel P -> P finals s0..s2 -> cap -> S sweep (lrA..lrC)
    -> lrsel S -> S finals s0..s4

Two values exist only mid-grid: the finals' LR (the sweep's winner) and Arm S's compute cap
cap_S (from Arm P's three finals). G3 freezes every config with those two as null, and this
module writes them to the **derived layer**, ``configs/derived/{run_id}.json``, one file per run,
each recorded in ``results/derived.csv`` with its sha256 so the preflight (PF07b) can check it.
Two CPU-only queue rows (D G-12; R11) do the work, never charged to the GPU ledger (X1):

* ``p{n}-lrsel-{ds}-{bb}-{arm}``: :func:`lrsel` reads each sweep point's record
  (:data:`POINT_FILE`, written by the CPU eval stage), picks the LR (:func:`select_sweep_lr`),
  writes the finals' derived files and the auditable ``results/sweeps/{cell}__{arm}.json``.
* ``p{n}-cap-{ds}-{bb}``: :func:`cap` computes cap_S from the three P finals' summaries,
  appends ``results/cell_budgets.csv`` and writes the S sweep points' derived files.

``python -I -m jepa_mu.runner.sweep {lrsel,cap} ROW_ID [--root DIR] [--runs-root DIR]`` (R21):
``--root`` holds ``configs/`` and ``results/`` (default: the repository), so a CPU rehearsal
never touches the real write-once layer. Exit codes are runner.run's: 0 done, 2 usage, 3 refused
(a missing or inconsistent input; the queue blocks the row for a human), and an uncaught
exception is a crash.

The selection rule (C G-10, pr:2038-2039)
------------------------------------------
A point is eligible iff it did not diverge and its truncation features are finite. Its value is
an **integer count**: Arm P, the max over the 3 probe LRs of the val correct-count at probe
seed 0; Arm S, the count behind its head's ``val_metric = k / n_val``. The highest count wins and
ties go to the lower LR; the grid is ascending (C G-9), so that is the earlier point. If no point
is eligible the lowest LR is used and logged: a ``note`` event ``what=sweep_all_diverged`` and a
``LEDGER:`` line on stdout for the user to paste (rendered, never appended; D G-15). Integer
counts make a tie exact; k/n would order the points the same, but counts are what an audit can
re-derive.

The grid is the frozen configs, never the records (I16): ``sweep_grid`` reads the cell's
``-s0-lr*.yaml`` set, and every point of it needs its record or the row is refused, so a lost
record can never turn into a silent 2-point decision.

Written once
------------
A derived file is never rewritten with another value. A second write of the *same* record (the
same bytes, the same inputs, the same writer) is a no-op, so a row that crashed half-way can
simply run again; anything else is refused (:class:`SweepError`). Files and records hold floats as
``repr``, which round-trips exactly: ``canonical_json``'s ``%.12g`` would round cap_S, and the S
finals would stop against a different number than ``cell_budgets.csv`` records.

Every input is read and every write validated before the first byte is written, so a refusal
writes nothing.

No torch and no numpy: these rows run as small CPU children of the queue.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args

from jepa_mu.eval.protocol import PROBE_LRS
from jepa_mu.runner.plan import parse_run_id
from jepa_mu.runner.resolve import (
    CELL_PHASES,
    REPO_ROOT,
    SWEEP_LRS,
    ConfigError,
    RunConfig,
    _no_constant,
    _unique_keys,
    derived_path,
    merge_derived,
    read_run_config,
    repo_path,
    required_derived,
    to_dict,
)
from jepa_mu.train.stopping import StopReason, cap_s, p_sweep_epochs
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import (
    atomic_write_bytes,
    decode_csv_lines,
    encode_csv_line,
    event,
    format_cell,
    rows_as_dicts,
    utc_now,
)
from jepa_mu.utils.store import LockedCsv

EXIT_OK, EXIT_USAGE, EXIT_REFUSED = 0, 2, 3  # runner.run's R17 codes (3: refused, blocked)

POINT_FILE = "eval/sweep_point.json"  # runs/{point}/eval/sweep_point.json, by the CPU stage (X9)
DERIVED_REL = Path("results/derived.csv")
DERIVED_CSV = REPO_ROOT / DERIVED_REL
DERIVED_COLUMNS = ("run_id", "sha256", "fields", "written_by", "written_utc", "inputs_sha256")
CELL_BUDGETS_REL = Path("results/cell_budgets.csv")
CELL_BUDGETS_COLUMNS = (
    "cell_id", "phase", "cap_s_gpu_s",
    "primary_gpu_s_s0", "primary_gpu_s_s1", "primary_gpu_s_s2",
    "primary_stopped_by_s0", "primary_stopped_by_s1", "primary_stopped_by_s2",
    "written_by", "written_utc", "inputs_sha256",
)  # fmt: skip
SWEEPS_REL = Path("results/sweeps")  # {cell}__{arm}.json: one selection record per (cell, arm)
SUMMARY_FILE = "train_summary.json"  # runner.run.SUMMARY_FILE (run.py is not imported here)
TRAIN_LOG = "train_log.csv"

SWEEP_ARMS = ("jepa", "sup")
FINAL_SEEDS = {"jepa": (0, 1, 2), "sup": (0, 1, 2, 3, 4)}  # pr:2040; 05 §5
CAP_SEEDS = FINAL_SEEDS["jepa"]  # cap_S is the mean over Arm P's three finals
# The grids pr:2036 allows: the 3-point grid, or the 2-point {3e-4, 1e-3} if G3 selects it.
LEGAL_GRIDS = (tuple(SWEEP_LRS.values()), tuple(SWEEP_LRS.values())[:2])
_SUFFIX_OF = {lr: suffix for suffix, lr in SWEEP_LRS.items()}
# RD-C3: the three ways a P final's primary can stop (plateau, cap reached, diverged)
PRIMARY_STOPS = ("plateau", "epoch_cap", "diverged")

_PHASE = "(" + "|".join(CELL_PHASES) + ")"
LRSEL_RE = re.compile(_PHASE + r"-lrsel-([a-z0-9]+)-(b[123])-(jepa|sup)")
CAP_RE = re.compile(_PHASE + r"-cap-([a-z0-9]+)-(b[123])")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class SweepError(ValueError):
    """An input is missing or inconsistent, or a write-once record would change: the row is
    refused (exit 3) and nothing is written."""


# --------------------------------------------------------------------------- point records


@dataclass(frozen=True)
class SweepPoint:
    """One sweep point at its truncation, as the CPU eval stage records it (X9).

    ``val_correct``: Arm P's val correct-count per probe LR at probe seed 0 (the endpoint
    probe's own 3-LR grid, pr:2038); None for Arm S. ``count`` is the selection value: Arm P the
    max over those probe LRs, Arm S the integer k behind its head's ``val_metric = k / n_val``.
    ``finite`` says the truncation features (P) or values (S) are finite. Checked when built,
    so every ``SweepPoint`` that exists is a well-formed one.
    """

    run_id: str
    lr: float
    stopped_by: str
    finite: bool
    n_val: int
    val_correct: Mapping[float, int] | None
    count: int

    def __post_init__(self) -> None:
        try:
            rid = parse_run_id(self.run_id)
        except (ValueError, TypeError) as e:
            raise ValueError(f"sweep point: {e}") from None
        where = f"sweep point {self.run_id}"
        if rid.suffix not in SWEEP_LRS or rid.arm not in SWEEP_ARMS or rid.seed != 0:
            raise ValueError(f"{where}: not a sweep point id (seed 0, -lrA/B/C, jepa or sup)")
        if type(self.lr) is not float or self.lr != SWEEP_LRS[rid.suffix]:
            raise ValueError(
                f"{where}: lr {self.lr!r}, but {rid.suffix} is {SWEEP_LRS[rid.suffix]}"
            )
        if self.stopped_by not in get_args(StopReason):
            raise ValueError(f"{where}: stopped_by {self.stopped_by!r} is not a stop reason")
        if type(self.finite) is not bool:
            raise ValueError(f"{where}: finite {self.finite!r} is not a bool")
        if type(self.n_val) is not int or self.n_val <= 0:
            raise ValueError(f"{where}: n_val {self.n_val!r} is not an int > 0")
        if not _is_count(self.count, self.n_val):
            raise ValueError(f"{where}: count {self.count!r} is not an int in [0, {self.n_val}]")
        if rid.arm == "sup":
            if self.val_correct is not None:
                raise ValueError(f"{where}: Arm S has no probe counts; val_correct must be None")
            return
        vc = self.val_correct
        if not isinstance(vc, Mapping) or set(vc) != set(PROBE_LRS):
            raise ValueError(f"{where}: val_correct needs one count per probe LR {PROBE_LRS}")
        if not all(_is_count(c, self.n_val) for c in vc.values()):
            raise ValueError(f"{where}: val_correct {dict(vc)} holds a non-count")
        if self.count != max(vc.values()):  # C G-10: the P value is the max over probe LRs
            raise ValueError(
                f"{where}: count {self.count} != max over probe LRs {max(vc.values())}"
            )
        object.__setattr__(self, "val_correct", MappingProxyType({lr: vc[lr] for lr in PROBE_LRS}))

    @property
    def eligible(self) -> bool:
        """pr:2039: "a point with a non-finite loss is ineligible"; a diverged one too."""
        return self.stopped_by != "diverged" and self.finite


def _is_count(c: object, n: int) -> bool:
    return type(c) is int and 0 <= c <= n


def _json_bytes(obj: object, *, indent: int | None = None) -> bytes:
    """Sorted keys, ASCII, no NaN, floats as ``repr`` (exact both ways, unlike canonical_json)."""
    seps = (",", ":") if indent is None else (",", ": ")
    text = json.dumps(obj, sort_keys=True, separators=seps, indent=indent, allow_nan=False)
    return (text + "\n").encode("ascii")


def _read_json(path: Path, what: str) -> dict:
    """One JSON object: no repeated key, no NaN/Infinity; a missing file says ``what``."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SweepError(f"no {what} {path}") from None
    try:
        doc = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_no_constant)
    except (json.JSONDecodeError, ConfigError) as e:
        raise SweepError(f"{path}: {e}") from None
    if not isinstance(doc, dict):
        raise SweepError(f"{path}: a JSON {type(doc).__name__}, want an object")
    return doc


def _point_doc(point: SweepPoint) -> dict:
    vc = point.val_correct
    return {
        "run_id": point.run_id,
        "lr": point.lr,
        "stopped_by": point.stopped_by,
        "finite": point.finite,
        "n_val": point.n_val,
        "val_correct": None if vc is None else {repr(lr): c for lr, c in vc.items()},
        "count": point.count,
    }


def write_point_record(run_dir: Path, point: SweepPoint) -> Path:
    """Write ``run_dir/POINT_FILE`` atomically; returns its path."""
    path = Path(run_dir) / POINT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, _json_bytes(_point_doc(point)))
    return path


def read_point_record(run_dir: Path) -> SweepPoint:
    """The point record of ``run_dir``; a missing or malformed one is a :class:`SweepError`."""
    path = Path(run_dir) / POINT_FILE
    doc = _read_json(path, "sweep point record")
    fields = ("run_id", "lr", "stopped_by", "finite", "n_val", "val_correct", "count")
    if set(doc) != set(fields):
        raise SweepError(f"{path}: keys {sorted(doc)}, want {sorted(fields)}")
    vc = doc["val_correct"]
    try:
        if vc is not None:
            if not isinstance(vc, dict) or any(repr(float(k)) != k for k in vc):
                raise ValueError(f"val_correct keys must be repr floats, got {vc!r}")
            vc = {float(k): c for k, c in vc.items()}
        return SweepPoint(**{**doc, "val_correct": vc})
    except ValueError as e:
        raise SweepError(f"{path}: {e}") from None


# --------------------------------------------------------------------------- selection


@dataclass(frozen=True)
class SweepDecision:
    """``points`` in grid order; ``winner`` the LR every final of (cell, arm) trains at."""

    cell_id: str
    arm: str
    grid: tuple[float, ...]
    points: tuple[SweepPoint, ...]
    winner: float
    rule: Literal["max_count", "all_diverged"]


def select_sweep_lr(points: Sequence[SweepPoint], grid: Sequence[float]) -> SweepDecision:
    """C G-10's rule (module docstring): eligible points only, the highest integer count wins,
    ties go to the lower LR, and if none is eligible ``grid[0]`` with ``rule="all_diverged"``.

    ``grid`` must be strictly ascending and ``points`` exactly one per grid LR, all of one cell
    and arm (one sweep) and one ``n_val``; anything else is a ``ValueError``.
    """
    grid = tuple(grid)
    if not grid or any(a >= b for a, b in itertools.pairwise(grid)):
        raise ValueError(f"sweep grid {grid} is not strictly ascending")
    by_lr: dict[float, SweepPoint] = {}
    for p in points:
        if p.lr in by_lr:
            raise ValueError(f"two sweep points at lr {p.lr}: {by_lr[p.lr].run_id}, {p.run_id}")
        by_lr[p.lr] = p
    if set(by_lr) != set(grid):
        raise ValueError(f"sweep points at {sorted(by_lr)}, but the grid is {grid}")
    ordered = tuple(by_lr[lr] for lr in grid)
    sweeps = {parse_run_id(p.run_id) for p in ordered}
    if len({(r.phase, r.cell_id, r.arm) for r in sweeps}) != 1:
        raise ValueError(f"sweep points of more than one sweep: {[p.run_id for p in ordered]}")
    if len({p.n_val for p in ordered}) != 1:  # integer counts compare over one val split only
        raise ValueError(f"sweep points with different n_val: {[p.n_val for p in ordered]}")
    rid = next(iter(sweeps))
    eligible = [p for p in ordered if p.eligible]
    if not eligible:
        return SweepDecision(rid.cell_id, rid.arm, grid, ordered, grid[0], "all_diverged")
    best = max(p.count for p in eligible)
    winner = next(p.lr for p in eligible if p.count == best)  # ascending: ties -> lower LR
    return SweepDecision(rid.cell_id, rid.arm, grid, ordered, winner, "max_count")


# --------------------------------------------------------------------------- frozen configs


def _split_cell(cell_id: str) -> tuple[str, str]:
    dataset, sep, backbone = cell_id.partition("__")
    if not sep or not re.fullmatch(r"[a-z0-9]+", dataset) or backbone not in ("b1", "b2", "b3"):
        raise SweepError(f"{cell_id!r} is not a cell id {{dataset}}__{{b1|b2|b3}}")
    return dataset, backbone


def read_frozen_config(
    run_id: str, *, root: Path = REPO_ROOT, derived: Path | None = None
) -> RunConfig:
    """``root/configs/runs/{run_id}.yaml`` typed (R21), with root's own ``cells.csv`` so a
    G3-swapped cell checks against G3's positions (RD-D5); ``derived`` merges a derived file.
    The file must be ``run_id``'s own: its ``run.run_id`` is its name (else ``ConfigError``)."""
    root = repo_path(root)
    path = root / "configs" / "runs" / f"{run_id}.yaml"
    cfg = read_run_config(
        path, root=root / "configs", derived=derived, cells_csv=root / "results" / "cells.csv"
    )
    if cfg.run.run_id != run_id:
        raise ConfigError(f"{path}: holds run {cfg.run.run_id!r}, not {run_id!r}")
    return cfg


def _point_id(phase: str, cell_id: str, arm: str, lr: float) -> str:
    dataset, backbone = _split_cell(cell_id)
    return f"{phase}-{dataset}-{backbone}-{arm}-s0-{_SUFFIX_OF[lr]}"


def sweep_grid(cell_id: str, arm: str, phase: str, *, root: Path = REPO_ROOT) -> tuple[float, ...]:
    """The (cell, arm) sweep grid, ascending: the LRs of the frozen sweep configs
    ``root/configs/runs/{phase}-{ds}-{bb}-{arm}-s0-lr*.yaml`` (I16), each typed (so its ``lr``
    is its point's, C G-9). It must be the 3-point grid or the 2-point one (pr:2036)."""
    dataset, backbone = _split_cell(cell_id)
    root = repo_path(root)
    paths = sorted(
        (root / "configs" / "runs").glob(f"{phase}-{dataset}-{backbone}-{arm}-s0-lr*.yaml")
    )
    lrs = []
    for path in paths:
        cfg = read_frozen_config(path.name.removesuffix(".yaml"), root=root)
        if cfg.run.kind != "sweep":
            raise SweepError(f"{path}: kind {cfg.run.kind!r}, want sweep")
        lrs.append(cfg.lr)
    grid = tuple(sorted(lrs))
    if grid not in LEGAL_GRIDS:
        names = [p.name for p in paths]
        raise SweepError(
            f"the frozen {phase} {arm} sweep of {cell_id} is {names}: neither the 3-point grid "
            f"{LEGAL_GRIDS[0]} nor the 2-point {LEGAL_GRIDS[1]} (pr:2036)"
        )
    return grid


# --------------------------------------------------------------------------- record tables


class _RecordCsv(LockedCsv):
    """A write-once record table: a re-appended identical row differs only in its timestamp."""

    volatile = ("written_utc",)


def derived_table(root: Path = REPO_ROOT) -> LockedCsv:
    """``root/results/derived.csv`` (D G-11): one row per derived file, keyed on ``run_id``."""
    return _RecordCsv(repo_path(root) / DERIVED_REL, DERIVED_COLUMNS, key=("run_id",))


def cell_budgets_table(root: Path = REPO_ROOT) -> LockedCsv:
    """``root/results/cell_budgets.csv``: one cap_S per cell, keyed on ``cell_id``."""
    return _RecordCsv(repo_path(root) / CELL_BUDGETS_REL, CELL_BUDGETS_COLUMNS, key=("cell_id",))


def _rows_by(table: LockedCsv, key: str) -> dict[str, dict[str, str]]:
    try:
        rows = table.read()
    except ValueError as e:  # a row whose cell count is not the header's, or not UTF-8
        raise SweepError(f"{table.path}: unreadable: {e}") from None
    if rows and tuple(rows[0]) != table.columns:
        raise SweepError(f"{table.path}: header {tuple(rows[0])} != {table.columns}")
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if row[key] in out:
            raise SweepError(f"{table.path}: {key} {row[key]} appears twice")
        out[row[key]] = row
    return out


def derived_record(run_id: str, *, root: Path = REPO_ROOT) -> dict[str, str] | None:
    """``run_id``'s ``derived.csv`` row, or None (PF07b compares its sha256 to the file)."""
    return _rows_by(derived_table(root), "run_id").get(run_id)


def _same_record(a: Mapping[str, str], b: Mapping[str, str], columns: Sequence[str]) -> bool:
    return all(a[c] == b[c] for c in columns if c != "written_utc")


def _parse_float_cell(s: str, where: str) -> float:
    try:
        x = float(s)
    except ValueError:
        raise SweepError(f"{where}: {s!r} is not a float") from None
    if not math.isfinite(x) or repr(x) != s:
        raise SweepError(f"{where}: {s!r} is not a finite repr float")
    return x


def _budget_row(cell_id: str, root: Path) -> tuple[dict[str, str], float]:
    """``cell_id``'s ``cell_budgets.csv`` row and its cap_S (exact: a repr float)."""
    table = cell_budgets_table(root)
    row = _rows_by(table, "cell_id").get(cell_id)
    if row is None:
        raise SweepError(f"{table.path} has no cap_S for {cell_id}: the cap row runs first")
    return row, _parse_float_cell(row["cap_s_gpu_s"], f"{table.path} {cell_id}")


def cell_cap_s(cell_id: str, *, root: Path = REPO_ROOT) -> float:
    """cap_S of ``cell_id`` as ``cell_budgets.csv`` records it (exact: a repr float)."""
    return _budget_row(cell_id, root)[1]


# --------------------------------------------------------------------------- derived files


@dataclass(frozen=True)
class _DerivedWrite:
    """A validated derived write: ``data`` for ``path`` and its ``row``; ``done`` = already
    recorded exactly (a no-op), ``has_file`` = the file is there with these bytes."""

    path: Path
    data: bytes
    row: dict[str, str]
    done: bool
    has_file: bool


def _prepare_derived(
    run_id: str, fields: Mapping[str, float], *, written_by: str, inputs_sha256: str, root: Path
) -> _DerivedWrite:
    """Every check of :func:`write_derived`, writing nothing."""
    if not isinstance(written_by, str) or not written_by or "\n" in written_by:
        raise ValueError(f"written_by {written_by!r} must be a one-line non-empty str")
    if not isinstance(inputs_sha256, str) or not _SHA256_RE.fullmatch(inputs_sha256):
        raise ValueError(f"inputs_sha256 {inputs_sha256!r} is not a sha256 hex digest")
    root = repo_path(root)
    path = derived_path(run_id, root)  # a ConfigError for a non-run-id, so no path escapes
    cfg = read_frozen_config(run_id, root=root)
    required = required_derived(cfg)
    # RD-C4 [frozen reading]: values known at G3 (a sweep point's lr, the anchor's 1e-3) stay in
    # the frozen layer; a derived file holds only mid-grid values, exactly required_derived's
    # keys (R20), each filling a frozen null with a finite number > 0 (merge_derived).
    if not required:
        raise ConfigError(
            f"{run_id}: a {cfg.run.kind} {cfg.run.arm} run takes no derived file; its values "
            f"are frozen at G3 (RD-C4, R20)"
        )
    merge_derived(to_dict(cfg), fields, required=required)
    data = _json_bytes({k: float(fields[k]) for k in sorted(fields)})
    row = {
        "run_id": run_id,
        "sha256": hashlib.sha256(data).hexdigest(),
        "fields": data.decode("ascii").rstrip("\n"),
        "written_by": written_by,
        "written_utc": utc_now(),
        "inputs_sha256": inputs_sha256,
    }
    table = derived_table(root)
    old = derived_record(run_id, root=root)
    on_disk = path.read_bytes() if path.is_file() else None
    if old is not None:
        if not _same_record(old, row, DERIVED_COLUMNS):
            raise SweepError(
                f"{run_id}: {table.path} already records {old['fields']} (sha256 "
                f"{old['sha256'][:12]}, by {old['written_by']}); a derived value is written once"
            )
        if on_disk is None or hashlib.sha256(on_disk).hexdigest() != old["sha256"]:
            raise SweepError(f"{path}: missing or changed since {table.path} recorded it")
        return _DerivedWrite(path, data, row, done=True, has_file=True)
    if on_disk is not None and on_disk != data:
        raise SweepError(
            f"{path} exists with other bytes and no {table.path} row; a derived value is "
            f"written once"
        )
    return _DerivedWrite(path, data, row, done=False, has_file=on_disk is not None)


def _commit_derived(w: _DerivedWrite, root: Path) -> str:
    if not w.done:
        if not w.has_file:  # file first: a crash before the row leaves bytes the re-run matches
            w.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(w.path, w.data)
        table = derived_table(root)
        table.path.parent.mkdir(parents=True, exist_ok=True)
        table.append([w.row])
    return w.row["sha256"]


def write_derived(
    run_id: str,
    fields: Mapping[str, float],
    *,
    written_by: str,
    inputs_sha256: str,
    root: Path = REPO_ROOT,
) -> str:
    """Write ``root/configs/derived/{run_id}.json`` once and record it in ``derived.csv``;
    returns the file's sha256.

    ``fields`` must be exactly ``required_derived`` of the run's frozen config, each target null
    there (RD-C4; else ``ConfigError``). ``written_by`` names the writer (the queue row),
    ``inputs_sha256`` what the values were derived from. The same record again is a no-op; a
    different value, writer or inputs is refused (:class:`SweepError`), as is a file that no
    longer matches its record (module docstring, "Written once").
    """
    root = repo_path(root)
    w = _prepare_derived(
        run_id, fields, written_by=written_by, inputs_sha256=inputs_sha256, root=root
    )
    return _commit_derived(w, root)


def _inputs_sha256(inputs: Sequence[tuple[str, str]]) -> str:
    """sha256 of a ``sha256sum``-format manifest ``"<sha256>  <label>\\n"`` of the inputs, in
    order: re-derivable with the files and ``sha256sum``."""
    return hashlib.sha256(
        "".join(f"{sha}  {label}\n" for label, sha in inputs).encode()
    ).hexdigest()


# --------------------------------------------------------------------------- the rows


def _runs(runs_root: Path | None) -> Path:
    return repo_path(runs_root if runs_root is not None else "runs")


def _refuse(cmd: str, row_id: str, e: Exception) -> int:
    print(f"sweep {cmd} {row_id}: refused: {e}", file=sys.stderr, flush=True)
    return EXIT_REFUSED


def _final_ids(phase: str, cell_id: str, arm: str) -> list[str]:
    dataset, backbone = _split_cell(cell_id)
    return [f"{phase}-{dataset}-{backbone}-{arm}-s{k}" for k in FINAL_SEEDS[arm]]


def _sweep_record(
    row_id: str,
    phase: str,
    decision: SweepDecision,
    point_shas: Sequence[str],
    inputs_sha: str,
    writes: Sequence[_DerivedWrite],
    cap_value: float | None,
) -> dict:
    """``results/sweeps/{cell}__{arm}.json`` (C G-10): the grid, the points with their counts
    and record sha256, the winner, the rule, and the derived files written."""
    pts = []
    for p, sha in zip(decision.points, point_shas, strict=True):
        pts.append({**_point_doc(p), "eligible": p.eligible, "sha256": sha})
    rec = {
        "row_id": row_id,
        "phase": phase,
        "cell_id": decision.cell_id,
        "arm": decision.arm,
        "grid": list(decision.grid),
        "points": pts,
        "winner": decision.winner,
        "rule": decision.rule,
        "inputs_sha256": inputs_sha,
        "derived": [
            {"run_id": w.row["run_id"], "sha256": w.row["sha256"], "fields": json.loads(w.data)}
            for w in writes
        ],
    }
    if cap_value is not None:
        rec["compute_cap_gpu_s"] = cap_value
    return rec


def lrsel(row_id: str, *, root: Path = REPO_ROOT, runs_root: Path | None = None) -> int:
    """The ``p{n}-lrsel-{ds}-{bb}-{arm}`` row: select the (cell, arm) LR and give it to the finals.

    Every point of :func:`sweep_grid` needs its :data:`POINT_FILE` under ``runs_root``, else exit
    3 with nothing written. Arm P's finals get ``{lr}``; Arm S's get ``{lr, compute_cap_gpu_s}``
    with cap_S from ``cell_budgets.csv`` (so the cap row must have run). ``all_diverged`` adds a
    note event and a ``LEDGER:`` line on stdout. Writes the finals' derived files, then
    ``results/sweeps/{cell}__{arm}.json``.
    """
    m = LRSEL_RE.fullmatch(row_id)
    if m is None:
        print(f"sweep lrsel: {row_id!r} is not a p2-p5 lrsel row id", file=sys.stderr)
        return EXIT_USAGE
    phase, dataset, backbone, arm = m.groups()
    cell_id, root, runs = f"{dataset}__{backbone}", repo_path(root), _runs(runs_root)
    try:
        grid = sweep_grid(cell_id, arm, phase, root=root)
        ids = [_point_id(phase, cell_id, arm, lr) for lr in grid]
        if missing := [i for i in ids if not (runs / i / POINT_FILE).is_file()]:
            raise SweepError(f"no point record {POINT_FILE} for {missing} (the grid is {grid})")
        points = [read_point_record(runs / i) for i in ids]
        if bad := [(i, p.run_id) for i, p in zip(ids, points, strict=True) if p.run_id != i]:
            raise SweepError(f"point records name other runs: {bad}")
        try:
            decision = select_sweep_lr(points, grid)
        except ValueError as e:  # records that are each well formed but disagree (n_val)
            raise SweepError(str(e)) from None
        point_shas = [sha256_file(runs / i / POINT_FILE) for i in ids]
        inputs = [(f"{i}/{POINT_FILE}", sha) for i, sha in zip(ids, point_shas, strict=True)]
        fields: dict[str, float] = {"lr": decision.winner}
        cap_value = None
        if arm == "sup":
            budget, cap_value = _budget_row(cell_id, root)
            line = encode_csv_line([budget[c] for c in CELL_BUDGETS_COLUMNS])
            inputs.append((f"{CELL_BUDGETS_REL}[{cell_id}]", hashlib.sha256(line).hexdigest()))
            fields["compute_cap_gpu_s"] = cap_value
        inputs_sha = _inputs_sha256(inputs)
        writes = [
            _prepare_derived(f, fields, written_by=row_id, inputs_sha256=inputs_sha, root=root)
            for f in _final_ids(phase, cell_id, arm)
        ]
    except (SweepError, ConfigError) as e:
        return _refuse("lrsel", row_id, e)
    for w in writes:
        _commit_derived(w, root)
    record = _sweep_record(row_id, phase, decision, point_shas, inputs_sha, writes, cap_value)
    sweeps = root / SWEEPS_REL
    sweeps.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(sweeps / f"{cell_id}__{arm}.json", _json_bytes(record, indent=2))
    print(f"sweep lrsel {row_id}: {decision.rule}, lr {decision.winner!r} for "
          f"{len(writes)} finals (grid {grid})", flush=True)  # fmt: skip
    if decision.rule == "all_diverged":  # pr:2039: "the lowest LR is used and logged"
        run_dir = runs / row_id
        run_dir.mkdir(parents=True, exist_ok=True)
        event(run_dir, "note", "sweep", what="sweep_all_diverged", cell_id=cell_id, arm=arm,
              grid=list(grid), winner=decision.winner, points=ids)  # fmt: skip
        print(
            f"LEDGER: {utc_now()[:10]} {row_id}: every point of the {cell_id} {arm} sweep "
            f"{list(grid)} diverged or was non-finite; its finals use the lowest LR "
            f"{decision.winner!r} (pr:2039, rule all_diverged)",
            flush=True,
        )
    return EXIT_OK


def _primary_gpu_s(run_id: str, summary: Mapping, where: Path) -> float:
    """RD-C3 [frozen reading]: a P seed contributes its GPU-s at its *primary* stop decision
    (``primary_gpu_s``): e_p if the plateau fired (seed 0 then continues to H_fix, so its run
    total ``gpu_s`` is larger), the cap epoch if ``epoch_cap``, the divergence epoch if
    ``diverged``. A run that did not continue stops where its primary does, so the two numbers
    must be equal there (Task 12: ``primary_gpu_s = gpu_s``)."""
    values = {}
    for key in ("gpu_s", "primary_gpu_s"):
        v = summary.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise SweepError(f"{where}: {key} {v!r} is not a GPU-second count > 0")
        values[key] = float(v)
    primary, total = values["primary_gpu_s"], values["gpu_s"]
    stop, primary_stop = summary.get("stopped_by"), summary.get("primary_stopped_by")
    if primary_stop not in PRIMARY_STOPS:
        raise SweepError(
            f"{where}: primary_stopped_by {primary_stop!r}, want one of {PRIMARY_STOPS}"
        )
    if primary > total:
        raise SweepError(f"{where}: primary_gpu_s {primary!r} > gpu_s {total!r}")
    if stop == primary_stop and primary != total:
        raise SweepError(
            f"{where}: {run_id} stopped where its primary did ({stop}), but primary_gpu_s "
            f"{primary!r} != gpu_s {total!r}"
        )
    return primary


def _train_losses(path: Path, n: int) -> list[str] | None:
    """The ``train_loss`` cells of epochs 1..n in file order (bitwise: the repr text), or None."""
    if not path.is_file():
        return None
    rows = rows_as_dicts(decode_csv_lines(path.read_bytes()), path)
    return [r["train_loss"] for r in rows if r["epoch"].isdigit() and 1 <= int(r["epoch"]) <= n]


def _prefix_note(phase: str, cell_id: str, root: Path, runs: Path) -> dict:
    """C G-8's free audit: the winning P sweep and seed 0's P final share every stream and the
    full-cap schedule, so their first ceil(cap/4) ``train_loss`` rows should be bitwise equal.
    Logged only, never a gate (an unreadable input is reported in ``detail``)."""
    final = _final_ids(phase, cell_id, "jepa")[0]
    note: dict = {"what": "sweep_final_prefix", "final_run": final, "sweep_run": None,
                  "epochs": None, "equal": False, "first_diff_epoch": None, "detail": ""}  # fmt: skip
    try:
        cfg = read_frozen_config(final, root=root, derived=derived_path(final, root))
    except ConfigError as e:
        return {**note, "detail": f"{final}: no LR to compare at: {e}"}
    if cfg.lr not in _SUFFIX_OF:
        return {**note, "detail": f"{final}: lr {cfg.lr!r} is no sweep point's"}
    n = p_sweep_epochs(cfg.horizon.schedule_epochs)
    sweep_run = _point_id(phase, cell_id, "jepa", cfg.lr)
    note.update(sweep_run=sweep_run, epochs=n)
    logs = []
    for run in (sweep_run, final):
        path = runs / run / TRAIN_LOG
        try:
            logs.append(_train_losses(path, n))
        except (ValueError, KeyError, OSError, csv.Error) as e:  # an audit never gates
            return {**note, "detail": f"{path}: unreadable: {type(e).__name__}: {e}"}
    a, b = logs
    if a is None or b is None:
        absent = [r for r, x in ((sweep_run, a), (final, b)) if x is None]
        return {**note, "detail": f"no {TRAIN_LOG} for {absent}"}
    for e in range(1, n + 1):
        if e > len(a) or e > len(b) or a[e - 1] != b[e - 1]:
            return {**note, "first_diff_epoch": e, "detail": f"{len(a)} vs {len(b)} rows <= {n}"}
    return {**note, "equal": True}


def cap(row_id: str, *, root: Path = REPO_ROOT, runs_root: Path | None = None) -> int:
    """The ``p{n}-cap-{ds}-{bb}`` row: cap_S, its ``cell_budgets.csv`` row, the S sweep's derived.

    RD-C3: cap_S = ``cap_s`` of the three P finals' ``primary_gpu_s`` (s0..s2, from their
    ``train_summary.json``). R3: each S sweep point's derived file is ``{compute_cap_gpu_s:
    cap_S}``, the finals' number; the loop truncates at the first boundary with cum >= cap/4.
    Then a note ``what=sweep_final_prefix`` (:func:`_prefix_note`), an audit that never gates.
    """
    m = CAP_RE.fullmatch(row_id)
    if m is None:
        print(f"sweep cap: {row_id!r} is not a p2-p5 cap row id", file=sys.stderr)
        return EXIT_USAGE
    phase, dataset, backbone = m.groups()
    cell_id, root, runs = f"{dataset}__{backbone}", repo_path(root), _runs(runs_root)
    try:
        finals = _final_ids(phase, cell_id, "jepa")
        summaries = []
        for fid in finals:
            path = runs / fid / SUMMARY_FILE
            doc = _read_json(path, "train summary")
            if doc.get("run_id") != fid:  # a copied or moved summary, as lrsel checks points
                raise SweepError(f"{path}: names run {doc.get('run_id')!r}, not {fid!r}")
            summaries.append((path, doc))
        gpu = [_primary_gpu_s(f, s, p) for f, (p, s) in zip(finals, summaries, strict=True)]
        cap_value = cap_s(gpu)
        inputs_sha = _inputs_sha256(
            [
                (f"{f}/{SUMMARY_FILE}", sha256_file(p))
                for f, (p, _) in zip(finals, summaries, strict=True)
            ]
        )
        budget = {
            "cell_id": cell_id, "phase": phase, "cap_s_gpu_s": cap_value,
            **{f"primary_gpu_s_s{k}": g for k, g in zip(CAP_SEEDS, gpu, strict=True)},
            **{f"primary_stopped_by_s{k}": s["primary_stopped_by"]
               for k, (_, s) in zip(CAP_SEEDS, summaries, strict=True)},
            "written_by": row_id, "written_utc": utc_now(), "inputs_sha256": inputs_sha,
        }  # fmt: skip
        table = cell_budgets_table(root)
        old = _rows_by(table, "cell_id").get(cell_id)
        new = {c: format_cell(v) for c, v in budget.items()}
        if old is not None and not _same_record(old, new, CELL_BUDGETS_COLUMNS):
            raise SweepError(
                f"{table.path} already records cap_S {old['cap_s_gpu_s']} for {cell_id} (from "
                f"{old['inputs_sha256'][:12]}); a cell's cap_S is written once"
            )
        grid = sweep_grid(cell_id, "sup", phase, root=root)
        s_fields = {"compute_cap_gpu_s": cap_value}  # R3: cap_S itself, not cap_S / 4
        writes = [
            _prepare_derived(
                _point_id(phase, cell_id, "sup", lr),
                s_fields,
                written_by=row_id,
                inputs_sha256=inputs_sha,
                root=root,
            )
            for lr in grid
        ]
    except (SweepError, ConfigError) as e:
        return _refuse("cap", row_id, e)
    if old is None:
        table.path.parent.mkdir(parents=True, exist_ok=True)
        table.append([budget])
    for w in writes:
        _commit_derived(w, root)
    print(f"sweep cap {row_id}: cap_S = {cap_value!r} GPU-s (primary_gpu_s {gpu}); "
          f"{len(writes)} S sweep points derived", flush=True)  # fmt: skip
    run_dir = runs / row_id
    run_dir.mkdir(parents=True, exist_ok=True)
    note = _prefix_note(phase, cell_id, root, runs)
    event(run_dir, "note", "sweep", **note)
    return EXIT_OK


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -I -m jepa_mu.runner.sweep",
        description="The grid's CPU selection rows (never charged to the GPU ledger, X1): "
        "lrsel picks a (cell, arm) sweep's LR for its finals; cap computes cap_S from Arm P's "
        "finals and gives it to the Arm S sweep. Exit 0 done, 2 usage, 3 refused.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, what in (("lrsel", "p{n}-lrsel-{ds}-{bb}-{arm}"), ("cap", "p{n}-cap-{ds}-{bb}")):
        p = sub.add_parser(name, help=f"the {what} row")
        p.add_argument("row_id", metavar="ROW_ID", help=what)
        p.add_argument("--root", type=Path, default=None,
                       help="holds configs/ and results/ (default: the repository; R21)")  # fmt: skip
        p.add_argument("--runs-root", type=Path, default=None, help="default: <repo>/runs")
    args = ap.parse_args(argv)
    root = REPO_ROOT if args.root is None else repo_path(args.root)
    fn = lrsel if args.cmd == "lrsel" else cap
    return fn(args.row_id, root=root, runs_root=args.runs_root)


if __name__ == "__main__":
    # Run the canonical module, not this ``__main__`` copy (as runner.run does).
    from jepa_mu.runner.sweep import main as _main

    raise SystemExit(_main())
