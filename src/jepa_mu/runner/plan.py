"""Run identity and the integer cell id each run's seed key uses.

Spec: 05 §2.3 (run-id grammar), 05 §2.4 and pr:2071-2076 (cell positions), 02 §7.3 (the seed
rule); digest 05 §1.1-§1.2; plan rulings R3 (cell integers) and R4 (the ``-shape`` suffix).
Phase 3: the ``-mb`` group (rulings X6; digest C G-14) and the post-G3 positions read from
``results/cells.csv`` (X3, RD-D5; plan R19).

Run ids
-------
``run_id := {phase}-{dataset}-{backbone}-{arm}-s{seed}[-{suffix}][-mb{128|64}]`` (05:115). The
suffix list is closed:

* ``lrA``/``lrB``/``lrC``: tuning points; they never produce endpoint rows.
* ``mulo``/``muhi``: the G2 smoke pair.
* ``shape``: P1's shape pass. Without it, its (b1, sup) runs would collide with the Arm S
  plateau pilots (ruling R4).

The final ``-mb128``/``-mb64`` group is P1's micro-batch fallback after an OOM at 256 (X6): a
re-run of the base id at a smaller forward chunk. It is legal for p1 only, and it is optional
and last, so every id without it parses exactly as before. An mb id keeps its base id's kind,
seed key and horizon; only ``trainer.micro_batch`` differs (``runner.resolve`` checks it).

A run id never changes: a crashed run resumes under the same id and the same seed.
``RunId`` checks the grammar when it is built, so every ``RunId`` that exists is a valid one.

Cell integers (``seed_cell_int``)
---------------------------------
The seed key (``utils.seeding``) needs an integer per cell. Two schemes, kept disjoint on
purpose:

* **Grid phases p2-p7**: the cell's 0-based row index in ``results/cells.csv``, which G3 writes
  sorted by ``cell_id`` in byte order, over the full 26-row list *after* any swap and *before*
  any drop (pr:2071-2074; RD-D5, below). Dropping a cell never renumbers the others: a dropped
  cell keeps its row (R19). Before G3 there is no ``cells.csv``, and the position is the one in
  the byte-sorted pre-G3 list of 26 cells (24 primaries plus the ``cifar100__b1`` /
  ``cifar100__b3`` anchors). Always call ``grid_cell_positions`` on ``GRID_CELLS_PRE_G3``,
  never on a filtered list.
* **P1**: ``1000 + the 0-based data row of prereg/predictions-v1.csv``. That file is frozen at
  G1 and covers every P1 training cell. The +1000 keeps P1 keys away from grid positions 0-25,
  so a P1 run never replays a grid run's streams. The smoke pair trains on ``cifar100__b1``
  data and keys on that row (1009). Its two runs therefore share init, data order and masks,
  and differ only in gain (ruling R3).

Paths resolve against the repository root, never the working directory: a run child's cwd is
its run directory.
"""

import csv
import itertools
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

PHASES = ("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7")
ARMS = ("jepa", "sup", "rand")
BACKBONES = ("b1", "b2", "b3")
SUFFIXES = ("lrA", "lrB", "lrC", "mulo", "muhi", "shape")
SMOKE_SUFFIXES = ("mulo", "muhi")
SMOKE_CELL = "cifar100__b1"  # the smoke pair trains on the anchor's data (ruling R3)
GRID_ANCHORS = ("cifar100__b1", "cifar100__b3")  # the two anchor cells in the 26-row list
P1_CELL_BASE = 1000

CELLS_CSV = REPO_ROOT / "results/cells.csv"  # written by G3 (Task 23); absent before it

# Groups: phase, dataset, backbone, arm, seed, suffix, micro-batch. The leading lookahead makes
# the -mb group p1-only in the pattern itself, so a bare ``RUN_ID_RE.fullmatch`` (queue.py,
# preflight.py, run.py) and ``RunId`` agree on what an id is.
RUN_ID_RE: re.Pattern = re.compile(
    r"^(?!p[02-7]-.*-mb(?:128|64)$)"
    r"(p[0-7])-([a-z0-9]+)-(b[123])-(jepa|sup|rand)-s([0-4])"
    r"(?:-(lrA|lrB|lrC|mulo|muhi|shape))?(?:-mb(128|64))?$"
)


@dataclass(frozen=True)
class RunId:
    """One run's identity; ``str(run)`` is its run id. ``micro_batch`` is the p1-only ``-mb``
    group (None for every other id)."""

    phase: str
    dataset: str
    backbone: str
    arm: str
    seed: int
    suffix: str | None = None
    micro_batch: int | None = None

    def __post_init__(self) -> None:
        # Round-trip through the grammar: a field holding a "-" or an empty suffix would give
        # a string that parses back into different fields.
        ok = type(self.seed) is int  # not bool, not "0"
        ok = ok and (self.micro_batch is None or type(self.micro_batch) is int)
        m = RUN_ID_RE.fullmatch(str(self)) if ok else None
        mb = None if self.micro_batch is None else str(self.micro_batch)
        fields = (
            self.phase,
            self.dataset,
            self.backbone,
            self.arm,
            str(self.seed),
            self.suffix,
            mb,
        )
        if m is None or m.groups() != fields:
            raise ValueError(f"not a valid run id: {self!r}")

    @property
    def cell_id(self) -> str:
        return f"{self.dataset}__{self.backbone}"

    def __str__(self) -> str:
        s = f"{self.phase}-{self.dataset}-{self.backbone}-{self.arm}-s{self.seed}"
        if self.suffix is not None:
            s += f"-{self.suffix}"
        if self.micro_batch is not None:
            s += f"-mb{self.micro_batch}"
        return s


def parse_run_id(s: str) -> RunId:
    """Parse a run id; ``ValueError`` if it is not in the grammar (05 §2.3)."""
    # fullmatch, because "$" alone also matches before a trailing newline
    m = RUN_ID_RE.fullmatch(s)
    if m is None:
        raise ValueError(f"not a valid run id: {s!r}")
    phase, dataset, backbone, arm, seed, suffix, mb = m.groups()
    return RunId(phase, dataset, backbone, arm, int(seed), suffix, None if mb is None else int(mb))


def _repo_path(path: Path | str) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _prediction_table(path: Path | str) -> list[dict[str, str]]:
    path = _repo_path(path)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        table = list(reader)
        header = reader.fieldnames or []
    if "cell_id" not in header:
        raise ValueError(f"{path}: no cell_id column (header {header})")
    seen: set[str] = set()
    for row in table:
        if row["cell_id"] in seen:
            raise ValueError(f"{path}: cell_id {row['cell_id']!r} appears twice")
        seen.add(row["cell_id"])
    return table


def prediction_rows(path: Path | str = Path("prereg/predictions-v1.csv")) -> list[str]:
    """The ``cell_id`` column of the frozen P0 predictions, in file order. A relative ``path``
    resolves against the repository root."""
    return [row["cell_id"] for row in _prediction_table(path)]


def p1_cell_int(cell_id: str, rows: Sequence[str]) -> int:
    """``1000 + rows.index(cell_id)``, the P1 cell integer (ruling R3)."""
    try:
        return P1_CELL_BASE + list(rows).index(cell_id)
    except ValueError:
        raise ValueError(f"cell {cell_id!r} is not a row of the P0 predictions") from None


def grid_cell_positions(cells: Iterable[str]) -> dict[str, int]:
    """``{cell: position}`` over ``sorted(cells)``. For ASCII cell ids, str order is byte order.

    Call it on ``GRID_CELLS_PRE_G3`` only. A filtered list renumbers the later cells (pr:2074).
    """
    ordered = sorted(cells)
    if len(set(ordered)) != len(ordered):
        raise ValueError(f"duplicate cell ids in {ordered}")
    return {cell: i for i, cell in enumerate(ordered)}


def _grid_cells_pre_g3() -> tuple[str, ...]:
    table = _prediction_table(Path("prereg/predictions-v1.csv"))
    roles = {row["cell_id"]: row["role"] for row in table}
    cells = [c for c, role in roles.items() if role == "primary"]
    for anchor in GRID_ANCHORS:
        if roles.get(anchor) != "anchor":
            raise RuntimeError(f"{anchor} is not an anchor row of the P0 predictions")
        cells.append(anchor)
    if len(cells) != 26:
        raise RuntimeError(f"expected 26 pre-G3 grid cells (24 primary + 2 anchor): {cells}")
    return tuple(sorted(cells))


GRID_CELLS_PRE_G3: tuple[str, ...] = _grid_cells_pre_g3()


def read_cell_positions(cells_csv: Path) -> dict[str, int]:
    """``{cell_id: position}`` from G3's ``cells.csv``, checked (RD-D5).

    RD-D5 [frozen reading] (X3; D G-5 over C G-1): a grid cell's position is "its 0-based row
    index in ``results/cells.csv``, sorted by ``cell_id`` in byte order" (pr:2071-2074), over
    the 26-row list after any G3 swap and before any drop. A swapped-in dataset therefore
    re-sorts with the rest (adult -> higgs puts ``higgs__b1`` at 14), rather than inheriting
    the replaced slot's positions. The file states it in an explicit ``position`` column, and
    three things must agree, or this raises ``ValueError``:

    * exactly 26 rows (R19: an L1-dropped cell keeps its row, with ``in_grid=false``);
    * the rows in strictly increasing byte order of ``cell_id`` (so no duplicates);
    * each ``position`` is its row index, written as a plain decimal.

    Extra columns are not read here. A relative path resolves against the repository root.
    """
    path = _repo_path(cells_csv)
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        table = list(reader)
        header = reader.fieldnames or []
    if missing := [c for c in ("position", "cell_id") if c not in header]:
        raise ValueError(f"{path}: no column(s) {missing} (header {header})")
    want = len(GRID_CELLS_PRE_G3)
    if len(table) != want:
        raise ValueError(
            f"{path}: {len(table)} rows, want {want}: the post-swap, pre-drop list (R19)"
        )
    cells = [row["cell_id"] for row in table]
    keys = [c.encode("utf-8") for c in cells]
    if any(a >= b for a, b in itertools.pairwise(keys)):
        raise ValueError(f"{path}: rows are not in strictly increasing byte order of cell_id")
    for i, row in enumerate(table):
        if row["position"] != str(i):
            raise ValueError(
                f"{path}: {row['cell_id']} has position {row['position']!r}, but its row index "
                f"in byte order is {i}"
            )
    return {cell: i for i, cell in enumerate(cells)}


def seed_cell_int(
    run: RunId, rows: Sequence[str] | None = None, *, cells_csv: Path | None = None
) -> int:
    """The ``cell`` slot of ``run``'s seed key (module docstring, "Cell integers").

    * p1: smoke runs (``-mulo``/``-muhi``) key on ``p1_cell_int("cifar100__b1")``; every other
      P1 run keys on its own cell's ``p1_cell_int``, an mb id on its base id's. ``rows``
      defaults to ``prediction_rows()``.
    * p2-p7: ``read_cell_positions(cells_csv)[run.cell_id]`` when ``cells_csv`` exists (G3 has
      run; RD-D5), else the cell's position in ``GRID_CELLS_PRE_G3``. Either way a cell
      outside the list raises (C §6 item 4: ``sc35b`` before G3). ``rows`` is unused there.
      ``cells_csv`` None means ``CELLS_CSV``, read here at call time: this is the one place the
      default path is resolved, so every caller passing None (the resolver does) sees the same
      file.
    * p0 trains nothing, so it has no seed key.
    """
    if run.phase == "p1":
        rows = prediction_rows() if rows is None else rows
        if run.suffix in SMOKE_SUFFIXES:
            if run.cell_id != SMOKE_CELL:
                raise ValueError(f"{run}: smoke runs train on {SMOKE_CELL} only")
            return p1_cell_int(SMOKE_CELL, rows)
        return p1_cell_int(run.cell_id, rows)
    if run.phase == "p0":
        raise ValueError(f"{run}: p0 has no training runs, hence no seed key")
    path = _repo_path(CELLS_CSV if cells_csv is None else cells_csv)
    if path.exists():  # a directory there fails loudly in the read, never falls back
        positions, where = read_cell_positions(path), f"the 26 cells of {path}"
    else:
        positions, where = grid_cell_positions(GRID_CELLS_PRE_G3), "the 26 pre-G3 grid cells"
    if run.cell_id not in positions:
        raise ValueError(f"{run}: {run.cell_id!r} is not one of {where}")
    return positions[run.cell_id]
