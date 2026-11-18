"""Run identity and the integer cell id each run's seed key uses.

Spec: 05 §2.3 (run-id grammar), 05 §2.4 and pr:2071-2076 (cell positions), 02 §7.3 (the seed
rule); digest 05 §1.1-§1.2; plan rulings R3 (cell integers) and R4 (the ``-shape`` suffix).

Run ids
-------
``run_id := {phase}-{dataset}-{backbone}-{arm}-s{seed}[-{suffix}]`` (05:115). The suffix list is
closed:

* ``lrA``/``lrB``/``lrC``: tuning points; they never produce endpoint rows.
* ``mulo``/``muhi``: the G2 smoke pair.
* ``shape``: P1's shape pass. Without it, its (b1, sup) runs would collide with the Arm S
  plateau pilots (ruling R4).

A run id never changes: a crashed run resumes under the same id and the same seed.
``RunId`` checks the grammar when it is built, so every ``RunId`` that exists is a valid one.

Cell integers (``seed_cell_int``)
---------------------------------
The seed key (``utils.seeding``) needs an integer per cell. Two schemes, kept disjoint on
purpose:

* **Grid phases p2-p7**: the cell's 0-based position in the byte-sorted pre-G3 list of 26
  cells (24 primaries plus the ``cifar100__b1`` / ``cifar100__b3`` anchors). The positions are
  fixed *over the full list, before any gate-3 drop*, so dropping a cell never renumbers the
  others (pr:2071-2074). Always call ``grid_cell_positions`` on ``GRID_CELLS_PRE_G3``, never on
  a filtered list.
* **P1**: ``1000 + the 0-based data row of prereg/predictions-v1.csv``. That file is frozen at
  G1 and covers every P1 training cell. The +1000 keeps P1 keys away from grid positions 0-25,
  so a P1 run never replays a grid run's streams. The smoke pair trains on ``cifar100__b1``
  data and keys on that row (1009). Its two runs therefore share init, data order and masks,
  and differ only in gain (ruling R3).

Paths resolve against the repository root, never the working directory: a run child's cwd is
its run directory.
"""

import csv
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

RUN_ID_RE: re.Pattern = re.compile(
    r"^(p[0-7])-([a-z0-9]+)-(b[123])-(jepa|sup|rand)-s([0-4])(?:-(lrA|lrB|lrC|mulo|muhi|shape))?$"
)


@dataclass(frozen=True)
class RunId:
    """One run's identity; ``str(run)`` is its run id."""

    phase: str
    dataset: str
    backbone: str
    arm: str
    seed: int
    suffix: str | None = None

    def __post_init__(self) -> None:
        # Round-trip through the grammar: a field holding a "-" or an empty suffix would give
        # a string that parses back into different fields.
        ok = type(self.seed) is int  # not bool, not "0"
        m = RUN_ID_RE.fullmatch(str(self)) if ok else None
        fields = (self.phase, self.dataset, self.backbone, self.arm, str(self.seed), self.suffix)
        if m is None or m.groups() != fields:
            raise ValueError(f"not a valid run id: {self!r}")

    @property
    def cell_id(self) -> str:
        return f"{self.dataset}__{self.backbone}"

    def __str__(self) -> str:
        base = f"{self.phase}-{self.dataset}-{self.backbone}-{self.arm}-s{self.seed}"
        return base if self.suffix is None else f"{base}-{self.suffix}"


def parse_run_id(s: str) -> RunId:
    """Parse a run id; ``ValueError`` if it is not in the grammar (05 §2.3)."""
    # fullmatch, because "$" alone also matches before a trailing newline
    m = RUN_ID_RE.fullmatch(s)
    if m is None:
        raise ValueError(f"not a valid run id: {s!r}")
    phase, dataset, backbone, arm, seed, suffix = m.groups()
    return RunId(phase, dataset, backbone, arm, int(seed), suffix)


def _prediction_table(path: Path | str) -> list[dict[str, str]]:
    path = Path(path)
    path = path if path.is_absolute() else REPO_ROOT / path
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


def seed_cell_int(run: RunId, rows: Sequence[str]) -> int:
    """The ``cell`` slot of ``run``'s seed key (module docstring, "Cell integers").

    * p1: smoke runs (``-mulo``/``-muhi``) key on ``p1_cell_int("cifar100__b1")``; every other
      P1 run keys on its own cell's ``p1_cell_int``.
    * p2-p7: the cell's position in ``GRID_CELLS_PRE_G3``. ``rows`` is unused there.
    * p0 trains nothing, so it has no seed key.
    """
    if run.phase == "p1":
        if run.suffix in SMOKE_SUFFIXES:
            if run.cell_id != SMOKE_CELL:
                raise ValueError(f"{run}: smoke runs train on {SMOKE_CELL} only")
            return p1_cell_int(SMOKE_CELL, rows)
        return p1_cell_int(run.cell_id, rows)
    if run.phase == "p0":
        raise ValueError(f"{run}: p0 has no training runs, hence no seed key")
    positions = grid_cell_positions(GRID_CELLS_PRE_G3)
    if run.cell_id not in positions:
        raise ValueError(f"{run}: {run.cell_id!r} is not one of the 26 pre-G3 grid cells")
    return positions[run.cell_id]
