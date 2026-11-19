"""Synthetic ``results/cells.csv`` files, shared by the runner tests (plan Task 2).

G3 writes the real file: one row per grid cell, byte-sorted by ``cell_id``, post-swap and
pre-drop, with ``position`` = the 0-based row index (RD-D5, X3). ``plan.read_cell_positions``
reads it, and until it exists ``plan.seed_cell_int`` falls back to ``GRID_CELLS_PRE_G3``. These
files let a test stand in for G3 without touching the real path. Import as
``from fixtures.cells import write_cells`` (``tests/`` is on ``sys.path``: it holds
``conftest.py`` and no ``__init__.py``).
"""

import csv
from collections.abc import Iterable
from pathlib import Path

COLUMNS = ("position", "cell_id", "dataset", "backbone", "in_grid")


def write_cells(
    path: Path, cells: Iterable[str], *, positions: Iterable[int | str] | None = None
) -> Path:
    """Write ``cells`` as a cells.csv at ``path``; return ``path``.

    With no ``positions``, the rows are byte-sorted and numbered 0, 1, ... (a well-formed file, as
    G3 writes it). With ``positions``, the rows keep the given order and take those numbers, so a
    test can write a malformed file (unsorted rows, or a position that is not the row index).
    """
    ordered = list(cells) if positions is not None else sorted(cells, key=str.encode)
    positions = range(len(ordered)) if positions is None else positions
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for pos, cell in zip(positions, ordered, strict=True):
            dataset, backbone = cell.split("__")
            w.writerow((pos, cell, dataset, backbone, "true"))
    return path
