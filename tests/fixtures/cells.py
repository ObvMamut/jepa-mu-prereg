"""Synthetic ``results/cells.csv`` files, shared by the runner tests (plan Task 2).

G3 writes the real file (``runner.grid.cells_rows``, Task 23): one row per grid cell,
byte-sorted by ``cell_id``, post-swap and pre-drop, with ``position`` = the 0-based row index
(RD-D5, X3) and ``domain`` (R19: the anchors are the rows with ``domain == "anchor"``, and
``in_grid=false``). ``plan.read_cell_positions`` reads it, and until it exists
``plan.seed_cell_int`` falls back to ``GRID_CELLS_PRE_G3``. These files carry the leading
identity columns only, enough for the readers of positions, ``domain`` and ``in_grid``; they let a
test stand in for G3 without touching the real path. Import as
``from fixtures.cells import write_cells`` (``tests/`` is on ``sys.path``: it holds
``conftest.py`` and no ``__init__.py``).
"""

import csv
from collections.abc import Iterable
from pathlib import Path

from jepa_mu.analysis.frozen import load_predictions
from jepa_mu.runner.plan import GRID_ANCHORS

COLUMNS = ("position", "cell_id", "domain", "dataset", "backbone", "in_grid")
_DOMAIN = {r["cell_id"]: r["domain"] for r in load_predictions()}


def write_cells(
    path: Path, cells: Iterable[str], *, positions: Iterable[int | str] | None = None
) -> Path:
    """Write ``cells`` as a cells.csv at ``path``; return ``path``.

    With no ``positions``, the rows are byte-sorted and numbered 0, 1, ... (a well-formed file, as
    G3 writes it). With ``positions``, the rows keep the given order and take those numbers, so a
    test can write a malformed file (unsorted rows, or a position that is not the row index).
    ``domain`` is the filed predictions' (empty for a cell they do not have); the two anchors are
    ``in_grid=false``, every other cell ``true``.
    """
    ordered = list(cells) if positions is not None else sorted(cells, key=str.encode)
    positions = range(len(ordered)) if positions is None else positions
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for pos, cell in zip(positions, ordered, strict=True):
            dataset, backbone = cell.split("__")
            in_grid = "false" if cell in GRID_ANCHORS else "true"
            w.writerow((pos, cell, _DOMAIN.get(cell, ""), dataset, backbone, in_grid))
    return path
