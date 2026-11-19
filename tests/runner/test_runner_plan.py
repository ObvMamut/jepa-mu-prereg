"""Run identity (05 §2.3), P1 cell integers (ruling R3) and grid positions (05 §1.2, RD-D5).

Spec: digest 05 §1.1-§1.2; rulings R3 (P1 cell int = 1000 + predictions row; smoke keys on
``cifar100__b1``; grid = 26-row byte-order positions) and R4 (the ``-shape`` suffix). Phase 3:
the p1-only ``-mb`` group (X6, C G-14, C §6 item 13) and the ``cells.csv`` positions after a G3
swap (X3, RD-D5, R19; C §6 items 3-4, D T-12).
"""

import csv
import inspect
import re
from pathlib import Path

import pytest

from jepa_mu.runner import plan
from jepa_mu.runner.plan import (
    ARMS,
    BACKBONES,
    CELLS_CSV,
    GRID_CELLS_PRE_G3,
    PHASES,
    REPO_ROOT,
    SUFFIXES,
    RunId,
    grid_cell_positions,
    p1_cell_int,
    parse_run_id,
    prediction_rows,
    read_cell_positions,
    seed_cell_int,
)

REPO = Path(__file__).resolve().parents[2]
PREDICTIONS = REPO / "prereg" / "predictions-v1.csv"
# The grammar as it stood before the -mb group (plan.py at 79adaa8), to prove P1 ids unchanged.
RUN_ID_RE_P1 = re.compile(
    r"^(p[0-7])-([a-z0-9]+)-(b[123])-(jepa|sup|rand)-s([0-4])(?:-(lrA|lrB|lrC|mulo|muhi|shape))?$"
)


@pytest.fixture(scope="module")
def rows() -> list[str]:
    return prediction_rows()


@pytest.fixture
def no_cells(tmp_path) -> Path:
    """A ``cells.csv`` path that does not exist: the pre-G3 fallback, whatever the repo holds."""
    return tmp_path / "absent" / "cells.csv"


# --------------------------------------------------------------------------- run-id grammar

GOOD = [
    "p1-forda-b1-jepa-s0",
    "p1-cifar100-b1-jepa-s0-mulo",
    "p2-elecdev-b3-sup-s4",
    "p2-elecdev-b3-jepa-s0-lrA",
    "p1-sc35-b2-sup-s0-shape",
]
BAD = [
    "p1-ForDA-b1-jepa-s0",  # dataset slugs are [a-z0-9]+
    "p2-elecdev-b3-jepa-s0-lrD",  # closed suffix list
    "p1-forda-b1-jepa-s0-foo",
    "p1-forda-b1-jepa-s5",  # seeds 0..4
    "p1-forda-b4-jepa-s0",  # backbones b1..b3
    "p8-forda-b1-jepa-s0",  # phases p0..p7
    "p1-forda-b1-jepa-s0\n",  # `$` alone would accept a trailing newline
    "p1-forda-b1-jepa-s0-",
    "p1-forda-b1-knn-s0",
    "p1-for_da-b1-jepa-s0",
]


def test_constants():
    assert PHASES == ("p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7")
    assert ARMS == ("jepa", "sup", "rand")
    assert BACKBONES == ("b1", "b2", "b3")
    assert SUFFIXES == ("lrA", "lrB", "lrC", "mulo", "muhi", "shape")


def test_run_id_grammar():
    for s in GOOD:
        r = parse_run_id(s)
        assert str(r) == s
        assert plan.RUN_ID_RE.fullmatch(s)
    for s in BAD:
        with pytest.raises(ValueError):
            parse_run_id(s)
    r = parse_run_id("p2-elecdev-b3-jepa-s0-lrA")
    assert r == RunId("p2", "elecdev", "b3", "jepa", 0, "lrA")
    assert r.cell_id == "elecdev__b3"
    assert parse_run_id("p1-forda-b1-jepa-s0").suffix is None


@pytest.mark.parametrize(
    "fields",
    [
        ("p1", "forda-b1", "b1", "jepa", 0, None),  # a field that smuggles in a separator
        ("p1", "forda", "b1", "jepa", 0, ""),  # empty suffix is not "no suffix"
        ("p1", "forda", "b1", "jepa", 5, None),
        ("p1", "forda", "b1", "jepa", "0", None),
        ("p1", "forda", "b1", "jepa", True, None),
    ],
)
def test_run_id_constructor_validates(fields):
    with pytest.raises(ValueError):
        RunId(*fields)


# --------------------------------------------------------------------------- predictions rows


def test_prediction_rows_file_order(rows):
    assert len(rows) == 77
    assert rows[0] == "adult__b1"
    assert rows[9] == "cifar100__b1"
    assert rows[-1] == "wafer__b3"
    assert len(set(rows)) == 77


def test_prediction_rows_ignore_the_working_directory(tmp_path, monkeypatch, rows):
    monkeypatch.chdir(tmp_path)  # a run child's cwd is its run dir, not the repo
    assert prediction_rows() == rows
    assert prediction_rows(PREDICTIONS) == rows


def test_prediction_rows_reject_bad_files(tmp_path):
    dup = tmp_path / "dup.csv"
    dup.write_text("cell_id,role\nadult__b1,primary\nadult__b1,primary\n", encoding="utf-8")
    with pytest.raises(ValueError, match="adult__b1"):
        prediction_rows(dup)
    nocol = tmp_path / "nocol.csv"
    nocol.write_text("cell,role\nadult__b1,primary\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cell_id"):
        prediction_rows(nocol)


# --------------------------------------------------------------------------- P1 cell ints


def test_p1_cell_ints(rows):
    assert p1_cell_int("cifar100__b1", rows) == 1009
    assert p1_cell_int("adult__b1", rows) == 1000
    assert p1_cell_int("forda__b1", rows) == 1035
    assert p1_cell_int("sc35__b2", rows) == 1057
    ints = [p1_cell_int(c, rows) for c in rows]
    assert all(i >= 1000 for i in ints)  # disjoint from the grid positions 0..25
    assert len(set(ints)) == len(rows)
    mulo = seed_cell_int(parse_run_id("p1-cifar100-b1-jepa-s0-mulo"), rows)
    muhi = seed_cell_int(parse_run_id("p1-cifar100-b1-jepa-s0-muhi"), rows)
    assert mulo == muhi == 1009  # the smoke pair differs only in gain
    assert seed_cell_int(parse_run_id("p1-forda-b1-jepa-s0"), rows) == 1035
    assert seed_cell_int(parse_run_id("p1-sc35-b2-sup-s0-shape"), rows) == 1057
    assert seed_cell_int(parse_run_id("p1-cifar100-b3-jepa-s0-shape"), rows) == 1011


def test_p1_cell_int_unknown_cell(rows):
    with pytest.raises(ValueError, match="nosuch__b1"):
        p1_cell_int("nosuch__b1", rows)
    with pytest.raises(ValueError):
        seed_cell_int(parse_run_id("p1-nosuch-b1-jepa-s0"), rows)


def test_smoke_suffix_only_on_the_anchor_b1_cell(rows):
    with pytest.raises(ValueError, match="cifar100__b1"):
        seed_cell_int(parse_run_id("p1-forda-b1-jepa-s0-mulo"), rows)


# --------------------------------------------------------------------------- grid positions


def test_grid_cells_pre_g3(rows):
    assert len(GRID_CELLS_PRE_G3) == 26
    assert list(GRID_CELLS_PRE_G3) == sorted(GRID_CELLS_PRE_G3)
    assert list(GRID_CELLS_PRE_G3) == sorted(GRID_CELLS_PRE_G3, key=lambda c: c.encode())
    assert "cifar100__b2" not in GRID_CELLS_PRE_G3
    assert {"cifar100__b1", "cifar100__b3"} <= set(GRID_CELLS_PRE_G3)
    assert set(GRID_CELLS_PRE_G3) <= set(rows)


def test_grid_positions(rows, no_cells):
    pos = grid_cell_positions(GRID_CELLS_PRE_G3)
    assert pos["adult__b1"] == 0
    assert pos["cifar100__b1"] == 6
    assert pos["cifar100__b3"] == 7
    assert pos["pendigits__b1"] == 20
    assert pos["sc35__b3"] == 25
    assert sorted(pos.values()) == list(range(26))
    # A gate-3 drop must not renumber: positions from a filtered list would shift.
    without_jannis = [c for c in GRID_CELLS_PRE_G3 if not c.startswith("jannis__")]
    assert grid_cell_positions(without_jannis)["pendigits__b1"] == 17
    # so seed_cell_int keys every grid phase on the full pre-G3 list
    for phase in PHASES[2:]:
        for cell in GRID_CELLS_PRE_G3:
            dataset, backbone = cell.split("__")
            run = parse_run_id(f"{phase}-{dataset}-{backbone}-jepa-s0")
            assert seed_cell_int(run, rows, cells_csv=no_cells) == pos[cell]


def test_grid_positions_reject_duplicates():
    with pytest.raises(ValueError):
        grid_cell_positions(["adult__b1", "adult__b1"])


def test_seed_cell_int_refuses_non_training_cells(rows, no_cells):
    with pytest.raises(ValueError):
        seed_cell_int(parse_run_id("p0-forda-b1-jepa-s0"), rows)  # P0 trains nothing
    with pytest.raises(ValueError, match="aloi__b1"):  # an alternate, not a pre-G3 grid cell
        seed_cell_int(parse_run_id("p2-aloi-b1-jepa-s0"), rows, cells_csv=no_cells)


# --------------------------------------------------------------------------- the -mb group


def test_run_id_mb_group(rows):
    # C §6 item 13 (G-14; X6): the P1 micro-batch fallback, one optional final group, p1 only
    r = parse_run_id("p1-forda-b1-jepa-s0-mb128")
    assert (r.micro_batch, r.suffix) == (128, None)
    assert str(r) == "p1-forda-b1-jepa-s0-mb128"
    assert r == RunId("p1", "forda", "b1", "jepa", 0, None, 128)
    r = parse_run_id("p1-forda-b2-sup-s0-shape-mb64")
    assert (r.suffix, r.micro_batch) == ("shape", 64)
    assert str(r) == "p1-forda-b2-sup-s0-shape-mb64"
    for bad in (
        "p2-forda-b1-jepa-s0-mb128",  # p1 only
        "p2-forda-b1-jepa-s0-lrA-mb64",
        "p1-forda-b1-jepa-s0-mb256",  # 128 or 64
        "p1-forda-b1-jepa-s0-mb128-shape",  # the mb group comes last
        "p1-forda-b1-jepa-s0-mb",
        "p1-forda-b1-jepa-s0-mb128\n",
    ):
        assert plan.RUN_ID_RE.fullmatch(bad) is None, bad  # queue.py/preflight.py see the same
        with pytest.raises(ValueError):
            parse_run_id(bad)
    for fields in (
        ("p2", "forda", "b1", "jepa", 0, None, 128),
        ("p1", "forda", "b1", "jepa", 0, None, 256),
        ("p1", "forda", "b1", "jepa", 0, None, True),
        ("p1", "forda", "b1", "jepa", 0, None, "128"),
    ):
        with pytest.raises(ValueError):
            RunId(*fields)
    # an mb id keys like its base id (G-14): same seed key, so same init, data order and masks
    for mb_id in ("p1-forda-b1-jepa-s0-mb128", "p1-cifar100-b1-jepa-s0-mulo-mb64"):
        base = parse_run_id(mb_id.rsplit("-", 1)[0])
        assert seed_cell_int(parse_run_id(mb_id), rows) == seed_cell_int(base, rows)


def _committed_p1_ids() -> list[str]:
    ids = {p.stem for p in (REPO / "configs" / "runs").glob("p1-*.yaml")}
    for q in sorted((REPO / "configs" / "queues").glob("p1*.csv")):
        with q.open(newline="", encoding="utf-8") as f:
            ids |= {row["run_id"] for row in csv.DictReader(f) if row["kind"] == "train"}
    return sorted(ids)


def test_p1_ids_unchanged(rows):
    ids = _committed_p1_ids()
    assert len(ids) == 51
    for s in ids:
        r = parse_run_id(s)
        assert r.micro_batch is None and str(r) == s
        old = RUN_ID_RE_P1.fullmatch(s).groups()  # what the pre-Phase-3 grammar parsed
        assert (r.phase, r.dataset, r.backbone, r.arm, str(r.seed), r.suffix) == old
        assert r == RunId(old[0], old[1], old[2], old[3], int(old[4]), old[5])
        assert seed_cell_int(r) == seed_cell_int(r, rows)  # rows default to the predictions


# --------------------------------------------------------------------------- RD-D5 positions


def _swap(cells, old: str, new: str) -> list[str]:
    """``cells`` with dataset ``old`` replaced by ``new`` in every backbone (a G3 swap)."""
    out = [c.replace(f"{old}__", f"{new}__") if c.startswith(f"{old}__") else c for c in cells]
    assert out != list(cells)
    return out


def _write_cells(path: Path, cells, *, positions=None) -> Path:
    """A ``cells.csv`` as Task 23 writes it (byte-sorted rows, ``position`` = row index), cut
    to the columns positions need. With ``positions`` given, ``cells`` keeps its order and the
    column is written as given."""
    ordered = list(cells) if positions is not None else sorted(cells, key=str.encode)
    positions = range(len(ordered)) if positions is None else positions
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("position", "cell_id", "dataset", "backbone", "in_grid"))
        for pos, cell in zip(positions, ordered, strict=True):
            dataset, backbone = cell.split("__")
            w.writerow((pos, cell, dataset, backbone, "true"))
    return path


BASE_POSITIONS = {  # C §6 item 3
    "adult__b1": 0,
    "audiomnist__b1": 3,
    "cifar100__b1": 6,
    "cifar100__b3": 7,
    "elecdev__b1": 8,
    "forda__b1": 11,
    "helena__b1": 14,
    "jannis__b3": 19,
    "pendigits__b2": 21,
    "sc35__b3": 25,
}


def test_positions_base(rows, tmp_path, no_cells):
    written = read_cell_positions(_write_cells(tmp_path / "cells.csv", GRID_CELLS_PRE_G3))
    assert written == grid_cell_positions(GRID_CELLS_PRE_G3)  # no swap: the file = the fallback
    for cells_csv in (no_cells, tmp_path / "cells.csv"):
        for cell, want in BASE_POSITIONS.items():
            dataset, backbone = cell.split("__")
            run = parse_run_id(f"p2-{dataset}-{backbone}-jepa-s0")
            assert seed_cell_int(run, rows, cells_csv=cells_csv) == want, cell
        sweep = seed_cell_int(parse_run_id("p2-forda-b1-jepa-s0-lrB"), cells_csv=cells_csv)
        final = seed_cell_int(parse_run_id("p2-forda-b1-jepa-s0"), cells_csv=cells_csv)
        assert sweep == final == 11  # a sweep point keys like its cell's finals
    assert CELLS_CSV == REPO_ROOT / "results" / "cells.csv"


def test_rd_d5_positions_after_swap(tmp_path, no_cells):
    # RD-D5 (X3; D G-5 over C G-1): the 0-based row index of the byte-sorted, post-swap,
    # pre-drop 26-row cells.csv. D T-12's pinned values.
    def positions(name: str, old: str, new: str) -> dict[str, int]:
        cells = _swap(GRID_CELLS_PRE_G3, old, new)
        return read_cell_positions(_write_cells(tmp_path / f"{name}.csv", cells))

    sc = positions("sc", "sc35", "sc35b")
    assert [sc[f"sc35b__b{k}"] for k in (1, 2, 3)] == [23, 24, 25]
    hg = positions("hg", "adult", "higgs")
    assert (hg["higgs__b1"], hg["helena__b1"], hg["audiomnist__b1"]) == (14, 11, 0)
    # The reading this rejects (C G-1's slot inheritance) puts higgs__b1 at 0. D T-12 counts
    # the cells the two readings disagree on: adult->higgs 17, helena->aloi 14, sc35->sc35b 0.
    base = grid_cell_positions(GRID_CELLS_PRE_G3)
    for old, new, differ in (("adult", "higgs", 17), ("helena", "aloi", 14), ("sc35", "sc35b", 0)):
        got = positions(new, old, new)
        inherited = {c.replace(f"{old}__", f"{new}__"): i for c, i in base.items()}
        assert sum(got[c] != inherited[c] for c in got) == differ, (old, new)
    # C §6 item 4: 23 with the swapped file; raises without one (today's behaviour, pre-G3)
    run = parse_run_id("p4-sc35b-b1-jepa-s0")
    assert seed_cell_int(run, cells_csv=tmp_path / "sc.csv") == 23
    with pytest.raises(ValueError, match="sc35b__b1"):
        seed_cell_int(run, cells_csv=no_cells)
    with pytest.raises(ValueError, match="sc35__b1"):  # swapped out: not in the file any more
        seed_cell_int(parse_run_id("p4-sc35-b1-jepa-s0"), cells_csv=tmp_path / "sc.csv")
    params = inspect.signature(seed_cell_int).parameters
    assert list(params) == ["run", "rows", "cells_csv"]  # no slot map: one reading, no switch
    assert params["cells_csv"].kind is inspect.Parameter.KEYWORD_ONLY


def test_cells_csv_position_must_match_sort(tmp_path):
    cells = sorted(GRID_CELLS_PRE_G3, key=str.encode)
    good = read_cell_positions(_write_cells(tmp_path / "good.csv", cells, positions=range(26)))
    assert good == grid_cell_positions(cells)
    bad = {
        "permuted": (cells, [1, 0, *range(2, 26)]),  # the column is not the row index
        "unsorted": ([cells[1], cells[0], *cells[2:]], [1, 0, *range(2, 26)]),  # rows unsorted
        "padded": (cells, ["00", *range(1, 26)]),
        "25 rows": (cells[:25], range(25)),  # R19: an L1 drop keeps its row (in_grid=false)
        "27 rows": ([*cells, "zzz__b1"], range(27)),
        "duplicate": ([cells[0], *cells[:25]], range(26)),
    }
    for name, (cell_rows, column) in bad.items():
        path = _write_cells(tmp_path / f"{name}.csv", cell_rows, positions=column)
        with pytest.raises(ValueError):
            read_cell_positions(path)
    nocol = tmp_path / "nocol.csv"
    nocol.write_text("cell_id\n" + "".join(f"{c}\n" for c in cells), encoding="utf-8")
    with pytest.raises(ValueError, match="position"):
        read_cell_positions(nocol)
