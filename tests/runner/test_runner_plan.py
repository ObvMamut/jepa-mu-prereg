"""Run identity (05 §2.3), P1 cell integers (ruling R3) and pre-G3 grid positions (05 §1.2).

Spec: digest 05 §1.1-§1.2; rulings R3 (P1 cell int = 1000 + predictions row; smoke keys on
``cifar100__b1``; grid = 26-row byte-order positions) and R4 (the ``-shape`` suffix).
"""

from pathlib import Path

import pytest

from jepa_mu.runner import plan
from jepa_mu.runner.plan import (
    ARMS,
    BACKBONES,
    GRID_CELLS_PRE_G3,
    PHASES,
    SUFFIXES,
    RunId,
    grid_cell_positions,
    p1_cell_int,
    parse_run_id,
    prediction_rows,
    seed_cell_int,
)

REPO = Path(__file__).resolve().parents[2]
PREDICTIONS = REPO / "prereg" / "predictions-v1.csv"


@pytest.fixture(scope="module")
def rows() -> list[str]:
    return prediction_rows()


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


def test_grid_positions(rows):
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
            assert seed_cell_int(run, rows) == pos[cell]


def test_grid_positions_reject_duplicates():
    with pytest.raises(ValueError):
        grid_cell_positions(["adult__b1", "adult__b1"])


def test_seed_cell_int_refuses_non_training_cells(rows):
    with pytest.raises(ValueError):
        seed_cell_int(parse_run_id("p0-forda-b1-jepa-s0"), rows)  # P0 trains nothing
    with pytest.raises(ValueError, match="aloi__b1"):
        seed_cell_int(parse_run_id("p2-aloi-b1-jepa-s0"), rows)  # an alternate, not a grid cell
