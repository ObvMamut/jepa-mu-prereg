"""The refuse-and-manifest core of the config generators (Task 16; C G-14, D T-22).

Synthetic one-key configs: the core owns file handling, refusals and the manifest, not what a
config means. The P1 byte-identity tests, which run the real generators, live in
``test_runner_p1.py``.
"""

import hashlib
from pathlib import Path

import pytest

from jepa_mu.runner import genset
from jepa_mu.runner.genset import read_manifest, write_set

MANIFEST = "MANIFEST-p1.sha256"


def _cfgs(*ids: str) -> dict[str, dict]:
    return {i: {"run": {"run_id": i}, "lr": 0.001} for i in ids}


def _rows(*ids: str, kind: str = "train", cat: str = "row1/timing") -> list[dict[str, str]]:
    return [
        {"run_id": i, "kind": kind, "depends_on": "", "max_resumes": "3", "budget_category": cat}
        for i in ids
    ]


def _put(out: Path, phase: str, ids: list[str], *, append: bool = False, extra=()):
    return write_set(
        phase,
        _cfgs(*ids),
        [*extra, *_rows(*ids)],
        out_root=out,
        manifest=MANIFEST,
        append=append,
    )


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


@pytest.fixture
def out(tmp_path) -> Path:
    return tmp_path / "configs"


def test_write_set_writes_configs_queue_and_sorted_manifest(out):
    bench = {**_rows("p1-bench")[0], "kind": "bench", "max_resumes": "0"}
    written = _put(out, "p1x", ["p1-b-b1-jepa-s0", "p1-a-b1-jepa-s0"], extra=[bench])
    assert [p.name for p in written] == ["p1-b-b1-jepa-s0.yaml", "p1-a-b1-jepa-s0.yaml", "p1x.csv"]
    text = (out / "queues" / "p1x.csv").read_text("utf-8")
    assert text.splitlines()[:3] == [
        "order,run_id,kind,depends_on,max_resumes,budget_category",
        "0,p1-bench,bench,,0,row1/timing",
        "1,p1-b-b1-jepa-s0,train,,3,row1/timing",
    ]
    cfg = (out / "runs" / "p1-a-b1-jepa-s0.yaml").read_bytes()
    lines = (out / "runs" / MANIFEST).read_text("utf-8").splitlines()
    other = (out / "runs" / "p1-b-b1-jepa-s0.yaml").read_bytes()
    assert lines == [  # sha256sum format, paths relative to configs' parent, sorted
        f"{hashlib.sha256(cfg).hexdigest()}  configs/runs/p1-a-b1-jepa-s0.yaml",
        f"{hashlib.sha256(other).hexdigest()}  configs/runs/p1-b-b1-jepa-s0.yaml",
    ]
    snap = _tree(out)
    assert _put(out, "p1x", ["p1-b-b1-jepa-s0", "p1-a-b1-jepa-s0"], extra=[bench]) == []
    assert _tree(out) == snap  # a repeated call is a no-op, byte for byte


def test_refuses_an_id_in_any_other_phases_queue(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"])
    _put(out, "p1y", ["p1-b-b1-jepa-s0"])
    snap = _tree(out)
    with pytest.raises(ValueError, match="p1-a-b1-jepa-s0.*another phase"):
        _put(out, "p1z", ["p1-c-b1-jepa-s0", "p1-a-b1-jepa-s0"])
    with pytest.raises(ValueError, match="another phase"):  # even through append
        _put(out, "p1y", ["p1-a-b1-jepa-s0"], append=True)
    assert _tree(out) == snap  # all-or-nothing: p1-c was not written either


def test_a_bench_row_collides_too(out):
    """R-T16a: the collision covers every row id, whatever its kind and on either side."""
    bench = {**_rows("p1-rebench")[0], "kind": "bench", "max_resumes": "0"}
    _put(out, "p1x", ["p1-a-b1-jepa-s0"], extra=[bench])
    snap = _tree(out)
    with pytest.raises(ValueError, match="p1-rebench.*another phase"):  # bench against bench
        _put(out, "p1y", ["p1-b-b1-jepa-s0"], extra=[bench])
    clash = {**bench, "run_id": "p1-a-b1-jepa-s0"}
    with pytest.raises(ValueError, match="p1-a-b1-jepa-s0.*another phase"):  # bench vs train
        _put(out, "p1y", ["p1-b-b1-jepa-s0"], extra=[clash])
    with pytest.raises(ValueError, match="p1-rebench.*another phase"):  # train vs bench
        _put(out, "p1y", ["p1-rebench"])
    assert _tree(out) == snap


def test_one_queue_columns():
    from jepa_mu.runner import queue

    assert genset.QUEUE_COLUMNS is queue.QUEUE_COLUMNS
    assert genset.ROW_FIELDS == queue.QUEUE_COLUMNS[1:]


def test_refuses_a_changed_file_and_writes_nothing(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"])
    cfg = out / "runs" / "p1-a-b1-jepa-s0.yaml"
    cfg.write_bytes(cfg.read_bytes() + b"# edited\n")
    snap = _tree(out)
    with pytest.raises(FileExistsError, match="p1-a-b1-jepa-s0"):
        _put(out, "p1x", ["p1-a-b1-jepa-s0"])
    assert _tree(out) == snap
    cfg.write_bytes(cfg.read_bytes().removesuffix(b"# edited\n"))
    queue = out / "queues" / "p1x.csv"
    queue.write_text(queue.read_text("utf-8") + "9,p1-x,train,,3,row1/timing\n", encoding="utf-8")
    snap = _tree(out)
    with pytest.raises(FileExistsError, match="p1x.csv"):
        _put(out, "p1x", ["p1-a-b1-jepa-s0"])
    assert _tree(out) == snap  # M9: the edited queue was not touched either


def test_refuses_a_stale_config_and_a_foreign_pin(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"])
    stale = out / "runs" / "p1-zzz-b1-jepa-s0.yaml"
    stale.write_text("lr: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="p1-zzz-b1-jepa-s0.yaml.*in no p1 queue"):
        _put(out, "p1y", ["p1-b-b1-jepa-s0"])
    stale.unlink()
    manifest = out / "runs" / MANIFEST
    manifest.write_text(manifest.read_text("utf-8") + f"{'0' * 64}  configs/runs/p1-q.yaml\n")
    with pytest.raises(ValueError, match="p1-q.yaml"):
        _put(out, "p1y", ["p1-b-b1-jepa-s0"])
    assert not (out / "runs" / "p1-b-b1-jepa-s0.yaml").exists()


def test_other_phases_pins_are_checked_and_carried_verbatim(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"])
    pins = read_manifest(out / "runs" / MANIFEST)
    _put(out, "p1y", ["p1-b-b1-jepa-s0"])
    assert pins.items() <= read_manifest(out / "runs" / MANIFEST).items()
    other = out / "runs" / "p1-a-b1-jepa-s0.yaml"
    original = other.read_bytes()
    other.write_bytes(original + b"# edit\n")
    snap = _tree(out)
    with pytest.raises(ValueError, match="no longer matches"):
        _put(out, "p1y", ["p1-b-b1-jepa-s0"])
    assert _tree(out) == snap  # the edit was not pinned
    other.write_bytes(original)
    other.unlink()
    with pytest.raises(ValueError, match="pins configs/runs/p1-a-b1-jepa-s0.yaml.*missing"):
        _put(out, "p1y", ["p1-b-b1-jepa-s0"])


def test_queue_train_rows_must_be_the_configs(out):
    with pytest.raises(ValueError, match="train rows"):
        write_set(
            "p1x",
            _cfgs("p1-a-b1-jepa-s0"),
            _rows("p1-a-b1-jepa-s0", "p1-b-b1-jepa-s0"),
            out_root=out,
            manifest=MANIFEST,
        )
    with pytest.raises(ValueError, match="run.run_id"):
        write_set(
            "p1x",
            {"p1-a-b1-jepa-s0": {"run": {"run_id": "p1-b-b1-jepa-s0"}}},
            _rows("p1-a-b1-jepa-s0"),
            out_root=out,
            manifest=MANIFEST,
        )
    with pytest.raises(ValueError, match="repeat a run id"):
        write_set(
            "p1x",
            _cfgs("p1-a-b1-jepa-s0"),
            _rows("p1-a-b1-jepa-s0", "p1-a-b1-jepa-s0"),
            out_root=out,
            manifest=MANIFEST,
        )
    for bad_phase, bad_manifest in (("P1", MANIFEST), ("p1x", "manifest.txt")):
        with pytest.raises(ValueError):
            write_set(bad_phase, {}, [], out_root=out, manifest=bad_manifest)
    assert not out.exists()


def test_append_keeps_every_existing_byte_and_adds_the_new_rows(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"], append=True)
    first = _tree(out)
    _put(out, "p1x", ["p1-b-b1-jepa-s0"], append=True)
    second = _tree(out)
    old_q, new_q = first["queues/p1x.csv"], second["queues/p1x.csv"]
    assert new_q.startswith(old_q) and new_q.endswith(b"1,p1-b-b1-jepa-s0,train,,3,row1/timing\n")
    assert first["runs/p1-a-b1-jepa-s0.yaml"] == second["runs/p1-a-b1-jepa-s0.yaml"]
    assert set(first["runs/" + MANIFEST].splitlines()) < set(
        second["runs/" + MANIFEST].splitlines()
    )
    # both in one call, one old and one new: the old row is skipped, the new one numbered on
    out2 = out.parent / "again" / "configs"
    _put(out2, "p1x", ["p1-a-b1-jepa-s0"], append=True)
    written = _put(out2, "p1x", ["p1-a-b1-jepa-s0", "p1-b-b1-jepa-s0"], append=True)
    assert [p.name for p in written] == ["p1-b-b1-jepa-s0.yaml", "p1x.csv"]
    assert _tree(out2) == second  # the same files as appending one call at a time
    assert (out2 / "queues" / "p1x.csv").read_bytes() == new_q
    # a later whole-file phase carries the appended phase's pins instead of calling them foreign
    _put(out, "p1y", ["p1-c-b1-jepa-s0"])
    assert len(read_manifest(out / "runs" / MANIFEST)) == 3


def test_append_refuses_a_changed_row_or_a_foreign_queue_file(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"], append=True)
    changed = _rows("p1-a-b1-jepa-s0", cat="row1/shape")
    snap = _tree(out)
    with pytest.raises(FileExistsError, match="existing row"):
        write_set(
            "p1x",
            _cfgs("p1-a-b1-jepa-s0"),
            changed,
            out_root=out,
            manifest=MANIFEST,
            append=True,
        )
    assert _tree(out) == snap
    queue = out / "queues" / "p1x.csv"
    queue.write_text(queue.read_text("utf-8").replace("0,p1-a", "7,p1-a"), encoding="utf-8")
    snap = _tree(out)
    with pytest.raises(FileExistsError, match="generator's format"):
        _put(out, "p1x", ["p1-b-b1-jepa-s0"], append=True)
    assert _tree(out) == snap


def test_queue_text_and_manifest_reader(tmp_path):
    rows = _rows("p1-a-b1-jepa-s0", "p1-b-b1-jepa-s0")
    assert genset.queue_text(rows, first_order=4, header=False) == (
        "4,p1-a-b1-jepa-s0,train,,3,row1/timing\n5,p1-b-b1-jepa-s0,train,,3,row1/timing\n"
    )
    assert read_manifest(tmp_path / "absent") == {}
    bad = tmp_path / "m"
    bad.write_text(f"{'0' * 64} one-space\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed"):
        read_manifest(bad)
