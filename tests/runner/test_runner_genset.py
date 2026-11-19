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
    # a bench id read_queue knows (Task 22 refuses an unknown one when the file is read)
    bench = {**_rows("p1-rebench")[0], "kind": "bench", "max_resumes": "0"}
    written = _put(out, "p1x", ["p1-b-b1-jepa-s0", "p1-a-b1-jepa-s0"], extra=[bench])
    assert [p.name for p in written] == ["p1-b-b1-jepa-s0.yaml", "p1-a-b1-jepa-s0.yaml", "p1x.csv"]
    text = (out / "queues" / "p1x.csv").read_text("utf-8")
    assert text.splitlines()[:3] == [
        "order,run_id,kind,depends_on,max_resumes,budget_category",
        "0,p1-rebench,bench,,0,row1/timing",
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


# --------------------------------------------------------------------------- Task 23 (rulings 3, 4)


def test_write_set_validates_its_own_queue_before_any_write(out):
    """Ruling 3: the queue text a call would leave behind must pass ``queue.read_queue`` before
    the first write. A set the runner's reader refuses would otherwise sit in ``queues/`` and
    block every later generator call, P1 included (each call reads every other queue)."""
    bogus = _rows("p1-a-b1-jepa-s0", cat="row99/bogus")
    with pytest.raises(ValueError, match=r"p1x\.csv.*row99/bogus"):
        write_set("p1x", _cfgs("p1-a-b1-jepa-s0"), bogus, out_root=out, manifest=MANIFEST)
    assert not out.exists() or _tree(out) == {}  # no config, no queue, no manifest
    bad_dep = [{**_rows("p1-a-b1-jepa-s0")[0], "depends_on": "p1-later"}]
    with pytest.raises(ValueError, match="p1-later"):
        write_set("p1x", _cfgs("p1-a-b1-jepa-s0"), bad_dep, out_root=out, manifest=MANIFEST)
    assert not out.exists() or _tree(out) == {}
    _put(out, "p1y", ["p1-b-b1-jepa-s0"])  # later sets are unaffected
    snap = _tree(out)
    with pytest.raises(ValueError, match="row99/bogus"):  # an appended row is checked too
        write_set(
            "p1y",
            _cfgs("p1-b-b1-jepa-s0", "p1-c-b1-jepa-s0"),
            [*_rows("p1-b-b1-jepa-s0"), *_rows("p1-c-b1-jepa-s0", cat="row99/bogus")],
            out_root=out,
            manifest=MANIFEST,
            append=True,
        )
    assert _tree(out) == snap


GRID_MANIFEST = "MANIFEST-p2.sha256"


def _grid_cfgs(amendment: int, *ids: str, lr: float = 0.001) -> dict[str, dict]:
    return {i: {"run": {"run_id": i, "amendment": amendment}, "lr": lr} for i in ids}


def _grid_put(out: Path, cfgs: dict[str, dict], **kw):
    rows = _rows(*cfgs, cat="row4/ts-p")
    return write_set("p2a", cfgs, rows, out_root=out, manifest=GRID_MANIFEST, **kw)


def test_supersede_needs_a_higher_amendment_and_keeps_the_old_bytes(out):
    """Ruling 4: a committed config changes only through an explicit, amendment-gated supersede.
    The old bytes move to ``runs/superseded/amendment-{N}/``, the manifest as it stood before
    amendment N first touched it is kept there too, and the manifest pins the new bytes."""
    ids = ("p2-a-b1-jepa-s0", "p2-b-b1-jepa-s0")
    _grid_put(out, _grid_cfgs(1, *ids))
    runs = out / "runs"
    old = (runs / f"{ids[0]}.yaml").read_bytes()
    old_manifest = (runs / GRID_MANIFEST).read_bytes()
    new = {**_grid_cfgs(2, ids[0], lr=0.003), **_grid_cfgs(1, ids[1])}  # same queue order
    snap = _tree(out)
    with pytest.raises(FileExistsError, match=ids[0]):  # never silently: no supersede named
        _grid_put(out, new)
    for kw, match in (
        ({"supersede": {ids[0]}}, "amendment"),  # no amendment number
        ({"supersede": {ids[0]}, "amendment": 1}, "amendment"),  # not above the original's 1
        ({"supersede": {"p2-zzz-b1-jepa-s0"}, "amendment": 2}, "p2-zzz"),  # not in the set
    ):
        with pytest.raises(ValueError, match=match):
            _grid_put(out, new, **kw)
        assert _tree(out) == snap
    with pytest.raises(ValueError, match="run.amendment"):  # the config must name amendment 2
        _grid_put(out, {**new, **_grid_cfgs(1, ids[0], lr=0.003)}, supersede={ids[0]}, amendment=2)
    assert _tree(out) == snap
    written = _grid_put(out, new, supersede={ids[0]}, amendment=2)
    record = runs / "superseded" / "amendment-2"
    assert sorted(p.relative_to(out).as_posix() for p in written) == [
        f"runs/{ids[0]}.yaml",
        f"runs/superseded/amendment-2/{GRID_MANIFEST}",
        f"runs/superseded/amendment-2/{ids[0]}.yaml",
    ]
    assert (record / f"{ids[0]}.yaml").read_bytes() == old
    assert (record / GRID_MANIFEST).read_bytes() == old_manifest
    pins = read_manifest(runs / GRID_MANIFEST)
    for i in ids:
        digest = hashlib.sha256((runs / f"{i}.yaml").read_bytes()).hexdigest()
        assert pins[f"configs/runs/{i}.yaml"] == digest
    assert pins[f"configs/runs/{ids[0]}.yaml"] != hashlib.sha256(old).hexdigest()
    snap = _tree(out)
    assert _grid_put(out, new, supersede={ids[0]}, amendment=2) == []  # idempotent
    assert _tree(out) == snap
    # R-X12a: the same unfiled amendment 2 may change the config again (a second ladder item);
    # its record keeps the bytes amendment 2 found, never the intermediate ones. A change under
    # 3 then records the config and the manifest as amendment 2 left them; 2's record stays.
    again = {**new, **_grid_cfgs(2, ids[0], lr=0.0003)}
    assert _grid_put(out, again, supersede={ids[0]}, amendment=2) == [runs / f"{ids[0]}.yaml"]
    assert (record / f"{ids[0]}.yaml").read_bytes() == old
    assert (record / GRID_MANIFEST).read_bytes() == old_manifest
    snap = _tree(out)
    _grid_put(out, {**new, **_grid_cfgs(3, ids[0], lr=0.00003)}, supersede={ids[0]}, amendment=3)
    third = runs / "superseded" / "amendment-3"
    assert (third / GRID_MANIFEST).read_bytes() == snap[f"runs/{GRID_MANIFEST}"]
    assert (third / f"{ids[0]}.yaml").read_bytes() == snap[f"runs/{ids[0]}.yaml"]
    assert (record / f"{ids[0]}.yaml").read_bytes() == old
    # R-T23d: each record still checks, through the overlay (a later record, else the live file)
    assert genset.verify_record(out, 2, GRID_MANIFEST) == 2
    assert genset.verify_record(out, 3, GRID_MANIFEST) == 2
    (record / f"{ids[0]}.yaml").write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match=r"1 pin\(s\) do not hold.*" + ids[0]):
        genset.verify_record(out, 2, GRID_MANIFEST)
    assert genset.verify_record(out, 3, GRID_MANIFEST) == 2  # amendment 3's record holds its own
    with pytest.raises(ValueError, match="no record"):
        genset.verify_record(out, 4, GRID_MANIFEST)


def test_supersede_numbers_only_grow(out):
    # Minor 6: amendment N must be above every amendment that superseded configs of the same
    # manifest. R-X12a: the newest N stays open to further changes (one ladder activation, many
    # items) while it is unfiled: a config it has not changed joins its record, but only while
    # its live bytes are what N's record of the manifest pins (N's starting point), and the
    # manifest record is never rewritten. Filing is the executor's (runner.grid._check_unfiled).
    ids = ("p2-a-b1-jepa-s0", "p2-b-b1-jepa-s0", "p2-c-b1-jepa-s0")
    _grid_put(out, _grid_cfgs(1, *ids))
    runs, record = out / "runs", out / "runs" / "superseded" / "amendment-3"
    frozen = {i: (runs / f"{i}.yaml").read_bytes() for i in ids}
    frozen_manifest = (runs / GRID_MANIFEST).read_bytes()
    first = _grid_cfgs(3, ids[0], lr=0.003)
    _grid_put(out, {**first, **_grid_cfgs(1, *ids[1:])}, supersede={ids[0]}, amendment=3)
    snap = _tree(out)
    with pytest.raises(ValueError, match="below amendment 3"):  # ids[1] is at 1, but 3 acted
        _grid_put(
            out,
            {**first, **_grid_cfgs(2, ids[1], lr=0.003), **_grid_cfgs(1, ids[2])},
            supersede={ids[1]},
            amendment=2,
        )
    assert _tree(out) == snap
    second = {**first, **_grid_cfgs(3, ids[1], lr=0.003), **_grid_cfgs(1, ids[2])}
    _grid_put(out, second, supersede={ids[1]}, amendment=3)  # a second item under 3
    assert {p.name for p in record.iterdir()} == {GRID_MANIFEST, *(f"{i}.yaml" for i in ids[:2])}
    assert all((record / f"{i}.yaml").read_bytes() == frozen[i] for i in ids[:2])
    assert (record / GRID_MANIFEST).read_bytes() == frozen_manifest
    assert genset.verify_record(out, 3, GRID_MANIFEST) == 3
    # a config hand-edited since amendment 3 began (its pin updated, so the live set checks) is
    # not what 3 found: refused, nothing written
    cfg = runs / f"{ids[2]}.yaml"
    cfg.write_bytes(cfg.read_bytes() + b"# edited\n")
    pins = read_manifest(runs / GRID_MANIFEST)
    pins[f"configs/runs/{ids[2]}.yaml"] = hashlib.sha256(cfg.read_bytes()).hexdigest()
    lines = "".join(f"{digest}  {rel}\n" for rel, digest in sorted(pins.items()))
    (runs / GRID_MANIFEST).write_text(lines, "utf-8")
    snap = _tree(out)
    with pytest.raises(ValueError, match="not as amendment 3's record"):
        _grid_put(
            out, {**second, **_grid_cfgs(3, ids[2], lr=0.003)}, supersede={ids[2]}, amendment=3
        )
    assert _tree(out) == snap
    _grid_put(out, {**second, **_grid_cfgs(4, ids[2], lr=0.003)}, supersede={ids[2]}, amendment=4)
    assert genset.record_amendments(out, GRID_MANIFEST) == [3, 4]


def test_plan_set_writes_nothing_and_apply_set_completes_it(out):
    # R-T23b: every refusal and every byte in the plan; the writes in apply_set, idempotent
    cfgs, rows = _grid_cfgs(1, "p2-a-b1-jepa-s0"), _rows("p2-a-b1-jepa-s0", cat="row4/ts-p")
    plan = genset.plan_set("p2a", cfgs, rows, out_root=out, manifest=GRID_MANIFEST)
    assert not out.exists()
    assert [p.relative_to(out).as_posix() for p, _ in plan.writes] == [
        "runs/p2-a-b1-jepa-s0.yaml",
        "queues/p2a.csv",
    ]
    assert genset.apply_set(plan) == [p for p, _ in plan.writes]
    assert (out / "runs" / GRID_MANIFEST).read_bytes() == plan.manifest[1]
    snap = _tree(out)
    assert genset.apply_set(plan) == [] and _tree(out) == snap  # applied again: nothing to do
    # R-T23f: a set that pins nothing (P7's one bench row) writes no manifest
    bench = {**_rows("p7-reeval")[0], "kind": "bench", "max_resumes": "1"}
    p7 = genset.plan_set("p7a", {}, [bench], out_root=out, manifest="MANIFEST-p7.sha256")
    assert p7.manifest is None
    genset.apply_set(p7)
    assert not (out / "runs" / "MANIFEST-p7.sha256").exists()
    assert (out / "queues" / "p7a.csv").exists()


def test_supersede_never_touches_a_p1_config_or_an_append_set(out):
    _put(out, "p1x", ["p1-a-b1-jepa-s0"])  # a P1 config carries no run.amendment (R1)
    snap = _tree(out)
    edited = {"p1-a-b1-jepa-s0": {"run": {"run_id": "p1-a-b1-jepa-s0", "amendment": 2}}}
    common = {
        "out_root": out,
        "manifest": MANIFEST,
        "supersede": {"p1-a-b1-jepa-s0"},
        "amendment": 2,
    }
    with pytest.raises(ValueError, match="no run.amendment"):
        write_set("p1x", edited, _rows("p1-a-b1-jepa-s0"), **common)
    with pytest.raises(ValueError, match="append"):
        write_set("p1x", edited, _rows("p1-a-b1-jepa-s0"), append=True, **common)
    assert _tree(out) == snap


def test_remove_moves_and_refuses_anything_else(out):
    """RD-C6 (ladder item 1): ``remove`` takes runs out of a whole-file set under an amendment.
    Their configs, the old queue and the old manifest are moved to the record, never deleted,
    and the live manifest pins the rest. Anything but that removal is refused before any write:
    no amendment or amendment 1, a removed id the set keeps, a queue changed beyond the removed
    rows, a removed config that no longer matches its pin, or one frozen outside an amendment."""
    ids = ("p2-a-b1-jepa-s0", "p2-b-b1-jepa-s0", "p2-c-b1-jepa-s0")
    _grid_put(out, _grid_cfgs(1, *ids))
    runs, gone = out / "runs", ids[1]
    snap = _tree(out)
    kept = _grid_cfgs(1, ids[0], ids[2])
    for kw, match in (
        ({"remove": {gone}}, "amendment"),
        ({"remove": {gone}, "amendment": 1}, "amendment"),
        ({"remove": {gone, ids[0]}, "amendment": 2}, "which the set keeps"),
    ):
        with pytest.raises(ValueError, match=match):
            _grid_put(out, kept, **kw)
        assert _tree(out) == snap
    reordered = _rows(ids[2], ids[0], cat="row4/ts-p")  # not the old order less the removed row
    with pytest.raises(FileExistsError, match="rows less"):
        write_set("p2a", kept, reordered, out_root=out, manifest=GRID_MANIFEST, remove={gone},
                  amendment=2)  # fmt: skip
    (runs / f"{gone}.yaml").write_bytes(snap[f"runs/{gone}.yaml"] + b"# edited\n")
    with pytest.raises(ValueError, match="not pinned as it is"):
        _grid_put(out, kept, remove={gone}, amendment=2)
    (runs / f"{gone}.yaml").write_bytes(snap[f"runs/{gone}.yaml"])
    assert _tree(out) == snap
    written = _grid_put(out, kept, remove={gone}, amendment=2)
    record = runs / "superseded" / "amendment-2"
    assert sorted(p.relative_to(out).as_posix() for p in written) == [
        "queues/p2a.csv",
        f"runs/superseded/amendment-2/{GRID_MANIFEST}",
        f"runs/superseded/amendment-2/{gone}.yaml",
        "runs/superseded/amendment-2/p2a.csv",
    ]
    assert not (runs / f"{gone}.yaml").exists()
    assert (record / f"{gone}.yaml").read_bytes() == snap[f"runs/{gone}.yaml"]
    assert (record / "p2a.csv").read_bytes() == snap["queues/p2a.csv"]
    assert (record / GRID_MANIFEST).read_bytes() == snap[f"runs/{GRID_MANIFEST}"]
    assert set(read_manifest(runs / GRID_MANIFEST)) == {f"configs/runs/{i}.yaml" for i in kept}
    assert genset.verify_record(out, 2, GRID_MANIFEST) == 3
    after = _tree(out)
    assert _grid_put(out, kept, remove={gone}, amendment=2) == [] and _tree(out) == after
    # a P1 config (no run.amendment) is never removed (X0.4)
    _put(out, "p1x", ["p1-a-b1-jepa-s0", "p1-b-b1-jepa-s0"])
    snap = _tree(out)
    with pytest.raises(ValueError, match="never removed"):
        write_set("p1x", _cfgs("p1-a-b1-jepa-s0"), _rows("p1-a-b1-jepa-s0"), out_root=out,
                  manifest=MANIFEST, remove={"p1-b-b1-jepa-s0"}, amendment=2)  # fmt: skip
    assert _tree(out) == snap
