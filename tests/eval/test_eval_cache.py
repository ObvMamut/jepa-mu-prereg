"""Feature cache (digest A G-A5, G-A14; T16): ``runs/{id}/features/{checkpoint}/``.

Pure numpy and files, no model: the cache holds pooled features, labels and a ``meta.json`` that is
written last and pins the weights' sha256.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from jepa_mu.eval import cache, protocol
from jepa_mu.eval.cache import (
    StaleCache,
    cache_complete,
    cache_dir,
    gc_cache,
    load_cache,
    nonfinite_counts,
    read_meta,
    write_cache,
)

WSHA = "a" * 64
SIZES = {"train": 30, "val": 8, "test": 6}
D = 5


def _arrays() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    out: dict[str, np.ndarray] = {}
    for s, n in SIZES.items():
        out[s] = rng.standard_normal((n, D)).astype(np.float32)
        out[f"{s}_y"] = (np.arange(n) % 3).astype(np.int64)
    return out


def _meta(**over) -> dict:
    meta = {
        "run_id": "p2-forda-b1-p-s0",
        "weights_file": "primary.pt",
        "weights_sha256": WSHA,
        "encoder_sha256": "b" * 64,
        "split_sha256": "c" * 64,
        "device": "cpu",
        "eval_commit": "deadbeef",
    }
    meta.update(over)
    return meta


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return tmp_path / "runs" / "p2-forda-b1-p-s0"


def test_cache_dir_layout_and_checkpoints(run_dir):
    assert cache_dir(run_dir, "primary") == run_dir / "features" / "primary"
    assert cache_dir(run_dir, "hfix") == run_dir / "features" / "hfix"
    with pytest.raises(ValueError, match="checkpoint"):
        cache_dir(run_dir, "last")


def test_write_load_roundtrip_and_meta(run_dir):
    arrays = _arrays()
    d = write_cache(run_dir, "primary", arrays, _meta())
    assert d == cache_dir(run_dir, "primary")
    assert sorted(p.name for p in d.iterdir()) == sorted(
        [*(f"{k}.npy" for k in arrays), "meta.json"]
    )
    meta = json.loads((d / "meta.json").read_text())
    assert meta["complete"] is True and meta["checkpoint"] == "primary"
    assert meta["layer"] == protocol.LAYER and meta["batch"] == protocol.EXTRACT_BATCH
    assert meta["split_sizes"] == SIZES
    assert meta["nonfinite"] == {"train": 0, "val": 0, "test": 0}
    for k in arrays:
        assert meta["array_sha256"][k] == hashlib.sha256((d / f"{k}.npy").read_bytes()).hexdigest()
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA)
    got = load_cache(run_dir, "primary", weights_sha256=WSHA)
    assert set(got) == set(arrays)
    for k, a in arrays.items():
        assert got[k].dtype == a.dtype and got[k].tobytes() == a.tobytes()
    # the other checkpoint is a separate directory
    assert not cache_complete(run_dir, "hfix", weights_sha256=WSHA)


def test_write_cache_validates(run_dir):
    arrays = _arrays()
    with pytest.raises(ValueError, match="missing"):
        write_cache(run_dir, "primary", {k: v for k, v in arrays.items() if k != "val"}, _meta())
    with pytest.raises(ValueError, match="float32"):
        write_cache(
            run_dir, "primary", {**arrays, "train": arrays["train"].astype(np.float64)}, _meta()
        )
    with pytest.raises(ValueError, match="int64"):
        write_cache(
            run_dir, "primary", {**arrays, "val_y": arrays["val_y"].astype(np.int32)}, _meta()
        )
    with pytest.raises(ValueError, match="rows"):
        write_cache(run_dir, "primary", {**arrays, "test_y": arrays["test_y"][:-1]}, _meta())
    bad = _meta()
    del bad["weights_sha256"]
    with pytest.raises(ValueError, match="weights_sha256"):
        write_cache(run_dir, "primary", arrays, bad)
    with pytest.raises(ValueError, match="complete"):
        write_cache(run_dir, "primary", arrays, _meta(complete=False))
    assert not (run_dir / "features").exists() or not any((run_dir / "features").rglob("*.npy"))
    empty = {**arrays, "val": arrays["val"][:0], "val_y": arrays["val_y"][:0]}
    with pytest.raises(ValueError, match="val: no rows"):
        write_cache(run_dir, "primary", empty, _meta())


@pytest.mark.parametrize("key", cache._WRITER_KEYS)
def test_write_cache_refuses_every_writer_owned_key(run_dir, key):
    with pytest.raises(ValueError, match="writer-owned"):
        write_cache(run_dir, "primary", _arrays(), _meta(**{key: "x"}))


@pytest.mark.parametrize("key", cache._CALLER_KEYS)
@pytest.mark.parametrize("value", ["", None, 5])
def test_write_cache_refuses_empty_or_non_string_caller_keys(run_dir, key, value):
    with pytest.raises(ValueError, match="non-empty strings"):
        write_cache(run_dir, "primary", _arrays(), _meta(**{key: value}))
    assert not (run_dir / "features" / "primary").exists()


def test_cache_incomplete_without_meta(run_dir):
    """A T16: arrays without ``meta.json`` (a crash between the arrays and the meta) are
    incomplete, and ``load_cache`` refuses them."""
    d = write_cache(run_dir, "primary", _arrays(), _meta())
    (d / "meta.json").unlink()
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)
    with pytest.raises(StaleCache, match="incomplete"):
        load_cache(run_dir, "primary", weights_sha256=WSHA)
    # Rebuilding over the partial directory works and completes it.
    write_cache(run_dir, "primary", _arrays(), _meta())
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA)
    # Nothing at all is incomplete too, and a missing array also is.
    assert not cache_complete(run_dir, "hfix", weights_sha256=WSHA)
    (d / "val.npy").unlink()
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)


@pytest.mark.parametrize("fail_at", [1, 4, 7])  # a data file, a later one, meta.json itself
def test_failed_rewrite_leaves_old_cache_complete(run_dir, monkeypatch, fail_at):
    """Ruling: the rewrite is a directory swap, so a failure mid-write leaves the OLD cache whole
    and readable (its ``array_sha256`` is what the G-A5 determinism check compares against)."""
    old = _arrays()
    write_cache(run_dir, "primary", old, _meta())
    old_meta = read_meta(run_dir, "primary")
    new = {k: (v + 1 if v.dtype == np.float32 else v) for k, v in _arrays().items()}
    real = cache.atomic_write_bytes
    calls: list[str] = []

    def boom(path, data):
        calls.append(Path(path).name)
        if len(calls) == fail_at:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(cache, "atomic_write_bytes", boom)
    with pytest.raises(OSError):
        write_cache(run_dir, "primary", new, _meta(weights_sha256="e" * 64))
    monkeypatch.undo()
    assert len(calls) == fail_at
    assert read_meta(run_dir, "primary") == old_meta
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA)
    got = load_cache(run_dir, "primary", weights_sha256=WSHA)
    assert all(got[k].tobytes() == old[k].tobytes() for k in old)
    assert not [p for p in (run_dir / "features").iterdir() if p.name.startswith(".")]


def test_failed_swap_restores_old_cache(run_dir, monkeypatch):
    """The moment between "old renamed away" and "new renamed in" can fail too."""
    old = _arrays()
    write_cache(run_dir, "primary", old, _meta())
    real_os = os

    class FailingSwap:
        def __getattr__(self, name):
            return getattr(real_os, name)

        def replace(self, src, dst):
            if ".tmp-" in str(src):
                raise OSError("swap failed")
            return real_os.replace(src, dst)

    monkeypatch.setattr(cache, "os", FailingSwap())
    with pytest.raises(OSError, match="swap failed"):
        write_cache(run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64))
    monkeypatch.undo()
    got = load_cache(run_dir, "primary", weights_sha256=WSHA)
    assert all(got[k].tobytes() == old[k].tobytes() for k in old)
    assert not [p for p in (run_dir / "features").iterdir() if p.name.startswith(".")]


def test_rewrite_replaces_cache_and_removes_stale_dirs(run_dir):
    write_cache(run_dir, "primary", _arrays(), _meta())
    features = run_dir / "features"
    for name in (".primary.tmp-99", ".primary.old-99", ".hfix.tmp-5"):
        (features / name).mkdir()
        (features / name / "train.npy").write_bytes(b"x")
    write_cache(run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64))
    assert read_meta(run_dir, "primary")["weights_sha256"] == "e" * 64
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)
    # primary's leftovers are gone; another checkpoint's are not this write's business
    assert sorted(p.name for p in features.iterdir()) == [".hfix.tmp-5", "primary"]


def test_audit_carried_only_for_same_weights(run_dir):
    """A same-weights, same-split rewrite (the determinism re-run) keeps the audit; other weights,
    other splits, or an old cache with no valid meta, drop it: a stale audit never sits next to new weights."""
    d = write_cache(run_dir, "primary", _arrays(), _meta())

    def plant():
        (d / "audit.npz").write_bytes(b"npz")
        (d / "audit.json").write_text("{}")
        (d / "notes.txt").write_text("other")

    def audit_files():
        return sorted(p.name for p in d.iterdir() if p.name.startswith("audit"))

    plant()
    write_cache(run_dir, "primary", _arrays(), _meta())  # same weights
    assert audit_files() == ["audit.json", "audit.npz"]
    assert (d / "audit.npz").read_bytes() == b"npz" and (d / "audit.json").read_text() == "{}"
    assert not (d / "notes.txt").exists()  # only the audit sidecars are carried

    write_cache(run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64))  # other weights
    assert audit_files() == []

    plant()
    write_cache(run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64))  # same, again
    assert audit_files() == ["audit.json", "audit.npz"]

    (d / "meta.json").unlink()  # old meta missing: nothing vouches for the audit
    write_cache(run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64))
    assert audit_files() == []

    plant()
    write_cache(
        run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64, split_sha256="f" * 64)
    )
    assert audit_files() == []  # same weights, different splits: the audit is not valid any more

    plant()
    (d / "meta.json").write_text("not json")  # old meta invalid
    write_cache(run_dir, "primary", _arrays(), _meta(weights_sha256="e" * 64))
    assert audit_files() == []


def _crash_between_renames(run_dir: Path, checkpoint: str = "primary", pid: int = 99) -> Path:
    """The state a crash leaves after ``final -> .old`` and before ``tmp -> final``."""
    final = run_dir / "features" / checkpoint
    old = run_dir / "features" / f".{checkpoint}.old-{pid}"
    final.rename(old)
    (run_dir / "features" / f".{checkpoint}.tmp-{pid}").mkdir()
    return old


def test_write_recovers_orphaned_old_cache_first(run_dir, monkeypatch):
    """A crash between the two renames leaves only ``.primary.old-99``; the next ``write_cache``
    puts it back before anything else, so ``read_meta`` sees the old meta (and the audit carries)."""
    d = write_cache(run_dir, "primary", _arrays(), _meta())
    (d / "audit.json").write_text("{}")
    old_meta = read_meta(run_dir, "primary")
    _crash_between_renames(run_dir)
    assert read_meta(run_dir, "primary") is None  # a reader sees "incomplete" meanwhile

    real = cache.atomic_write_bytes
    seen: list = []

    def spy(path, data):
        seen.append(read_meta(run_dir, "primary"))  # at the first write the old cache is back
        monkeypatch.setattr(cache, "atomic_write_bytes", real)
        real(path, data)

    monkeypatch.setattr(cache, "atomic_write_bytes", spy)
    write_cache(run_dir, "primary", _arrays(), _meta())
    assert seen == [old_meta]
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA)
    assert (d / "audit.json").read_text() == "{}"  # the recovered cache's audit was carried
    assert sorted(p.name for p in (run_dir / "features").iterdir()) == ["primary"]


def test_orphan_without_valid_meta_is_deleted_not_recovered(run_dir):
    d = write_cache(run_dir, "primary", _arrays(), _meta())
    (d / "meta.json").write_text("not json")
    _crash_between_renames(run_dir)
    write_cache(run_dir, "primary", _arrays(), _meta())
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA)
    assert sorted(p.name for p in (run_dir / "features").iterdir()) == ["primary"]


def test_gc_recovers_orphaned_old_cache(run_dir):
    write_cache(run_dir, "primary", _arrays(), _meta())
    write_cache(run_dir, "hfix", _arrays(), _meta())
    _crash_between_renames(run_dir, "primary")
    gone = gc_cache(run_dir)
    features = run_dir / "features"
    assert sorted(p.relative_to(features).as_posix() for p in gone) == sorted(
        f"{c}/{k}.npy" for c in ("primary", "hfix") for k in cache.ARRAY_NAMES
    )
    assert read_meta(run_dir, "primary") is not None  # recovered, then its arrays were GC'd
    assert sorted(p.name for p in features.iterdir()) == ["hfix", "primary"]


def test_missing_cache_dir_is_incomplete(run_dir):
    assert read_meta(run_dir, "primary") is None
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)
    with pytest.raises(StaleCache, match="incomplete"):
        load_cache(run_dir, "primary", weights_sha256=WSHA)


def test_read_meta_returns_the_validated_meta(run_dir):
    write_cache(run_dir, "primary", _arrays(), _meta())
    meta = read_meta(run_dir, "primary")
    assert meta["weights_sha256"] == WSHA and meta["complete"] is True
    assert set(meta["array_sha256"]) == set(cache.ARRAY_NAMES)
    assert read_meta(run_dir, "hfix") is None


def _rewrite_meta(run_dir: Path, edit) -> None:
    path = run_dir / "features" / "primary" / "meta.json"
    meta = json.loads(path.read_text())
    edit(meta)
    path.write_text(json.dumps(meta))


def _stripper(key):
    return lambda m: m.pop(key)


_MUTATIONS = {
    **{f"strip_{k}": _stripper(k) for k in (*cache._WRITER_KEYS, *cache._CALLER_KEYS)},
    "array_sha256_missing_name": lambda m: m["array_sha256"].pop("val_y"),
    "array_sha256_extra_name": lambda m: m["array_sha256"].update(foo="a"),
    "array_sha256_list": lambda m: m.update(array_sha256=["a"] * 6),
    "array_sha256_value_int": lambda m: m["array_sha256"].update(train=7),
    "weights_sha256_int": lambda m: m.update(weights_sha256=123),
    "weights_sha256_empty": lambda m: m.update(weights_sha256=""),
    "split_sizes_str": lambda m: m.update(split_sizes="30,8,6"),
    "split_sizes_missing_split": lambda m: m["split_sizes"].pop("test"),
    "split_sizes_float": lambda m: m["split_sizes"].update(train=30.5),
    "nonfinite_list": lambda m: m.update(nonfinite=[0, 0, 0]),
    "nonfinite_str_value": lambda m: m["nonfinite"].update(val="0"),
    "batch_str": lambda m: m.update(batch="512"),
    "batch_bool": lambda m: m.update(batch=True),
    "complete_str": lambda m: m.update(complete="true"),
    "complete_false": lambda m: m.update(complete=False),
    "checkpoint_other": lambda m: m.update(checkpoint="hfix"),
}


@pytest.mark.parametrize("name", list(_MUTATIONS))
def test_malformed_meta_is_incomplete_never_keyerror(run_dir, name):
    """A stripped or mistyped ``meta.json`` reads as incomplete everywhere: ``read_meta`` None,
    ``cache_complete`` False, ``load_cache`` raises ``StaleCache`` (never a KeyError)."""
    write_cache(run_dir, "primary", _arrays(), _meta())
    _rewrite_meta(run_dir, _MUTATIONS[name])
    assert read_meta(run_dir, "primary") is None
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA) is False
    with pytest.raises(StaleCache):
        load_cache(run_dir, "primary", weights_sha256=WSHA)


@pytest.mark.parametrize("raw", [b"not json {", b"", b"[]", b"null", b"3", b'"s"', b"\xff\xfe"])
def test_non_json_meta_is_incomplete(run_dir, raw):
    d = write_cache(run_dir, "primary", _arrays(), _meta())
    (d / "meta.json").write_bytes(raw)
    assert read_meta(run_dir, "primary") is None
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)
    with pytest.raises(StaleCache):
        load_cache(run_dir, "primary", weights_sha256=WSHA)


def test_cache_stale_weights_refused(run_dir):
    """A T16: a changed weights sha raises ``StaleCache``; ``cache_complete`` says no."""
    write_cache(run_dir, "primary", _arrays(), _meta())
    other = "d" * 64
    assert not cache_complete(run_dir, "primary", weights_sha256=other)
    with pytest.raises(StaleCache, match="weights"):
        load_cache(run_dir, "primary", weights_sha256=other)


def test_load_cache_verifies_array_bytes(run_dir):
    d = write_cache(run_dir, "primary", _arrays(), _meta())
    path = d / "train.npy"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x01
    path.write_bytes(bytes(raw))
    with pytest.raises(StaleCache, match="train"):
        load_cache(run_dir, "primary", weights_sha256=WSHA)
    # verify=False skips the hash (the caller accepts the risk) and still loads the array
    assert load_cache(run_dir, "primary", weights_sha256=WSHA, verify=False)["train"].shape == (
        30,
        D,
    )


def test_nonfinite_counts():
    """A T16 (counting part): rows with a NaN or inf, per float array; labels are not counted."""
    arrays = _arrays()
    assert nonfinite_counts(arrays) == {"train": 0, "val": 0, "test": 0}
    arrays["train"][3, 1] = np.nan
    arrays["train"][3, 2] = np.inf  # still one row
    arrays["train"][9, 0] = -np.inf
    arrays["test"][0, 0] = np.nan
    assert nonfinite_counts(arrays) == {"train": 2, "val": 0, "test": 1}


def test_nonfinite_recorded_in_meta(run_dir):
    arrays = _arrays()
    arrays["val"][0, 0] = np.nan
    d = write_cache(run_dir, "primary", arrays, _meta())
    assert json.loads((d / "meta.json").read_text())["nonfinite"] == {
        "train": 0, "val": 1, "test": 0,
    }  # fmt: skip
    assert np.isnan(load_cache(run_dir, "primary", weights_sha256=WSHA)["val"][0, 0])


def test_gc_keeps_meta_and_audit(run_dir):
    d = write_cache(run_dir, "primary", _arrays(), _meta())
    write_cache(run_dir, "hfix", _arrays(), _meta())
    (d / "audit.npz").write_bytes(b"npz")
    (d / "audit.json").write_text("{}")
    (run_dir / "features" / "hfix" / "audit.json").write_text("{}")
    other = run_dir / "primary.pt"
    other.write_bytes(b"w")
    gone = gc_cache(run_dir)
    assert sorted(p.relative_to(run_dir).as_posix() for p in gone) == sorted(
        f"features/{c}/{k}.npy"
        for c in ("primary", "hfix")
        for k in ("train", "val", "test", "train_y", "val_y", "test_y")
    )
    assert not list((run_dir / "features").rglob("*.npy"))
    for c in ("primary", "hfix"):
        assert (run_dir / "features" / c / "meta.json").is_file()
    assert (d / "audit.npz").is_file() and (d / "audit.json").is_file() and other.is_file()
    # Without its arrays the cache is no longer complete, so the stage would re-extract.
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)
    assert gc_cache(run_dir) == []  # idempotent
    assert gc_cache(run_dir / "nowhere") == []


def test_gc_removes_stale_rewrite_dirs(run_dir):
    write_cache(run_dir, "primary", _arrays(), _meta())
    features = run_dir / "features"
    for name in (".primary.tmp-9", ".hfix.old-9"):
        (features / name).mkdir()
        (features / name / "train.npy").write_bytes(b"x")
    gone = gc_cache(run_dir)
    assert [p.relative_to(features).as_posix() for p in gone] == sorted(
        f"primary/{k}.npy" for k in cache.ARRAY_NAMES
    )
    assert sorted(p.name for p in features.iterdir()) == ["primary"]


TRAIN_VAL = ("train", "val")


def test_train_val_cache_roundtrip_and_split_set_pinned(run_dir):
    """Task 27 (R-T27e): ``splits=("train", "val")`` is a P sweep point's cache (X9: no test split),
    written and read by the one writer and reader. The split set is part of what is pinned: a
    train+val cache never reads as a three-split one, nor the reverse."""
    arrays = {k: a for k, a in _arrays().items() if not k.startswith("test")}
    d = write_cache(run_dir, "primary", arrays, _meta(), splits=TRAIN_VAL)
    meta = read_meta(run_dir, "primary")
    assert meta is not None
    assert meta["split_sizes"] == {"train": 30, "val": 8}
    assert meta["nonfinite"] == {"train": 0, "val": 0}
    assert set(meta["array_sha256"]) == {"train", "val", "train_y", "val_y"}
    assert sorted(p.name for p in d.iterdir()) == sorted(
        [*(f"{k}.npy" for k in arrays), "meta.json"]
    )
    assert cache_complete(run_dir, "primary", weights_sha256=WSHA, splits=TRAIN_VAL)
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)  # default: all three
    got = load_cache(run_dir, "primary", weights_sha256=WSHA, splits=TRAIN_VAL)
    assert {k: v.tobytes() for k, v in got.items()} == {k: v.tobytes() for k, v in arrays.items()}
    with pytest.raises(StaleCache, match="splits"):
        load_cache(run_dir, "primary", weights_sha256=WSHA)
    write_cache(run_dir, "primary", _arrays(), _meta())  # three splits again
    with pytest.raises(StaleCache, match="splits"):
        load_cache(run_dir, "primary", weights_sha256=WSHA, splits=TRAIN_VAL)
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA, splits=TRAIN_VAL)


def test_splits_keyword_validated(run_dir):
    arrays = _arrays()
    with pytest.raises(ValueError, match="missing"):  # the default still wants the test split
        write_cache(run_dir, "primary", {k: arrays[k] for k in arrays if "test" not in k}, _meta())
    with pytest.raises(ValueError, match="unexpected"):  # arrays beyond the split set
        write_cache(run_dir, "primary", arrays, _meta(), splits=TRAIN_VAL)
    for bad in ((), ("train", "train"), ("train", "holdout"), ("val", "train")):
        with pytest.raises(ValueError, match="splits"):
            write_cache(run_dir, "primary", arrays, _meta(), splits=bad)
        with pytest.raises(ValueError, match="splits"):
            load_cache(run_dir, "primary", weights_sha256=WSHA, splits=bad)
    assert not cache_dir(run_dir, "primary").exists()


# --------------------------------------------------------------------------- R-T27f


def test_cache_gc_imports_no_torch_or_numpy():
    """The queue process (Task 22) collects runs through ``eval.cache_gc``, so importing it may
    load neither torch nor numpy (R-T5a), and neither ``eval.stage`` nor ``runner.queue`` (no
    import cycle)."""
    code = (
        "import sys\n"
        "from jepa_mu.eval import cache_gc\n"
        "bad = sorted(m for m in sys.modules if m.split('.')[0] in ('torch', 'numpy'))\n"
        "bad += [m for m in ('jepa_mu.eval.stage', 'jepa_mu.runner.queue', 'jepa_mu.eval.cache')"
        " if m in sys.modules]\n"
        "print(bad)\n"
        "sys.exit(1 if bad else 0)\n"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=False
    )
    assert r.returncode == 0, (r.stdout, r.stderr)


def test_cache_reexports_the_one_gc():
    from jepa_mu.eval import cache_gc

    for name in ("gc_cache", "gc_run", "cached_arrays", "SPLITS", "CHECKPOINTS", "ARRAY_NAMES"):
        assert getattr(cache, name) is getattr(cache_gc, name)
    assert cache._CALLER_KEYS is cache_gc._CALLER_KEYS


def test_gc_run_needs_a_source_and_records_it(run_dir):
    from jepa_mu.eval.cache_gc import cached_arrays, gc_run
    from jepa_mu.runner.run import read_status, write_status

    d = write_cache(run_dir, "primary", _arrays(), _meta())
    write_status(run_dir, state="done")
    assert cached_arrays(run_dir) == sorted(d.glob("*.npy"))
    with pytest.raises(TypeError, match="source"):
        gc_run(run_dir)  # required keyword
    with pytest.raises(ValueError, match="source"):
        gc_run(run_dir, source="")
    before = cached_arrays(run_dir)
    assert len(before) == len(cache.ARRAY_NAMES)  # a refused call deleted nothing
    assert gc_run(run_dir, source="queue") == before
    assert not cached_arrays(run_dir) and (d / "meta.json").is_file()
    [ev] = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    assert ev["kind"] == "gc" and ev["source"] == "queue"
    assert ev["paths"] == [f"features/primary/{k}.npy" for k in sorted(cache.ARRAY_NAMES)]
    assert read_status(run_dir)["state"] == "gc"


# --------------------------------------------------------------------------- user decision §9.6

DROPPED = {"ckpt/last.pt": 300, "ckpt/best.pt": 100, "ckpt/prev.pt": 200}  # bytes, all different
KEPT = ("init.pt", "primary.pt", "hfix.pt", "ckpt/.tmp.pt", "train_log.csv", "train_summary.json")


def _trained_run(run_dir: Path) -> Path:
    """A finished final's directory as the queue's ``GC`` meets it: the training checkpoints, the
    weights files, a stale ``.tmp.pt`` (no reader loads it), the feature cache with its audit
    files, logs and records; state ``done``. Returns the cache directory."""
    from jepa_mu.runner.run import write_status

    d = write_cache(run_dir, "primary", _arrays(), _meta())
    (d / "audit.npz").write_bytes(b"npz")
    (d / "audit.json").write_text("{}")
    (run_dir / "ckpt").mkdir()
    for rel, n in DROPPED.items():
        (run_dir / rel).write_bytes(b"x" * n)
    for rel in KEPT:
        (run_dir / rel).write_bytes(b"w")
    write_status(run_dir, state="done")
    return d


def test_gc_run_drops_the_training_checkpoints(run_dir):
    """User decision §9.6 (2026-11-20, gate ledger Entry 9): collection also deletes
    ``ckpt/last.pt``, ``ckpt/best.pt`` and ``ckpt/prev.pt``, after the arrays, in the one ``gc``
    event (its ``bytes`` are the checkpoints'). The weights files, a stale ``.tmp.pt``, the meta,
    the audit files, logs and records stay. A second collection deletes nothing and raises
    nothing."""
    from jepa_mu.eval.cache_gc import gc_run
    from jepa_mu.runner.run import read_status

    d = _trained_run(run_dir)
    arrays = [f"features/primary/{k}.npy" for k in sorted(cache.ARRAY_NAMES)]
    gone = gc_run(run_dir, source="queue")
    assert [p.relative_to(run_dir).as_posix() for p in gone] == arrays + list(DROPPED)
    assert not any((run_dir / rel).exists() for rel in DROPPED)
    for rel in KEPT:
        assert (run_dir / rel).is_file(), rel
    assert (d / "meta.json").is_file() and (d / "audit.npz").is_file()
    assert (d / "audit.json").is_file() and (run_dir / "status.json").is_file()
    [ev] = [json.loads(x) for x in (run_dir / "events.jsonl").read_text().splitlines()]
    assert (ev["kind"], ev["source"]) == ("gc", "queue")
    assert ev["paths"] == arrays + list(DROPPED) and ev["bytes"] == sum(DROPPED.values())
    assert read_status(run_dir)["state"] == "gc"

    assert gc_run(run_dir, source="queue") == []  # as after a crash before the state write
    second = json.loads((run_dir / "events.jsonl").read_text().splitlines()[-1])
    assert (second["paths"], second["bytes"]) == ([], 0)
    for rel in KEPT:
        assert (run_dir / rel).is_file(), rel


def test_gc_run_refuses_a_symlinked_checkpoint(run_dir, tmp_path):
    """A ``ckpt/last.pt`` that is a symlink out of the run is refused before anything is deleted:
    the target, the other checkpoints and the arrays survive; no ``gc`` event; still ``done``."""
    from jepa_mu.eval.cache_gc import cached_arrays, gc_run
    from jepa_mu.monitor.disk import GcRefused
    from jepa_mu.runner.run import read_status

    _trained_run(run_dir)
    target = tmp_path / "elsewhere.pt"
    target.write_bytes(b"precious")
    (run_dir / "ckpt" / "last.pt").unlink()
    (run_dir / "ckpt" / "last.pt").symlink_to(target)
    before = cached_arrays(run_dir)
    with pytest.raises(GcRefused, match="last.pt"):
        gc_run(run_dir, source="queue")
    assert target.read_bytes() == b"precious" and (run_dir / "ckpt" / "last.pt").is_symlink()
    assert (run_dir / "ckpt" / "best.pt").is_file() and (run_dir / "ckpt" / "prev.pt").is_file()
    assert cached_arrays(run_dir) == before and len(before) == len(cache.ARRAY_NAMES)
    assert not (run_dir / "events.jsonl").exists()
    assert read_status(run_dir)["state"] == "done"


def test_gc_run_refuses_a_symlinked_ckpt_directory(run_dir, tmp_path):
    """X96 review I2, the dangerous case: ``ckpt/`` itself is a symlink. ``unlink`` of
    ``run/ckpt/last.pt`` would then delete the file in the link's target. Only the resolved
    path check stops it. Pointing out of the run is refused as "not inside". Pointing at another
    directory of the run is refused as "not one of" the three paths. Either way nothing is
    deleted: the target's files, the arrays, no event, still ``done``."""
    from jepa_mu.eval.cache_gc import cached_arrays, gc_run
    from jepa_mu.monitor.disk import GcRefused
    from jepa_mu.runner.run import read_status

    _trained_run(run_dir)
    before = cached_arrays(run_dir)
    outside = tmp_path / "elsewhere-ckpt"
    inside = run_dir / "keep"
    shutil.move(run_dir / "ckpt", outside)
    shutil.copytree(outside, inside)
    for target, why in ((outside, "not inside"), (inside, "not one of")):
        (run_dir / "ckpt").symlink_to(target, target_is_directory=True)
        with pytest.raises(GcRefused, match=why):
            gc_run(run_dir, source="queue")
        for rel, n in DROPPED.items():
            assert (target / Path(rel).name).read_bytes() == b"x" * n, (target, rel)
        assert cached_arrays(run_dir) == before
        assert not (run_dir / "events.jsonl").exists()
        assert read_status(run_dir)["state"] == "done"
        (run_dir / "ckpt").unlink()
