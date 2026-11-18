import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fake_dataset import SLUG, fetch, fetch_calls, make_entry, noise, prep

from jepa_mu.data import registry
from jepa_mu.data.io import write_npz
from jepa_mu.data.registry import (
    IntegrityError,
    _rmtree,
    build_processed,
    ensure_raw,
    load_arrays,
    load_split,
    main,
    manifest_path,
    prep_version,
    processed_dir,
    read_manifest,
    rebuild_check,
    register,
    verify,
)
from jepa_mu.utils.hashing import canonical_json, sha256_file, write_sha256_manifest


@pytest.fixture(autouse=True)
def no_real_entry_modules(monkeypatch):
    """The CLI imports ``ENTRY_MODULES``; run alone, this file would register (and then
    ``--all`` would really download) the production datasets into the emptied registry."""
    monkeypatch.setattr(registry, "ENTRY_MODULES", ())


# ---------------------------------------------------------------- hashing


def test_canonical_json_exact():
    assert canonical_json({"b": 1.0, "a": 0.1 + 0.2}) == '{"a":0.3,"b":1}\n'


def test_canonical_json_types_and_nesting():
    obj = {"z": [1, 2.5, True, None], "a": {"y": False, "x": "é"}, "n": 3}
    assert canonical_json(obj) == '{"a":{"x":"\\u00e9","y":false},"n":3,"z":[1,2.5,true,null]}\n'
    assert canonical_json({"i": 10**15}) == '{"i":1000000000000000}\n'  # ints stay ints
    assert canonical_json({"f": 1e-5}) == '{"f":1e-05}\n'  # '%.12g'
    assert canonical_json({"k": (1, 2)}) == '{"k":[1,2]}\n'  # tuples are arrays


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_canonical_json_rejects_non_finite(bad):
    with pytest.raises(ValueError):
        canonical_json({"v": bad})
    with pytest.raises(ValueError):
        canonical_json([bad])


def test_canonical_json_rejects_non_string_keys_and_unknown_types():
    with pytest.raises(TypeError):
        canonical_json({1: "a"})
    with pytest.raises(TypeError):
        canonical_json({"p": Path("x")})


def test_canonical_json_accepts_numpy_scalars():
    assert canonical_json({"a": np.int64(3), "b": np.float32(0.5)}) == '{"a":3,"b":0.5}\n'


def test_sha256_file_known_value(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_manifest_sorted_relative(tmp_path):
    root = tmp_path / "root"
    (root / "sub").mkdir(parents=True)
    for rel, data in {"b.txt": b"b", "a.txt": b"a", "sub/c.txt": b"c"}.items():
        (root / rel).write_bytes(data)
    out = tmp_path / "SHA256SUMS"
    # Absolute, deliberately unsorted input; the output must not depend on the order.
    digest = write_sha256_manifest([root / "sub/c.txt", root / "b.txt", root / "a.txt"], root, out)
    lines = out.read_text().splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == ["a.txt", "b.txt", "sub/c.txt"]
    assert lines[0].startswith(sha256_file(root / "a.txt"))
    assert digest == sha256_file(out)
    out2 = tmp_path / "SHA256SUMS2"
    write_sha256_manifest([root / "a.txt", root / "sub/c.txt", root / "b.txt"], root, out2)
    assert out.read_bytes() == out2.read_bytes()


def test_manifest_rejects_paths_outside_root(tmp_path):
    (tmp_path / "root").mkdir()
    outside = tmp_path / "x.txt"
    outside.write_text("x")
    with pytest.raises(ValueError):
        write_sha256_manifest([outside], tmp_path / "root", tmp_path / "out")


# ---------------------------------------------------------------- registration


@pytest.mark.parametrize("slug", ["", "Fake", "fa-ke", "fa_ke", "fa ke", "ünï"])
def test_register_rejects_bad_slugs(slug):
    with pytest.raises(ValueError):
        register(make_entry(slug=slug))


def test_register_rejects_duplicates():
    register(make_entry())
    with pytest.raises(ValueError):
        register(make_entry())
    assert list(registry.REGISTRY) == [SLUG]


# ---------------------------------------------------------------- TOFU


def test_tofu_records_hashes_and_fetches_once(fake_entry, data_root):
    raw = ensure_raw(SLUG, data_root)
    assert raw == data_root / "raw" / SLUG
    m = read_manifest(SLUG, data_root)
    assert m["raw_sha256"] == {
        "fake_test.csv": sha256_file(raw / "fake_test.csv"),
        "fake_train.csv": sha256_file(raw / "fake_train.csv"),
    }
    assert m["published_counts"] == fake_entry.published_counts
    assert manifest_path(SLUG, data_root) == data_root / "manifests" / f"{SLUG}.json"
    assert len(fetch_calls) == 1
    ensure_raw(SLUG, data_root)  # second call verifies, does not fetch
    assert len(fetch_calls) == 1


def test_entry_without_a_raw_digest_hook_records_exactly_the_per_file_map(fake_entry, data_root):
    """Back-compat: every pre-hook manifest (all non-tabular slugs) stays valid byte for byte."""
    assert fake_entry.raw_digest is None
    raw = ensure_raw(SLUG, data_root)
    m = read_manifest(SLUG, data_root)
    expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(raw.iterdir())}
    assert canonical_json(m["raw_sha256"]) == canonical_json(expected)
    assert "raw_tree_sha256" not in m and "raw_digest" not in m
    assert registry.raw_files(fake_entry, raw) == expected


def _train_only_digest(root: Path) -> dict[str, str]:
    return {"train": sha256_file(root / "fake_train.csv")}


def test_raw_digest_hook_replaces_the_per_file_map_in_check_1(data_root):
    entry = dataclasses.replace(make_entry(), raw_digest=_train_only_digest)
    register(entry)
    raw = ensure_raw(SLUG, data_root)
    m = read_manifest(SLUG, data_root)
    assert m["raw_sha256"] == {"train": sha256_file(raw / "fake_train.csv")}
    # a file the digest does not cover may change (and be added) without tripping check 1 ...
    (raw / "fake_test.csv").chmod(0o644)
    (raw / "fake_test.csv").write_bytes(b"edited upstream")
    raw.chmod(0o755)
    (raw / "extra.txt").write_text("new metadata file")
    ensure_raw(SLUG, data_root)
    # ... a covered one may not
    (raw / "fake_train.csv").chmod(0o644)
    (raw / "fake_train.csv").write_bytes(b"x")
    with pytest.raises(IntegrityError, match="check 1"):
        ensure_raw(SLUG, data_root)


def test_raw_digest_hook_also_governs_a_fresh_download_against_the_manifest(data_root):
    register(dataclasses.replace(make_entry(), raw_digest=_train_only_digest))
    raw = ensure_raw(SLUG, data_root)
    _rmtree(raw)
    ensure_raw(SLUG, data_root)  # re-download must reproduce the digest: it does
    _rmtree(raw)

    def other_fetch(raw_dir: Path) -> None:
        fetch(raw_dir)
        (raw_dir / "fake_train.csv").write_bytes(b"changed upstream")

    registry.REGISTRY[SLUG] = dataclasses.replace(registry.REGISTRY[SLUG], fetch=other_fetch)
    with pytest.raises(IntegrityError, match="check 1"):
        ensure_raw(SLUG, data_root)
    assert not raw.exists()  # the mismatching download was discarded


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file modes")
def test_raw_readonly(fake_entry, data_root):
    raw = ensure_raw(SLUG, data_root)
    for p in raw.rglob("*"):
        assert not os.access(p, os.W_OK), p
    with pytest.raises(PermissionError):
        (raw / "fake_train.csv").write_bytes(b"x")
    with pytest.raises(PermissionError):
        (raw / "new.csv").write_bytes(b"x")


def _flip_first_byte(path: Path) -> None:
    path.chmod(0o644)
    data = bytearray(path.read_bytes())
    data[0] ^= 0x01
    path.write_bytes(bytes(data))


def test_tofu_then_mismatch_aborts(fake_entry, data_root):
    raw = ensure_raw(SLUG, data_root)
    _flip_first_byte(raw / "fake_train.csv")
    with pytest.raises(IntegrityError, match="fake_train.csv"):
        ensure_raw(SLUG, data_root)


def test_extra_or_missing_raw_file_aborts(fake_entry, data_root):
    raw = ensure_raw(SLUG, data_root)
    raw.chmod(0o755)
    (raw / "stray.txt").write_text("x")
    with pytest.raises(IntegrityError, match="stray.txt"):
        ensure_raw(SLUG, data_root)
    (raw / "stray.txt").unlink()
    (raw / "fake_test.csv").unlink()
    with pytest.raises(IntegrityError, match="fake_test.csv"):
        ensure_raw(SLUG, data_root)


def test_refetch_after_raw_loss_checks_against_manifest(fake_entry, data_root):
    """A fresh checkout has the committed manifest but no raw/: re-download must match it."""
    raw = ensure_raw(SLUG, data_root)
    _rmtree(raw)
    assert ensure_raw(SLUG, data_root) == raw  # upstream unchanged -> ok
    assert len(fetch_calls) == 2

    _rmtree(raw)

    def changed_upstream(raw_dir: Path) -> None:
        fetch(raw_dir)
        _flip_first_byte(raw_dir / "fake_test.csv")

    registry.REGISTRY[SLUG] = dataclasses.replace(fake_entry, fetch=changed_upstream)
    with pytest.raises(IntegrityError, match="fake_test.csv"):
        ensure_raw(SLUG, data_root)
    assert not raw.exists()  # a mismatching download is never installed


def test_rmtree_does_not_chmod_hard_linked_files(tmp_path):
    """Cleaning a stale ``.partial`` must not make an installed sibling's files writable."""
    sibling = tmp_path / "sc35"
    sibling.mkdir()
    shared = sibling / "a.wav"
    shared.write_bytes(b"x")
    shared.chmod(0o444)
    sibling.chmod(0o555)
    partial = tmp_path / ".sc35b.partial"
    partial.mkdir()
    os.link(shared, partial / "a.wav")
    partial.chmod(0o555)  # a read-only directory, as an installed raw dir would be
    _rmtree(partial)
    assert not partial.exists()
    assert shared.read_bytes() == b"x"
    assert shared.stat().st_mode & 0o777 == 0o444  # unchanged: still read-only
    sibling.chmod(0o755)  # let pytest clean up


# ---------------------------------------------------------------- raw tree digest (> 1,000 files)


def _tree_digest(files: dict[str, str]) -> str:
    import hashlib

    lines = "".join(f"{k}\t{files[k]}\n" for k in sorted(files))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def test_small_raw_tree_keeps_the_per_file_list(fake_entry, data_root):
    ensure_raw(SLUG, data_root)
    m = read_manifest(SLUG, data_root)
    assert registry.RAW_LIST_MAX == 1000
    assert set(m["raw_sha256"]) == {"fake_test.csv", "fake_train.csv"}
    assert "raw_tree_sha256" not in m and "raw_file_count" not in m


def test_large_raw_tree_stores_a_digest_and_a_count(fake_entry, data_root, monkeypatch):
    monkeypatch.setattr(registry, "RAW_LIST_MAX", 1)  # two raw files are now "a large tree"
    raw = ensure_raw(SLUG, data_root)
    m = read_manifest(SLUG, data_root)
    files = {n: sha256_file(raw / n) for n in ("fake_test.csv", "fake_train.csv")}
    assert "raw_sha256" not in m
    assert m["raw_file_count"] == 2
    assert m["raw_tree_sha256"] == _tree_digest(files)
    # the whole pipeline works against the digest
    build_processed(SLUG, data_root)
    verify(SLUG, data_root)
    rebuild_check(SLUG, data_root)
    ensure_raw(SLUG, data_root)
    assert len(fetch_calls) == 1


def test_large_raw_tree_detects_change_missing_and_extra(fake_entry, data_root, monkeypatch):
    monkeypatch.setattr(registry, "RAW_LIST_MAX", 1)
    raw = ensure_raw(SLUG, data_root)
    raw.chmod(0o755)
    (raw / "stray.txt").write_text("x")
    with pytest.raises(IntegrityError, match="check 1.*3 files.*2"):
        ensure_raw(SLUG, data_root)
    (raw / "stray.txt").unlink()
    _flip_first_byte(raw / "fake_train.csv")  # same count, different content
    with pytest.raises(IntegrityError, match="check 1.*digest"):
        ensure_raw(SLUG, data_root)


def test_large_raw_tree_refetch_must_reproduce_the_digest(fake_entry, data_root, monkeypatch):
    monkeypatch.setattr(registry, "RAW_LIST_MAX", 1)
    raw = ensure_raw(SLUG, data_root)
    _rmtree(raw)

    def changed_upstream(raw_dir: Path) -> None:
        fetch(raw_dir)
        _flip_first_byte(raw_dir / "fake_test.csv")

    registry.REGISTRY[SLUG] = dataclasses.replace(fake_entry, fetch=changed_upstream)
    with pytest.raises(IntegrityError, match="digest"):
        ensure_raw(SLUG, data_root)
    assert not raw.exists()


def test_verify_detects_raw_tamper_in_digest_mode(fake_entry, data_root, monkeypatch):
    monkeypatch.setattr(registry, "RAW_LIST_MAX", 1)
    build_processed(SLUG, data_root)
    raw = registry.raw_dir(fake_entry, data_root)
    _flip_first_byte(raw / "fake_train.csv")
    with pytest.raises(IntegrityError, match="check 1"):
        verify(SLUG, data_root)


def test_manifest_with_neither_raw_record_is_an_integrity_error(fake_entry, data_root):
    build_processed(SLUG, data_root)
    p = manifest_path(SLUG, data_root)
    m = json.loads(p.read_text())
    del m["raw_sha256"]
    p.write_text(canonical_json(m))
    with pytest.raises(IntegrityError, match="raw"):
        verify(SLUG, data_root)


def test_unknown_slug_raises_keyerror(data_root):
    with pytest.raises(KeyError):
        ensure_raw("nope", data_root)


# ---------------------------------------------------------------- build / verify


def test_prep_version_is_stable_12_hex_and_tracks_source_and_config(fake_entry):
    pv = prep_version(fake_entry)
    assert len(pv) == 12 and int(pv, 16) >= 0
    assert prep_version(make_entry()) == pv
    assert prep_version(make_entry(prep_config={"k": 1})) != pv
    assert prep_version(make_entry(prep_config={"k": 2})) != prep_version(
        make_entry(prep_config={"k": 1})
    )

    def other_prep(raw_dir, out_dir):
        prep(raw_dir, out_dir)

    assert prep_version(make_entry(prep=other_prep)) != pv


def test_build_processed_layout_and_manifest(fake_entry, data_root):
    out = build_processed(SLUG, data_root)
    pv = prep_version(fake_entry)
    assert out == data_root / "processed" / SLUG / pv == processed_dir(SLUG, pv, data_root)
    for rel in (
        "train.npz",
        "val.npz",
        "test.npz",
        "splits/train.json",
        "splits/val.json",
        "splits/test.json",
        "medprobe.json",
        "mu_subsample.json",
        "norm_stats.json",
    ):
        assert (out / rel).is_file(), rel
    m = read_manifest(SLUG, data_root)
    assert m["prep_version"] == pv
    assert m["split_counts"] == {"train": 90, "val": 10, "test": 40}
    assert set(m["split_sha256"]) == {"train", "val", "test", "medprobe", "mu_subsample"}
    assert m["split_sha256"]["train"] == sha256_file(out / "splits" / "train.json")
    assert m["norm_stats_sha256"] == sha256_file(out / "norm_stats.json")
    assert set(m["processed_sha256"]) >= {"train.npz", "val.npz", "test.npz"}
    assert m["label_map"] == {"0": 0, "1": 1, "2": 2}  # carried from manifest_extra.json
    assert set(m["class_histogram"]) == {"train", "val", "test"}
    assert sum(m["class_histogram"]["train"].values()) == 90
    # Index files are sorted ints and carry seed + versions (03 §4).
    idx = json.loads((out / "splits" / "val.json").read_text())
    assert idx["seed"] == 0 and idx["indices"] == sorted(idx["indices"])
    assert "numpy" in idx["versions"]
    # medprobe = whole train for a split smaller than 2,048 (03 §5.3).
    assert len(json.loads((out / "medprobe.json").read_text())["indices"]) == 90
    verify(SLUG, data_root)


def test_unknown_manifest_keys_survive_rebuilds(fake_entry, data_root):
    ensure_raw(SLUG, data_root)
    p = manifest_path(SLUG, data_root)
    m = json.loads(p.read_text())
    m["level_maps"] = {"workclass": ["a", "b"]}
    p.write_text(canonical_json(m))
    build_processed(SLUG, data_root)
    assert read_manifest(SLUG, data_root)["level_maps"] == {"workclass": ["a", "b"]}


def test_manifest_is_canonical_json(fake_entry, data_root):
    build_processed(SLUG, data_root)
    text = manifest_path(SLUG, data_root).read_text()
    assert text == canonical_json(json.loads(text))


def test_build_processed_is_idempotent(fake_entry, data_root):
    out = build_processed(SLUG, data_root)
    before = (out / "train.npz").stat().st_mtime_ns
    assert build_processed(SLUG, data_root) == out
    assert (out / "train.npz").stat().st_mtime_ns == before


def test_rebuild_byte_identical(fake_entry, data_root):
    out = build_processed(SLUG, data_root)
    m1 = read_manifest(SLUG, data_root)
    rebuild_check(SLUG, data_root)  # check 5, non-destructive
    shutil.rmtree(data_root / "processed")
    time.sleep(2.1)  # np.savez-style zip timestamps would differ after this
    out2 = build_processed(SLUG, data_root)
    assert out2 == out
    assert read_manifest(SLUG, data_root) == m1
    verify(SLUG, data_root)


def test_rebuild_check_detects_nondeterministic_prep(fake_entry, data_root):
    build_processed(SLUG, data_root)
    noise["on"] = True  # same prep source, same prep_version, different bytes per call
    with pytest.raises(IntegrityError, match="noise.txt"):
        rebuild_check(SLUG, data_root)


def test_published_count_mismatch_aborts(fake_entry, data_root):
    # The pre-registered table says 3601 train rows; the (fixture) raw files hold 100.
    wrong = dataclasses.replace(
        fake_entry, published_counts={**fake_entry.published_counts, "train": 3601}
    )
    registry.REGISTRY[SLUG] = wrong
    with pytest.raises(IntegrityError, match="published"):
        build_processed(SLUG, data_root)


def test_published_count_mismatch_against_manifest_aborts(fake_entry, data_root):
    build_processed(SLUG, data_root)
    p = manifest_path(SLUG, data_root)
    m = json.loads(p.read_text())
    m["published_counts"]["classes"] = 4
    p.write_text(canonical_json(m))
    with pytest.raises(IntegrityError, match="published"):
        verify(SLUG, data_root)


def test_published_classes_are_measured_not_trusted(fake_entry, data_root):
    """`classes` is checked against the labels actually present, not just the prep's claim."""
    claimed = {**fake_entry.published_counts, "classes": 5}

    def lying_prep(raw_dir, out_dir):
        prep(raw_dir, out_dir)
        (out_dir / "observed_counts.json").write_text(canonical_json(claimed))

    registry.REGISTRY[SLUG] = dataclasses.replace(
        fake_entry, prep=lying_prep, published_counts=claimed
    )
    with pytest.raises(IntegrityError, match="classes"):
        build_processed(SLUG, data_root)


def test_verify_requires_a_build(fake_entry, data_root):
    ensure_raw(SLUG, data_root)
    with pytest.raises(IntegrityError, match="not built"):
        verify(SLUG, data_root)


def test_verify_detects_raw_tamper(fake_entry, data_root):
    build_processed(SLUG, data_root)
    _flip_first_byte(data_root / "raw" / SLUG / "fake_train.csv")
    with pytest.raises(IntegrityError, match="fake_train.csv"):
        verify(SLUG, data_root)


def test_verify_detects_prep_drift(fake_entry, data_root):
    build_processed(SLUG, data_root)
    registry.REGISTRY[SLUG] = dataclasses.replace(fake_entry, prep_config={"changed": True})
    with pytest.raises(IntegrityError, match="prep_version"):
        verify(SLUG, data_root)


def _proc(data_root: Path) -> Path:
    return processed_dir(SLUG, read_manifest(SLUG, data_root)["prep_version"], data_root)


def _rewrite_index(data_root: Path, rel: str, indices: list[int]) -> None:
    """Replace an index file *and* its manifest hash, so only the semantic check can fire."""
    path = _proc(data_root) / rel
    path.write_text(canonical_json({"indices": indices, "seed": 0, "versions": {}}))
    p = manifest_path(SLUG, data_root)
    m = json.loads(p.read_text())
    m["split_sha256"][Path(rel).stem] = sha256_file(path)
    p.write_text(canonical_json(m))


def _indices(data_root: Path, rel: str) -> list[int]:
    return json.loads((_proc(data_root) / rel).read_text())["indices"]


def test_verify_detects_index_file_tamper(fake_entry, data_root):
    out = build_processed(SLUG, data_root)
    (out / "splits" / "val.json").write_text("{}")
    with pytest.raises(IntegrityError, match="val.json"):
        verify(SLUG, data_root)


def test_verify_detects_overlap(fake_entry, data_root):
    build_processed(SLUG, data_root)
    val = _indices(data_root, "splits/val.json")
    train = _indices(data_root, "splits/train.json")
    # Same size, but one val index is now also a train index (and one index is uncovered).
    _rewrite_index(data_root, "splits/val.json", sorted([*val[:-1], train[0]]))
    with pytest.raises(IntegrityError, match="disjoint"):
        verify(SLUG, data_root)


def test_verify_detects_gap(fake_entry, data_root):
    build_processed(SLUG, data_root)
    val = _indices(data_root, "splits/val.json")
    _rewrite_index(data_root, "splits/val.json", [*val[:-1], 10_000])  # outside the dataset
    with pytest.raises(IntegrityError, match="cover"):
        verify(SLUG, data_root)


def test_verify_detects_bad_subset_files(fake_entry, data_root):
    build_processed(SLUG, data_root)
    _rewrite_index(data_root, "medprobe.json", [0, 1, 2])
    with pytest.raises(IntegrityError, match="medprobe"):
        verify(SLUG, data_root)


def _replace_npz(data_root: Path, name: str, **arrays) -> None:
    path = _proc(data_root) / f"{name}.npz"
    write_npz(path, **arrays)
    p = manifest_path(SLUG, data_root)
    m = json.loads(p.read_text())
    m["processed_sha256"][f"{name}.npz"] = sha256_file(path)
    p.write_text(canonical_json(m))


def test_verify_detects_nan_in_tensors(fake_entry, data_root):
    build_processed(SLUG, data_root)
    x, y = load_split(SLUG, "train", data_root)
    x = x.copy()
    x[3, 1] = np.nan
    _replace_npz(data_root, "train", x=x, y=y)
    with pytest.raises(IntegrityError, match="finite"):
        verify(SLUG, data_root)


def test_verify_detects_wrong_dtype(fake_entry, data_root):
    build_processed(SLUG, data_root)
    x, y = load_split(SLUG, "val", data_root)
    _replace_npz(data_root, "val", x=x.astype(np.float64), y=y)
    with pytest.raises(IntegrityError, match="dtype"):
        verify(SLUG, data_root)
    _replace_npz(data_root, "val", x=x, y=y.astype(np.int32))
    with pytest.raises(IntegrityError, match="dtype"):
        verify(SLUG, data_root)


def test_verify_detects_missing_class_in_a_split(fake_entry, data_root):
    build_processed(SLUG, data_root)
    x, y = load_split(SLUG, "val", data_root)
    _replace_npz(data_root, "val", x=x, y=np.where(y == 2, 0, y))
    with pytest.raises(IntegrityError, match="class"):
        verify(SLUG, data_root)


def test_load_arrays_returns_every_array_and_load_split_is_its_x_y(fake_entry, data_root):
    build_processed(SLUG, data_root)
    arrays = load_arrays(SLUG, "val", data_root)
    assert sorted(arrays) == ["x", "y"]
    x, y = load_split(SLUG, "val", data_root)
    assert np.array_equal(arrays["x"], x) and np.array_equal(arrays["y"], y)
    with pytest.raises(ValueError):
        load_arrays(SLUG, "holdout", data_root)  # type: ignore[arg-type]


def test_load_split_roundtrip_and_tamper(fake_entry, data_root):
    out = build_processed(SLUG, data_root)
    for split, n in (("train", 90), ("val", 10), ("test", 40)):
        x, y = load_split(SLUG, split, data_root)
        assert x.shape == (n, 4) and x.dtype == np.float32
        assert y.shape == (n,) and y.dtype == np.int64
    with pytest.raises(ValueError):
        load_split(SLUG, "holdout", data_root)  # type: ignore[arg-type]
    (out / "test.npz").chmod(0o644)
    (out / "test.npz").write_bytes(b"junk")
    with pytest.raises(IntegrityError, match="test.npz"):
        load_split(SLUG, "test", data_root)


def test_load_arrays_errors_carry_their_own_label(fake_entry, data_root):
    with pytest.raises(IntegrityError, match=r"\[.*\] load_arrays: not built"):
        load_arrays(SLUG, "val", data_root)
    out = build_processed(SLUG, data_root)
    (out / "val.npz").chmod(0o644)
    (out / "val.npz").write_bytes(b"junk")
    with pytest.raises(IntegrityError, match=r"load_arrays: val\.npz is missing or does not"):
        load_arrays(SLUG, "val", data_root)
    with pytest.raises(IntegrityError, match="load_arrays"):  # load_split is a view of it
        load_split(SLUG, "val", data_root)


def test_write_npz_is_byte_deterministic(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    arrs = {"x": np.arange(6, dtype=np.float32).reshape(2, 3), "y": np.array([0, 1])}
    write_npz(a, **arrs)
    time.sleep(2.1)  # np.savez would stamp a new zip mtime here
    write_npz(b, **arrs)
    assert a.read_bytes() == b.read_bytes()
    with np.load(a) as z:
        assert z["x"].dtype == np.float32 and z["y"].tolist() == [0, 1]


# ---------------------------------------------------------------- CLI


def test_cli_empty_registry_all_is_ok(data_root, capsys):
    for cmd in (["fetch"], ["verify"], ["rebuild", "--check"]):
        assert main([*cmd, "--all", "--data-root", str(data_root)]) == 0
    assert "no datasets registered" in capsys.readouterr().out


def test_cli_unknown_slug_is_a_usage_error(data_root, capsys):
    assert main(["verify", "nope", "--data-root", str(data_root)]) == 2
    assert "nope" in capsys.readouterr().err


def test_cli_fetch_verify_rebuild(fake_entry, data_root):
    root = ["--data-root", str(data_root)]
    assert main(["fetch", SLUG, *root]) == 0
    assert main(["verify", SLUG, *root]) == 0
    assert main(["rebuild", "--check", SLUG, *root]) == 0
    assert main(["fetch", "--all", *root]) == 0
    _flip_first_byte(data_root / "raw" / SLUG / "fake_train.csv")
    assert main(["verify", SLUG, *root]) == 1


def test_cli_all_iterates_sorted(data_root, capsys):
    for slug in ("bb", "aa", "cc"):
        register(make_entry(slug=slug))
    assert main(["fetch", "--all", "--data-root", str(data_root)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [ln.split()[1] for ln in lines if ln.startswith("fetch ")] == ["aa", "bb", "cc"]


def test_cli_module_entrypoint_shares_one_registry_with_the_entry_modules(tmp_path):
    """``python -m jepa_mu.data.registry`` must see the entries its ENTRY_MODULES register.

    Nothing is built in an empty data root, so ``verify --all`` fails once per registered slug
    (exit 1, "not built"); with a split registry (``__main__`` vs the canonical module) it
    would instead exit 0 with "no datasets registered".
    """
    cmd = [sys.executable, "-I", "-m", "jepa_mu.data.registry", "verify", "--all"]
    r = subprocess.run(
        [*cmd, "--data-root", str(tmp_path / "data")], capture_output=True, text=True, check=False
    )
    assert r.returncode == 1, r.stderr
    assert "no datasets registered" not in r.stdout
    assert len(r.stdout.splitlines()) == r.stderr.count("not built; run fetch first") >= 9


# ---------------------------------------------------------------- fix round 1


def test_fresh_checkout_rebuild_must_match_committed_hashes(fake_entry, data_root):
    """processed/ is gitignored, manifests/ is committed: a rebuild on a fresh checkout is
    compared with the recorded hashes and never silently re-pins them."""
    build_processed(SLUG, data_root)
    before = manifest_path(SLUG, data_root).read_bytes()
    pv = read_manifest(SLUG, data_root)["prep_version"]
    shutil.rmtree(data_root / "processed")
    noise["on"] = True  # byte-different output, identical source and prep_version
    with pytest.raises(IntegrityError, match="noise.txt"):
        build_processed(SLUG, data_root)
    assert manifest_path(SLUG, data_root).read_bytes() == before  # nothing re-pinned
    assert not processed_dir(SLUG, pv, data_root).exists()  # a failing build is not installed
    assert not any((data_root / "processed" / SLUG).glob(".build-*"))  # scratch cleaned
    noise["on"] = False
    build_processed(SLUG, data_root)  # the honest rebuild still succeeds
    assert manifest_path(SLUG, data_root).read_bytes() == before


def test_repin_is_allowed_for_a_new_prep_version(fake_entry, data_root):
    old_out = build_processed(SLUG, data_root)
    old = read_manifest(SLUG, data_root)
    registry.REGISTRY[SLUG] = dataclasses.replace(fake_entry, prep_config={"gen": 2})
    new_out = build_processed(SLUG, data_root)
    assert new_out != old_out and old_out.is_dir()  # old generation kept (03 §7 rule ii)
    new = read_manifest(SLUG, data_root)
    assert new["prep_version"] != old["prep_version"]
    verify(SLUG, data_root)


def test_helper_modules_are_fixed_and_sorted():
    assert registry.HELPER_MODULES == tuple(sorted(registry.HELPER_MODULES))
    assert {"jepa_mu.data.splits", "jepa_mu.utils.hashing", "jepa_mu.utils.numeric"} <= set(
        registry.HELPER_MODULES
    )
    assert "jepa_mu.data.io" in registry.HELPER_MODULES  # defines write_npz


@pytest.mark.parametrize("module", [*registry.HELPER_MODULES, "fake_dataset"])
def test_prep_version_tracks_helper_and_prep_module_source(fake_entry, monkeypatch, module):
    """Editing any shared helper (or the module defining prep) must re-version the dataset."""
    pv = prep_version(fake_entry)
    original = registry._module_source
    monkeypatch.setattr(
        registry,
        "_module_source",
        lambda name: original(name) + ("\n# edited\n" if name == module else ""),
    )
    assert prep_version(fake_entry) != pv
    monkeypatch.setattr(registry, "_module_source", original)
    assert prep_version(fake_entry) == pv


def test_hand_edited_manifest_raises_integrity_error(fake_entry, data_root):
    build_processed(SLUG, data_root)
    p = manifest_path(SLUG, data_root)
    m = json.loads(p.read_text())
    del m["split_counts"]
    m["split_sha256"].pop("medprobe")
    p.write_text(canonical_json(m))
    with pytest.raises(IntegrityError, match="missing keys"):
        verify(SLUG, data_root)
    with pytest.raises(IntegrityError, match="missing keys"):
        load_split(SLUG, "train", data_root)


def test_readonly_skips_symlinks(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("x")
    d = tmp_path / "d"
    d.mkdir()
    (d / "link").symlink_to(target)
    registry._make_readonly(d)
    assert os.access(target, os.W_OK)  # the link target was not touched
