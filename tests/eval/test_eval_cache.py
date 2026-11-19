"""Feature cache (digest A G-A5, G-A14; T16): ``runs/{id}/features/{checkpoint}/``.

Pure numpy and files, no model: the cache holds pooled features, labels and a ``meta.json`` that is
written last and pins the weights' sha256.
"""

import hashlib
import json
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


def test_rewrite_removes_old_meta_first(run_dir, monkeypatch):
    """A crash while rewriting arrays must not leave the old ``meta.json`` vouching for them."""
    write_cache(run_dir, "primary", _arrays(), _meta())
    real = cache.atomic_write_bytes
    calls: list[str] = []

    def boom(path, data):
        calls.append(Path(path).name)
        if len(calls) == 2:
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(cache, "atomic_write_bytes", boom)
    with pytest.raises(OSError):
        write_cache(run_dir, "primary", _arrays(), _meta())
    assert not cache_complete(run_dir, "primary", weights_sha256=WSHA)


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
