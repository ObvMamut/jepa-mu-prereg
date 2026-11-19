"""Training data: split tensors, medprobe index, validation masks, epoch sampler, loader.

Spec: 02 §1.3 (dataloading), §1.6 (the 8 fixed validation draws), A20 (one masks call per
optimizer step), A22, A35; digest 02 D01, G16, G20; digest 04 G22, G23; plan rulings R6, R7, R15.

The worktree has no processed arrays, so every dataset here is a small fake built in ``tmp_path``
with the same writers the preps use (``write_npz``, ``write_index_file``, ``canonical_json``).
No CUDA anywhere: the loader runs with ``pin_memory=False``.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from jepa_mu.data import masks, registry
from jepa_mu.data.io import write_npz
from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.data.splits import subset, write_index_file
from jepa_mu.data.tokenizers import spec_for, tokenize
from jepa_mu.train import data as tdata
from jepa_mu.train.data import (
    EpochBatches,
    MaskIdx,
    SplitTensors,
    build_val_masks,
    load_eval_split,
    load_train_data,
    make_loader,
    mask_indices,
    val_masks_digest,
)
from jepa_mu.utils.hashing import canonical_json, sha256_file

PV = "fakepv000001"
SPLITS = ("train", "val", "test")
SIZES = {"train": 300, "val": 40, "test": 20}


# --------------------------------------------------------------------------- fake datasets


def _write_fake(data_root: Path, slug: str, arrays: dict, extra: dict | None = None) -> Path:
    """A processed dataset as the registry docstring specifies, plus its manifest."""
    out = registry.processed_dir(slug, PV, data_root)
    (out / "splits").mkdir(parents=True)
    offset, counts, hist = 0, {}, {}
    for s in SPLITS:
        n = arrays[s]["y"].shape[0]
        write_npz(out / f"{s}.npz", **arrays[s])
        write_index_file(out / "splits" / f"{s}.json", np.arange(offset, offset + n), seed=0)
        offset += n
        counts[s] = n
        labels, k = np.unique(arrays[s]["y"], return_counts=True)
        hist[s] = {str(c): int(v) for c, v in zip(labels, k, strict=True)}
    write_index_file(out / "medprobe.json", subset(counts["train"], registry.MEDPROBE_K), seed=0)
    write_index_file(
        out / "mu_subsample.json", subset(counts["train"], registry.MU_SUBSAMPLE_K), seed=0
    )
    manifest = {
        "prep_version": PV,
        "processed_sha256": {f"{s}.npz": sha256_file(out / f"{s}.npz") for s in SPLITS},
        "split_sha256": {
            **{s: sha256_file(out / "splits" / f"{s}.json") for s in SPLITS},
            "medprobe": sha256_file(out / "medprobe.json"),
            "mu_subsample": sha256_file(out / "mu_subsample.json"),
        },
        "split_counts": counts,
        "published_counts": {"classes": len(hist["train"])},
        "norm_stats_sha256": "0" * 64,
        "class_histogram": hist,
        "raw_sha256": {},
        **(extra or {}),
    }
    path = registry.manifest_path(slug, data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(manifest), encoding="utf-8")
    return out


def _labels(rng: np.random.Generator, n: int, classes: int) -> np.ndarray:
    y = np.arange(n, dtype=np.int64) % classes  # every class in every split
    return rng.permutation(y)


def _fake(
    data_root: Path, slug: str, sample_shape: tuple, dtype, classes: int, sizes: dict = SIZES
) -> dict:
    rng = np.random.default_rng(20261119)
    arrays = {
        s: {
            "x": rng.standard_normal((n, *sample_shape)).astype(dtype),
            "y": _labels(rng, n, classes),
        }
        for s, n in sizes.items()
    }
    _write_fake(data_root, slug, arrays)
    return arrays


def _fake_adult(data_root: Path) -> dict:
    """14 tokens like adult (6 numeric, 8 categorical), with a schema-v1 ``tabular`` block."""
    rng = np.random.default_rng(7)
    numeric = [f"n{i}" for i in range(6)]
    categorical = [f"c{j}" for j in range(8)]
    n_levels = {c: j + 2 for j, c in enumerate(categorical)}
    arrays = {}
    for s, n in SIZES.items():
        cat = np.stack([rng.integers(0, n_levels[c], n) for c in categorical], axis=1)
        arrays[s] = {
            "x": rng.standard_normal((n, 6)).astype(np.float32),
            "cat": cat.astype(np.int64),
            "y": _labels(rng, n, 2),
        }
    train_cat = arrays["train"]["cat"]
    tabular = {
        "schema_version": 1,
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "levels": {c: [f"L{k}" for k in range(n_levels[c])] for c in categorical},
        "train_level_counts": {
            c: np.bincount(train_cat[:, j], minlength=n_levels[c]).tolist()
            for j, c in enumerate(categorical)
        },
    }
    _write_fake(data_root, "adult", arrays, extra={"tabular": tabular})
    return arrays


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    return tmp_path / "data"


# --------------------------------------------------------------------------- load_index


def test_load_index_checked(data_root):
    _fake(data_root, "forda", (1, 500), np.float32, 2)
    medprobe = registry.load_index("forda", "medprobe", data_root)
    assert medprobe.dtype == np.int64
    np.testing.assert_array_equal(medprobe, subset(SIZES["train"], registry.MEDPROBE_K))
    sub = registry.load_index("forda", "mu_subsample", data_root)
    np.testing.assert_array_equal(sub, np.arange(SIZES["train"]))

    path = registry.processed_dir("forda", PV, data_root) / "medprobe.json"
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0x01  # one flipped bit: the sha256 no longer matches the manifest
    path.write_bytes(bytes(raw))
    with pytest.raises(registry.IntegrityError, match="medprobe"):
        registry.load_index("forda", "medprobe", data_root)


def test_load_index_reads_each_file_under_its_own_key(data_root):
    """Above 2,048 train rows medprobe.json and mu_subsample.json differ, so a load_index that
    checked or read the wrong ``split_sha256`` key would fail here."""
    n_train = registry.MEDPROBE_K + 52
    _fake(data_root, "pendigits", (2, 8), np.float32, 10, sizes={**SIZES, "train": n_train})
    out = registry.processed_dir("pendigits", PV, data_root)
    assert (out / "medprobe.json").read_bytes() != (out / "mu_subsample.json").read_bytes()
    medprobe = registry.load_index("pendigits", "medprobe", data_root)
    assert medprobe.size == registry.MEDPROBE_K
    np.testing.assert_array_equal(medprobe, subset(n_train, registry.MEDPROBE_K))
    sub = registry.load_index("pendigits", "mu_subsample", data_root)
    np.testing.assert_array_equal(sub, np.arange(n_train))
    np.testing.assert_array_equal(
        load_train_data("pendigits", "pendigits", data_root).medprobe_idx, medprobe
    )
    for name, other in (("medprobe", "mu_subsample"), ("mu_subsample", "medprobe")):
        path = out / f"{name}.json"
        good = path.read_bytes()
        bad = bytearray(good)
        bad[len(bad) // 2] ^= 0x01
        path.write_bytes(bytes(bad))
        with pytest.raises(registry.IntegrityError, match=name):
            registry.load_index("pendigits", name, data_root)
        registry.load_index("pendigits", other, data_root)  # the other file still verifies
        path.write_bytes(good)


def test_load_index_rejects_bad_name_and_bad_contents(data_root):
    _fake(data_root, "forda", (1, 500), np.float32, 2)
    with pytest.raises(ValueError, match="medprobe"):
        registry.load_index("forda", "train", data_root)
    # A file whose hash is re-pinned but which points outside the train split is still refused.
    out = registry.processed_dir("forda", PV, data_root)
    write_index_file(out / "medprobe.json", np.arange(SIZES["train"]) + 5, seed=0)
    mpath = registry.manifest_path("forda", data_root)
    manifest = registry.read_manifest("forda", data_root)
    manifest["split_sha256"]["medprobe"] = sha256_file(out / "medprobe.json")
    mpath.write_text(canonical_json(manifest), encoding="utf-8")
    with pytest.raises(registry.IntegrityError, match="train split"):
        registry.load_index("forda", "medprobe", data_root)


def test_load_index_missing_dataset(data_root):
    with pytest.raises(registry.IntegrityError, match="not built"):
        registry.load_index("forda", "medprobe", data_root)


# --------------------------------------------------------------------------- load_train_data


def test_never_loads_test(data_root, monkeypatch):
    _fake(data_root, "forda", (1, 500), np.float32, 2)
    test_npz = registry.processed_dir("forda", PV, data_root) / "test.npz"
    test_npz.write_bytes(b"garbage, not an npz")
    requested = []
    real = registry.load_arrays

    def spy(slug, split, root):
        requested.append(split)
        return real(slug, split, root)

    monkeypatch.setattr(registry, "load_arrays", spy)
    td = load_train_data("forda", "forda", data_root)
    assert sorted(requested) == ["train", "val"]
    assert len(td.train) == SIZES["train"] and len(td.val) == SIZES["val"]


def test_tokens_fp32(data_root):
    arrays = _fake(data_root, "audiomnist", (32, 32), np.float16, 10)
    td = load_train_data("audiomnist", "audiomnist", data_root)
    assert (td.pool_slug, td.data_slug) == ("audiomnist", "audiomnist")
    assert td.spec == spec_for("audiomnist", {}) and td.mask_spec is MASK_SPECS["audiomnist"]
    assert td.n_classes == 10 and td.spe == SIZES["train"] // 256
    np.testing.assert_array_equal(td.medprobe_idx, np.arange(SIZES["train"]))
    for split, st in (("train", td.train), ("val", td.val)):
        assert st.values.dtype == torch.float32 and st.values.device.type == "cpu"
        assert st.values.shape == (SIZES[split], 64, 16) and st.values.is_contiguous()
        assert st.y.dtype == torch.int64
        np.testing.assert_array_equal(st.y.numpy(), arrays[split]["y"])
        tok16 = tokenize(td.spec, arrays[split]["x"]).values
        assert tok16.dtype == np.float16
        # The cast is exact: fp32 holds every fp16 value, and casting back loses nothing.
        np.testing.assert_array_equal(st.values.numpy(), tok16.astype(np.float32))
        np.testing.assert_array_equal(st.values.numpy().astype(np.float16), tok16)


def test_tokens_ts_and_tab(data_root):
    arrays = _fake(data_root, "forda", (1, 500), np.float32, 2)
    td = load_train_data("forda", "forda", data_root)
    assert td.train.values.shape == (SIZES["train"], 31, 16)
    want = tokenize(td.spec, arrays["train"]["x"]).values
    np.testing.assert_array_equal(td.train.values.numpy(), want)

    tab = _fake_adult(data_root)
    td = load_train_data("adult", "adult", data_root)
    manifest = registry.read_manifest("adult", data_root)
    assert td.spec == spec_for("adult", manifest) and td.spec.n_tokens == 14
    want = tokenize(td.spec, (tab["val"]["x"], tab["val"]["cat"])).values
    assert td.val.values.dtype == torch.float32
    assert td.val.values.shape == (SIZES["val"], 14, max(td.spec.width))
    np.testing.assert_array_equal(td.val.values.numpy(), want)
    assert td.n_classes == 2


def test_pool_and_data_slugs_are_separate(data_root):
    """G23: the smoke rows' tokenizer and mask come from the pool slug, the files from cifar100."""
    _fake(data_root, "cifar100", (3, 32, 32), np.float32, 4)
    td = load_train_data("cifar100pis0020", "cifar100", data_root)
    assert (td.pool_slug, td.data_slug) == ("cifar100pis0020", "cifar100")
    assert td.mask_spec is MASK_SPECS["cifar100pis0020"]
    assert td.train.values.shape == (SIZES["train"], 64, 48)
    with pytest.raises(KeyError):
        load_train_data("nosuchpool", "cifar100", data_root)


def test_split_tensors_validates():
    with pytest.raises(ValueError, match="float32"):
        SplitTensors(values=torch.zeros(4, 2, 3, dtype=torch.float16), y=torch.zeros(4).long())
    with pytest.raises(ValueError, match="int64"):
        SplitTensors(values=torch.zeros(4, 2, 3), y=torch.zeros(4, dtype=torch.int32))
    with pytest.raises(ValueError, match="rows"):
        SplitTensors(values=torch.zeros(4, 2, 3), y=torch.zeros(5).long())
    assert len(SplitTensors(values=torch.zeros(4, 2, 3), y=torch.zeros(4).long())) == 4


# --------------------------------------------------------------------------- mask indices

KIND_SLUGS = ("forda", "audiomnist", "adult", "cifar100")  # ts_span, spec_block, tab_subset, multi


def _rows(mask: np.ndarray) -> np.ndarray:
    return np.stack([np.flatnonzero(r) for r in mask])


@pytest.mark.parametrize("slug", KIND_SLUGS)
def test_mask_one_call(slug, monkeypatch):
    spec = MASK_SPECS[slug]
    rng, ref = np.random.default_rng(99), np.random.default_rng(99)
    calls = []
    for name in ("sample", "simulate_multiblock_batch"):
        real = getattr(masks, name)

        def counted(*a, _real=real, _name=name, **k):
            calls.append(_name)
            return _real(*a, **k)

        monkeypatch.setattr(masks, name, counted)
    idx = mask_indices(spec, rng, 256)
    assert len(calls) == 1, calls
    monkeypatch.undo()

    draw = masks.sample(spec, ref, 256)
    assert rng.bit_generator.state == ref.bit_generator.state
    np.testing.assert_array_equal(rng.integers(0, 2**62, 16), ref.integers(0, 2**62, 16))
    np.testing.assert_array_equal(idx.ctx.numpy(), _rows(draw.context))
    union = np.zeros_like(draw.target)
    for t in idx.tgt:
        np.put_along_axis(union, t.numpy(), True, axis=1)
    np.testing.assert_array_equal(union, draw.target)


@pytest.mark.parametrize(
    ("slug", "ctx", "tgt"), [("forda", 15, 16), ("audiomnist", 32, 32), ("adult", 7, 7)]
)
def test_mask_rectangular_per_sample(slug, ctx, tgt):
    spec = MASK_SPECS[slug]
    idx = mask_indices(spec, np.random.default_rng(1), 256)
    assert isinstance(idx, MaskIdx)
    assert idx.ctx.dtype == torch.int64 and idx.ctx.shape == (256, ctx)
    assert len(idx.tgt) == 1 and idx.tgt[0].shape == (256, tgt) and idx.tgt[0].dtype == torch.int64
    for t in (idx.ctx, idx.tgt[0]):
        assert (t.diff(dim=1) > 0).all()  # ascending per row
        assert t.min() >= 0 and t.max() < spec.n_tokens
    both = torch.cat([idx.ctx, idx.tgt[0]], dim=1).sort(dim=1).values
    assert torch.equal(both, torch.arange(spec.n_tokens).expand(256, -1))  # disjoint, covering


def test_mask_rectangular_multiblock():
    spec = MASK_SPECS["cifar100"]
    for seed in range(5):
        batch = masks.simulate_multiblock_batch(spec, np.random.default_rng(seed), 256)
        idx = mask_indices(spec, np.random.default_rng(seed), 256)
        h, w = batch.target_hw
        assert len(idx.tgt) == 4
        for k, t in enumerate(idx.tgt):  # sampling order, each exactly h*w wide
            assert t.shape == (256, h * w) and t.dtype == torch.int64
            np.testing.assert_array_equal(t.numpy(), _rows(batch.target_blocks[:, k]))
        crop = int(batch.context.sum(axis=1)[0])
        assert idx.ctx.shape == (256, crop) and (idx.ctx.diff(dim=1) > 0).all()
        np.testing.assert_array_equal(idx.ctx.numpy(), _rows(batch.context))


def test_mask_indices_refuses_ragged(monkeypatch):
    spec = MASK_SPECS["adult"]

    def ragged(spec_, rng, n):
        target = np.zeros((n, spec_.n_tokens), dtype=bool)
        target[:, :7] = True
        target[0, 7] = True
        return masks.MaskDraw(context=~target, target=target)

    monkeypatch.setattr(masks, "sample", ragged)
    with pytest.raises(RuntimeError, match="rectangular"):
        mask_indices(spec, np.random.default_rng(0), 4)


# --------------------------------------------------------------------------- validation masks


def _same(a: MaskIdx, b: MaskIdx) -> bool:
    return (
        torch.equal(a.ctx, b.ctx)
        and len(a.tgt) == len(b.tgt)
        and all(torch.equal(x, y) for x, y in zip(a.tgt, b.tgt, strict=True))
    )


def test_val_masks_deterministic():
    spec = MASK_SPECS["forda"]
    n_val = 600  # batches of 256, 256, 88
    a, b = build_val_masks(spec, n_val), build_val_masks(spec, n_val)
    assert val_masks_digest(a) == val_masks_digest(b)
    assert len(val_masks_digest(a)) == 64
    assert val_masks_digest(build_val_masks(spec, n_val, seed_base=2001)) != val_masks_digest(a)
    assert len(a.draws) == 8
    for d, batches in enumerate(a.draws):
        rng = np.random.default_rng(2000 + d)
        want = [mask_indices(spec, rng, m) for m in (256, 256, 88)]
        assert len(batches) == 3
        assert all(_same(x, y) for x, y in zip(batches, want, strict=True))


def test_val_masks_multiblock_short_batch():
    spec = MASK_SPECS["cifar100"]
    vm = build_val_masks(spec, 300, n_draws=2)
    for d, batches in enumerate(vm.draws):
        rng = np.random.default_rng(2000 + d)
        first = mask_indices(spec, rng, 256)
        full = mask_indices(spec, rng, 256)  # simulate 256, keep the first 44
        assert _same(batches[0], first)
        assert batches[1].ctx.shape[0] == 44
        assert torch.equal(batches[1].ctx, full.ctx[:44])
        assert all(torch.equal(t, f[:44]) for t, f in zip(batches[1].tgt, full.tgt, strict=True))


def test_val_masks_per_sample_short_batch_samples_n():
    spec = MASK_SPECS["adult"]
    vm = build_val_masks(spec, 300, n_draws=1)
    rng = np.random.default_rng(2000)
    mask_indices(spec, rng, 256)
    assert _same(vm.draws[0][1], mask_indices(spec, rng, 44))


def test_val_masks_digest_sensitive_to_layout():
    spec = MASK_SPECS["adult"]
    vm = build_val_masks(spec, 300, n_draws=1)
    one = vm.draws[0][0]
    swapped = tdata.ValMasks(draws=((MaskIdx(ctx=one.tgt[0], tgt=(one.ctx,)), vm.draws[0][1]),))
    assert val_masks_digest(swapped) != val_masks_digest(vm)


# Regression pins: the validation masks are a per-dataset constant (A22). These digests change only
# if numpy's PCG64 stream, the frozen masks.py, or this module's canonical layout changes; any of
# those must be a deliberate, logged event, never a silent drift between runs.
# n_val = the real validation sizes of forda (360) and the anchor (5,000). Self-pins, recorded from
# this implementation (2026-11-19, numpy 2.3.5), not an independent oracle.
GOLDEN_DIGESTS = {
    ("forda", 360): "60fd43a016a8ab4bd3e74ace704b70350e7fc2fd20e65b62793b276c237210eb",
    ("cifar100", 5000): "003985d9760052c75169bcc0a4a221dd669b10388f59106bddeedc9405360236",
}


@pytest.mark.parametrize(("slug", "n_val"), sorted(GOLDEN_DIGESTS))
def test_val_masks_golden(slug, n_val):
    digest = val_masks_digest(build_val_masks(MASK_SPECS[slug], n_val))
    assert digest == GOLDEN_DIGESTS[(slug, n_val)]


# --------------------------------------------------------------------------- sampler and loader


def test_epoch_batches_one_permutation():
    rng, ref = np.random.default_rng(3), np.random.default_rng(3)
    sampler = EpochBatches(1000, 256, rng)
    assert len(sampler) == 3
    it = iter(sampler)
    assert rng.bit_generator.state == ref.bit_generator.state  # nothing drawn until consumed
    for _epoch in range(2):
        batches = list(it)
        perm = ref.permutation(1000)
        assert len(batches) == 3 and all(len(b) == 256 for b in batches)  # drop_last
        assert batches == [perm[256 * j : 256 * (j + 1)].tolist() for j in range(3)]
        assert all(isinstance(i, int) for i in batches[0])
        assert rng.bit_generator.state == ref.bit_generator.state  # exactly one permutation
        it = iter(sampler)


def test_epoch_batches_validates():
    with pytest.raises(ValueError):
        EpochBatches(100, 256, np.random.default_rng(0))
    with pytest.raises(TypeError):
        EpochBatches(1000, 256, 0)


@dataclass(frozen=True)
class _Cfg:
    num_workers: int
    persistent_workers: bool = True
    pin_memory: bool = False


def _epochs(num_workers: int, n_epochs: int = 2):
    split = SplitTensors(
        values=torch.arange(1000 * 4 * 3, dtype=torch.float32).reshape(1000, 4, 3),
        y=torch.arange(1000, dtype=torch.int64) % 7,
    )
    rng = np.random.default_rng(11)
    before = torch.get_rng_state()
    loader = make_loader(
        split, EpochBatches(1000, 256, rng), _Cfg(num_workers), 5, device=torch.device("cpu")
    )
    assert loader.num_workers == num_workers
    assert loader.persistent_workers is (num_workers > 0)
    out = [[(xb.clone(), yb.clone()) for xb, yb in loader] for _ in range(n_epochs)]
    assert torch.equal(torch.get_rng_state(), before)  # the loader never draws from torch's RNG
    state = rng.bit_generator.state
    del loader
    return split, out, state


# Python 3.12 warns when a multi-threaded process forks. Only the full suite is multi-threaded
# here (the file alone passes under -W error). Loader workers keep the fork start method on
# purpose (ledger ruling): they share the large token tensors copy-on-write and only index CPU
# tensors, never CUDA; the runner starts the workers before its first CUDA call.
@pytest.mark.filterwarnings(
    r"ignore:This process \(pid=\d+\) is multi-threaded, use of fork\(\) may lead to deadlocks"
    r":DeprecationWarning"
)
def test_loader_worker_invariance():
    split, serial, state0 = _epochs(0)
    _, parallel, state2 = _epochs(2)
    ref = np.random.default_rng(11)
    for e in range(2):
        perm = ref.permutation(1000)
        assert len(serial[e]) == len(parallel[e]) == 3
        for j, ((x0, y0), (x2, y2)) in enumerate(zip(serial[e], parallel[e], strict=True)):
            rows = torch.from_numpy(perm[256 * j : 256 * (j + 1)])
            assert x0.dtype == torch.float32 and x0.shape == (256, 4, 3)
            assert torch.equal(x0, split.values[rows]) and torch.equal(y0, split.y[rows])
            assert torch.equal(x0, x2) and torch.equal(y0, y2)
    # One permutation per epoch, whatever the worker count (resume equivalence, R7).
    assert state0 == state2 == ref.bit_generator.state


def test_loader_pins_only_for_a_cuda_target():
    """Pinned memory only helps host-to-GPU copies, and with a GPU visible torch initializes CUDA
    to pin. A CPU-target loader therefore never pins, whatever the config says. Only the
    attribute is checked: a pinned loader is never iterated here (no CUDA in tests)."""
    split = SplitTensors(values=torch.zeros(300, 2, 3), y=torch.zeros(300, dtype=torch.int64))

    def loader(pin: bool, device: str):
        sampler = EpochBatches(300, 256, np.random.default_rng(0))
        cfg = _Cfg(0, pin_memory=pin)
        return make_loader(split, sampler, cfg, 5, device=torch.device(device))

    assert loader(True, "cpu").pin_memory is False
    assert loader(True, "cuda").pin_memory is True
    assert loader(False, "cuda").pin_memory is False
    assert not torch.cuda.is_initialized()


# --------------------------------------------------------------------------- load_eval_split


def _cfg(pool: str, data: str):
    """The two fields ``load_eval_split`` reads from a ``RunConfig``."""
    return SimpleNamespace(run=SimpleNamespace(pool_slug=pool, dataset=data))


def test_load_eval_split_same_bytes(data_root):
    arrays = _fake(data_root, "forda", (1, 500), np.float32, 2)
    td = load_train_data("forda", "forda", data_root)
    ev = load_eval_split(_cfg("forda", "forda"), data_root)
    for name in ("train", "val"):
        got, want = getattr(ev, name), getattr(td, name)
        assert got.values.numpy().tobytes() == want.values.numpy().tobytes()
        assert got.y.numpy().tobytes() == want.y.numpy().tobytes()
    # The test split is its own rows: tokenized the same way, and disjoint from train and val.
    assert len(ev.test) == SIZES["test"]
    want_test = tdata._split_tensors(td.spec, arrays["test"])
    assert ev.test.values.numpy().tobytes() == want_test.values.numpy().tobytes()
    assert ev.test.y.numpy().tobytes() == want_test.y.numpy().tobytes()
    rows = lambda st: {r.numpy().tobytes() for r in st.values}
    assert not rows(ev.test) & (rows(ev.train) | rows(ev.val))
    np.testing.assert_array_equal(ev.medprobe_idx, td.medprobe_idx)
    assert ev.n_classes == td.n_classes == 2
    manifest = registry.read_manifest("forda", data_root)
    assert (
        ev.split_sha256
        == hashlib.sha256(canonical_json(manifest["split_sha256"]).encode()).hexdigest()
    )


def test_tokenizer_spec_and_split_set_sha256_are_the_loaders(data_root, monkeypatch):
    """Task 27 (R-T27e): the evaluation stage builds encoders from ``tokenizer_spec`` and keys its
    cache on ``split_set_sha256``; the loaders use the same two, and neither reads an array."""
    _fake(data_root, "cifar100", (3, 32, 32), np.float32, 2)
    _fake_adult(data_root)
    for pool, data in (("cifar100pis0020", "cifar100"), ("adult", "adult")):
        td = load_train_data(pool, data, data_root)
        ev = load_eval_split(_cfg(pool, data), data_root)
        manifest = registry.read_manifest(data, data_root)
        with monkeypatch.context() as m:
            m.setattr(registry, "load_arrays", lambda *a, **k: pytest.fail("read an array"))
            assert tdata.tokenizer_spec(pool, data, data_root) == td.spec
            assert tdata.split_set_sha256(data, data_root) == ev.split_sha256
        assert (
            ev.split_sha256
            == hashlib.sha256(canonical_json(manifest["split_sha256"]).encode()).hexdigest()
        )
    with pytest.raises(FileNotFoundError, match="manifest"):
        tdata.tokenizer_spec("forda", "forda", data_root)
    with pytest.raises(FileNotFoundError, match="manifest"):
        tdata.split_set_sha256("forda", data_root)


def test_load_eval_split_pool_and_data_slugs_and_checks(data_root):
    _fake(data_root, "cifar100", (3, 32, 32), np.float32, 2)
    ev = load_eval_split(_cfg("cifar100pis0020", "cifar100"), data_root)
    assert ev.train.values.shape[1:] == (64, 48)
    with pytest.raises(KeyError, match="pool row"):
        load_eval_split(_cfg("nope", "cifar100"), data_root)
    # A test label outside the manifest's classes is refused, like train and val.
    out = registry.processed_dir("cifar100", PV, data_root)
    with np.load(out / "test.npz") as z:
        bad = {k: z[k] for k in z.files}
    bad["y"] = bad["y"] + 5
    write_npz(out / "test.npz", **bad)
    manifest = registry.read_manifest("cifar100", data_root)
    manifest["processed_sha256"]["test.npz"] = sha256_file(out / "test.npz")
    registry.manifest_path("cifar100", data_root).write_text(canonical_json(manifest), "utf-8")
    with pytest.raises(ValueError, match="test labels outside"):
        load_eval_split(_cfg("cifar100pis0020", "cifar100"), data_root)
