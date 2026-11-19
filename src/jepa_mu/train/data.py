"""Training data: split tensors, the medprobe index, validation masks, the epoch sampler and loader.

Spec: 02 §1.3 (epochs and dataloading), §1.6 (the 8 fixed validation draws, A22), A20 (one masks
call per optimizer step), A35 / §7.3 (one stateful data-order generator per run); digest 02 D01,
G16, G20; digest 04 G22, G23; plan rulings R6, R7, R15.

What lives in RAM
-----------------
Each split is tokenized **once**, at load, into a ``(n, T, D_max)`` float32 CPU tensor (G20). The
frozen tokenizer returns values in the input's dtype (float16 for the spectrogram rows), and the
encoders take float32, so the cast happens here. It is exact: float32 holds every float16 value,
which a test checks by casting back. The largest train split (CIFAR-100, 45,000 × 64 × 48) is
553 MB, which a 16 GB laptop holds easily, so nothing is re-read or re-tokenized per epoch.

Training reads only the train and validation splits. ``load_train_data`` never opens the test split
(R15: the test split is touched exactly once, by the final probe, 03 §0), and a test replaces
``test.npz`` with garbage to prove it. The evaluation stage alone reads the test split, through
``load_eval_split``.

``pool_slug`` and ``data_slug`` are separate on purpose (digest 04 G23). The pool slug picks the
tokenizer and the mask distribution (``MASK_SPECS``); the data slug picks the files. They differ
only for rows that have no files of their own, such as the init-gain smoke rows, whose data are
CIFAR-100's (03 §1b.5).

Masks
-----
``mask_indices`` turns **one** call of the frozen mask module into index tensors: for the
multiblock kind, ``simulate_multiblock_batch(spec, rng, n)``; for every other kind,
``sample(spec, rng, n)``. For multiblock, ``sample`` is itself one ``simulate_multiblock_batch``
call, so both consume the generator identically. Training calls it once per optimizer step with
n = 256, before any micro-batch split (A20), so the anchor's mask is the 256-sample collated
draw that μ was filed for. Exactly one call per step matters twice: it fixes the mask
distribution, and it makes the mask stream's position a function of the step counter alone,
which is what a resumed run relies on.

Every kind gives a constant token count per row within one call (ts_span C·masked_steps, the
spectrogram's 32, tabular n_masked, multiblock's batch-minimum context crop and its h·w target
blocks), so the indices are rectangular ``(B, k)`` tensors. ``mask_indices`` checks this and
raises instead of padding: a ragged row would mean the frozen module changed.

Validation masks (A22)
----------------------
8 draws per validation sample, per dataset, never per run: draw d uses
``np.random.default_rng(2000 + d)`` over the validation split in index order, in batches of 256.
Multiblock always simulates a full 256-sample batch and keeps the first n rows of a short last
batch (so the crop statistics match training's); the per-sample kinds simply sample n. The draws
are a deterministic function of ``(spec, n_val)``, so every seed and family of a dataset sees
identical validation masks, and ``val_masks_digest`` pins them: a run records the digest, and
two runs of one dataset must agree on it byte for byte.

Data order (R7)
---------------
``EpochBatches`` holds the run's stream-1 generator and draws ``rng.permutation(n)`` once per
epoch, lazily, on the first batch request, then yields ``n // batch`` full batches
(``drop_last``). The generator is the run's checkpointed object: the checkpoint captures its state
at an epoch boundary and ``restore_rng`` writes it back in place, so the sampler (which keeps a
reference) resumes on the exact next permutation. The permutation is drawn lazily because
``DataLoader`` calls ``iter()`` on its batch sampler more than once when it builds a worker
iterator; only the iterator that is actually consumed draws.

The loader (R6, D01)
--------------------
Workers only gather pre-tokenized rows by index: the permutation and the masks are drawn in the
main process, so batch contents do not depend on the worker count (a test compares 0 and 2
workers). The loader gets a private ``torch.Generator`` seeded from the worker base seed, because
``DataLoader`` otherwise draws every iterator's base seed from torch's *global* RNG. A
non-persistent loader would then advance that global RNG once per epoch and a persistent one once
per process, and a resumed run would not match an uninterrupted one.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch

from jepa_mu.data import masks, registry
from jepa_mu.data.masks import MASK_SPECS, MaskSpec
from jepa_mu.data.tokenizers import TokenizerSpec, spec_for, tokenize
from jepa_mu.utils.hashing import canonical_json
from jepa_mu.utils.seeding import worker_init_fn

if TYPE_CHECKING:
    from jepa_mu.runner.resolve import RunConfig

BATCH = 256  # 02:111 (batch 256, drop_last), [PIN:G1]
VAL_DRAWS = 8  # 02:173-186, A22
VAL_SEED_BASE = 2000  # draw d uses default_rng(2000 + d), A22
_DIGEST_TAG = b"jepa_mu.train.data.val_masks/v1\n"


# --------------------------------------------------------------------------- split tensors


@dataclass(frozen=True, eq=False)
class SplitTensors:
    """One split in RAM: ``values`` (n, T, D_max) float32 CPU, ``y`` (n,) int64 CPU."""

    values: torch.Tensor
    y: torch.Tensor

    def __post_init__(self) -> None:
        v, y = self.values, self.y
        if v.dtype != torch.float32 or v.ndim != 3 or v.device.type != "cpu":
            raise ValueError(f"values must be a (n, T, D_max) float32 CPU tensor, got "
                             f"{v.dtype} {tuple(v.shape)} on {v.device}")  # fmt: skip
        if y.dtype != torch.int64 or y.ndim != 1 or y.device.type != "cpu":
            raise ValueError(f"y must be a (n,) int64 CPU tensor, got {y.dtype} {tuple(y.shape)}")
        if v.shape[0] != y.shape[0]:
            raise ValueError(f"values has {v.shape[0]} rows but y has {y.shape[0]}")

    def __len__(self) -> int:
        return self.values.shape[0]


@dataclass(frozen=True, eq=False)
class TrainData:
    """Everything a training run reads from disk, loaded once (the test split is never read)."""

    pool_slug: str  # tokenizer + MASK_SPECS key (smoke rows: their own pool row)
    data_slug: str  # the processed dataset the arrays come from
    spec: TokenizerSpec
    mask_spec: MaskSpec
    train: SplitTensors
    val: SplitTensors
    medprobe_idx: np.ndarray  # int64 indices into the train split (snapshot probe set, 03 §5.3)
    n_classes: int
    # sha256 of medprobe.json: manifest["split_sha256"]["medprobe"], which load_index verified.
    # The mediator snapshots carry it as ``probe_set_hash`` (controller ruling).
    medprobe_sha256: str

    @property
    def spe(self) -> int:
        """Optimizer steps per epoch: ``len(train) // 256`` (drop_last)."""
        return len(self.train) // BATCH


def _split_tensors(spec: TokenizerSpec, arrays: dict[str, np.ndarray]) -> SplitTensors:
    """Tokenize one split once, cast exactly to float32 (G20)."""
    x = arrays["x"]
    if spec.kind == "tab":
        # A tabular split without categorical columns may omit ``cat`` (the registry allows
        # that only when the manifest lists none); the tokenizer still takes an (n, 0) block.
        cat = arrays.get("cat", np.zeros((x.shape[0], 0), dtype=np.int64))
        tokens = tokenize(spec, (x, cat))
    else:
        tokens = tokenize(spec, x)
    want = (x.shape[0], spec.n_tokens, max(spec.width))
    if tokens.values.shape != want:
        raise ValueError(f"{spec.name}: tokens {tokens.values.shape}, want {want}")
    values = np.ascontiguousarray(tokens.values, dtype=np.float32)
    return SplitTensors(
        values=torch.from_numpy(values), y=torch.from_numpy(arrays["y"].astype(np.int64))
    )


def _manifest(data_slug: str, data_root: Path) -> dict:
    manifest = registry.read_manifest(data_slug, data_root)
    if manifest is None:
        path = registry.manifest_path(data_slug, data_root)
        raise FileNotFoundError(f"{data_slug}: no manifest at {path}")
    return manifest


def tokenizer_spec(pool_slug: str, data_slug: str, data_root: Path) -> TokenizerSpec:
    """The tokenizer of pool row ``pool_slug`` over ``data_slug``, from the manifest alone (no
    array is read): the spec ``load_train_data`` tokenizes with, so an encoder built from it fits
    that run's tensors (the evaluation stage builds its encoders this way). ``FileNotFoundError``
    without a manifest."""
    return spec_for(pool_slug, _manifest(data_slug, data_root))


def split_set_sha256(data_slug: str, data_root: Path) -> str:
    """sha256 of ``canonical_json(manifest["split_sha256"])``: one id for every split-index file
    (train, val, test, medprobe, mu_subsample), from the manifest alone. ``EvalSplits.split_sha256``
    is this value, and the feature cache pins it. ``FileNotFoundError`` without a manifest."""
    manifest = _manifest(data_slug, data_root)
    return hashlib.sha256(canonical_json(manifest["split_sha256"]).encode("utf-8")).hexdigest()


def load_train_data(pool_slug: str, data_slug: str, data_root: Path) -> TrainData:
    """Load and tokenize the train and validation splits of ``data_slug`` for pool row
    ``pool_slug``, plus the hash-checked medprobe index. Never reads the test split (R15).

    Raises ``registry.IntegrityError`` on any hash or count mismatch, ``KeyError`` for a pool slug
    that is not a pool row, and ``ValueError`` if the pool row's tokenizer and mask disagree on
    the token count or a label falls outside the manifest's classes.
    """
    if pool_slug not in MASK_SPECS:
        raise KeyError(f"{pool_slug!r} is not a 03 §1b pool row (no MASK_SPECS entry)")
    raw = {s: registry.load_arrays(data_slug, s, data_root) for s in ("train", "val")}
    manifest = registry.read_manifest(data_slug, data_root)  # present: load_arrays needed it
    spec = tokenizer_spec(pool_slug, data_slug, data_root)
    mask_spec = MASK_SPECS[pool_slug]
    if mask_spec.n_tokens != spec.n_tokens:
        raise ValueError(f"{pool_slug}: tokenizer has {spec.n_tokens} tokens, mask "
                         f"{mask_spec.n_tokens}")  # fmt: skip
    n_classes = len(manifest["class_histogram"]["train"])  # dense labels, every class in train
    splits = {s: _split_tensors(spec, a) for s, a in raw.items()}
    for s, st in splits.items():
        if len(st) and (st.y.min() < 0 or st.y.max() >= n_classes):
            raise ValueError(f"{data_slug}: {s} labels outside [0, {n_classes})")
    return TrainData(
        pool_slug=pool_slug,
        data_slug=data_slug,
        spec=spec,
        mask_spec=mask_spec,
        train=splits["train"],
        val=splits["val"],
        medprobe_idx=registry.load_index(data_slug, "medprobe", data_root),
        n_classes=n_classes,
        medprobe_sha256=manifest["split_sha256"]["medprobe"],
    )


@dataclass(frozen=True, eq=False)
class EvalSplits:
    """All three splits for the evaluation stage, tokenized exactly as training tokenized them."""

    train: SplitTensors
    val: SplitTensors
    test: SplitTensors
    medprobe_idx: np.ndarray  # int64 indices into the train split
    n_classes: int
    # split_set_sha256(): one id for every split-index file the features were extracted under.
    split_sha256: str


def load_eval_split(cfg: RunConfig, data_root: Path) -> EvalSplits:
    """Train, val and test of the run's dataset for the evaluation stage (digest A G-A3, T15).

    Train and val are ``load_train_data``'s own tensors (the very call, so the bytes are the
    training loader's); test is tokenized by the same ``_split_tensors`` with the same tokenizer
    spec and range-checked like the other two. **Only the evaluation stage may call this**: it
    is the one place the test split is read (R15); ``load_train_data`` still never opens it.
    """
    td = load_train_data(cfg.run.pool_slug, cfg.run.dataset, data_root)
    test = _split_tensors(td.spec, registry.load_arrays(td.data_slug, "test", data_root))
    if len(test) and (test.y.min() < 0 or test.y.max() >= td.n_classes):
        raise ValueError(f"{td.data_slug}: test labels outside [0, {td.n_classes})")
    return EvalSplits(
        train=td.train,
        val=td.val,
        test=test,
        medprobe_idx=td.medprobe_idx,
        n_classes=td.n_classes,
        split_sha256=split_set_sha256(td.data_slug, data_root),
    )


# --------------------------------------------------------------------------- mask indices


@dataclass(frozen=True, eq=False)
class MaskIdx:
    """One masks call as index tensors.

    ``ctx`` (B, T_ctx) int64, ascending per row: the visible tokens. ``tgt``: one (B, T_tgt) block
    for the per-sample kinds; for multiblock the ``n_pred`` blocks (B, h·w) in sampling order, one
    predictor pass each (02 §1.1; the union is never formed).
    """

    ctx: torch.Tensor
    tgt: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        rows = self.ctx.shape[0] if self.ctx.ndim == 2 else None
        for t in (self.ctx, *self.tgt):
            if t.dtype != torch.int64 or t.ndim != 2 or t.shape[0] != rows:
                raise ValueError(f"index tensors must be (B, k) int64 with one B, got "
                                 f"{t.dtype} {tuple(t.shape)}")  # fmt: skip
        if not self.tgt:
            raise ValueError("a MaskIdx needs at least one target block")

    def head(self, n: int) -> MaskIdx:
        """The first ``n`` rows (a short validation batch of a simulated multiblock batch)."""
        return MaskIdx(ctx=self.ctx[:n].clone(), tgt=tuple(t[:n].clone() for t in self.tgt))


def _row_indices(mask: np.ndarray, what: str) -> torch.Tensor:
    """(n, T) bool -> (n, k) int64 token indices, ascending per row; k must be the same in
    every row."""
    counts = mask.sum(axis=1)
    if (counts != counts[0]).any():
        raise RuntimeError(f"{what}: per-row token counts {counts.min()}..{counts.max()} differ; "
                           "index tensors must be rectangular")  # fmt: skip
    _, cols = np.nonzero(mask)  # row-major, so ascending within each row
    return torch.from_numpy(cols.astype(np.int64).reshape(mask.shape[0], int(counts[0])))


def mask_indices(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskIdx:
    """Exactly one frozen masks call for ``n`` rows, as rectangular index tensors.

    Multiblock: ``simulate_multiblock_batch(spec, rng, n)``, whose target blocks are kept
    separately in sampling order. Other kinds: ``sample(spec, rng, n)``. The generator is left
    exactly where that single call leaves it.
    """
    if spec.kind == "multiblock":
        b = masks.simulate_multiblock_batch(spec, rng, n)
        hw = b.target_hw[0] * b.target_hw[1]
        tgt = tuple(
            _row_indices(b.target_blocks[:, k], f"{spec.name} target block {k}")
            for k in range(b.target_blocks.shape[1])
        )
        if any(t.shape[1] != hw for t in tgt):
            raise RuntimeError(f"{spec.name}: a target block is not {b.target_hw} = {hw} tokens")
        return MaskIdx(ctx=_row_indices(b.context, f"{spec.name} context"), tgt=tgt)
    d = masks.sample(spec, rng, n)
    return MaskIdx(
        ctx=_row_indices(d.context, f"{spec.name} context"),
        tgt=(_row_indices(d.target, f"{spec.name} target"),),
    )


# --------------------------------------------------------------------------- validation masks


@dataclass(frozen=True, eq=False)
class ValMasks:
    """The fixed validation masks: ``draws[d][j]`` is draw d of validation batch j."""

    draws: tuple[tuple[MaskIdx, ...], ...]


def build_val_masks(
    spec: MaskSpec,
    n_val: int,
    n_draws: int = VAL_DRAWS,
    seed_base: int = VAL_SEED_BASE,
    batch: int = BATCH,
) -> ValMasks:
    """The A22 draws: draw d uses ``default_rng(seed_base + d)`` over ``n_val`` samples in index
    order, in batches of ``batch``. A short last batch: multiblock simulates ``batch`` rows and
    keeps the first ones; the per-sample kinds sample exactly that many."""
    for name, v in (("n_val", n_val), ("n_draws", n_draws), ("batch", batch)):
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f"{name} must be a positive int, got {v!r}")
    draws = []
    for d in range(n_draws):
        rng = np.random.default_rng(seed_base + d)
        batches = []
        for start in range(0, n_val, batch):
            m = min(batch, n_val - start)
            if spec.kind == "multiblock":
                batches.append(mask_indices(spec, rng, batch).head(m))
            else:
                batches.append(mask_indices(spec, rng, m))
        draws.append(tuple(batches))
    return ValMasks(draws=tuple(draws))


def val_masks_digest(vm: ValMasks) -> str:
    """sha256 over the canonical byte layout of every index tensor.

    Layout: the tag ``jepa_mu.train.data.val_masks/v1\\n``, then for each draw d and batch j in
    order, for ``ctx`` and then each target block k, an ASCII header ``"{d} {j} ctx {rows}
    {cols}\\n"`` (``tgt{k}`` for a target block) followed by the tensor's values as C-order
    little-endian int64. The headers make the layout self-delimiting, so two different partitions
    of the same numbers cannot collide.
    """
    h = hashlib.sha256(_DIGEST_TAG)
    for d, batches in enumerate(vm.draws):
        for j, idx in enumerate(batches):
            named = (("ctx", idx.ctx), *((f"tgt{k}", t) for k, t in enumerate(idx.tgt)))
            for name, t in named:
                rows, cols = t.shape
                h.update(f"{d} {j} {name} {rows} {cols}\n".encode("ascii"))
                h.update(np.ascontiguousarray(t.numpy(), dtype="<i8").tobytes())
    return h.hexdigest()


# --------------------------------------------------------------------------- sampler and loader


class EpochBatches(torch.utils.data.Sampler[list[int]]):
    """Batches of one seeded permutation per epoch, ``drop_last`` (02 §1.3, A35, R7).

    ``rng`` is the run's stream-1 generator. It is used in place and never copied, so restoring
    its state (``seeding.restore_rng``) moves this sampler too.

    **When to capture it for a checkpoint.** At an epoch boundary: after the epoch's loop has
    consumed its last batch and before the next ``iter(loader)``. With workers, ``iter()``
    prefetches batches at once, which already draws the next epoch's permutation, so a state
    captured after that call would make a resumed run skip one permutation.
    """

    def __init__(self, n: int, batch: int, rng: np.random.Generator) -> None:
        if not isinstance(rng, np.random.Generator):
            raise TypeError(f"rng must be a numpy Generator, got {type(rng).__name__}")
        if batch < 1 or n < batch:
            raise ValueError(f"need n >= batch >= 1 for at least one step, got n={n}, "
                             f"batch={batch}")  # fmt: skip
        self.n, self.batch, self.rng = n, batch, rng

    def __len__(self) -> int:
        return self.n // self.batch

    def __iter__(self) -> Iterator[list[int]]:
        # A generator: the permutation is drawn on the first batch request, not on ``iter()``.
        perm = self.rng.permutation(self.n)
        for j in range(len(self)):
            yield perm[j * self.batch : (j + 1) * self.batch].tolist()


class LoaderCfg(Protocol):
    """What ``make_loader`` reads from the run config's data block (``DataCfg``, Task 2)."""

    num_workers: int
    persistent_workers: bool
    pin_memory: bool


class _Rows(torch.utils.data.Dataset):
    """Row i of a split: ``(values[i], y[i])``. Workers only gather; they never draw."""

    def __init__(self, split: SplitTensors) -> None:
        self.values, self.y = split.values, split.y

    def __len__(self) -> int:
        return self.values.shape[0]

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.values[i], self.y[i]


def make_loader(
    split: SplitTensors,
    sampler: EpochBatches,
    cfg: LoaderCfg,
    worker_base_seed: int,
    *,
    device: torch.device,
) -> torch.utils.data.DataLoader:
    """A loader over ``split`` that yields ``(values (B, T, D_max) float32, y (B,) int64)`` in the
    sampler's order.

    Memory is pinned only when ``cfg.pin_memory`` is set **and** ``device`` is a CUDA device.
    Pinned host memory only speeds up host-to-GPU copies, and with a GPU visible torch pins (and
    so initializes CUDA) whenever ``pin_memory`` is True, even for a run whose target is the CPU.

    ``num_workers = cfg.num_workers``; workers are persistent when there are any and
    ``cfg.persistent_workers`` is set (``DataLoader`` refuses persistence without workers). Each
    worker's python, numpy and torch RNGs are seeded ``worker_base_seed + worker_id``
    (``seeding.worker_init_fn``), and the loader's own base-seed draws come from a private
    generator, never torch's global RNG (module docstring).
    """
    if sampler.n != len(split):
        raise ValueError(f"sampler permutes {sampler.n} rows, the split has {len(split)}")
    workers = int(cfg.num_workers)
    gen = torch.Generator()
    gen.manual_seed(int(worker_base_seed))
    return torch.utils.data.DataLoader(
        _Rows(split),
        batch_sampler=sampler,
        num_workers=workers,
        persistent_workers=bool(cfg.persistent_workers) and workers > 0,
        pin_memory=bool(cfg.pin_memory) and device.type == "cuda",
        worker_init_fn=worker_init_fn(worker_base_seed) if workers > 0 else None,
        generator=gen,
    )
