"""The +BN linear probe: the study's primary endpoint protocol (prereg §10.2; digest 04 §1.2, G10-G12).

**What it is.** A frozen encoder's pooled features ``z`` (``eval.features``) go through
``BatchNorm1d(d, affine=False)`` and one ``Linear(d, C)``. No dropout, no hidden layer. The BN
has no parameters; it only standardises each feature with batch statistics while fitting and with
running statistics (momentum 0.1) at val and test. Why: raw features differ in scale between
checkpoints, and a probe's accuracy should not depend on that, so the probe sees every feature
standardised and a single LR grid works for all runs.

**What is pinned** (all quoted, none re-derived; constants live in ``eval.protocol``):

* AdamW, betas (0.9, 0.999), eps 1e-8, ``weight_decay=0.0`` written out (G11), 100 epochs, batch
  1024, cross-entropy, no early stopping, no augmentation.
* Cosine decay to 0, stepped **per optimizer step**, no warmup: with ``K = epochs * ceil(n/batch)``
  steps, step ``k = 0..K-1`` uses ``lr * 0.5 * (1 + cos(pi k / K))``. ``lr_at(K)`` is exactly 0,
  but no step ever runs at it, so the last step still moves the weights a little.
* ``drop_last=False``: the final partial batch of each epoch is kept. The order is a fresh
  ``rng.permutation(n)`` every epoch from the probe seed's numpy generator.
* 9 fits per (run, checkpoint) = 3 LRs x 3 probe seeds. The LR is the one with the largest *sum*
  over the 3 seeds of val correct-counts (the same ranking as the mean, but compared as integers,
  so a tie is a real tie and not a float rounding artefact). Ties go to the smaller LR (G12).
* Test is read only for the 3 heads at the chosen LR, once each (G12). ``use_test=False`` never
  reads it.
* CPU, float32. The caller fixes the thread count (recorded in the environment fingerprint).

**Seeds (G10).** ``probe_rngs`` keys on ``SeedSequence([root, cell, arm, seed, 3, probe_seed])``
and spawns two children: child 0 seeds a ``torch.Generator`` (head init), child 1 a numpy
``Generator`` (epoch orders). For one probe seed all 3 LRs call ``probe_rngs`` afresh with the
same key, so they start from the same weights and see the same batches, and the LR is the only
thing that differs between them.

**Head init.** ``nn.Linear``'s own reset draws from torch's global RNG, which a fit must never
touch. ``_init_linear`` repeats its rule (Kaiming-uniform with ``a = sqrt(5)`` for the weight,
``U(-1/sqrt(d), 1/sqrt(d))`` for the bias) but draws from the probe seed's generator.

**One hazard, kept as a loud error.** BatchNorm in train mode cannot normalise a batch of one row.
With ``drop_last=False`` that happens when ``n % batch == 1``. Dropping or padding that row would
change the frozen protocol, so ``fit`` raises instead; the caller then decides (an amendment, not
a silent choice).
"""

import math
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from jepa_mu.eval.protocol import (
    BN_MOMENTUM,
    PROBE_BATCH,
    PROBE_EPOCHS,
    PROBE_LRS,
    PROBE_SEEDS,
)
from jepa_mu.utils.seeding import Arm, Stream, seed_sequence, to_torch_seed

_BETAS = (0.9, 0.999)  # = 02's AdamW (prereg:1964), G11
_EPS = 1e-8
_EVAL_CHUNK = 8192  # rows per forward at val/test; BN is in eval mode, so chunking is value-exact

Rngs = tuple[torch.Generator, np.random.Generator]


class LinearProbe(nn.Module):
    """``BatchNorm1d(d, affine=False, momentum=0.1)`` then ``Linear(d, C)``."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        self.bn = nn.BatchNorm1d(d, affine=False, momentum=BN_MOMENTUM)
        self.linear = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.bn(x))


def probe_rngs(cell: int, arm: Arm, seed: int, probe_seed: int) -> Rngs:
    """(torch generator for head init, numpy generator for epoch orders), both fresh (G10)."""
    ss = seed_sequence(cell, arm, seed, Stream.PROBE, probe_seed)
    c0, c1 = ss.spawn(2)
    return torch.Generator().manual_seed(to_torch_seed(c0)), np.random.default_rng(c1)


def total_steps(n: int, epochs: int, batch: int) -> int:
    """``K = epochs * ceil(n / batch)``: the number of optimizer steps of one fit."""
    return epochs * math.ceil(n / batch)


def lr_at(lr: float, k: int, total: int) -> float:
    """Per-step cosine to 0 with no warmup: ``lr * 0.5 * (1 + cos(pi k / K))``."""
    return lr * 0.5 * (1.0 + math.cos(math.pi * k / total))


def _init_linear(lin: nn.Linear, gen: torch.Generator) -> None:
    """``nn.Linear.reset_parameters`` (same distributions) but drawing from ``gen``."""
    nn.init.kaiming_uniform_(lin.weight, a=math.sqrt(5), generator=gen)
    bound = 1.0 / math.sqrt(lin.in_features)
    nn.init.uniform_(lin.bias, -bound, bound, generator=gen)


def _as_tensors(z: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    if z.dtype != np.float32:
        raise TypeError(f"probe features must be float32 (prereg §10.2), got {z.dtype}")
    if z.ndim != 2 or y.shape != (z.shape[0],):
        raise ValueError(f"expected z (n, d) and y (n,), got {z.shape} and {y.shape}")
    return torch.from_numpy(np.ascontiguousarray(z)), torch.from_numpy(
        np.ascontiguousarray(y, dtype=np.int64)
    )


def fit(
    z_tr: np.ndarray,
    y_tr: np.ndarray,
    n_classes: int,
    lr: float,
    rngs: Rngs,
    *,
    epochs: int = PROBE_EPOCHS,
    batch: int = PROBE_BATCH,
) -> LinearProbe:
    """Fit one head on the train features; returns it (still in train mode; ``correct`` evals it)."""
    x, y = _as_tensors(z_tr, y_tr)
    n, d = x.shape
    if n % batch == 1:
        raise ValueError(
            f"n={n} leaves a last batch of one row, which BatchNorm in train mode cannot "
            f"normalise; the frozen protocol keeps drop_last=False, so this needs a ruling"
        )
    torch_gen, np_rng = rngs
    head = LinearProbe(d, n_classes)
    _init_linear(head.linear, torch_gen)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, betas=_BETAS, eps=_EPS, weight_decay=0.0)
    # torch's step() runs a CUDA-graph-capture health check that initialises a CUDA context
    # whenever a GPU is visible. A CPU probe must not create one (it would take VRAM from a
    # concurrent run, and the CPU-only test phase forbids CUDA), and there is nothing to capture.
    opt._accelerator_graph_capture_health_check = lambda: None
    total = total_steps(n, epochs, batch)
    head.train()
    k = 0
    for _ in range(epochs):
        perm = torch.from_numpy(np_rng.permutation(n))
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            for group in opt.param_groups:
                group["lr"] = lr_at(lr, k, total)
            loss = F.cross_entropy(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            k += 1
    return head


@torch.no_grad()
def correct(head: LinearProbe, z: np.ndarray, y: np.ndarray) -> int:
    """Top-1 correct count with BN in eval mode (running stats)."""
    x, t = _as_tensors(z, y)
    head.eval()
    hits = 0
    for start in range(0, x.shape[0], _EVAL_CHUNK):
        pred = head(x[start : start + _EVAL_CHUNK]).argmax(dim=1)
        hits += int((pred == t[start : start + _EVAL_CHUNK]).sum())
    return hits


@dataclass(frozen=True)
class ProbeResult:
    """``val_correct[lr]`` = correct counts per probe seed; ``test_correct`` = per probe seed at
    ``chosen_lr`` (None when the test split was not read)."""

    chosen_lr: float
    val_correct: Mapping[float, tuple[int, int, int]]
    n_val: int
    test_correct: tuple[int, int, int] | None
    n_test: int | None


def select_lr(val_correct: Mapping[float, Sequence[int]]) -> float:
    """The LR with the largest sum of val correct-counts over seeds; ties go to the smaller LR."""
    best_lr, best = None, -1
    for lr in sorted(val_correct):
        total = sum(int(c) for c in val_correct[lr])
        if total > best:
            best_lr, best = lr, total
    if best_lr is None:
        raise ValueError("no learning rates to choose from")
    return best_lr


@contextmanager
def _threads(n: int | None):
    """Scope torch's intra-op and the BLAS/OpenMP pools to ``n`` threads, then restore them."""
    if n is None:
        yield
        return
    previous = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        with threadpool_limits(limits=n):
            yield
    finally:
        torch.set_num_threads(previous)


def run_protocol(
    z: Mapping[str, np.ndarray],
    y: Mapping[str, np.ndarray],
    n_classes: int,
    key: tuple[int, Arm, int],
    *,
    use_test: bool,
    threads: int | None = None,
) -> ProbeResult:
    """9 fits (3 probe seeds x 3 LRs) on ``train``, LR picked on ``val``, optional test read.

    ``key`` = (cell, arm, seed). All 9 heads are kept until the LR is chosen (they are tiny), so
    the test split is touched only for the 3 heads at the chosen LR, and only if ``use_test``.
    """
    cell, arm, seed = key
    with _threads(threads):
        heads: dict[tuple[float, int], LinearProbe] = {}
        val: dict[float, list[int]] = {lr: [] for lr in PROBE_LRS}
        for probe_seed in PROBE_SEEDS:
            for lr in PROBE_LRS:
                head = fit(
                    z["train"], y["train"], n_classes, lr, probe_rngs(cell, arm, seed, probe_seed)
                )
                heads[(lr, probe_seed)] = head
                val[lr].append(correct(head, z["val"], y["val"]))
        val_correct = {lr: (v[0], v[1], v[2]) for lr, v in val.items()}
        chosen = select_lr(val_correct)
        test_correct = None
        n_test = None
        if use_test:
            counts = [correct(heads[(chosen, s)], z["test"], y["test"]) for s in PROBE_SEEDS]
            test_correct = (counts[0], counts[1], counts[2])
            n_test = int(y["test"].shape[0])
    return ProbeResult(chosen, val_correct, int(y["val"].shape[0]), test_correct, n_test)
