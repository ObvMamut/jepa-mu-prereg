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

**Phase 3 generalization.** ``fit_heads`` fits one head per LR in lockstep on shared batches and
takes any ``HeadFactory`` (``linear_head`` is today's), over ``(n, d)`` or ``(n, T, d)`` inputs and
any device; ``fit`` is its one-LR, linear-head case and is bitwise what it always was.
``run_protocol`` takes ``probe_seeds`` (the sweep passes ``(0,)``), ``make_head`` and ``device``.
Both take ``on_epoch``, a callback run once after every epoch of every lockstep LR group: the
evaluation stage's heartbeat (Task 27), so a long attentive fit is not mistaken for a hang. It is
called with no arguments and is given nothing, so it can touch no RNG or tensor of the fit.

**One hazard, kept as a loud error.** BatchNorm in train mode cannot normalise a batch of one row.
With ``drop_last=False`` that happens when ``n % batch == 1``. Dropping or padding that row would
change the frozen protocol, so ``fit`` raises instead (and so does ``fit_heads`` for every head,
BatchNorm or not: one n-eligibility rule across heads); the caller then decides (an amendment, not
a silent choice).
"""

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

from jepa_mu.eval.lr_select import select_lr  # used below and re-exported; torch-free home (R-T5a)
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

CPU = torch.device("cpu")
Rngs = tuple[torch.Generator, np.random.Generator]
# (in_dim, n_classes, init generator) -> an untrained head on the CPU. The generator is the probe
# seed's own: a factory must draw every init value from it, and the head's forward must be
# deterministic and never use torch's global RNG (see ``fit_heads``).
HeadFactory = Callable[[int, int, torch.Generator], nn.Module]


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


def linear_head(d: int, n_classes: int, gen: torch.Generator) -> LinearProbe:
    """Today's head: ``LinearProbe(d, C)`` with ``_init_linear`` drawing from ``gen`` (G10)."""
    head = LinearProbe(d, n_classes)
    _init_linear(head.linear, gen)
    return head


def _as_tensors(z: np.ndarray, y: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """``z`` is pooled ``(n, d)`` or a token set ``(n, T, d)``; ``y`` is ``(n,)``."""
    if z.dtype != np.float32:
        raise TypeError(f"probe features must be float32 (prereg §10.2), got {z.dtype}")
    if z.ndim not in (2, 3) or y.shape != (z.shape[0],):
        raise ValueError(f"expected z (n, d) or (n, T, d) and y (n,), got {z.shape} and {y.shape}")
    return torch.from_numpy(np.ascontiguousarray(z)), torch.from_numpy(
        np.ascontiguousarray(y, dtype=np.int64)
    )


def _same_rngs(a: Rngs, b: Rngs) -> bool:
    return bool(torch.equal(a[0].get_state(), b[0].get_state())) and (
        a[1].bit_generator.state == b[1].bit_generator.state
    )


def fit_heads(
    make_head: HeadFactory,
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    lrs: Sequence[float],
    rngs: Callable[[], Rngs],
    *,
    device: torch.device = CPU,
    epochs: int = PROBE_EPOCHS,
    batch: int = PROBE_BATCH,
    on_epoch: Callable[[], None] | None = None,
) -> dict[float, nn.Module]:
    """One head per LR, stepped in lockstep on shared batches; returns them in ``lrs`` order.

    ``rngs()`` is called once per LR and must return *fresh, identical* streams (G10): the heads
    then start from the same weights and see the same epoch orders, and the LR is the only thing
    that differs. That is checked here and refused loudly. Because the orders are identical, one
    permutation per epoch is drawn (from the first stream) and every head consumes it, so the
    result equals the same fits run one after another, bit for bit (``fit`` is this function with
    one LR). The draw order per stream is the protocol's: head init first, then one permutation
    per epoch.

    ``x`` is ``(n, d)`` or ``(n, T, d)`` float32 and stays on the host; each batch is moved to
    ``device`` (a no-op on the CPU), and so is each head after its init. Heads are returned in
    train mode, as ``fit`` always did (``correct`` evals them).

    **What a head must be.** Its forward pass must be deterministic and must not draw from torch's
    global RNG (so no dropout unless it carries its own explicit generator): the fit's epoch
    orders and init come only from ``rngs``, and a head that consumed the global stream would make
    the fit depend on whatever ran before it. (``nn.Linear``'s constructor still draws from the
    global stream before ``_init_linear`` overwrites its values; that is how ``fit`` has always
    behaved and it never affects a fit's output.)

    **One n-eligibility rule for every head.** ``n % batch == 1`` is refused for all heads, with
    or without BatchNorm, so a probe's eligibility never depends on which head is fitted.

    ``on_epoch()`` (optional) runs after each epoch's last step, ``epochs`` times in all; it gets
    no argument, so the fit's bits cannot depend on it (``test_on_epoch_changes_no_bit``).
    """
    xt, yt = _as_tensors(x, y)
    n, d = xt.shape[0], xt.shape[-1]
    if n % batch == 1:
        raise ValueError(
            f"n={n} leaves a last batch of one row, which BatchNorm in train mode cannot "
            f"normalise; the frozen protocol keeps drop_last=False, so this needs a ruling"
        )
    if not lrs:
        raise ValueError("no learning rates to fit")
    if len(set(lrs)) != len(lrs):
        raise ValueError(f"duplicate learning rates {list(lrs)}: the result is keyed by LR")
    streams = [rngs() for _ in lrs]
    if not all(_same_rngs(streams[0], s) for s in streams[1:]):
        raise ValueError("rngs() must return identical fresh streams for every LR (G10)")
    heads = [make_head(d, n_classes, gen).to(device) for gen, _ in streams]
    opts = [
        torch.optim.AdamW(h.parameters(), lr=lr, betas=_BETAS, eps=_EPS, weight_decay=0.0)
        for h, lr in zip(heads, lrs, strict=True)
    ]
    total = total_steps(n, epochs, batch)
    for h in heads:
        h.train()
    np_rng = streams[0][1]
    k = 0
    for _ in range(epochs):
        perm = torch.from_numpy(np_rng.permutation(n))
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            xb, yb = xt[idx].to(device), yt[idx].to(device)
            for head, opt, lr in zip(heads, opts, lrs, strict=True):
                for group in opt.param_groups:
                    group["lr"] = lr_at(lr, k, total)
                loss = F.cross_entropy(head(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            k += 1
        if on_epoch is not None:
            on_epoch()
    return dict(zip(lrs, heads, strict=True))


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
    """Fit one linear head on the train features; returns it (still in train mode).

    Bitwise what it was before ``fit_heads`` existed: ``test_fit_golden_bitwise`` pins it.
    """
    heads = fit_heads(
        linear_head, z_tr, y_tr, n_classes, (lr,), lambda: rngs, epochs=epochs, batch=batch
    )
    head = heads[lr]
    assert isinstance(head, LinearProbe)  # linear_head built it
    return head


@torch.no_grad()
def correct(head: nn.Module, z: np.ndarray, y: np.ndarray) -> int:
    """Top-1 correct count with the head in eval mode (BN running stats), on the head's device."""
    x, t = _as_tensors(z, y)
    device = next(head.parameters()).device
    head.eval()
    hits = 0
    for start in range(0, x.shape[0], _EVAL_CHUNK):
        pred = head(x[start : start + _EVAL_CHUNK].to(device)).argmax(dim=1)
        hits += int((pred == t[start : start + _EVAL_CHUNK].to(device)).sum())
    return hits


@dataclass(frozen=True)
class ProbeResult:
    """``val_correct[lr]`` = correct counts per probe seed (in ``probe_seeds`` order);
    ``test_correct`` = per probe seed at ``chosen_lr`` (None when the test split was not read)."""

    chosen_lr: float
    val_correct: Mapping[float, tuple[int, ...]]
    n_val: int
    test_correct: tuple[int, ...] | None
    n_test: int | None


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
    probe_seeds: Sequence[int] = PROBE_SEEDS,
    make_head: HeadFactory = linear_head,
    device: torch.device = CPU,
    threads: int | None = None,
    on_epoch: Callable[[], None] | None = None,
) -> ProbeResult:
    """3 LRs x ``probe_seeds`` fits on ``train``, LR picked on ``val``, optional test read.

    ``key`` = (cell, arm, seed). All heads are kept until the LR is chosen (they are tiny), so
    the test split is touched only for the heads at the chosen LR, and only if ``use_test``;
    ``z["test"]`` is read nowhere else, so ``z`` may lack the key when ``use_test`` is False.
    The default (3 probe seeds, linear head, CPU) is the frozen 9-fit protocol, unchanged; the
    sweep passes ``probe_seeds=(0,)``, which reuses probe seed 0's streams exactly (prereg:2069).
    ``on_epoch`` goes to every probe seed's ``fit_heads``: ``PROBE_EPOCHS * len(probe_seeds)``
    calls.
    """
    if not probe_seeds:
        raise ValueError("no probe seeds")
    cell, arm, seed = key
    with _threads(threads):
        heads: dict[tuple[float, int], nn.Module] = {}
        val: dict[float, list[int]] = {lr: [] for lr in PROBE_LRS}
        for probe_seed in probe_seeds:

            def rngs(probe_seed: int = probe_seed) -> Rngs:
                return probe_rngs(cell, arm, seed, probe_seed)

            fitted = fit_heads(
                make_head,
                z["train"],
                y["train"],
                n_classes,
                PROBE_LRS,
                rngs,
                device=device,
                on_epoch=on_epoch,
            )
            for lr in PROBE_LRS:
                heads[(lr, probe_seed)] = fitted[lr]
                val[lr].append(correct(fitted[lr], z["val"], y["val"]))
        val_correct = {lr: tuple(v) for lr, v in val.items()}
        chosen = select_lr(val_correct)
        test_correct = None
        n_test = None
        if use_test:
            test_correct = tuple(
                correct(heads[(chosen, s)], z["test"], y["test"]) for s in probe_seeds
            )
            n_test = int(y["test"].shape[0])
    return ProbeResult(chosen, val_correct, int(y["val"].shape[0]), test_correct, n_test)
