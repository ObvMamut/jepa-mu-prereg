"""Pooled features at the pre-registered layer, and the encoder's content hash (prereg §10.1;
digest 04 §1.1).

**The layer.** Every endpoint and every mediator reads the encoder's terminal feature map, mean-
pooled over the token/position axis (``eval.protocol.LAYER``). ``Encoder.forward`` already ends
at that map: B1/B3 after their final LayerNorm, B2 after its last stage (no final norm, 01 §4.5),
reshaped to ``(B, T, d)``, so ``mean(dim=1)`` *is* B2's global average pool. Pooling here, not in
the encoder, keeps the attentive probe's un-pooled token set the same forward.

**Precision.** Extraction runs in fp32 with autocast disabled (prereg §10.7 "Precision": "feature
extraction, snapshots and the retrieval audit in fp32 without autocast"). ``torch.autocast(...,
enabled=False)`` switches off any autocast the caller is inside, such as the training loop's
bf16 region, so a snapshot taken mid-epoch reads the same bytes as one taken outside it. TF32
off is a process flag set at start-up (``utils.seeding.apply_process_flags``); ``encode_pooled``
and ``mediators.snapshots.take_snapshot`` both refuse to run without it (``require_tf32_off``).

**Mode.** The encoder runs in eval mode and every submodule's own ``training`` flag is restored
afterwards, so a snapshot inside a training epoch leaves the training state as it found it. (No
family has a BatchNorm or dropout today, so eval mode changes no number yet; it stays pinned.)

**Heartbeat.** ``on_batch`` (optional, no arguments) runs after every chunk: the evaluation
stage's beat, so a long extraction inside the run child is not mistaken for a hang (Task 27). It
is given nothing, so no output bit can depend on it.
"""

import hashlib
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from jepa_mu.eval.protocol import EXTRACT_BATCH


def require_tf32_off(where: str) -> None:
    """Raise ``RuntimeError`` unless TF32 is off for matmul and cuDNN (prereg §10.7 "Precision").

    cuDNN's flag defaults to True in torch, so this is a real check, not a formality. It reads the
    legacy ``allow_tf32`` flags, which is what ``apply_process_flags`` sets.
    """
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    if matmul or cudnn:
        raise RuntimeError(
            f"{where}: TF32 must be off: torch.backends.cuda.matmul.allow_tf32 = {matmul}, "
            f"torch.backends.cudnn.allow_tf32 = {cudnn}"
        )


def _forward_batches[T](
    where: str,
    encoder: nn.Module,
    values: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int,
    visible_idx: torch.Tensor | None,
    per_batch: Callable[[torch.Tensor], T],
    on_batch: Callable[[], None] | None = None,
) -> list[T]:
    """The one extraction forward (G-A5: ``encode_pooled`` and ``encode_tokens`` share it, so the
    two cannot drift): validate, eval mode, fp32 with autocast off, ``batch_size`` row chunks.

    ``per_batch`` gets each chunk's ``(b, T, d)`` float32 encoder output on ``device`` and returns
    what to keep (already moved to the CPU); results come back in row order. Modes are restored.
    ``on_batch()`` runs after each chunk's ``per_batch``.
    """
    require_tf32_off(where)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = values.shape[0]
    if n == 0:
        raise ValueError(f"{where}: no rows")
    if visible_idx is not None and visible_idx.shape[0] != n:
        raise ValueError(f"visible_idx has {visible_idx.shape[0]} rows, values has {n}")
    modes = [(m, m.training) for m in encoder.modules()]
    encoder.eval()
    try:
        out = []
        with torch.autocast(device.type, enabled=False):
            for i in range(0, n, batch_size):
                v = values[i : i + batch_size].to(device=device, dtype=torch.float32)
                idx = None if visible_idx is None else visible_idx[i : i + batch_size].to(device)
                out.append(per_batch(encoder(v, idx).float()))
                if on_batch is not None:
                    on_batch()
    finally:
        for m, training in modes:
            m.training = training
    return out


@torch.no_grad()
def encode_pooled(
    encoder: nn.Module,
    values: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 512,
    visible_idx: torch.Tensor | None = None,
    on_batch: Callable[[], None] | None = None,
) -> np.ndarray:
    """``(n, d_fam)`` float32, C-order: ``encoder(values, visible_idx).float().mean(dim=1)``.

    ``values`` is ``(n, T, D_max)`` raw tokens (any device or float dtype; cast to fp32 on
    ``device``); ``visible_idx`` (optional) is ``(n, T_vis)``, row-aligned with ``values``.
    The encoder must already be on ``device``. Rows are processed in ``batch_size`` chunks and
    returned in row order. Batch size 512 is pinned for extraction (digest 04 §1.1, audit F-A9).
    """
    pooled = _forward_batches(
        "encode_pooled",
        encoder,
        values,
        device=device,
        batch_size=batch_size,
        visible_idx=visible_idx,
        per_batch=lambda tok: tok.mean(dim=1).cpu(),
        on_batch=on_batch,
    )
    return np.ascontiguousarray(torch.cat(pooled).numpy(), dtype=np.float32)


@torch.no_grad()
def encode_tokens(
    encoder: nn.Module,
    values: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = EXTRACT_BATCH,
    on_batch: Callable[[], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(pooled (n, d), tokens (n, T, d))`` float32, C-order, from ONE forward per chunk.

    ``pooled`` is the mean of the same token tensor over the token axis, taken on ``device`` just
    as ``encode_pooled`` does, so it is bitwise ``encode_pooled(...)`` (digest A G-A5, T15): the
    linear probe, kNN and attentive endpoints read one extraction pass. Tokens are the full
    un-pooled terminal feature map for the attentive probe; they live in RAM only and are never
    written to the cache. No ``visible_idx``: masked views belong to the audit, which pools.
    """
    n = values.shape[0]
    out: dict[str, torch.Tensor] = {}
    pos = 0

    def keep(tok: torch.Tensor) -> None:
        # One (n, T, d) output filled chunk by chunk: no list of chunks plus a torch.cat copy,
        # which would hold the largest cell's 6.94 GB twice. The copies are exact.
        nonlocal pos
        if not out:
            out["tokens"] = torch.empty((n, *tok.shape[1:]), dtype=torch.float32)
            out["pooled"] = torch.empty((n, tok.shape[2]), dtype=torch.float32)
        b = tok.shape[0]
        out["pooled"][pos : pos + b] = tok.mean(dim=1)
        out["tokens"][pos : pos + b] = tok
        pos += b

    _forward_batches(
        "encode_tokens",
        encoder,
        values,
        device=device,
        batch_size=batch_size,
        visible_idx=None,
        per_batch=keep,
        on_batch=on_batch,
    )
    return out["pooled"].numpy(), out["tokens"].numpy()


def encoder_sha256(encoder: nn.Module) -> str:
    """Hex sha256 of the encoder's state: a content identity for weights, not for code.

    Format (pinned by a test): over ``sorted(state_dict())`` keys, each entry contributes
    ``key.encode() + b"\\0" + repr(shape).encode() + b"\\0" + <fp32 C-order bytes>``. The shape
    frames the bytes, so two states with the same values under different shapes differ; fp32
    is the master-weight dtype (prereg §10.7), so the bytes are the weights themselves.
    """
    h = hashlib.sha256()
    state = encoder.state_dict()
    for key in sorted(state):
        a = state[key].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
        h.update(key.encode() + b"\0" + repr(a.shape).encode() + b"\0" + a.tobytes())
    return h.hexdigest()
