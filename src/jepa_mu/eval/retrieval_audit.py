"""The retrieval audit: a representation-collapse diagnostic (prereg §10.3; digest A G-A2, G-A4,
G-A9, G-A11).

Two masked views of the same ``medprobe`` rows are encoded and pooled; each row of view 1 should
retrieve its own view-2 partner by cosine similarity. The observed MRR is compared to a null of
1,000 random re-pairings. The flag is interpretation-only: it moves no verdict.

Frozen readings implemented here, each as its one reading:

* **RD-A2.** Index tie-breaks make exact collapse give an observed MRR equal to every permuted MRR,
  so ``mrr < p99.9`` stays False. Every MRR, observed and null, is ``math.fsum(1/ranks) / n``
  (correctly rounded, so every permutation of one multiset gives the same double; ``np.mean``
  would break that), and ``null_degenerate = null.max() == null.min()`` records the collapse.
* **RD-A4.** ``n = len(medprobe_idx)``: the masks are built for n rows (4 batches at n = 900).
* **RD-A9.** A view is the mean over every position the encoder returns: the visible tokens for B1,
  all T (mask-filled ones included) for B2 and B3. That is ``encode_pooled`` with ``visible_idx``.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from jepa_mu.analysis.frozen import AID
from jepa_mu.analysis.stats import analysis_rng
from jepa_mu.data.masks import MaskSpec
from jepa_mu.eval.features import encode_pooled
from jepa_mu.eval.knn import l2_normalize
from jepa_mu.eval.protocol import (
    AUDIT_BATCH,
    AUDIT_MASK_SEEDS,
    AUDIT_N_PERM,
    AUDIT_PCTL,
)
from jepa_mu.train.data import ValMasks, build_val_masks

# Cosine is the dot product only for unit rows; ``l2_normalize`` leaves a zero row zero. The
# measured max deviation of ``audit_views`` output from unit norm is 1.2e-7. Normalizing again
# would move bits, so the contract is enforced by refusal, never by re-normalizing.
_UNIT_TOL = 1e-5


@dataclass(frozen=True)
class AuditResult:
    mrr: float
    top1: float
    null_p999: float
    flagged: bool
    null_degenerate: bool
    n: int


def audit_views(
    encoder: nn.Module,
    values: torch.Tensor,
    medprobe_idx: np.ndarray,
    mask_spec: MaskSpec,
    *,
    device: torch.device,
    on_masks: Callable[[ValMasks], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The two L2-normalized float32 ``(n, d)`` views of the ``medprobe`` rows, in index order.

    ``values`` is the train split's raw tokens; ``medprobe_idx`` selects the audit rows. Draw 0 of
    ``build_val_masks(spec, n, n_draws=2, seed_base=1001)`` masks view 1 and draw 1 (seed 1002)
    view 2; batch j encodes ``idx[256j : 256j + m]`` with draw v's batch-j context indices.
    ``on_masks`` (optional) is handed that ``ValMasks`` once, before any encoding: the evaluation
    stage records its digests in ``audit.json`` from the masks actually used (Task 27).
    """
    idx = np.asarray(medprobe_idx, dtype=np.int64)
    if idx.ndim != 1 or idx.size == 0:
        raise ValueError(f"medprobe_idx must be a non-empty 1-D index array, got {idx.shape}")
    n = int(idx.size)  # RD-A4: n = len(medprobe), not a fixed 2,048
    masks = build_val_masks(
        mask_spec, n, n_draws=2, seed_base=AUDIT_MASK_SEEDS[0], batch=AUDIT_BATCH
    )
    if on_masks is not None:
        on_masks(masks)
    views = []
    for draw in masks.draws:
        parts = []
        for j, mask in enumerate(draw):
            rows = torch.as_tensor(idx[AUDIT_BATCH * j : AUDIT_BATCH * j + mask.ctx.shape[0]])
            # RD-A9: the mean over every returned position (encode_pooled, unchanged).
            parts.append(
                encode_pooled(
                    encoder,
                    values[rows],
                    device=device,
                    batch_size=AUDIT_BATCH,
                    visible_idx=mask.ctx,
                )
            )
        views.append(l2_normalize(np.concatenate(parts)))
    return views[0], views[1]


def _ranks(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """``(n, n)`` int64: ``R[i, j]`` is the 1-based rank of partner j for query i, under
    ``np.lexsort((j, -s))`` on the float32 cosine row ``s`` (ties go to the smaller index)."""
    n = v1.shape[0]
    s = (v1 @ v2.T).astype(np.float32, copy=False)
    cols = np.arange(n)
    ranks = np.empty((n, n), dtype=np.int64)
    positions = np.arange(1, n + 1)
    for i in range(n):
        ranks[i, np.lexsort((cols, -s[i]))] = positions
    return ranks


def _mrr(ranks: np.ndarray) -> float:
    # RD-A2: fsum, never np.mean.
    return math.fsum(1.0 / ranks) / ranks.size


def audit_stats(v1: np.ndarray, v2: np.ndarray, cell_int: int, seed: int) -> AuditResult:
    """MRR, top-1, the permutation null's 99.9th percentile and the flags (RD-A2).

    The null re-pairs rows with ``rng.permutation(n)``, 1,000 times, from
    ``analysis_rng(8, cell_int, seed)``; each draw's MRR reads the observed rank matrix at
    ``(i, pi(i))``. ``flagged`` is the strict ``mrr < percentile(null, 99.9, "linear")``.

    Both views must already be L2-normalized (what ``audit_views`` returns; all-zero rows are
    allowed): the similarity is the plain dot product, and a ``ValueError`` refuses the rest.
    """
    v1 = np.asarray(v1, dtype=np.float32)
    v2 = np.asarray(v2, dtype=np.float32)
    if v1.ndim != 2 or v1.shape != v2.shape:
        raise ValueError(f"views must share one (n, d) shape, got {v1.shape} and {v2.shape}")
    for name, v in (("v1", v1), ("v2", v2)):
        norm = np.linalg.norm(v, axis=1)
        if np.any((norm != 0) & (np.abs(norm - 1) > _UNIT_TOL)):
            raise ValueError(
                f"{name} rows must be L2-normalized (norm 1 or 0), as audit_views gives"
            )
    n = v1.shape[0]
    ranks = _ranks(v1, v2)
    rows = np.arange(n)
    own = ranks[rows, rows]
    mrr = _mrr(own)
    top1 = float(np.mean(own == 1))
    rng = analysis_rng(AID["audit"], cell_int, seed)
    null = np.array([_mrr(ranks[rows, rng.permutation(n)]) for _ in range(AUDIT_N_PERM)])
    p999 = float(np.percentile(null, AUDIT_PCTL, method="linear"))
    return AuditResult(
        mrr=mrr,
        top1=top1,
        null_p999=p999,
        flagged=bool(mrr < p999),
        null_degenerate=bool(null.max() == null.min()),
        n=n,
    )
