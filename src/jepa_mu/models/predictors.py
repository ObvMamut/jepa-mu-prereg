"""The narrow ViT predictor of every family (01 §4.4-§4.6, §5.2) and its D6 init [torch, CPU].

One structure for all three families, because mu's predictor-side term is defined for this
parametrization class (01 §4.1): making B2/B3's predictors convolutional would move them outside
the theory.

    ctx (B, T_ctx, d_fam) at ctx_idx       context features at the visible positions
      -> in_proj: Linear(d_fam -> d_pred)  + positional table[ctx_idx]
    mask query (d_pred)                    + positional table[tgt_idx], one per target position
      -> concatenate [context ; queries]   full self-attention over both
      -> depth pre-norm blocks -> final LayerNorm(d_pred) over the whole sequence
      -> keep the query positions -> out_proj: Linear(d_pred -> d_fam) -> (B, T_tgt, d_fam)

This is upstream's predictor (``vision_transformer.py``: ``predictor_embed`` + positional on the
context, mask tokens + positional on the targets, blocks, ``predictor_norm``, ``predictor_proj``).
For B2/B3 the caller passes the trunk outputs at the visible positions only, so the predictor
never sees the trunk's guess at a filled position (01 §5.2).

**Init (07 D6, 02 §1.8).** ``in_proj`` and ``out_proj`` are the two maps mu reads: W_p =
W_out · W_in (07 D5). Their weights are drawn ``trunc_normal_(std=0.02, a=-2, b=2)`` (absolute
bounds) and their biases set to 0, from ``recipe.init["pred_proj"]``. mu draws the same
distribution in numpy (Task 11's ``init_draws``); the two match in distribution, not bit for bit,
because mu reads a 64-draw ensemble and never this module's single draw. The positional table and
mask query take ``init["tables"]``, and the blocks and norms keep torch's own init.

``apply_pred_init_gain`` is the G2 smoke runs' gain (07 D6): the runner calls it once, on a fresh
start, after ``build_predictor`` and before the optimizer exists, and never on resume.
``predictor_linear_path`` gives a built predictor's W_p for the smoke runs' step-0 |U| (02 §1.8).
"""

import math

import numpy as np
import torch
from torch import nn

from jepa_mu.models.encoders import Transformer, learned_table
from jepa_mu.models.recipes import Recipe


class Predictor(nn.Module):
    """``forward(ctx (B, T_ctx, d_fam), ctx_idx (B, T_ctx), tgt_idx (B, T_tgt)) -> (B, T_tgt, d_fam)``."""

    def __init__(self, recipe: Recipe, n_tokens: int):
        super().__init__()
        d, p = recipe.d_fam, recipe.pred_dim
        self.d_fam = d
        self.in_proj = nn.Linear(d, p)
        self.out_proj = nn.Linear(p, d)
        proj = recipe.init["pred_proj"]
        for lin in (self.in_proj, self.out_proj):
            nn.init.trunc_normal_(lin.weight, std=proj["std"], a=proj["a"], b=proj["b"])
            nn.init.constant_(lin.bias, proj["bias"])
        self.pos = learned_table((n_tokens, p), recipe.init["tables"])
        self.mask_query = learned_table((p,), recipe.init["tables"])
        self.transformer = Transformer(p, recipe.pred_depth, recipe.pred_heads, recipe.mlp_ratio)

    def forward(
        self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor
    ) -> torch.Tensor:
        if ctx.ndim != 3 or ctx.shape[-1] != self.d_fam or tuple(ctx_idx.shape) != ctx.shape[:2]:
            raise ValueError(f"ctx {tuple(ctx.shape)} and ctx_idx {tuple(ctx_idx.shape)}: "
                             f"want (B, T_ctx, {self.d_fam}) and (B, T_ctx)")  # fmt: skip
        if tgt_idx.ndim != 2 or tgt_idx.shape[0] != ctx.shape[0]:
            raise ValueError(f"tgt_idx shape {tuple(tgt_idx.shape)}, want (B, T_tgt)")
        x = self.in_proj(ctx) + self.pos[ctx_idx]
        queries = self.mask_query + self.pos[tgt_idx]
        z = self.transformer(torch.cat([x, queries], dim=1))
        return self.out_proj(z[:, x.shape[1] :])


def build_predictor(recipe: Recipe, n_tokens: int) -> nn.Module:
    """The family's predictor with a positional table of ``n_tokens`` rows, D6-initialized, on the
    CPU. Attributes ``in_proj`` (d_fam -> d_pred) and ``out_proj`` (d_pred -> d_fam) are the
    ``nn.Linear`` maps mu reads."""
    return Predictor(recipe, n_tokens)


def predictor_linear_path(pred: nn.Module) -> np.ndarray:
    """W_p = out_proj.weight @ in_proj.weight in float64, (d_fam, d_fam) (07 D5; 02 §1.8).

    Both weights are cast to float64 first (exact from float32), and the product is numpy's, the
    same arithmetic as the mu core's own W_out · W_in.
    """
    w_out = pred.out_proj.weight.detach().to("cpu", torch.float64).numpy()
    w_in = pred.in_proj.weight.detach().to("cpu", torch.float64).numpy()
    return w_out @ w_in


def apply_pred_init_gain(pred: nn.Module, gain: float) -> None:
    """07 D6: ``in_proj.weight`` and ``out_proj.weight`` times ``gain``, in place, once.

    Nothing else is touched: biases, blocks, norms, mask query and positional table keep their
    init. Call it after ``build_predictor`` and before the optimizer is built, on a fresh start
    only (a resumed run restores the scaled weights from its checkpoint). mu's W_p then scales as
    gain², while the forward output scales as ≈ gain because of the final LayerNorm (07 D6 caveat).
    """
    real = isinstance(gain, (int, float)) and not isinstance(gain, bool)
    if not (real and math.isfinite(gain) and gain > 0):
        raise ValueError(f"pred_init_gain must be a finite real > 0, got {gain!r}")
    with torch.no_grad():
        pred.in_proj.weight.mul_(gain)
        pred.out_proj.weight.mul_(gain)
