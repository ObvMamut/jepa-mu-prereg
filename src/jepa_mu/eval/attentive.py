"""The attentive probe (prereg §10.2 "attentive"; digest A G-A6, G-A7, RD-A7).

**What it is.** A small attention pooler over the frozen encoder's *token set* ``(n, T, d)``, then
a linear classifier: ``LayerNorm(d)`` on the tokens (one LN, feeding keys *and* values), 4 learned
queries attending over them with 4 heads, ``out_proj``, the 4 query outputs flattened to ``4d``,
``BatchNorm1d(4d, affine=False)`` and ``Linear(4d, C)``. No MLP, no residual. Why: it asks "can a
tiny learned readout find the class in the tokens", where the linear probe asks the same of the
mean-pooled vector.

**RD-A7 (frozen reading, one path, no switch).** One LN, not two (V-JEPA-style poolers normalise
once; two would add ``2d`` parameters). The queries are not normalised. Attention uses the
``nn.MultiheadAttention(d, 4, bias=True, batch_first=True)`` *parameterisation*: its parameters
are stored and counted, but its ``forward`` is never called. The init is drawn **in this order from
the probe seed's torch generator on the CPU**: queries ``N(0, 0.02)``; ``in_proj_weight``
Xavier-uniform; ``out_proj.weight`` Kaiming-uniform (``a = sqrt(5)``); the classifier through
``_init_linear``. Biases start at 0 and the LN at weight 1 / bias 0 (what MHA's own reset does).
The parameter count is every parameter, ``b_k`` included: ``4d + 2d + (4d^2 + 4d) + (4dC + C)``.

**G-A6: the folded forward.** The full recipe projects all ``T`` tokens to keys and values for
every query: ``O(B T d^2)`` FLOPs. The two projections can be moved off the tokens instead. For
head ``h`` with query ``q`` (``d_h = d / 4``)::

    u_{q,h} = W_{k,h}^T (W_{q,h} q + b_{q,h}) / sqrt(d_h)       # (d,), independent of the batch
    a_{q,h} = softmax_t( LN(x)_t . u_{q,h} )                     # b_k adds a constant: cancels
    out_{q,h} = (sum_t a_{q,h,t} LN(x)_t) W_{v,h}^T + b_{v,h}    # sum first, project once

Both are exact rewrites of the same function (the attention-weighted mean commutes with the linear
value projection because the weights sum to 1), so the output and every gradient equal the full
form's. ``b_k`` is therefore never used and its gradient is zero; it is still a parameter, so the
count stays the one the recipe has. Cost is about ``d/16`` of the full form's FLOPs. Everything is
float32 plain matmul and softmax (no fused SDPA, whose backward need not be deterministic).

**Head contract** (``linear_probe.fit_heads``): the forward is deterministic and never touches
torch's global RNG, and the init comes only from the generator ``fit_heads`` passes. The
constructors of ``nn.MultiheadAttention`` and ``nn.Linear`` do draw from the global stream, but
every value they draw is overwritten before use, exactly as ``linear_head`` already behaves.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from jepa_mu.eval.linear_probe import _init_linear
from jepa_mu.eval.protocol import ATT_HEADS, ATT_LN_EPS, ATT_QUERIES, ATT_QUERY_STD, BN_MOMENTUM


class AttentiveProbe(nn.Module):
    """LN on tokens, 4 queries x 4 heads (folded), ``out_proj``, flatten, BN, ``Linear(4d, C)``."""

    def __init__(self, d: int, n_classes: int):
        super().__init__()
        if d % ATT_HEADS:
            raise ValueError(f"d={d} must be divisible by the {ATT_HEADS} attention heads")
        self.d = d
        self.ln = nn.LayerNorm(d, eps=ATT_LN_EPS)
        self.queries = nn.Parameter(torch.empty(ATT_QUERIES, d))
        # Parameters only: ``forward`` below never calls ``mha(...)`` (the folded form, G-A6).
        self.mha = nn.MultiheadAttention(d, ATT_HEADS, bias=True, batch_first=True)
        self.bn = nn.BatchNorm1d(ATT_QUERIES * d, affine=False, momentum=BN_MOMENTUM)
        self.head = nn.Linear(ATT_QUERIES * d, n_classes)

    @property
    def n_params(self) -> int:
        """Every parameter, ``b_k`` included: ``4d + 2d + (4d^2 + 4d) + (4dC + C)`` (A T9)."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """``tokens`` ``(B, T, d)`` float32 -> logits ``(B, C)``. See the module docstring."""
        b, _, d = tokens.shape
        h, dh = ATT_HEADS, d // ATT_HEADS
        x = self.ln(tokens)
        w_q, w_k, w_v = self.mha.in_proj_weight.chunk(3)  # each (d, d), rows grouped by head
        b_q, _b_k, b_v = self.mha.in_proj_bias.chunk(3)  # b_k cancels in the softmax: unused
        q = (self.queries @ w_q.T + b_q).view(ATT_QUERIES, h, dh)  # (Q, H, dh)
        u = torch.einsum("qhe,hed->qhd", q, w_k.view(h, dh, d)) / math.sqrt(dh)  # (Q, H, d)
        scores = x @ u.reshape(ATT_QUERIES * h, d).T  # (B, T, Q*H)
        a = scores.softmax(dim=1)
        pooled = a.transpose(1, 2) @ x  # (B, Q*H, d): sum_t a_t LN(x)_t
        pooled = pooled.view(b, ATT_QUERIES, h, d)
        out = torch.einsum("bqhd,hed->bqhe", pooled, w_v.view(h, dh, d)) + b_v.view(h, dh)
        out = F.linear(
            out.reshape(b, ATT_QUERIES, d), self.mha.out_proj.weight, self.mha.out_proj.bias
        )
        return self.head(self.bn(out.reshape(b, ATT_QUERIES * d)))


def attentive_head(d: int, n_classes: int, gen: torch.Generator) -> AttentiveProbe:
    """An ``AttentiveProbe`` initialised from ``gen`` in RD-A7's pinned order (a ``HeadFactory``)."""
    probe = AttentiveProbe(d, n_classes)
    with torch.no_grad():
        nn.init.normal_(probe.queries, 0.0, ATT_QUERY_STD, generator=gen)  # 1. queries
        nn.init.xavier_uniform_(probe.mha.in_proj_weight, generator=gen)  # 2. q, k, v projections
        nn.init.kaiming_uniform_(probe.mha.out_proj.weight, a=math.sqrt(5), generator=gen)  # 3.
        _init_linear(probe.head, gen)  # 4. classifier: weight then bias
        nn.init.zeros_(probe.mha.in_proj_bias)
        nn.init.zeros_(probe.mha.out_proj.bias)
        nn.init.ones_(probe.ln.weight)
        nn.init.zeros_(probe.ln.bias)
    return probe
