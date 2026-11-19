"""EMA teacher for the JEPA context/target encoders (02 §1.2).

The target encoder is not trained by gradient. It is an exponential moving average of the online
encoder, which is what keeps the regression target slowly moving and prevents collapse (the
I-JEPA / BYOL recipe). Three rules, all pre-registered:

* **Init is exact.** ``EMATeacher(online)`` is a deepcopy: at step 0, theta_bar = theta bitwise.
* **Update after every optimizer step, in fp32:** ``theta_bar <- m * theta_bar + (1 - m) * theta``
  over *every* parameter of the online encoder (positional / channel tables and the mask vector
  included; the teacher never uses ``mask_vector``, and tracking it is harmless).
* **No gradients, no optimizer state.** Teacher parameters have ``requires_grad`` False and are
  never given to an optimizer; the momentum ``m`` follows ``ema_momentum`` (linear from ``m0`` to
  ``m_end`` over the epoch cap's step count, not the realized stop).

Buffers (``weight_mask``, ``channel_of_token``) are non-persistent constants in ``encoders.py``;
``update`` copies them anyway so the teacher can never drift from the online structure.

The teacher forward sees the full unmasked sequence (``visible_idx=None``). The caller runs it
under the same bf16 autocast as the rest of the train step (02 §1.2); the update itself is fp32.
"""

import copy

import torch
from torch import nn


def ema_momentum(k: int, total: int, m0: float, m_end: float) -> float:
    """m_k = m0 + (m_end - m0) * k / total, for step k = 0, 1, ...; ``total`` is the schedule's
    steps S. Past the schedule (k >= S, a run trained beyond its horizon) m holds at ``m_end``,
    the same rule as ``train.optim.lr_at`` holding eta_min, so m never overshoots 1."""
    if k < 0 or total < 1:
        raise ValueError(f"need k >= 0 and total >= 1, got k={k}, total={total}")
    if k >= total:
        return m_end
    return m0 + (m_end - m0) * k / total


class EMATeacher(nn.Module):
    """A frozen fp32 copy of the online encoder, moved by ``update`` and read through ``forward``."""

    def __init__(self, online: nn.Module) -> None:
        super().__init__()
        self.encoder = copy.deepcopy(online).float().requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "EMATeacher":
        """The teacher is always in eval mode, so a blanket ``model.train()`` cannot flip it."""
        return super().train(False)

    @torch.no_grad()
    def update(self, online: nn.Module, m: float) -> None:
        """theta_bar <- m * theta_bar + (1 - m) * theta over parameters; buffers are copied."""
        teacher_p = dict(self.encoder.named_parameters())
        online_p = dict(online.named_parameters())
        if teacher_p.keys() != online_p.keys():
            raise ValueError("online encoder's parameter names differ from the teacher's")
        names = list(teacher_p)
        # lerp(a, b, w) = a + w (b - a) = m a + (1 - m) b for w = 1 - m, all in the params' fp32.
        torch._foreach_lerp_(
            [teacher_p[n] for n in names], [online_p[n].detach() for n in names], 1.0 - m
        )
        teacher_b = dict(self.encoder.named_buffers())
        online_b = dict(online.named_buffers())
        if teacher_b.keys() != online_b.keys():
            raise ValueError("online encoder's buffer names differ from the teacher's")
        for n, b in teacher_b.items():
            b.copy_(online_b[n])

    @torch.no_grad()
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """Teacher latents of the full sequence: ``(B, T, D_max) -> (B, T, d_fam)``."""
        return self.encoder(values, visible_idx=None)
