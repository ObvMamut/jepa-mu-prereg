"""Optimizer, learning-rate schedule and parameter groups shared by every training arm (02 §1.0, §1.3).

**What lives here.** Four small, pure pieces the training loop (Task 9) composes:

* the step arithmetic of the schedule (``total_steps``, ``warmup_steps``, ``warmup_epochs``),
* ``lr_at``: linear warmup then cosine decay to ``eta_min``, evaluated per optimizer step ``k``,
* ``param_groups``: the weight-decay split, *by module type*,
* ``build_adamw`` / ``set_lr``: the optimizer, and the one way the loop sets its learning rate.

**The schedule (pre-registered, A23).** With ``S = spe * schedule_epochs`` total steps and
``W = max(3 * spe, round_half_up(S / 20))`` warmup steps (5 % of the run, but never under three
epochs), step ``k = 0, 1, ...`` uses

    k <  W :  base * (k + 1) / W                                     (reaches ``base`` at k = W - 1)
    W <= k < S :  eta_min + (base - eta_min) * 0.5 * (1 + cos(pi * (k - W) / (S - W)))
    k >= S :  eta_min                                                (Arm S only runs past S)

with ``eta_min = base / 100``. The cosine length is the *epoch cap*, never the realized stop, so an
early-stopped run is still on the same curve as one that ran to the cap (02 §1.0).

**Why exact arithmetic for W.** ``0.05 * S`` in binary floating point can land a hair under a
``.5`` tie (the 0.145 * 100 trap in ``utils.numeric``) and round the wrong way. ``S / 20`` is
computed as a ``Fraction`` and rounded by the frozen ``round_half_up``, so W is the same integer on
every machine. ``frac`` is converted with ``Fraction(frac).limit_denominator()``, which turns the
float ``0.05`` back into 1/20 rather than its 55-digit binary expansion.

**Why weight decay is by module type, never by ndim (02:108, A24).** Decay touches the ``weight`` of
``nn.Linear`` / ``nn.Conv1d`` / ``nn.Conv2d`` only. Everything else is exempt: biases, norm
parameters, ``nn.Embedding``, the learned positional / channel / mask tables, the predictor's mask
query and positional table, and ``TokenwiseLinear``'s weight *and* bias (its weight is a 3-D tensor
that an "ndim >= 2 decays" rule would wrongly decay, and the learned tables are 1-D or 2-D
look-up tables that are not matrices acting on activations). The rule is applied per owning module,
so a parameter can never be classified by its shape.

``TrainerCfg`` (Task 2) is not imported: ``build_adamw`` only needs the three attributes in
``TrainerLike``, which keeps this module a leaf.
"""

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Protocol

import torch
from torch import nn

from jepa_mu.utils.numeric import round_half_up


class TrainerLike(Protocol):
    """The optimizer fields of ``TrainerCfg`` that ``build_adamw`` reads (02 §1.0)."""

    @property
    def betas(self) -> tuple[float, float]: ...

    @property
    def eps(self) -> float: ...

    @property
    def weight_decay(self) -> float: ...


def total_steps(spe: int, schedule_epochs: int) -> int:
    """S = steps per epoch x schedule length in epochs."""
    return spe * schedule_epochs


def warmup_steps(spe: int, schedule_epochs: int, min_epochs: int = 3, frac: float = 0.05) -> int:
    """W = max(min_epochs * spe, round_half_up(frac * S)), the second term in exact rationals."""
    s = Fraction(total_steps(spe, schedule_epochs))
    return max(min_epochs * spe, round_half_up(s * Fraction(frac).limit_denominator()))


def warmup_epochs(spe: int, schedule_epochs: int) -> int:
    """ceil(W / spe): the first epoch boundary at or after warmup ends (ruling R5).

    The prereg's plateau floor is stated in epochs, but W need not be a whole number of epochs
    (smoke: W = 656 steps = 3.75 epochs), so the floor starts at the next boundary.
    """
    return -(-warmup_steps(spe, schedule_epochs) // spe)


def lr_at(
    k: int, base: float, spe: int, schedule_epochs: int, eta_min_ratio: float = 0.01
) -> float:
    """Learning rate for optimizer step ``k`` (0-based); see the module docstring."""
    if k < 0:
        raise ValueError(f"step k must be >= 0, got {k}")
    w, s = warmup_steps(spe, schedule_epochs), total_steps(spe, schedule_epochs)
    # Exact rational product, so eta_min_ratio 0.01 gives bitwise ``base / 100`` (prereg §10.7).
    eta_min = float(Fraction(base) * Fraction(eta_min_ratio).limit_denominator())
    # k >= S is checked first: a 1-epoch shape-pass horizon has W > S, and past S the LR is
    # eta_min whatever W is. For every real cap (>= 50 epochs) W < S and the order is moot.
    if k >= s:
        return eta_min
    if k < w:
        return base * (k + 1) / w
    return eta_min + (base - eta_min) * 0.5 * (1.0 + math.cos(math.pi * (k - w) / (s - w)))


def param_groups(*modules: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """``(decay, no_decay)``: split every parameter of ``modules`` by its owning module's type.

    Decay iff the owner is ``nn.Linear`` / ``nn.Conv1d`` / ``nn.Conv2d`` and the parameter is named
    ``"weight"``; all else is no-decay. Asserts that each parameter lands in exactly one group, and
    that none is reached twice (the same module passed twice, or a parameter shared across
    modules), because a duplicate in an optimizer raises late and unhelpfully.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for root in modules:
        for module_name, module in root.named_modules():
            decays = isinstance(module, nn.Linear | nn.Conv1d | nn.Conv2d)
            for name, p in module.named_parameters(recurse=False):
                assert id(p) not in seen, f"parameter {module_name}.{name} reached twice"
                seen.add(id(p))
                (decay if decays and name == "weight" else no_decay).append(p)
    everything = {id(p) for root in modules for p in root.parameters()}
    assert seen == everything, "param_groups missed a parameter"
    assert len(decay) + len(no_decay) == len(seen)
    return decay, no_decay


def build_adamw(
    modules: Sequence[nn.Module], base_lr: float, cfg: TrainerLike
) -> torch.optim.AdamW:
    """AdamW over ``modules`` with two groups: decayed (``cfg.weight_decay``) then no-decay (0)."""
    decay, no_decay = param_groups(*modules)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=base_lr,
        betas=cfg.betas,
        eps=cfg.eps,
    )


def set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    """Set every group's learning rate; the loop calls this before each ``opt.step()`` (AU item 13)."""
    for group in opt.param_groups:
        group["lr"] = lr
