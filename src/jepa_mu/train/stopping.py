"""Stopping rules: plateau (both arms), Arm S compute cap, hard ceiling, stop-reason priority.

Pure python, no torch: the training loop and Arm S import this module, and the rules must be
testable (and auditable) without a model.

The plateau rule is frozen in the pre-registration (prereg §10.7; 02 §1.6 "Rule, exactly", A15)
and is reproduced here verbatim:

* improvement at epoch ``e`` iff ``v_e < best * (1 - 1e-3)`` (min mode, Arm P: validation JEPA
  loss) or ``v_e > best * (1 + 1e-3)`` (max mode, Arm S: validation top-1). Strict: a value that
  lands exactly on the threshold is not an improvement.
* on improvement ``best <- v_e`` and ``best_epoch <- e``. Otherwise nothing moves. A run of
  sub-threshold gains therefore never resets the patience clock, which is the point of the
  relative threshold: slow creep must not keep a plateaued run alive forever.
* ``best`` is initialised by the first update (epoch 1); step 0 is not used.
* stop at the end of epoch ``e`` iff ``e - best_epoch >= patience`` and
  ``e >= warmup_epochs + patience``. The second clause is a floor: the LR warmup is not allowed
  to count against the patience budget (the best epoch can be 1 while the LR is still ramping).

``warmup_epochs`` is the caller's ``W_ep``. Ruling R5 sets ``W_ep = ceil(W / spe)``; this module
just takes the integer.

Why a ``rel`` multiplier rather than an absolute delta: validation losses and accuracies live on
different scales per dataset and backbone, and the rule must be one number across all of them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

StopReason = Literal[
    "plateau", "epoch_cap", "compute_cap", "hard_ceiling", "diverged", "max_steps", "manual"
]

REL = 1e-3
"""Minimum relative improvement (frozen, prereg §10.7)."""


def patience_for(cap_epochs: int) -> int:
    """``max(8, ceil(cap_epochs / 10))``: TS 300 -> 30, anchor 200 -> 20, AU 100 -> 10, SC 80 -> 8.

    Integer arithmetic on purpose: ``-(-cap // 10)`` is an exact ceiling division, with no float
    rounding to reason about.
    """
    return max(8, -(-cap_epochs // 10))


@dataclass
class PlateauStopper:
    """Strict relative plateau detector. Call ``update`` then ``should_stop`` once per epoch."""

    mode: Literal["min", "max"]
    patience: int
    warmup_epochs: int
    rel: float = REL
    best: float | None = None
    best_epoch: int | None = None

    def update(self, epoch: int, value: float) -> bool:
        """Record epoch ``epoch``'s metric. Returns True iff it is a (strict, relative) improvement.

        Raises ``ValueError`` on a non-finite value, before touching any state: the caller maps
        that to ``stopped_by = diverged`` (02 §8; the best finite checkpoint stays primary).
        """
        if not math.isfinite(value):
            raise ValueError(f"non-finite plateau metric at epoch {epoch}: {value!r}")
        if self.mode == "min":
            improved = self.best is None or value < self.best * (1.0 - self.rel)
        elif self.mode == "max":
            improved = self.best is None or value > self.best * (1.0 + self.rel)
        else:
            raise ValueError(f"mode must be 'min' or 'max', got {self.mode!r}")
        if improved:
            self.best = float(value)
            self.best_epoch = int(epoch)
        return improved

    def should_stop(self, epoch: int) -> bool:
        """True at the end of ``epoch`` iff the patience and the warmup-floor clauses both hold."""
        if self.best_epoch is None:
            return False
        return (
            epoch - self.best_epoch >= self.patience and epoch >= self.warmup_epochs + self.patience
        )

    def state_dict(self) -> dict:
        """JSON-plain state (checkpointed with the run)."""
        return {
            "mode": self.mode,
            "patience": self.patience,
            "warmup_epochs": self.warmup_epochs,
            "rel": self.rel,
            "best": self.best,
            "best_epoch": self.best_epoch,
        }

    def load_state_dict(self, d: dict) -> None:
        self.mode = d["mode"]
        self.patience = int(d["patience"])
        self.warmup_epochs = int(d["warmup_epochs"])
        self.rel = float(d["rel"])
        self.best = None if d["best"] is None else float(d["best"])
        self.best_epoch = None if d["best_epoch"] is None else int(d["best_epoch"])


def hard_ceiling_epochs(p_cap_epochs: int) -> int:
    """Arm S runaway guard: 3 x Arm P's epoch cap (02 §2.2). Should never bind."""
    return 3 * p_cap_epochs


def compute_cap_stop(cum_gpu_s: float, epochs_done: int, cap_gpu_s: float) -> bool:
    """Arm S compute cap, checked at an epoch boundary (02 §2.2, A26).

    S stops at the boundary whose cumulative GPU-seconds is nearest ``cap_S``, predicted from the
    running mean epoch time: stop now iff ``cum + mean/2 >= cap``, i.e. iff the cap lies closer
    to this boundary than to the next one. With no epoch done there is no mean, so never stop.
    """
    if epochs_done <= 0:
        return False
    return cum_gpu_s + (cum_gpu_s / epochs_done) / 2.0 >= cap_gpu_s


def s_stop_reason(*, plateau: bool, compute_cap: bool, at_ceiling: bool) -> StopReason | None:
    """Arm S stop reason at one boundary; priority plateau > compute_cap > hard_ceiling (R11)."""
    if plateau:
        return "plateau"
    if compute_cap:
        return "compute_cap"
    if at_ceiling:
        return "hard_ceiling"
    return None
