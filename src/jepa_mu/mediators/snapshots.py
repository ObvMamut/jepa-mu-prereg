"""Mediator snapshots: cadence, spectra, RankMe, the realized unstable count and the per-run
trajectory summary (prereg §10.5; digest 02 §1.9, 04 §1.6).

**What a snapshot is.** The online encoder embeds the fixed medprobe set (2,048 train samples, or
the whole train split for the four small alternates) at the pre-registered layer: eval mode, fp32,
no autocast, TF32 off, mean-pooled (``eval.features.encode_pooled``). The ``(n, d_fam)`` matrix's
singular values are taken in float64 on the CPU, uncentred and centred (column mean subtracted),
and both full vectors are kept so that any aggregate can be recomputed without retraining.

**Cadence** (prereg §10.5). Step 0 (after init and gain, before step 1), then every ¼ epoch for
epochs 1-5: quarter k = 1..20 at ``round_half_up(k·spe/4)`` optimizer steps, then every 5 epochs
(``5j·spe``, j >= 2), plus the primary (plateau) checkpoint and the final step, which the
training loop adds (and, for seed 0's continuation to the cap, the ``hfix`` step). The quarter step is computed on a ``Fraction``: ``k·spe/4`` is exact, so
a tie such as 15.5 (spe 31, k 2) always rounds up to 16 and binary float error never moves a step.
When spe < 4 (the 900-row splits, spe 3) several k share a step; the steps are a *set*, so the
duplicates collapse to one snapshot (spe 3: 1, 2, 2, 3, ... -> 1, 2, 3, ...).

**Distinct points.** A slope is fitted over distinct steps only. A primary or final snapshot that
lands on a cadence step (e* <= 5 lands on the quarter step e*·spe) is the same weights at the same
step, so it is the same point: ``trajectory_summary`` keeps the first-logged snapshot of each
step, and the point counts it reports are counts of distinct steps actually used.

**Windows** are closed, ``0 <= step/spe <= hi``, and are tested on integers (``step <= hi·spe``),
so no float division decides membership. The x-axis is ``step/spe`` recomputed from the integer
step, not the logged ``epoch_frac`` (which canonical JSON rounds to 12 significant digits).

**Undefined values** (digest 04 G6/G7): RankMe of an all-zero spectrum (exactly constant
embeddings, centred) is NaN, since p = s/Σs is 0/0 and no ε is added. A non-finite embedding
matrix has no spectrum: every singular value is NaN. Slopes skip non-finite points and report how
many points they used; fewer than 2 gives NaN. A realized count whose t or step-0 snapshot is
missing (a run that stopped before epoch 5) or non-finite is ``None``, never 0, because 0 is a
real count that G2 could compare.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from torch import nn

from jepa_mu.eval.features import encode_pooled, require_tf32_off
from jepa_mu.eval.protocol import KAPPA, KAPPA_SEC, T_EPOCH, T_EPOCH_SEC
from jepa_mu.utils.numeric import round_half_up

QUARTERS = 20  # quarter snapshots k = 1..20 cover epochs 0-5 (prereg §10.5)
EVERY = 5  # after epoch 5: every 5 epochs, steps 5j·spe for j >= 2
SLOPE_EPOCHS = 5  # early-rank slope window: epochs 0-5, 21 points nominal (H4's L1 quantity)
ONE_EPOCH = 1  # one-epoch diagnostic (C6) window: epochs 0-1, 5 points nominal
# "hfix": seed 0's weights at the epoch cap after its continuation (digest C G-7); for seed 0
# "final" then marks the primary's stop decision (e_p), as it does for every other P seed.
ROLES = ("init", "quarter", "every5", "primary", "final", "hfix")


def snapshot_steps(spe: int, last_step: int) -> list[int]:
    """Sorted distinct cadence steps <= ``last_step``: 0, the 20 quarter steps, then 5j·spe.

    The primary and final snapshots are not cadence steps; the training loop adds them.
    """
    if spe < 1:
        raise ValueError(f"spe must be >= 1, got {spe}")
    if last_step < 0:
        raise ValueError(f"last_step must be >= 0, got {last_step}")
    steps = {0}
    steps.update(round_half_up(Fraction(k * spe, 4)) for k in range(1, QUARTERS + 1))
    j = 2
    while EVERY * j * spe <= last_step:
        steps.add(EVERY * j * spe)
        j += 1
    return sorted(s for s in steps if s <= last_step)


def singular_values(z: np.ndarray, centred: bool) -> np.ndarray:
    """float64 singular values of ``z`` (n, d), descending, length min(n, d).

    ``centred`` subtracts the column mean first. A non-finite ``z`` gives all-NaN values.
    """
    if z.ndim != 2 or 0 in z.shape:
        raise ValueError(f"singular_values: need a non-empty (n, d) matrix, got {z.shape}")
    x = z.astype(np.float64)
    if not np.isfinite(x).all():
        return np.full(min(x.shape), np.nan)
    if centred:
        x = x - x.mean(axis=0)
    return np.linalg.svd(x, compute_uv=False)


def rankme(s: np.ndarray) -> float:
    """RankMe = exp(-Σ p_i log p_i), p_i = s_i / Σ_j s_j (prereg §10.5, arXiv:2210.02885).

    0·log 0 = 0 and no ε is added; not normalized by d_fam. Σs == 0 or a non-finite value -> NaN.
    """
    s = np.asarray(s, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise ValueError(f"rankme: need a non-empty 1-D spectrum, got shape {s.shape}")
    if not np.isfinite(s).all():
        return math.nan
    if (s < 0).any():
        raise ValueError("rankme: singular values are non-negative")
    total = math.fsum(s.tolist())
    if total == 0.0:
        return math.nan
    p = s / total
    p = p[p > 0]  # 0·log 0 = 0
    return math.exp(-math.fsum((p * np.log(p)).tolist()))


def realized_unstable_count(s_t: np.ndarray, s_0: np.ndarray, kappa: float = KAPPA) -> int:
    """#{i : s_t[i] > kappa·s_0[i]}, strict, on equal-length descending spectra (prereg §10.5).

    Pass the centred spectra. Non-finite input raises: an undefined count is not 0.
    """
    a, b = np.asarray(s_t, dtype=np.float64), np.asarray(s_0, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"realized_unstable_count: spectra shapes {a.shape} vs {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("realized_unstable_count: non-finite spectrum")
    # i indexes the descending-sorted values at both times (prereg §10.5); an unsorted input
    # (e.g. ascending eigenvalues read back from a log) would pair the wrong modes silently.
    if (np.diff(a) > 0).any() or (np.diff(b) > 0).any():
        raise ValueError("realized_unstable_count: spectra must be sorted descending")
    return int(np.count_nonzero(a > kappa * b))


def ols_slope(x: Sequence[float], y: Sequence[float]) -> float:
    """OLS slope Σ(x - x̄)(y - ȳ) / Σ(x - x̄)², float64 with ``math.fsum``.

    Pairs with a non-finite x or y are skipped; fewer than 2 finite points (or no spread in x)
    gives NaN.
    """
    pts = [
        (float(a), float(b))
        for a, b in zip(x, y, strict=True)
        if math.isfinite(a) and math.isfinite(b)
    ]
    if len(pts) < 2:
        return math.nan
    n = len(pts)
    xm = math.fsum(a for a, _ in pts) / n
    ym = math.fsum(b for _, b in pts) / n
    sxx = math.fsum((a - xm) ** 2 for a, _ in pts)
    if sxx == 0.0:
        return math.nan
    return math.fsum((a - xm) * (b - ym) for a, b in pts) / sxx


@dataclass(frozen=True)
class Snapshot:
    """One mediator snapshot. The ``mediators.jsonl`` row is ``asdict(snap) | {"encoder":
    "online"}`` (the loop writes it; non-finite floats become ``None`` there)."""

    step: int
    epoch_frac: float  # step / spe
    roles: tuple[str, ...]  # subset of ROLES
    sv: tuple[float, ...]  # uncentred singular values, float64, descending
    sv_c: tuple[float, ...]  # centred singular values
    rankme: float
    rankme_c: float  # H4's trajectory summary reads this one
    n_rows: int
    probe_set_hash: str  # sha256 of medprobe.json


def take_snapshot(
    encoder: nn.Module,
    probe_values: torch.Tensor,
    *,
    step: int,
    spe: int,
    roles: tuple[str, ...],
    probe_set_hash: str,
    device: torch.device,
) -> Snapshot:
    """Embed the probe set with ``encoder`` (fp32, no autocast) and summarize its spectra.

    Raises ``RuntimeError`` unless TF32 is off for both matmul and cuDNN (prereg §10.7
    "Precision": set at process start; cuDNN's flag defaults to True in torch).
    """
    require_tf32_off("take_snapshot")
    roles = tuple(roles)
    if not roles or len(set(roles)) != len(roles) or any(r not in ROLES for r in roles):
        raise ValueError(f"roles must be distinct, non-empty, from {ROLES}; got {roles}")
    if spe < 1 or step < 0:
        raise ValueError(f"need spe >= 1 and step >= 0, got spe={spe}, step={step}")
    z = encode_pooled(encoder, probe_values, device=device)
    sv, sv_c = singular_values(z, centred=False), singular_values(z, centred=True)
    return Snapshot(
        step=step,
        epoch_frac=step / spe,
        roles=roles,
        sv=tuple(sv.tolist()),
        sv_c=tuple(sv_c.tolist()),
        rankme=rankme(sv),
        rankme_c=rankme(sv_c),
        n_rows=int(z.shape[0]),
        probe_set_hash=probe_set_hash,
    )


def trajectory_summary(snaps: Sequence[Snapshot], spe: int) -> dict:
    """Per-run mediator summaries over distinct steps (prereg §10.5).

    Keys: ``early_rank_slope`` / ``early_rank_n_points`` (centred RankMe vs step/spe over
    0 <= step/spe <= 5), ``one_epoch_slope`` / ``one_epoch_n_points`` (0..1), and the realized
    unstable counts ``realized_unstable_count`` (κ = 1, t = 5: the primary), ``..._k2_t5``,
    ``..._k1_t2``, ``..._k2_t2`` (secondaries). A count is ``None`` when its step-0 or step
    t·spe snapshot is missing or non-finite.
    """
    if spe < 1:
        raise ValueError(f"spe must be >= 1, got {spe}")
    if len({s.probe_set_hash for s in snaps}) > 1:
        raise ValueError("trajectory_summary: snapshots come from different probe sets")
    by_step: dict[int, Snapshot] = {}
    for s in snaps:
        if not math.isclose(s.epoch_frac, s.step / spe, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError(f"snapshot at step {s.step}: epoch_frac {s.epoch_frac} != step/{spe}")
        by_step.setdefault(s.step, s)  # first-logged wins: a primary on a cadence step merges

    def window(hi_epochs: int) -> tuple[float, int]:
        pts = [
            (step / spe, s.rankme_c)
            for step, s in sorted(by_step.items())
            if 0 <= step <= hi_epochs * spe and math.isfinite(s.rankme_c)
        ]
        return ols_slope([x for x, _ in pts], [y for _, y in pts]), len(pts)

    def count(kappa: float, t_epoch: int) -> int | None:
        s0, st = by_step.get(0), by_step.get(t_epoch * spe)
        if s0 is None or st is None:
            return None
        a, b = np.asarray(st.sv_c, dtype=np.float64), np.asarray(s0.sv_c, dtype=np.float64)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            return None
        return realized_unstable_count(a, b, kappa)

    early_slope, early_n = window(SLOPE_EPOCHS)
    e1_slope, e1_n = window(ONE_EPOCH)
    return {
        "early_rank_slope": early_slope,
        "early_rank_n_points": early_n,
        "one_epoch_slope": e1_slope,
        "one_epoch_n_points": e1_n,
        "realized_unstable_count": count(KAPPA, T_EPOCH),
        "realized_unstable_count_k2_t5": count(KAPPA_SEC, T_EPOCH),
        "realized_unstable_count_k1_t2": count(KAPPA, T_EPOCH_SEC),
        "realized_unstable_count_k2_t2": count(KAPPA_SEC, T_EPOCH_SEC),
    }
