"""Mask distributions for every pool row: gate-1 FROZEN (01 §3, 07 D3/D13, 03 §1b.4).

Why this module is frozen
-------------------------
μ's drive term depends on the mask, so the mask distribution is part of the instrument
under test. The same code must produce the μ pipeline's Monte-Carlo moments (Tasks 11/13),
Arm P's training masks and the pretrain-validation masks (01 §3.1). Its sha256 is
pre-registered at gate 1, and any change after the freeze is a logged deviation.

What it provides
----------------
* ``MASK_SPECS``: one ``MaskSpec`` per 03 §1b.2 pool row (37 rows: primaries, alternates, the
  anchor ``cifar100``, the 7 mask-ratio smoke rows ``cifar100ctxNN`` and the 10 init-gain
  smoke rows ``cifar100pisNNNN``, which use the anchor's own mask).
  ``MaskSpec.n_tokens`` is copied from 03 §1b.4 and does **not** import the tokenizers
  (Task 4), which keeps the two frozen modules decoupled. A later task asserts
  ``MASK_SPECS[s].n_tokens == TOKENIZER_SPECS[s].n_tokens`` for every slug.
* ``sample(spec, rng, n) -> MaskDraw``: training-side draws. ``MaskDraw.context`` and
  ``.target`` are ``(n, T)`` bool arrays: True means visible to the context encoder, or
  predicted, respectively.
* ``mu_draws(spec, rng, n_draws) -> MaskDraw``: the μ-mode draws (07 D3). For the per-sample
  kinds this is ``sample(spec, rng, n_draws)``. For ``multiblock`` each draw is the **first
  sample of an independently simulated batch** of ``batch`` = 256 samples (Flag 16). The
  other 255 samples are simulated only because the batch-minimum crop depends on them, and
  are then discarded.
* ``keep_moments(context) -> (ρ, P)``: the exact sample means ρ = E[m₁] (T,) and
  P = E[m₁m₁ᵀ] (T, T), in float64, computed from integer counts.
* ``context_moments(spec, rng, n_draws)`` is the plan's signature. It equals
  ``keep_moments(mu_draws(spec, rng, n_draws).context)``.
* ``simulate_multiblock_batch``, ``block_size``: the anchor collator, exposed for the 07 §6.3
  tests (size map, geometry, crop, relaxation order).
* ``round_half_up``: re-exported from ``jepa_mu.utils.numeric`` (one rule for splits and
  masks).

How Task 13 uses it (07 D3, D5, §7)
-----------------------------------
For each pool row::

    draws = mu_draws(MASK_SPECS[slug], np.random.default_rng(12345), 1024)
    rho, P = keep_moments(draws.context)  # == context_moments(spec, rng(12345), 1024)
    p_tgt = float(draws.target.mean())  # mean target fraction over the same 1,024 draws

Each row creates its **own fresh** ``default_rng(12345)``, and so does each mask setting of
the replicate, with ``default_rng(12346)``. Creating the generator is the caller's job. This
module only consumes the generator it is given, sequentially:

* per-sample kinds: draw j starts from the state draw j − 1 left, so one call for n draws
  equals n calls for one draw;
* multiblock in μ mode: batch j starts from the state batch j − 1 left.

Row order therefore cannot change any row's masks. That is what makes ``cifar100ctx85`` and
``cifar100pis*`` reproduce ``cifar100`` bit for bit (03 §1b.2).

Randomness discipline
---------------------
Every random draw goes through the passed ``numpy.random.Generator``. Nothing touches numpy's
global RNG, and nothing else carries state: apart from the generator, every function is pure.
The module imports only numpy and the standard library (no torch), because the μ core imports
it (01 §6.6).

The algorithms
--------------
``ts_span`` (01 §3.2; 03 §3.1, R5). The target covers M_t = round_half_up(0.5·S) of the S
timesteps, identically in all C channels. Token index = S·c + t (PenDigits 8·c + t,
SpokenArabicDigits 23·c + t). Repeat until M_t steps are covered:

1. draw ℓ ~ Geometric(1/4) on {1, 2, …}, **truncated** to [1, 8] by rejection (redraw while
   ℓ > 8; this conditions on ℓ ≤ 8 and does not clip it);
2. draw a start uniformly on {0, …, S − ℓ};
3. if [start, start + ℓ) shares a step with a span already placed, reject it and go back to
   step 1, drawing both ℓ and the start again;
4. otherwise place it. If it would cover more than the remaining M_t − count steps, keep its
   first M_t − count steps ("trim the final span"; the overlap test used the full span).

   Why both ℓ and the start are redrawn: a fixed ℓ may fit nowhere once spans fragment the
   sequence, while ℓ = 1 always fits somewhere, so the loop terminates.

``spec_block`` (01 §3.2; 03 §3.2). The target is two non-overlapping 4×4 blocks on the 8×8
grid. The draw order is block 1 (top, left), then block 2 (top, left), with each corner
uniform on {0, …, 4}² (inclusive: the 5×5 valid grid). If the two blocks overlap, the whole
pair is redrawn. The pair is therefore uniform over the 48 non-overlapping unordered pairs,
and exactly 32 tokens are masked. Pair rejection is not a style choice. With a sequential
redraw of block 2 alone, a block 1 with both corner coordinates in {1, 2, 3} would leave no
valid block 2, and the loop would never end.

``tab_subset`` (01 §3.2; 03 §3.3, R6). The target is exactly M = round_half_up(0.5·F) of the
F feature tokens: the first M entries of ``rng.permutation(F)``, which is exactly uniform.

For these three kinds, context = ¬target.

``multiblock``, the anchor and both smoke grids (07 §2.3, D13). This is a re-implementation
from 07's description of upstream ``MaskCollator`` (``image/src/masks/multiblock.py`` @
``3176215b2d16``). No code is copied (07 D14). One batch of B samples goes as follows.

1. **Sizes, per batch.** Draw u_pred = ``rng.random()`` first, then u_enc = ``rng.random()``.
   ``block_size`` maps u to (h, w): scale = lo + u·(hi − lo), aspect = a_lo + u·(a_hi − a_lo),
   max_keep = int(H·W·scale), h = int(round(√(max_keep·aspect))) and
   w = int(round(√(max_keep/aspect))). Then ``while h >= H: h -= 1`` and
   ``while w >= W: w -= 1``. The target block uses ``pred_scale`` and ``pred_aspect``. The
   context block uses ``enc_scale`` with the aspect **fixed at (1, 1)**: upstream never passes
   the config's aspect range to it. ``round`` is Python's built-in, which rounds halves to
   even. That is upstream's rule, so ``round_half_up`` is deliberately **not** used here.
2. **Positions, per sample, in sample order.** First the ``n_pred`` = 4 target blocks, each
   with top = ``rng.integers(0, H − h)`` then left = ``rng.integers(0, W − w)``. The upper
   bound is exclusive, as upstream's: at 8×8, row 7 and column 7 are never covered. A target is
   never constrained, so it is accepted on its first draw. This needs h·w > ``min_keep``,
   otherwise upstream would loop forever, and here a ``ValueError`` is raised instead.
   Then the context block is drawn the same way.
3. **Context = enc block minus the targets.** The context is accepted only if **more than**
   ``min_keep`` = 4 tokens survive (≥ 5). Otherwise a new position is drawn. After every 20
   consecutive rejections (``RELAX_AFTER``), one more target stops constraining,
   **last-sampled first**: after j relaxations only targets 1 … 4 − j are subtracted. The
   targets themselves never change, so a relaxed context can overlap a target.
4. **Crop.** Every context in the batch keeps only its lowest-raster-index tokens, down to the
   batch minimum. Upstream applies the same crop to the targets, but there it is a no-op
   (every target block in a batch has exactly h·w tokens), so it is not repeated here.

``MaskDraw.target`` for multiblock is the union of the 4 target blocks. Its mean is p_tgt
(07 D5). At the anchor its expectation is exactly 0.42837: P(4×3 target) = 17/33, and the
union covers 0.393285 of the grid for 3×3 targets and 0.461398 for 4×3, under the exclusive
bound. The oracle's 0.4353 (07 Appendix B) is not that expectation but the mix of its 40
batches, 25 of which drew 4×3. The u values are float64 numpy draws, where upstream uses
float32 torch draws. 07 D13 asks for a distributional match plus the exact size map (07
§6.3), not stream identity.

Upstream constants that are hard-coded here (07 D13): ``nenc`` = 1, ``allow_overlap`` = false,
and 20 rejections per relaxation.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from jepa_mu.utils.numeric import round_half_up

__all__ = [
    "MASK_SPECS",
    "RELAX_AFTER",
    "MaskDraw",
    "MaskSpec",
    "MultiblockBatch",
    "block_size",
    "context_moments",
    "keep_moments",
    "mu_draws",
    "round_half_up",
    "sample",
    "simulate_multiblock_batch",
]

RELAX_AFTER = 20  # upstream's per-relaxation timeout (07 §2.3, multiblock.py:96-100)

MaskKind = Literal["ts_span", "spec_block", "tab_subset", "multiblock"]


@dataclass(frozen=True)
class MaskSpec:
    """One pool row's mask distribution.

    ``params`` is a tuple of ``(name, value)`` pairs, so a spec stays hashable and comparable.
    Read it with ``dict(spec.params)``. The keys per kind are:

    * ``ts_span``: ``channels``, ``steps`` (per channel), ``masked_steps``, ``span_p``,
      ``span_max``;
    * ``spec_block``: ``height``, ``width``, ``block_h``, ``block_w``, ``n_blocks``;
    * ``tab_subset``: ``n_masked``;
    * ``multiblock``: ``height``, ``width``, ``enc_scale``, ``pred_scale``, ``pred_aspect``,
      ``n_pred``, ``min_keep``, ``batch`` (the μ-mode batch, 07 D3).
    """

    name: str
    kind: MaskKind
    n_tokens: int
    params: tuple[tuple[str, Any], ...]


@dataclass(frozen=True, eq=False)
class MaskDraw:
    """``n`` mask draws over ``T`` tokens: ``context`` True = visible, ``target`` True = predicted."""

    context: np.ndarray  # (n, T) bool
    target: np.ndarray  # (n, T) bool


@dataclass(frozen=True, eq=False)
class MultiblockBatch:
    """One simulated anchor batch, with the intermediate states 07 §6.3's tests inspect."""

    target_hw: tuple[int, int]  # the batch's target block size (h, w)
    context_hw: tuple[int, int]  # the batch's enc (context) block size (h, w)
    target_blocks: np.ndarray  # (B, n_pred, T) bool, in sampling order
    context_block: np.ndarray  # (B, T) bool: the accepted enc block, before subtraction
    context_before_crop: np.ndarray  # (B, T) bool: enc block minus the constraining targets
    context: np.ndarray  # (B, T) bool: after the batch-minimum crop
    n_relaxations: np.ndarray  # (B,) int64: targets dropped from the constraint

    @property
    def target(self) -> np.ndarray:
        """(B, T) bool: the union of each sample's target blocks."""
        return self.target_blocks.any(axis=1)


# --------------------------------------------------------------------------- per-sample kinds


# Every rejection loop below is capped at _MAX_TRIES attempts and raises RuntimeError past it,
# so an impossible configuration fails loudly instead of hanging, for example inside a Phase-2
# DataLoader worker. The cap is stream-neutral: every path that ends within it draws exactly
# what an uncapped loop would. For every MASK_SPECS row, the chance that a valid draw trips it
# is astronomically small; each loop states its bound.
_MAX_TRIES = 10_000


def _span_length(rng: np.random.Generator, p: float, max_len: int) -> int:
    """ℓ ~ Geometric(p) on {1, 2, …} conditioned on ℓ <= max_len, by rejection."""
    # A draw is rejected with probability (1 - p)^max_len = 0.75^8 ≈ 0.100, so 10,000
    # consecutive rejections have probability ≈ 1e-9995.
    for _ in range(_MAX_TRIES):
        length = int(rng.geometric(p))
        if length <= max_len:
            return length
    raise RuntimeError(f"span length: {_MAX_TRIES} rejections (p={p}, span_max={max_len})")


def _ts_span_one(rng: np.random.Generator, n_tokens: int, p: dict) -> np.ndarray:
    steps, masked = p["steps"], p["masked_steps"]
    covered = [False] * steps
    count = 0
    attempts = 0
    while count < masked:
        # Each attempt places a span with probability >= P(ℓ = 1 | ℓ <= 8)·(S - M_t + 1)/S
        # >= 0.278·16/31 > 0.14 for every pool row. At most M_t <= 32 placements are needed,
        # so 10,000 attempts fall short with probability < e^-1300 (Chernoff bound).
        attempts += 1
        if attempts > _MAX_TRIES:
            raise RuntimeError(
                f"ts_span: {_MAX_TRIES} span attempts (overlap rejections) without covering "
                f"{masked} of {steps} steps"
            )
        length = _span_length(rng, p["span_p"], p["span_max"])
        start = int(rng.integers(0, steps - length + 1))
        if any(covered[start : start + length]):
            continue  # overlap: redraw both the length and the start
        take = min(length, masked - count)  # trim the final span to hit exactly M_t
        covered[start : start + take] = [True] * take
        count += take
    return np.tile(np.array(covered, dtype=bool), p["channels"])  # token index = steps·c + t


def _spec_block_one(rng: np.random.Generator, n_tokens: int, p: dict) -> np.ndarray:
    height, width, bh, bw = p["height"], p["width"], p["block_h"], p["block_w"]
    # A pair is accepted with probability 96/625 (the non-overlapping ordered pairs), so
    # 10,000 consecutive rejections have probability (529/625)^10000 ≈ e^-1667.
    for _ in range(_MAX_TRIES):
        corners = [
            (int(rng.integers(0, height - bh + 1)), int(rng.integers(0, width - bw + 1)))
            for _ in range(p["n_blocks"])
        ]
        overlap = any(
            abs(r1 - r2) < bh and abs(c1 - c2) < bw
            for i, (r1, c1) in enumerate(corners)
            for r2, c2 in corners[i + 1 :]
        )
        if not overlap:
            break
    else:
        raise RuntimeError(f"spec_block: {_MAX_TRIES} rejections of overlapping blocks")
    grid = np.zeros((height, width), dtype=bool)
    for r, c in corners:
        grid[r : r + bh, c : c + bw] = True
    return grid.ravel()


def _tab_subset_one(rng: np.random.Generator, n_tokens: int, p: dict) -> np.ndarray:
    target = np.zeros(n_tokens, dtype=bool)
    target[rng.permutation(n_tokens)[: p["n_masked"]]] = True
    return target


_PER_SAMPLE = {
    "ts_span": _ts_span_one,
    "spec_block": _spec_block_one,
    "tab_subset": _tab_subset_one,
}


def _per_sample_targets(spec: MaskSpec, rng: np.random.Generator, n: int) -> np.ndarray:
    one = _PER_SAMPLE.get(spec.kind)
    if one is None:
        raise ValueError(f"{spec.name}: not a per-sample mask kind: {spec.kind!r}")
    p = dict(spec.params)
    target = np.empty((n, spec.n_tokens), dtype=bool)
    for i in range(n):  # draw i starts from the state draw i - 1 left
        target[i] = one(rng, spec.n_tokens, p)
    return target


# --------------------------------------------------------------------------- multiblock


def block_size(
    u: float,
    scale: tuple[float, float],
    aspect: tuple[float, float],
    height: int,
    width: int,
) -> tuple[int, int]:
    """Upstream ``_sample_block_size`` given its uniform draw ``u`` (07 §2.3, D13 rule 1).

    One ``u`` sets both the scale and the aspect. ``round`` is Python's built-in, which rounds
    halves to even, as upstream does. On a float it already returns an ``int``, so upstream's
    ``int(round(...))`` is written ``round(...)``.
    """
    lo, hi = scale
    mask_scale = lo + u * (hi - lo)
    max_keep = int(height * width * mask_scale)
    a_lo, a_hi = aspect
    aspect_ratio = a_lo + u * (a_hi - a_lo)
    h = round(math.sqrt(max_keep * aspect_ratio))
    w = round(math.sqrt(max_keep / aspect_ratio))
    while h >= height:
        h -= 1
    while w >= width:
        w -= 1
    return h, w


def _block_table(h: int, w: int, height: int, width: int) -> list[list[int]]:
    """Bitmask (bit = raster index row·width + col) of every h×w block, by [top][left].

    Only tops/lefts reachable under the exclusive upper bound are listed.
    """
    row = (1 << w) - 1
    return [
        [sum(row << ((top + r) * width + left) for r in range(h)) for left in range(width - w)]
        for top in range(height - h)
    ]


def _keep_lowest(bits: int, k: int) -> int:
    """The ``k`` lowest set bits of ``bits``: the crop to the lowest raster indices."""
    out = 0
    for _ in range(k):
        low = bits & -bits
        out |= low
        bits ^= low
    return out


@dataclass(frozen=True)
class _BatchBits:
    target_hw: tuple[int, int]
    context_hw: tuple[int, int]
    targets: list[list[int]]  # per sample, n_pred bitmasks in sampling order
    blocks: list[int]  # per sample, the accepted enc block
    before_crop: list[int]  # per sample, the accepted context
    n_relaxations: list[int]
    crop: int  # the batch minimum context size


def _multiblock_bits(p: dict, rng: Any, batch_size: int) -> _BatchBits:
    """One collated batch as bitmasks (07 D13 rules 1-4). ``rng`` needs ``random``/``integers``."""
    height, width, n_pred, min_keep = p["height"], p["width"], p["n_pred"], p["min_keep"]
    u_pred = rng.random()  # the target size is drawn first ...
    u_enc = rng.random()  # ... then the context size, from its own uniform
    hp, wp = block_size(u_pred, p["pred_scale"], p["pred_aspect"], height, width)
    he, we = block_size(u_enc, p["enc_scale"], (1.0, 1.0), height, width)
    if hp * wp <= min_keep or he * we <= min_keep:
        raise ValueError(f"blocks {hp}x{wp} / {he}x{we} cannot exceed min_keep={min_keep}")
    pred_table = _block_table(hp, wp, height, width)
    enc_table = _block_table(he, we, height, width)
    integers = rng.integers
    targets, blocks, before_crop, relaxations = [], [], [], []
    for _ in range(batch_size):
        sample_targets = []
        for _ in range(n_pred):
            top = integers(0, height - hp)
            left = integers(0, width - wp)
            sample_targets.append(pred_table[top][left])
        tries, timeout = 0, RELAX_AFTER
        # Bounded by construction: after n_pred·RELAX_AFTER rejections no target constrains
        # the block, and an unconstrained block has he·we > min_keep tokens (checked above),
        # so at most n_pred·RELAX_AFTER + 1 positions are drawn.
        while True:
            top = integers(0, height - he)
            left = integers(0, width - we)
            block = enc_table[top][left]
            context = block
            for k in range(max(n_pred - tries, 0)):  # last-sampled targets are dropped first
                context &= ~sample_targets[k]
            if context.bit_count() > min_keep:  # strictly more than min_keep
                break
            timeout -= 1
            if timeout == 0:
                tries += 1
                timeout = RELAX_AFTER
        targets.append(sample_targets)
        blocks.append(block)
        before_crop.append(context)
        relaxations.append(tries)
    crop = min(c.bit_count() for c in before_crop)
    return _BatchBits((hp, wp), (he, we), targets, blocks, before_crop, relaxations, crop)


def _bits_to_bool(bits: list[int] | list[list[int]], n_tokens: int) -> np.ndarray:
    """Bitmasks (any nesting) -> bool array with a trailing token axis."""
    words = np.array(bits, dtype=np.uint64)
    shifts = np.arange(n_tokens, dtype=np.uint64)
    return ((words[..., None] >> shifts) & np.uint64(1)).astype(bool)


def _check_multiblock(spec: MaskSpec) -> dict:
    if spec.kind != "multiblock":
        raise ValueError(f"{spec.name}: not a multiblock spec: {spec.kind!r}")
    p = dict(spec.params)
    if p["height"] * p["width"] != spec.n_tokens or spec.n_tokens > 64:
        raise ValueError(f"{spec.name}: grid must hold n_tokens <= 64 tokens (one uint64)")
    return p


def simulate_multiblock_batch(spec: MaskSpec, rng: Any, batch_size: int) -> MultiblockBatch:
    """Simulate one collated batch of ``batch_size`` anchor masks (07 §2.3, D13).

    ``rng`` is a ``numpy.random.Generator`` (any object with ``random()`` and
    ``integers(low, high)`` works, which is what the relaxation-order test uses).
    """
    _check_n(batch_size)
    p = _check_multiblock(spec)
    t = spec.n_tokens
    b = _multiblock_bits(p, rng, batch_size)
    return MultiblockBatch(
        target_hw=b.target_hw,
        context_hw=b.context_hw,
        target_blocks=_bits_to_bool(b.targets, t),
        context_block=_bits_to_bool(b.blocks, t),
        context_before_crop=_bits_to_bool(b.before_crop, t),
        context=_bits_to_bool([_keep_lowest(c, b.crop) for c in b.before_crop], t),
        n_relaxations=np.array(b.n_relaxations, dtype=np.int64),
    )


# --------------------------------------------------------------------------- public sampling


def _check_n(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"need a positive integer number of draws, got {n!r}")


def sample(spec: MaskSpec, rng: np.random.Generator, n: int) -> MaskDraw:
    """``n`` training-side draws.

    Per-sample kinds give ``n`` independent draws, consumed sequentially. For ``multiblock``,
    one call is **one collated batch of n**: one size draw and one crop over all n samples,
    which is upstream's ``MaskCollator.__call__`` on a batch of n.
    """
    _check_n(n)
    if spec.kind == "multiblock":
        b = simulate_multiblock_batch(spec, rng, n)
        return MaskDraw(context=b.context, target=b.target)
    target = _per_sample_targets(spec, rng, n)
    return MaskDraw(context=~target, target=target)


def mu_draws(spec: MaskSpec, rng: np.random.Generator, n_draws: int) -> MaskDraw:
    """The μ pipeline's ``n_draws`` per-sample masks (07 D3).

    Per-sample kinds: ``sample(spec, rng, n_draws)``. ``multiblock``: draw j is sample 0 of
    the j-th independently simulated batch of ``batch`` samples (256), the batches being
    simulated one after another from ``rng``. p_tgt is ``float(result.target.mean())``.
    """
    _check_n(n_draws)
    if spec.kind != "multiblock":
        return sample(spec, rng, n_draws)
    p = _check_multiblock(spec)
    contexts, targets = [], []
    for _ in range(n_draws):
        b = _multiblock_bits(p, rng, p["batch"])
        contexts.append(_keep_lowest(b.before_crop[0], b.crop))
        union = 0
        for block in b.targets[0]:
            union |= block
        targets.append(union)
    return MaskDraw(
        context=_bits_to_bool(contexts, spec.n_tokens),
        target=_bits_to_bool(targets, spec.n_tokens),
    )


def keep_moments(context: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact sample moments of context-keep indicators: ρ = E[m₁] (T,), P = E[m₁m₁ᵀ] (T, T).

    Both are integer counts (int64, so no rounding and no BLAS summation order) divided once by
    n in float64. Hence P is exactly symmetric and diag(P) == ρ bitwise, the identity
    P_ii = E[m_i²] = E[m_i] that 07 D13's trace lemma uses.
    """
    m = np.asarray(context)
    if m.dtype != bool or m.ndim != 2 or m.shape[0] < 1:
        raise ValueError(f"context must be a non-empty (n, T) bool array, got {m.dtype} {m.shape}")
    n = m.shape[0]
    counts = m.astype(np.int64)
    return counts.sum(axis=0) / n, (counts.T @ counts) / n


def context_moments(
    spec: MaskSpec, rng: np.random.Generator, n_draws: int
) -> tuple[np.ndarray, np.ndarray]:
    """ρ = E[m₁] (T,) and P = E[m₁m₁ᵀ] (T, T), float64, over ``mu_draws(spec, rng, n_draws)``."""
    return keep_moments(mu_draws(spec, rng, n_draws).context)


# --------------------------------------------------------------------------- the pool


def _half(n: int) -> int:
    return round_half_up(Fraction(n, 2))  # round_half_up(0.5·n), exactly


def _ts(name: str, steps: int, channels: int = 1) -> MaskSpec:
    params = (
        ("channels", channels),
        ("steps", steps),
        ("masked_steps", _half(steps)),
        ("span_p", 0.25),
        ("span_max", 8),
    )
    return MaskSpec(name, "ts_span", channels * steps, params)


def _spec(name: str) -> MaskSpec:
    params = (("height", 8), ("width", 8), ("block_h", 4), ("block_w", 4), ("n_blocks", 2))
    return MaskSpec(name, "spec_block", 64, params)


def _tab(name: str, n_features: int) -> MaskSpec:
    return MaskSpec(name, "tab_subset", n_features, (("n_masked", _half(n_features)),))


_ANCHOR_ENC_SCALE = (0.8, 0.9)  # run.sh:35, the paper's CIFAR runs (07 D13, Flag 11)


def _multiblock(name: str, enc_scale: tuple[float, float] = _ANCHOR_ENC_SCALE) -> MaskSpec:
    params = (
        ("height", 8),
        ("width", 8),
        ("enc_scale", enc_scale),
        ("pred_scale", (0.15, 0.2)),
        ("pred_aspect", (0.75, 1.5)),
        ("n_pred", 4),
        ("min_keep", 4),
        ("batch", 256),
    )
    return MaskSpec(name, "multiblock", 64, params)


# 03 §1b.5: enc_mask_scale per mask-ratio setting, written as literals so that no float
# subtraction enters (as in tools/upstream_oracle.py).
_SMOKE_ENC_SCALES = {
    "cifar100ctx20": (0.15, 0.25),
    "cifar100ctx30": (0.25, 0.35),
    "cifar100ctx40": (0.35, 0.45),
    "cifar100ctx50": (0.45, 0.55),
    "cifar100ctx60": (0.55, 0.65),
    "cifar100ctx70": (0.65, 0.75),
    "cifar100ctx85": _ANCHOR_ENC_SCALE,
}
# 03 §1b.5: init-gain rows vary the predictor only; their mask is the anchor's (07 D13).
_INIT_GAIN_SLUGS = (
    "cifar100pis0002",
    "cifar100pis0005",
    "cifar100pis0010",
    "cifar100pis0020",
    "cifar100pis0050",
    "cifar100pis0080",
    "cifar100pis0100",
    "cifar100pis0200",
    "cifar100pis0500",
    "cifar100pis1000",
)

# In 03 §1b.2 pool order. Token counts and masked counts: 03 §1b.4.
MASK_SPECS: dict[str, MaskSpec] = {
    s.name: s
    for s in (
        _ts("forda", 31),  # 16 of 31
        _ts("elecdev", 12),  # 6 of 12
        _ts("pendigits", 8, channels=2),  # 4 steps x 2 channels = 8 of 16
        _spec("sc35"),
        _spec("audiomnist"),
        _tab("adult", 14),  # 7
        _tab("helena", 27),  # 14
        _tab("jannis", 54),  # 27
        _multiblock("cifar100"),
        _ts("starlightcurves", 64),  # 32
        _ts("wafer", 19),  # 10
        _ts("twopatterns", 16),  # 8
        _ts("crop", 23),  # 12
        _ts("melbournepedestrian", 12),  # 6
        _ts("spokenarabicdigits", 23, channels=13),  # 12 steps x 13 = 156 of 299
        _spec("sc35b"),
        _spec("sc35c"),
        _spec("sc11"),
        _tab("higgs", 28),  # 14
        _tab("aloi", 128),  # 64
        *(_multiblock(slug, enc) for slug, enc in _SMOKE_ENC_SCALES.items()),
        *(_multiblock(slug) for slug in _INIT_GAIN_SLUGS),
    )
}
