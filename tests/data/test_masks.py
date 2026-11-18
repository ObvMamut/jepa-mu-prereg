"""Tests for the gate-1 FROZEN mask samplers (``jepa_mu.data.masks``).

What is tested, and against which spec:

* per-domain algorithms and exact counts: 01 §3.2, 03 §1b.4 (the brief's Task 5 list);
* the multiblock (anchor) sampler: 07 §6.3, which supersedes the brief's "|context| >= 4" and
  "±0.02" with strict ``> min_keep``, a 4-SE ``<=`` tolerance, the exact size-map replay, the
  geometry checks and the relaxation-order stub test;
* μ-mode batch semantics and seeding: 07 D3 (each of the 1,024 draws is the first sample of an
  independently simulated batch of 256; one generator consumed sequentially per pool row).

The fixed-seed regression golden ``tests/golden/mask_draws.json`` is written by running this
file as a script (see ``_write_golden``); the test only reads it.
"""

import hashlib
import json
import math
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from jepa_mu.data import masks
from jepa_mu.data.masks import MASK_SPECS, MaskDraw, MaskSpec
from jepa_mu.utils import numeric

GOLDEN_DIR = Path(__file__).resolve().parents[1] / "golden"
ORACLE = GOLDEN_DIR / "upstream_oracle.json"
MASK_GOLDEN = GOLDEN_DIR / "mask_draws.json"
GOLDEN_DRAWS = 100
MU_SEED = 12345  # 07 D3: a fresh default_rng(12345) per pool row

# 03 §1b.2 (slugs, in pool order) and §1b.4 (T, masked tokens); channels from 01 §2.2 / R4b.
POOL_TABLE = {
    # slug: (kind, n_tokens, masked tokens per draw (None = realized), channels)
    "forda": ("ts_span", 31, 16, 1),
    "elecdev": ("ts_span", 12, 6, 1),
    "pendigits": ("ts_span", 16, 8, 2),
    "sc35": ("spec_block", 64, 32, None),
    "audiomnist": ("spec_block", 64, 32, None),
    "adult": ("tab_subset", 14, 7, None),
    "helena": ("tab_subset", 27, 14, None),
    "jannis": ("tab_subset", 54, 27, None),
    "cifar100": ("multiblock", 64, None, None),
    "starlightcurves": ("ts_span", 64, 32, 1),
    "wafer": ("ts_span", 19, 10, 1),
    "twopatterns": ("ts_span", 16, 8, 1),
    "crop": ("ts_span", 23, 12, 1),
    "melbournepedestrian": ("ts_span", 12, 6, 1),
    "spokenarabicdigits": ("ts_span", 299, 156, 13),
    "sc35b": ("spec_block", 64, 32, None),
    "sc35c": ("spec_block", 64, 32, None),
    "sc11": ("spec_block", 64, 32, None),
    "higgs": ("tab_subset", 28, 14, None),
    "aloi": ("tab_subset", 128, 64, None),
    **{s: ("multiblock", 64, None, None) for s in (
        "cifar100ctx20", "cifar100ctx30", "cifar100ctx40", "cifar100ctx50",
        "cifar100ctx60", "cifar100ctx70", "cifar100ctx85",
        "cifar100pis0002", "cifar100pis0005", "cifar100pis0010", "cifar100pis0020",
        "cifar100pis0050", "cifar100pis0080", "cifar100pis0100", "cifar100pis0200",
        "cifar100pis0500", "cifar100pis1000",
    )},
}  # fmt: skip

# 03 §1b.5 / 07 D13: mask-ratio slug -> (oracle key, enc_mask_scale). Literals, as in the oracle.
SMOKE = {
    "cifar100ctx20": ("smoke_c020", (0.15, 0.25)),
    "cifar100ctx30": ("smoke_c030", (0.25, 0.35)),
    "cifar100ctx40": ("smoke_c040", (0.35, 0.45)),
    "cifar100ctx50": ("smoke_c050", (0.45, 0.55)),
    "cifar100ctx60": ("smoke_c060", (0.55, 0.65)),
    "cifar100ctx70": ("smoke_c070", (0.65, 0.75)),
    "cifar100ctx85": ("smoke_c085", (0.8, 0.9)),
}
ANCHOR = "cifar100ctx85"  # identical configuration to `cifar100` (03 §1b.2)
FLOOR_SETTINGS = ("cifar100ctx20", "cifar100ctx30", "cifar100ctx40")  # crop to exactly 5 tokens
N_BATCHES, BATCH = 40, 256  # 07 §6.3: the golden's 10,240 samples per setting
# Row 7 and column 7 of the 8x8 grid: the exclusive upper bound never reaches them (07 §2.3).
NEVER_COVERED = [7, 15, 23, 31, 39, 47, 55, *range(56, 64)]


def _p(spec: MaskSpec) -> dict:
    return dict(spec.params)


def _specs(kind: str) -> list[MaskSpec]:
    return [s for s in MASK_SPECS.values() if s.kind == kind]


def _oracle() -> dict:
    return json.loads(ORACLE.read_text(encoding="utf-8"))


class _ScriptedRng:
    """Stands in for numpy's Generator: hands out scripted uniforms, integers and lengths."""

    def __init__(self, uniforms=(), integers=(), geometric=()):
        self._uniforms = list(uniforms)
        self._integers = list(integers)
        self._geometric = list(geometric)
        self.integers_drawn = 0
        self.geometric_drawn = 0

    def random(self) -> float:
        return self._uniforms.pop(0)

    def integers(self, low: int, high: int) -> int:
        value = self._integers.pop(0)
        assert low <= value < high
        self.integers_drawn += 1
        return value

    def geometric(self, p: float) -> int:
        self.geometric_drawn += 1
        return self._geometric.pop(0)


# --------------------------------------------------------------------------- pool and helpers


def test_mask_specs_cover_the_pool():
    """Every 03 §1b.2 row has a spec, in pool order, with 03 §1b.4's kind and token count."""
    assert list(MASK_SPECS) == list(POOL_TABLE)
    for slug, (kind, n_tokens, _, channels) in POOL_TABLE.items():
        spec = MASK_SPECS[slug]
        assert (spec.name, spec.kind, spec.n_tokens) == (slug, kind, n_tokens)
        if kind == "ts_span":
            p = _p(spec)
            assert p["channels"] == channels
            assert p["channels"] * p["steps"] == n_tokens


def test_multiblock_constants():
    """07 D13's table; the init-gain rows (`pis`) and ctx85 use the anchor's mask exactly."""
    anchor = MASK_SPECS["cifar100"]
    assert _p(anchor) == {
        "height": 8,
        "width": 8,
        "enc_scale": (0.8, 0.9),
        "pred_scale": (0.15, 0.2),
        "pred_aspect": (0.75, 1.5),
        "n_pred": 4,
        "min_keep": 4,
        "batch": 256,
    }
    for slug, spec in MASK_SPECS.items():
        if slug.startswith("cifar100pis"):
            assert (spec.kind, spec.n_tokens, spec.params) == (
                anchor.kind,
                anchor.n_tokens,
                anchor.params,
            )
    for slug, (_, enc_scale) in SMOKE.items():
        want = {**_p(anchor), "enc_scale": enc_scale}
        assert _p(MASK_SPECS[slug]) == want


def test_round_half_up():
    """Re-exported from utils.numeric, not redefined (one rule for splits and masks)."""
    assert masks.round_half_up is numeric.round_half_up
    assert masks.round_half_up(15.5) == 16
    assert masks.round_half_up(13.5) == 14
    assert masks.round_half_up(2.5) == 3


# --------------------------------------------------------------------------- per-sample kinds


def test_ts_span_exact_count():
    """Exactly C·round_half_up(0.5·T) tokens, every draw, time-aligned across channels."""
    rng = np.random.default_rng(0)
    for spec in _specs("ts_span"):
        _, n_tokens, n_masked, channels = POOL_TABLE[spec.name]
        d = masks.sample(spec, rng, 500)
        assert d.target.shape == (500, n_tokens) and d.target.dtype == bool
        assert (d.target.sum(axis=1) == n_masked).all(), spec.name
        steps = n_tokens // channels
        per_channel = d.target.reshape(500, channels, steps)  # token index = steps·c + t
        assert (per_channel == per_channel[:, :1, :]).all(), spec.name
    pen = masks.sample(MASK_SPECS["pendigits"], rng, 500).target
    for t in range(8):
        assert (pen[:, t] == pen[:, 8 + t]).all()
    for slug, (m, t) in {"forda": (16, 31), "elecdev": (6, 12), "pendigits": (8, 16)}.items():
        d = masks.sample(MASK_SPECS[slug], rng, 200)
        assert d.target.shape[1] == t and (d.target.sum(axis=1) == m).all()


def test_ts_span_reaches_every_position():
    """Off-by-one guard on the start range: every step is masked in some draw, visible in another."""
    rng = np.random.default_rng(1)
    for spec in _specs("ts_span"):
        target = masks.sample(spec, rng, 2000).target
        assert target.any(axis=0).all(), spec.name
        assert (~target).any(axis=0).all(), spec.name


def test_ts_span_length_is_truncated_geometric():
    """ℓ ~ Geometric(1/4) conditioned on ℓ <= 8 (01 §3.2 "truncated to [1, 8]"), within 4 SE."""
    rng = np.random.default_rng(2)
    n = 40_000
    lengths = np.array([masks._span_length(rng, 0.25, 8) for _ in range(n)])
    assert lengths.min() >= 1 and lengths.max() <= 8
    k = np.arange(1, 9)
    pmf = 0.25 * 0.75 ** (k - 1)
    pmf /= pmf.sum()
    freq = np.bincount(lengths, minlength=9)[1:] / n
    assert (np.abs(freq - pmf) <= 4 * np.sqrt(pmf * (1 - pmf) / n)).all()


def test_ts_span_overlap_uses_full_span_and_trim_keeps_first_steps():
    """Scripted generator on ElectricDevices (S = 12, M_t = 6), pinning three unstated choices.

    1. ℓ = 3 at start 9 covers steps 9-11 (count 3).
    2. ℓ = 9 > 8 is rejected by the truncation and consumes no start draw; ℓ = 8 at start 4 is
       [4, 12), which overlaps step 9-11, so it is rejected. Its *trimmed* form [4, 7) would
       not overlap: the overlap test must use the full drawn span.
    3. ℓ = 5 at start 0 is placed and trimmed to the remaining 3 steps, keeping its FIRST
       steps 0-2 (not 2-4).
    """
    rng = _ScriptedRng(geometric=[3, 9, 8, 5], integers=[9, 4, 0])
    target = masks.sample(MASK_SPECS["elecdev"], rng, 1).target[0]
    assert np.flatnonzero(target).tolist() == [0, 1, 2, 9, 10, 11]
    assert (rng.geometric_drawn, rng.integers_drawn) == (4, 3)


@pytest.mark.parametrize(
    "spec",
    [
        # five 4×4 blocks can never be pairwise disjoint on an 8×8 grid
        MaskSpec(
            "bad_spec", "spec_block", 64,
            (("height", 8), ("width", 8), ("block_h", 4), ("block_w", 4), ("n_blocks", 5)),
        ),
        # every span length exceeds span_max = 0
        MaskSpec(
            "bad_len", "ts_span", 8,
            (("channels", 1), ("steps", 8), ("masked_steps", 4), ("span_p", 0.25),
             ("span_max", 0)),
        ),
        # 5 steps can never be covered in a 4-step series: every later span overlaps
        MaskSpec(
            "bad_count", "ts_span", 4,
            (("channels", 1), ("steps", 4), ("masked_steps", 5), ("span_p", 0.25),
             ("span_max", 4)),
        ),
    ],
    ids=lambda s: s.name,
)  # fmt: skip
def test_rejection_loops_are_bounded(spec):
    """An impossible configuration raises instead of hanging (e.g. a Phase-2 DataLoader worker)."""
    with pytest.raises(RuntimeError, match="rejection"):
        masks.sample(spec, np.random.default_rng(10), 1)


def _block_bits(top: int, left: int, size: int = 4, width: int = 8) -> int:
    return sum(1 << ((top + r) * width + left + c) for r in range(size) for c in range(size))


def test_spec_two_blocks():
    """Exactly 32 of 64 tokens: two non-overlapping 4×4 blocks with corners in 0..4 (01 §3.2).

    Pair rejection makes the unordered pair uniform over the 48 non-overlapping pairs, checked
    at 4 SD per pair over 10,000 draws.
    """
    blocks = {(r, c): _block_bits(r, c) for r in range(5) for c in range(5)}
    valid_pairs = {
        frozenset((a, b)): blocks[a] | blocks[b]
        for a, b in combinations(blocks, 2)
        if not blocks[a] & blocks[b]
    }
    assert len(valid_pairs) == 48
    by_bits = {bits: pair for pair, bits in valid_pairs.items()}
    rng = np.random.default_rng(3)
    for spec in _specs("spec_block"):
        d = masks.sample(spec, rng, 300)
        assert (d.target.sum(axis=1) == 32).all()
        for row in d.target:
            assert int(sum(1 << int(i) for i in np.flatnonzero(row))) in by_bits
    n = 10_000
    d = masks.sample(MASK_SPECS["sc35"], rng, n)
    counts = dict.fromkeys(valid_pairs.values(), 0)
    for row in d.target:
        counts[sum(1 << int(i) for i in np.flatnonzero(row))] += 1
    p = 1 / 48
    freq = np.array(list(counts.values())) / n
    assert (np.abs(freq - p) <= 4 * math.sqrt(p * (1 - p) / n)).all()


def test_tab_subset_exact_count():
    """Exactly round_half_up(0.5·F) features, every draw; per-feature frequency M/F.

    The brief's "0.5 ± 0.01 over 10k draws" is corrected in two ways: the expected frequency is
    M/F (Helena: 14/27 = 0.5185, which 0.5 ± 0.01 would reject), and 40,000 draws make ±0.01
    a 4-SE band (07 §6.3's reasoning, Flag 20) rather than 2 SE, which a correct sampler would
    fail on some of Jannis' 54 features.
    """
    rng = np.random.default_rng(4)
    for slug, m in {"adult": 7, "helena": 14, "jannis": 27, "higgs": 14, "aloi": 64}.items():
        d = masks.sample(MASK_SPECS[slug], rng, 200)
        assert (d.target.sum(axis=1) == m).all(), slug
    n = 40_000
    for slug in ("adult", "helena", "jannis"):
        spec = MASK_SPECS[slug]
        m = _p(spec)["n_masked"]
        freq = masks.sample(spec, rng, n).target.mean(axis=0)
        assert (np.abs(freq - m / spec.n_tokens) <= 0.01).all(), slug


def test_context_is_complement():
    """ts / spec / tab: context = ¬target (01 §3.2, 07 D3)."""
    rng = np.random.default_rng(5)
    for spec in MASK_SPECS.values():
        if spec.kind == "multiblock":
            continue
        d = masks.sample(spec, rng, 100)
        assert d.context.dtype == bool and d.context.shape == d.target.shape
        assert (d.context == ~d.target).all(), spec.name


def test_per_sample_kinds_consume_the_rng_sequentially():
    """One call for n draws equals n calls for one draw: draw j starts where j − 1 left (07 D3)."""
    for slug in ("forda", "pendigits", "sc35", "adult"):
        spec = MASK_SPECS[slug]
        whole = masks.sample(spec, np.random.default_rng(6), 20)
        rng = np.random.default_rng(6)
        parts = [masks.sample(spec, rng, 1) for _ in range(20)]
        assert (whole.target == np.concatenate([p.target for p in parts])).all(), slug
        mu = masks.mu_draws(spec, np.random.default_rng(6), 20)
        assert (mu.target == whole.target).all() and (mu.context == whole.context).all()


# --------------------------------------------------------------------------- multiblock: exact


def test_multiblock_size_map_exact_replay():
    """07 §6.3: replay upstream's 256 step seeds per setting through our size function.

    u values are float32 draws stored with 12 significant digits; ``float(np.float32(u))``
    recovers the exact value upstream used, so the comparison is exact, not approximate.
    """
    size_map = _oracle()["smoke_grid_block_size_map"]
    assert sorted(size_map) == sorted(key for key, _ in SMOKE.values())
    for slug, (key, _) in SMOKE.items():
        p = _p(MASK_SPECS[slug])
        rows = size_map[key]
        assert len(rows) == 256
        for u_pred, hp, wp, u_enc, he, we in rows:
            got_pred = masks.block_size(
                float(np.float32(u_pred)), p["pred_scale"], p["pred_aspect"], 8, 8
            )
            got_enc = masks.block_size(float(np.float32(u_enc)), p["enc_scale"], (1.0, 1.0), 8, 8)
            assert got_pred == (hp, wp), (key, u_pred)
            assert got_enc == (he, we), (key, u_enc)


def test_block_size_rounds_half_to_even():
    """07 D13 rule 1: Python's ``round`` (halves to even) is part of the rule, not round_half_up.

    No pool setting reaches an exact half with an even floor, so the size map cannot see the
    difference; this input does: max_keep = int(64·25/64) = 25, √(25·0.25) = √6.25 = 2.5 → 2
    (half-up would give 3), and √(25/0.25) = 10 is clamped to 7 by the ``w >= 8`` guard.
    """
    assert masks.block_size(0.0, (25 / 64, 25 / 64), (0.25, 0.25), 8, 8) == (2, 7)


@pytest.fixture(scope="module")
def smoke_runs() -> dict[str, list[masks.MultiblockBatch]]:
    """40 batches of 256 per mask-ratio setting, a fresh rng(12345) per setting."""
    runs = {}
    for slug in SMOKE:
        rng = np.random.default_rng(MU_SEED)
        runs[slug] = [
            masks.simulate_multiblock_batch(MASK_SPECS[slug], rng, BATCH) for _ in range(N_BATCHES)
        ]
    return runs


def _all_rectangles(m: np.ndarray, hw: tuple[int, int]) -> bool:
    """True iff every row of ``m`` (..., 64) is a completely filled h×w rectangle on the 8×8 grid.

    The bounding box of the set tokens is h×w and holds h·w tokens, so it is completely filled.
    """
    g = m.reshape(-1, 8, 8)
    rows, cols = g.any(axis=2), g.any(axis=1)
    h = 8 - rows[:, ::-1].argmax(axis=1) - rows.argmax(axis=1)
    w = 8 - cols[:, ::-1].argmax(axis=1) - cols.argmax(axis=1)
    count = g.sum(axis=(1, 2))
    return bool(((h == hw[0]) & (w == hw[1]) & (count == hw[0] * hw[1])).all())


def test_multiblock_geometry(smoke_runs):
    """07 §6.3 exact geometry and context checks, every sample of every batch."""
    for slug, batches in smoke_runs.items():
        for b in batches:
            assert b.target_blocks.shape == (BATCH, 4, 64)
            hp, wp = b.target_hw
            assert b.target_hw in {(3, 3), (4, 3)}, slug  # Appendix B: every setting
            assert 0.75 <= hp / wp <= 1.5
            assert _all_rectangles(b.target_blocks, b.target_hw), slug
            assert _all_rectangles(b.context_block, b.context_hw), slug
            used = b.target_blocks.any(axis=(0, 1)) | b.context_block.any(axis=0)
            assert not used[NEVER_COVERED].any(), slug
            # Before the crop: strictly more than min_keep = 4 tokens, inside the enc block.
            pre = b.context_before_crop
            assert (pre.sum(axis=1) > 4).all(), slug
            assert not (pre & ~b.context_block).any()
            # Unrelaxed contexts never touch a target (allow_overlap is false).
            unrelaxed = b.n_relaxations == 0
            assert not (pre[unrelaxed] & b.target[unrelaxed]).any(), slug
            # After the crop: batch-minimum length, the lowest raster indices of `pre`.
            k = int(pre.sum(axis=1).min())
            assert (b.context.sum(axis=1) == k).all()
            assert (b.context == (pre & (np.cumsum(pre, axis=1) <= k))).all()
    for b in smoke_runs[ANCHOR]:
        assert b.context_hw == (7, 7)
        assert (b.n_relaxations == 0).all()
        assert not (b.context & b.target).any()
    for slug in FLOOR_SETTINGS:
        for b in smoke_runs[slug]:
            assert (b.context.sum(axis=1) == 5).all(), slug


def test_multiblock_distribution_matches_oracle(smoke_runs):
    """07 §6.3: |ours − golden| <= 4·sqrt(SE_golden² + SE_ours²), SE = SD(40 batch means)/√40.

    At 0.2–0.4 the context tolerance is exactly 0 (every batch mean is 5/64), which is why the
    comparison is ``<=``. The golden stores no per-batch SD for the pre-crop context, so that
    check assumes SE_golden = SE_ours, as 07 §6.3's own anchor worked example does.
    """
    oracle = _oracle()["smoke_grid_upstream"]
    for slug, (key, _) in SMOKE.items():
        g = oracle[key]
        batches = smoke_runs[slug]
        per_batch = {
            "context": np.array([b.context.mean() for b in batches]),
            "before_crop": np.array([b.context_before_crop.mean() for b in batches]),
            "target": np.array([b.target.mean() for b in batches]),
        }
        se = {name: x.std(ddof=1) / math.sqrt(N_BATCHES) for name, x in per_batch.items()}
        se_golden = {
            "context": g["mc_context_fraction"]["sd_batch_means"] / math.sqrt(N_BATCHES),
            "before_crop": se["before_crop"],
            "target": g["mc_target_coverage"]["sd_batch_means"] / math.sqrt(N_BATCHES),
        }
        golden = {
            "context": g["mean_context_fraction"],
            "before_crop": g["mean_context_fraction_before_crop"],
            "target": g["mean_target_coverage"],
        }
        for name, x in per_batch.items():
            tol = 4 * math.sqrt(se_golden[name] ** 2 + se[name] ** 2)
            assert abs(x.mean() - golden[name]) <= tol, (slug, name, x.mean(), golden[name], tol)
        if slug in FLOOR_SETTINGS:
            assert se["context"] == 0 and per_batch["context"].mean() == 0.078125


# P(target 4×3) at the anchor's pred scale/aspect. u > 16/33 gives max_keep 11 with
# 11·aspect >= 12.25 (h = 4), or max_keep 12; below it, 3×3 (test_multiblock_target_size_threshold).
P_43 = Fraction(17, 33)


def _one_block_coverage(h: int, w: int) -> list[Fraction]:
    """q_t = P(one uniformly placed h×w block covers token t), exclusive upper bound (07 §2.3)."""
    counts = [0] * 64
    for top in range(8 - h):
        for left in range(8 - w):
            for r in range(h):
                for c in range(w):
                    counts[(top + r) * 8 + left + c] += 1
    return [Fraction(k, (8 - h) * (8 - w)) for k in counts]


def _union_coverage(hw: tuple[int, int]) -> list[Fraction]:
    """P(t in the union of 4 independent target blocks) = 1 − (1 − q_t)⁴."""
    return [1 - (1 - q) ** 4 for q in _one_block_coverage(*hw)]


def _exact_p_tgt() -> Fraction:
    c33, c43 = (sum(_union_coverage(hw)) / 64 for hw in ((3, 3), (4, 3)))
    return (1 - P_43) * c33 + P_43 * c43


@pytest.fixture(scope="module")
def anchor_runs() -> list[masks.MultiblockBatch]:
    """300 anchor batches of 256 from rng(12345) (76,800 samples)."""
    rng = np.random.default_rng(MU_SEED)
    return [masks.simulate_multiblock_batch(MASK_SPECS["cifar100"], rng, BATCH) for _ in range(300)]


def test_multiblock_target_size_threshold():
    """block_size is 3×3 for u < 16/33 and 4×3 for u > 16/33, so P(4×3) = 17/33 exactly."""
    p = _p(MASK_SPECS["cifar100"])

    def size(u: float) -> tuple[int, int]:
        return masks.block_size(u, p["pred_scale"], p["pred_aspect"], 8, 8)

    u_star = 16 / 33
    for u in np.linspace(0.0, 1.0, 20_001)[:-1]:
        assert size(float(u)) == ((4, 3) if u > u_star else (3, 3)), u
    assert size(u_star - 1e-9) == (3, 3) and size(u_star + 1e-9) == (4, 3)


def test_multiblock_closed_form_coverage(anchor_runs):
    """Block-position uniformity and p_tgt against closed forms, independent of the golden.

    Given the batch's target size, a sample's 4 target blocks are independent and uniform over
    the (8 − h)(8 − w) positions, so token t is in the union with probability 1 − (1 − q_t)⁴.
    At the anchor the enc block is always 7×7 at (0, 0), and it never relaxes: four targets
    cover at most 43 of its 49 tokens (brute force over all placements), leaving >= 6 > 4. The
    pre-crop context therefore keeps t with probability [t in 7×7]·(1 − q_t)⁴. Each per-token
    frequency lies within 4 SE of its closed form (SE 0 where the closed form is 0).

    p_tgt = (16/33)·c(3×3) + (17/33)·c(4×3) = 0.428373, checked within 4 SE of the 300 batch
    means (samples within a batch share one size draw). The oracle's 0.4353 is the mix of its
    40 batches, 25 of them 4×3.
    """
    in_block = np.zeros((8, 8), dtype=bool)
    in_block[:7, :7] = True
    in_block = in_block.ravel()
    for hw in ((3, 3), (4, 3)):
        batches = [b for b in anchor_runs if b.target_hw == hw]
        assert all(b.context_hw == (7, 7) and (b.n_relaxations == 0).all() for b in batches)
        target = np.concatenate([b.target for b in batches])
        before_crop = np.concatenate([b.context_before_crop for b in batches])
        n = target.shape[0]
        cover = np.array([float(x) for x in _union_coverage(hw)])
        keep = np.where(in_block, 1.0 - cover, 0.0)
        for freq, want in ((target.mean(axis=0), cover), (before_crop.mean(axis=0), keep)):
            assert (np.abs(freq - want) <= 4 * np.sqrt(want * (1 - want) / n)).all(), hw
    p_tgt = float(_exact_p_tgt())
    assert round(p_tgt, 6) == 0.428373
    batch_means = np.array([b.target.mean() for b in anchor_runs])
    se = batch_means.std(ddof=1) / math.sqrt(len(batch_means))
    assert abs(batch_means.mean() - p_tgt) <= 4 * se
    share_43 = np.mean([b.target_hw == (4, 3) for b in anchor_runs])
    p43 = float(P_43)
    assert abs(share_43 - p43) <= 4 * math.sqrt(p43 * (1 - p43) / len(anchor_runs))


def test_multiblock_batch_size_must_be_positive():
    with pytest.raises(ValueError, match="positive integer"):
        masks.simulate_multiblock_batch(MASK_SPECS["cifar100"], np.random.default_rng(0), 0)


@pytest.mark.parametrize(
    ("covering", "n_relax"),
    [
        ((4,), 1),  # only the last-sampled target covers the context block
        ((3, 4), 2),  # the last two do
    ],
)
def test_multiblock_relaxation_drops_last_sampled_target_first(covering, n_relax):
    """07 §6.3 / §2.3: after each 20 rejections the LAST-sampled remaining target stops constraining.

    Targets and context are 3×3 (u = 0 at scales (0.15, ·) gives max_keep 9). Target 1 sits at
    (1, 1) and shares one token, (3, 3), with the context block at (3, 3); targets 2 and 3 are
    disjoint from it unless listed in ``covering``, in which case they sit exactly on it. With
    last-first relaxation the context is accepted after exactly 20·n_relax rejections, as the
    block minus target 1 (8 tokens). Dropping target 1 first would need 80 rejections and keep 9.
    """
    spec = MASK_SPECS["cifar100ctx20"]  # the anchor with enc scale (0.15, 0.25)
    context_at = (3, 3)
    disjoint = {2: (0, 4), 3: (4, 0)}  # rows 0-2 / columns 0-2: no token shared with the block
    targets = [(1, 1), *(context_at if k in covering else disjoint[k] for k in (2, 3)), context_at]
    script = [v for t in targets for v in t] + [v for _ in range(100) for v in context_at]
    rng = _ScriptedRng(uniforms=[0.0, 0.0], integers=script)
    b = masks.simulate_multiblock_batch(spec, rng, 1)
    assert b.target_hw == (3, 3) and b.context_hw == (3, 3)
    assert rng.integers_drawn == 2 * 4 + 2 * (20 * n_relax + 1)
    assert b.n_relaxations.tolist() == [n_relax]
    block = np.zeros((8, 8), dtype=bool)
    block[3:6, 3:6] = True
    want = block.copy()
    want[3, 3] = False  # target 1's corner, still constraining
    assert (b.context_block[0] == block.ravel()).all()
    assert (b.context_before_crop[0] == want.ravel()).all()
    assert (b.context[0] == want.ravel()).all()  # batch of one: the crop keeps everything


def test_multiblock_size_draws_pred_first_then_enc():
    """07 D13 rule 1: the batch's first uniform sizes the targets, its own second one the context.

    The size-map replay feeds u values directly, so it cannot see the draw order; this can.
    u = 0.9 gives a 4×3 target or a 4×4 context, u = 0.0 a 3×3 of either. The script also
    pins the per-sample order: 4 targets (top, left), then the context (top, left).
    """
    spec = MASK_SPECS["cifar100ctx20"]
    script = [0, 0] * 4 + [4, 4]  # targets on rows 0-3 / cols 0-2; context on rows 4-6 / cols 4-6
    rng = _ScriptedRng(uniforms=[0.9, 0.0], integers=script)
    b = masks.simulate_multiblock_batch(spec, rng, 1)
    assert (b.target_hw, b.context_hw) == ((4, 3), (3, 3))
    assert rng.integers_drawn == len(script)
    want_target = np.zeros((8, 8), dtype=bool)
    want_target[0:4, 0:3] = True
    want_context = np.zeros((8, 8), dtype=bool)
    want_context[4:7, 4:7] = True
    assert (b.target[0] == want_target.ravel()).all()
    assert (b.context[0] == want_context.ravel()).all()


# --------------------------------------------------------------------------- μ mode and moments


def test_mu_draws_are_first_samples_of_independent_batches():
    """07 D3: μ draw j = sample 0 of batch j, each batch a full 256-sample simulation."""
    spec = MASK_SPECS["cifar100"]
    mu = masks.mu_draws(spec, np.random.default_rng(MU_SEED), 3)
    rng = np.random.default_rng(MU_SEED)
    for j in range(3):
        b = masks.simulate_multiblock_batch(spec, rng, 256)
        assert (mu.context[j] == b.context[0]).all()
        assert (mu.target[j] == b.target[0]).all()


def test_sample_multiblock_is_one_collated_batch():
    """``sample`` on a multiblock spec simulates one batch of n (the training collator)."""
    spec = MASK_SPECS["cifar100"]
    d = masks.sample(spec, np.random.default_rng(7), 64)
    b = masks.simulate_multiblock_batch(spec, np.random.default_rng(7), 64)
    assert (d.context == b.context).all() and (d.target == b.target).all()


def test_moments_bernoulli_limit():
    """Under i.i.d. Bernoulli(p) keep bits, E[m] → p and off-diagonal E[mmᵀ] → p² (07 D3 / Eq. 10).

    The brief asks for a "test-only Bernoulli spec". Instead of adding a production code path
    that only tests use to the frozen module, the Bernoulli draws are made here and fed to
    ``keep_moments``, the exact estimator ``context_moments`` applies to sampled masks.
    """
    n, t, p = 4096, 16, 0.3
    context = np.random.default_rng(8).random((n, t)) < p
    rho, outer = masks.keep_moments(context)
    assert rho.shape == (t,) and outer.shape == (t, t)
    assert rho.dtype == np.float64 and outer.dtype == np.float64
    bound = 4 / math.sqrt(n)
    assert (np.abs(rho - p) < bound).all()
    off = ~np.eye(t, dtype=bool)
    assert (np.abs(outer[off] - p * p) < bound).all()


def test_moments_are_exact_sample_means():
    """ρ and P are exact means: integer counts / n, so P is symmetric and diag(P) == ρ bitwise.

    diag(P) == ρ is the trace identity 07 D13's proof (step 1) rests on. n is deliberately not
    a power of two, so any lossy step (e.g. a float32 cast) would change count / n.
    """
    for slug in ("forda", "spokenarabicdigits", "sc35", "jannis", "cifar100"):
        spec = MASK_SPECS[slug]
        n = 60 if spec.kind == "multiblock" else 1000
        d = masks.mu_draws(spec, np.random.default_rng(MU_SEED), n)
        rho, outer = masks.keep_moments(d.context)
        c = d.context.astype(np.int64)
        assert (rho == c.sum(axis=0) / n).all()
        assert (outer == np.einsum("ni,nj->ij", c, c) / n).all()
        assert (outer == outer.T).all() and (np.diag(outer) == rho).all()
        got = masks.context_moments(spec, np.random.default_rng(MU_SEED), n)
        assert (got[0] == rho).all() and (got[1] == outer).all()


def test_no_global_rng():
    """No draw touches numpy's global RNG: reseeding it changes nothing, and nothing consumes it."""
    for slug in ("forda", "spokenarabicdigits", "sc35", "helena", "cifar100", "cifar100ctx20"):
        spec = MASK_SPECS[slug]
        rng = np.random.default_rng(9)
        ref = [masks.sample(spec, rng, 8) for _ in range(2)]
        rng = np.random.default_rng(9)
        first = masks.sample(spec, rng, 8)
        np.random.seed(123)
        second = masks.sample(spec, rng, 8)
        after = np.random.random()  # the global stream must be exactly where seed(123) left it
        np.random.seed(123)
        assert after == np.random.random()
        for got, want in zip((first, second), ref, strict=True):
            assert (got.context == want.context).all() and (got.target == want.target).all()


# --------------------------------------------------------------------------- regression golden


def _digest(d: MaskDraw) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(d.context, dtype=bool).tobytes())
    h.update(np.ascontiguousarray(d.target, dtype=bool).tobytes())
    return h.hexdigest()


def _golden_doc() -> dict:
    """The first 100 μ-mode draws of every pool row, from that row's own fresh rng(12345)."""
    draws = {}
    for slug, spec in MASK_SPECS.items():
        d = masks.mu_draws(spec, np.random.default_rng(MU_SEED), GOLDEN_DRAWS)
        draws[slug] = {
            "sha256": _digest(d),
            "context_tokens": int(d.context.sum()),
            "target_tokens": int(d.target.sum()),
        }
    return {
        "description": (
            "Fixed-seed regression golden for jepa_mu.data.masks (Task 5). Per slug: "
            "mu_draws(MASK_SPECS[slug], numpy.random.default_rng(12345), 100), a fresh generator "
            "per slug; sha256 over context.tobytes() then target.tobytes(), each a C-order "
            "(100, n_tokens) bool array."
        ),
        "n_draws": GOLDEN_DRAWS,
        "numpy": np.__version__,
        "seed": MU_SEED,
        "draws": draws,
    }


def test_fixed_seed_regression():
    golden = json.loads(MASK_GOLDEN.read_text(encoding="utf-8"))
    doc = _golden_doc()
    assert golden["n_draws"] == doc["n_draws"] and golden["seed"] == doc["seed"]
    assert list(golden["draws"]) == sorted(MASK_SPECS)
    for slug, entry in doc["draws"].items():
        assert golden["draws"][slug] == entry, slug
    # 03 §1b.2: these rows reproduce the anchor bit for bit (same spec, same fresh seed).
    for slug in ("cifar100ctx85", "cifar100pis0002", "cifar100pis1000"):
        assert doc["draws"][slug] == doc["draws"]["cifar100"]


def _write_golden() -> None:
    from jepa_mu.utils.hashing import canonical_json

    MASK_GOLDEN.write_text(canonical_json(_golden_doc()), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:] != ["--write-golden"]:
        sys.exit("usage: python -I tests/data/test_masks.py --write-golden")
    _write_golden()
