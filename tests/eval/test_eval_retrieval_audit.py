"""``eval.retrieval_audit``: the masked-view retrieval audit (plan Task 8; digest A G-A2, G-A4,
G-A9, G-A11, T4-T8; prereg §10.3).

Pinned values (T4-T7) are the planning run's, at float32 on the CPU; they are quoted, never tuned.
"""

import math

import numpy as np
import pytest
import torch
from torch import nn

from jepa_mu.analysis.stats import analysis_rng
from jepa_mu.data.masks import MASK_SPECS
from jepa_mu.eval import protocol
from jepa_mu.eval.knn import l2_normalize
from jepa_mu.eval.retrieval_audit import AuditResult, audit_stats, audit_views
from jepa_mu.train.data import ValMasks, build_val_masks, val_masks_digest

pytestmark = pytest.mark.usefixtures("tf32_off")

CPU = torch.device("cpu")
CIFAR100_CTX_WIDTHS = {6, 7, 8, 9, 10, 13, 15}


def _draws():
    """X, the T6 noise and the T7 noise: the first three draws of ``default_rng(7)``. The pinned
    values are for L2-normalized views (what ``audit_views`` returns), so the draws are
    normalized here after any mixing; ``audit_stats`` itself never normalizes."""
    g = np.random.default_rng(7)
    return tuple(g.standard_normal((2048, 64)) for _ in range(3))


def _u(a):
    return l2_normalize(a)


def test_audit_constants():
    assert protocol.AUDIT_MASK_SEEDS == (1001, 1002)
    assert protocol.AUDIT_N_PERM == 1000
    assert protocol.AUDIT_PCTL == 99.9
    assert protocol.AUDIT_BATCH == 256


def test_audit_identity():
    # A T4
    x, _, _ = _draws()
    r = audit_stats(_u(x), _u(x), 0, 0)
    assert isinstance(r, AuditResult)
    assert r.mrr == 1.0 and r.top1 == 1.0 and r.n == 2048
    assert r.null_p999 == pytest.approx(0.0064414, abs=5e-8)
    assert not r.flagged
    assert not r.null_degenerate


def test_rd_a2_exact_collapse():
    # A T5 (RD-A2): with index tie-breaks, collapse gives the observed MRR H_n / n, equal to every
    # permuted MRR; the strict `<` therefore never flags it, and `null_degenerate` records it.
    ones = l2_normalize(np.ones((2048, 64), dtype=np.float32))  # 1/8 each: s is exactly 1.0
    h = math.fsum(1.0 / r for r in range(1, 2049)) / 2048
    r = audit_stats(ones, ones, 0, 0)
    assert r.mrr == pytest.approx(0.00400492127530162, rel=1e-15, abs=0)
    assert r.mrr == h
    assert r.top1 == 0.00048828125
    assert r.null_p999 == r.mrr and not r.flagged and r.null_degenerate
    # `fsum` is correctly rounded, so every permutation of the one multiset gives one double. With
    # `np.mean` the same null has 3 distinct values (spread 1.7e-18), which would silently break
    # `null_degenerate`.
    ranks = np.broadcast_to(np.arange(1, 2049), (2048, 2048))
    rng = analysis_rng(8, 0, 0)
    fs, mean = set(), set()
    for _ in range(protocol.AUDIT_N_PERM):
        inv = 1.0 / ranks[np.arange(2048), rng.permutation(2048)]
        fs.add(math.fsum(inv) / 2048)
        mean.add(float(np.mean(inv)))
    assert len(fs) == 1 and len(mean) == 3


@pytest.mark.slow
def test_rd_a2_exact_collapse_all_78_keys():
    ones = l2_normalize(np.ones((2048, 64), dtype=np.float32))
    for cell in range(26):
        for seed in range(3):
            r = audit_stats(ones, ones, cell, seed)
            assert r.null_p999 == r.mrr and not r.flagged and r.null_degenerate, (cell, seed)


def test_audit_noise():
    # A T6: an independent V2 retrieves at chance and is flagged.
    x, noise, _ = _draws()
    r = audit_stats(_u(x), _u(noise), 0, 0)
    assert r.mrr == pytest.approx(0.0033421, abs=5e-8)
    assert r.null_p999 == pytest.approx(0.0062092, abs=5e-8)
    assert r.flagged and not r.null_degenerate


def test_audit_weak_signal():
    # A T7: V2 = X + 6 * (the THIRD standard_normal((2048, 64)) draw of default_rng(7)).
    x, _, third = _draws()
    r = audit_stats(_u(x), _u(x + 6 * third), 0, 0)
    assert r.mrr == pytest.approx(0.0514480, abs=5e-8)
    assert r.top1 == pytest.approx(0.0190430, abs=5e-8)
    assert r.null_p999 == pytest.approx(0.0062382, abs=5e-8)
    assert not r.flagged
    # The second draw (T6's noise) would give 0.0427907: the third draw is the pinned one.
    second = audit_stats(_u(x), _u(x + 6 * _draws()[1]), 0, 0)
    assert second.mrr == pytest.approx(0.0427907, abs=5e-8)


def test_audit_null_is_keyed_by_cell_and_seed():
    x, noise, _ = _draws()
    u1, u2 = _u(x[:256]), _u(noise[:256])
    a = audit_stats(u1, u2, 3, 1)
    assert a == audit_stats(u1, u2, 3, 1)
    assert a.null_p999 != audit_stats(u1, u2, 4, 1).null_p999
    assert a.null_p999 != audit_stats(u1, u2, 3, 2).null_p999


def test_audit_stats_validates():
    z = np.ones((4, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="shape"):
        audit_stats(z, z[:3], 0, 0)
    with pytest.raises(ValueError, match="shape"):
        audit_stats(z[0], z[0], 0, 0)


def test_audit_stats_refuses_raw_views():
    # The cosine contract is enforced by refusal: re-normalizing would move bits.
    x = _u(_draws()[0][:64])
    raw = np.random.default_rng(1).standard_normal((64, 8)).astype(np.float32)
    with pytest.raises(ValueError, match="L2-normalized"):
        audit_stats(raw, raw, 0, 0)
    with pytest.raises(ValueError, match="L2-normalized"):
        audit_stats(x, 2 * x, 0, 0)
    # Zero rows are what l2_normalize leaves for a zero input: allowed.
    z = x.copy()
    z[0] = 0
    assert audit_stats(z, z, 0, 0).n == 64
    # Unit views as audit_views returns them pass (deviation ~1e-7 against a 1e-5 tolerance).
    assert audit_stats(x, x, 0, 0).mrr > 0


class _AllPositions(nn.Module):
    """A B2/B3-style stub: returns the same known (n, T, d) tensor whatever ``visible_idx`` says
    (mask-filled positions included), as B2 and B3 do."""

    def __init__(self, out: torch.Tensor):
        super().__init__()
        self.out = out
        self.seen: list[torch.Tensor | None] = []

    def forward(self, x, visible_idx=None):
        self.seen.append(visible_idx)
        # Rows are identified by the id planted in x[:, 0, 0].
        return self.out[x[:, 0, 0].round().long()]


def test_rd_a9_pooled_over_all_positions():
    # RD-A9 (I11): the pooled view is the mean over EVERY returned position, not over the visible
    # ones; `visible_idx` reaches the encoder but never subsets its output.
    n, t, d = 300, 31, 5
    g = torch.Generator().manual_seed(0)
    out = torch.randn(n, t, d, generator=g)
    values = torch.zeros(n, t, 3)
    values[:, 0, 0] = torch.arange(n).float()
    enc = _AllPositions(out)
    spec = MASK_SPECS["forda"]  # 31 tokens, 15 visible per view
    idx = np.arange(n)[::-1].copy()  # a non-trivial medprobe_idx
    v1, v2 = audit_views(enc, values, idx, spec, device=CPU)
    full = out[torch.as_tensor(idx)].mean(dim=1)
    full = full / full.norm(dim=1, keepdim=True)
    for v in (v1, v2):
        assert v.dtype == np.float32 and v.shape == (n, d) and v.flags.c_contiguous
        np.testing.assert_allclose(v, full.numpy(), rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0, rtol=1e-6)
    # Both views of a stub that ignores the mask coincide, and the masks did reach the encoder.
    np.testing.assert_array_equal(v1, v2)
    assert len(enc.seen) == 4 and all(s is not None for s in enc.seen)  # 2 batches x 2 views
    # The mean over only the visible positions would differ (the contrast the reading rules out).
    visible = enc.seen[0]
    sub = out[torch.as_tensor(idx[:256])]
    only_visible = sub.gather(1, visible[:, :, None].expand(-1, -1, d)).mean(dim=1)
    assert not torch.allclose(only_visible, sub.mean(dim=1))


def test_audit_views_batches_follow_the_masks(monkeypatch):
    # RD-A4/G-A11: n = len(medprobe_idx); batch j covers idx[256j:256j+m] and draw v's batch j.
    n = 300
    seen = []
    import jepa_mu.eval.retrieval_audit as ra

    def fake_encode(enc, values, *, device, batch_size, visible_idx):
        seen.append((values[:, 0, 0].long().tolist(), batch_size, visible_idx.clone()))
        return np.ones((values.shape[0], 2), dtype=np.float32)

    monkeypatch.setattr(ra, "encode_pooled", fake_encode)
    values = torch.zeros(1000, 4, 3)
    values[:, 0, 0] = torch.arange(1000).float()
    idx = np.arange(1000)[::-1][:n].copy()
    spec = MASK_SPECS["adult"]
    audit_views(nn.Identity(), values, idx, spec, device=CPU)
    vm = build_val_masks(spec, n, n_draws=2, seed_base=1001)
    assert [len(s[0]) for s in seen] == [256, 44, 256, 44]
    assert [s[1] for s in seen] == [256] * 4
    assert seen[0][0] == idx[:256].tolist() and seen[1][0] == idx[256:].tolist()
    for pos, (v, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        assert torch.equal(seen[pos][2], vm.draws[v][j].ctx)


@pytest.mark.parametrize(
    ("slug", "n", "batches", "rows", "digest"),
    [
        ("forda", 2048, 8, 256, "b775172b1ac63b4e"),
        ("sc35", 2048, 8, 256, "806cf89bdc5cf081"),
        ("adult", 2048, 8, 256, "e148c68fd9b8d78b"),
        ("cifar100", 2048, 8, 256, "d6f43ec58d209e45"),
        ("wafer", 900, 4, 256, "c31b5ce558599578"),
    ],
)
def test_rd_a4_rd_a9_audit_masks(slug, n, batches, rows, digest):
    # A T8 (RD-A4: the masks are built for n = len(medprobe) rows).
    spec = MASK_SPECS[slug]
    two = build_val_masks(spec, n, n_draws=2, seed_base=protocol.AUDIT_MASK_SEEDS[0])
    one = build_val_masks(spec, n, n_draws=1, seed_base=protocol.AUDIT_MASK_SEEDS[0])
    two_b = build_val_masks(spec, n, n_draws=1, seed_base=protocol.AUDIT_MASK_SEEDS[1])
    joined = ValMasks(draws=(one.draws[0], two_b.draws[0]))
    assert val_masks_digest(two) == val_masks_digest(joined)
    assert val_masks_digest(two).startswith(digest)
    assert [len(d) for d in two.draws] == [batches, batches]
    for d in two.draws:
        assert all(b.ctx.shape[0] == rows for b in d[:-1])
    last = n - 256 * (batches - 1)
    assert all(d[-1].ctx.shape[0] == last for d in two.draws)
    # The anchor's multiblock context is the minimum over its batch, so its width varies per
    # batch (the digest prose "6-8" at A:518 is wrong; see the report).
    expect = {
        "forda": {15},
        "sc35": {32},
        "adult": {7},
        "wafer": {9},
        "cifar100": CIFAR100_CTX_WIDTHS,
    }
    assert {b.ctx.shape[1] for d in two.draws for b in d} == expect[slug]


def test_audit_views_end_to_end_on_a_real_encoder():
    # B1 keeps only the visible tokens, so its two views differ; both are unit-norm float32.
    from pathlib import Path

    from jepa_mu.data.tokenizers import TOKENIZER_SPECS
    from jepa_mu.models.encoders import build_encoder
    from jepa_mu.models.recipes import load_recipe

    root = Path(__file__).resolve().parents[2] / "configs" / "backbones"
    torch.manual_seed(0)
    enc = build_encoder(load_recipe("b1", root=root), TOKENIZER_SPECS["forda"])
    values = torch.randn(40, 31, 16, generator=torch.Generator().manual_seed(1))
    v1, v2 = audit_views(enc, values, np.arange(40), MASK_SPECS["forda"], device=CPU)
    assert v1.shape == v2.shape == (40, 192) and v1.dtype == np.float32
    assert not np.array_equal(v1, v2)
    np.testing.assert_allclose(np.linalg.norm(v1, axis=1), 1.0, rtol=1e-5)
    r = audit_stats(v1, v2, 0, 0)
    assert r.n == 40


def test_audit_views_hands_back_the_masks_it_used(monkeypatch):
    """Task 27 (Minor 8): ``on_masks`` gets the very ``ValMasks`` whose context indices encoded the
    two views, so ``audit.json``'s digests are of what was used, not of a rebuild."""
    import jepa_mu.eval.retrieval_audit as ra

    used = []

    def fake_encode(enc, values, *, device, batch_size, visible_idx):
        used.append(visible_idx)
        return np.ones((values.shape[0], 2), dtype=np.float32)

    monkeypatch.setattr(ra, "encode_pooled", fake_encode)
    got = []
    spec = MASK_SPECS["adult"]
    audit_views(nn.Identity(), torch.zeros(300, 4, 3), np.arange(300), spec, device=CPU,
                on_masks=got.append)  # fmt: skip
    assert len(got) == 1
    ctx = [b.ctx for d in got[0].draws for b in d]
    assert all(a is b for a, b in zip(ctx, used, strict=True))  # the same tensor objects
    ref = build_val_masks(spec, 300, n_draws=2, seed_base=protocol.AUDIT_MASK_SEEDS[0])
    assert val_masks_digest(got[0]) == val_masks_digest(ref)
