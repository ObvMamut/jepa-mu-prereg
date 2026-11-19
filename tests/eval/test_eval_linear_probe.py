"""Task 11: the +BN linear probe protocol (prereg §10.2; digest 04 §1.2, G10-G12). CPU only."""

import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

from jepa_mu.eval import linear_probe as lp
from jepa_mu.eval import protocol
from jepa_mu.utils.seeding import Arm

KEY = (1009, Arm.JEPA, 0)


def _blobs(n_per: int, n_classes: int, d: int, seed: int, sep: float = 6.0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, sep, size=(n_classes, d))
    y = np.repeat(np.arange(n_classes), n_per)
    z = centers[y] + rng.normal(size=(n_classes * n_per, d))
    perm = rng.permutation(len(y))
    return z[perm].astype(np.float32), y[perm].astype(np.int64)


def _random_task(n: int, d: int, n_classes: int, seed: int):
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(n, d)).astype(np.float32),
        rng.integers(0, n_classes, size=n).astype(np.int64),
    )


def _splits(n_tr=300, n_va=200, n_te=200, d=8, c=3, seed=0):
    z, y = _blobs((n_tr + n_va + n_te) // c + 1, c, d, seed, sep=1.5)
    z, y = z[: n_tr + n_va + n_te], y[: n_tr + n_va + n_te]
    return (
        {"train": z[:n_tr], "val": z[n_tr : n_tr + n_va], "test": z[n_tr + n_va :]},
        {"train": y[:n_tr], "val": y[n_tr : n_tr + n_va], "test": y[n_tr + n_va :]},
        c,
    )


def test_grid_constant():
    assert protocol.PROBE_LRS == (3e-4, 1e-3, 3e-3)
    assert protocol.PROBE_EPOCHS == 100
    assert protocol.PROBE_BATCH == 1024
    assert protocol.PROBE_SEEDS == (0, 1, 2)
    assert protocol.BN_MOMENTUM == 0.1


def test_probe_head_shape():
    d, c = 16, 5
    head = lp.LinearProbe(d, c)
    bn, lin = head.bn, head.linear
    assert isinstance(bn, nn.BatchNorm1d)
    assert list(bn.parameters()) == []  # affine=False
    assert bn.momentum == 0.1 and bn.eps == 1e-5
    assert isinstance(lin, nn.Linear)
    assert sum(p.numel() for p in head.parameters()) == d * c + c
    assert head(torch.zeros(4, d)).shape == (4, c)


def test_known_answers():
    z, y = _blobs(200, 4, 16, seed=1)
    z_tr, y_tr, z_va, y_va = z[:600], y[:600], z[600:], y[600:]
    # 3e-3: with n=600 a fit is only 100 optimizer steps, and 1e-3 is still under-trained there
    # (that is why the frozen protocol sweeps the LR); the pipeline itself is lr-independent.
    head = lp.fit(z_tr, y_tr, 4, 3e-3, lp.probe_rngs(1009, Arm.JEPA, 0, 0))
    assert lp.correct(head, z_va, y_va) / len(y_va) >= 0.99

    # random labels: chance level inside a binomial 3-sigma band
    c, n_va = 5, 4000
    zr, yr = _random_task(2000 + n_va, 16, c, seed=2)
    head = lp.fit(zr[:2000], yr[:2000], c, 1e-3, lp.probe_rngs(1009, Arm.JEPA, 0, 0))
    acc = lp.correct(head, zr[2000:], yr[2000:]) / n_va
    sigma = math.sqrt((1 / c) * (1 - 1 / c) / n_va)
    assert abs(acc - 1 / c) < 3 * sigma


def test_step_count_and_total_steps(monkeypatch):
    assert lp.total_steps(900, 100, 1024) == 100
    assert lp.total_steps(3241, 100, 1024) == 400
    assert lp.total_steps(1024, 100, 1024) == 100
    assert lp.total_steps(1025, 100, 1024) == 200

    calls = []
    orig = torch.optim.AdamW.step

    def spy(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    for n, expect in ((900, 100), (3241, 400)):
        calls.clear()
        z, y = _random_task(n, 4, 3, seed=n)
        lp.fit(z, y, 3, 1e-3, lp.probe_rngs(0, Arm.JEPA, 0, 0))
        assert len(calls) == expect


def test_cosine_to_zero():
    base, K = 1e-3, 400
    lrs = [lp.lr_at(base, k, K) for k in range(K + 1)]
    assert lrs[0] == base
    assert all(a > b for a, b in itertools.pairwise(lrs))
    assert lrs[K - 1] > 0.0
    assert lp.lr_at(base, K, K) == 0.0
    assert lrs[K // 2] == pytest.approx(base / 2)


def test_lr_applied_per_step(monkeypatch):
    seen = []
    orig = torch.optim.AdamW.step

    def spy(self, *a, **k):
        seen.append(self.param_groups[0]["lr"])
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    z, y = _random_task(3000, 4, 3, seed=3)  # 3 batches per epoch
    lp.fit(z, y, 3, 3e-3, lp.probe_rngs(0, Arm.JEPA, 0, 0), epochs=4)
    K = 12
    assert seen == [lp.lr_at(3e-3, k, K) for k in range(K)]


def test_wd_zero_explicit(monkeypatch):
    groups = []
    orig = torch.optim.AdamW.step

    def spy(self, *a, **k):
        groups.append([dict(g) for g in self.param_groups])
        return orig(self, *a, **k)

    monkeypatch.setattr(torch.optim.AdamW, "step", spy)
    z, y = _random_task(64, 4, 3, seed=4)
    lp.fit(z, y, 3, 1e-3, lp.probe_rngs(0, Arm.JEPA, 0, 0), epochs=1)
    g = groups[0]
    assert g and all(pg["weight_decay"] == 0.0 for pg in g)
    assert all(pg["betas"] == (0.9, 0.999) and pg["eps"] == 1e-8 for pg in g)


def test_lr_tie_smaller():
    assert lp.select_lr({3e-4: (5, 5, 5), 1e-3: (5, 5, 5), 3e-3: (4, 4, 4)}) == 3e-4
    assert lp.select_lr({3e-4: (1, 1, 1), 1e-3: (5, 5, 6), 3e-3: (6, 5, 5)}) == 1e-3
    assert lp.select_lr({3e-3: (9, 9, 9), 1e-3: (9, 9, 9), 3e-4: (1, 1, 1)}) == 1e-3
    # ints, not float means: 1/3-fraction sums that tie as ints must tie
    assert lp.select_lr({3e-4: (1, 0, 0), 1e-3: (0, 1, 0), 3e-3: (0, 0, 1)}) == 3e-4
    assert lp.select_lr({3e-4: (0, 0, 0), 1e-3: (0, 0, 1), 3e-3: (0, 0, 1)}) == 1e-3


def test_probe_rngs_keyed_and_fresh():
    a = lp.probe_rngs(1009, Arm.JEPA, 0, 1)
    b = lp.probe_rngs(1009, Arm.JEPA, 0, 1)
    c = lp.probe_rngs(1009, Arm.JEPA, 0, 2)
    assert torch.equal(a[0].get_state(), b[0].get_state())
    assert a[1].bit_generator.state == b[1].bit_generator.state
    assert not torch.equal(a[0].get_state(), c[0].get_state())
    assert a[1].bit_generator.state != c[1].bit_generator.state
    assert isinstance(a[0], torch.Generator) and isinstance(a[1], np.random.Generator)


def test_fit_same_rngs_same_head():
    z, y = _random_task(500, 6, 3, seed=5)
    h1 = lp.fit(z, y, 3, 1e-3, lp.probe_rngs(7, Arm.SUP, 1, 2), epochs=3)
    h2 = lp.fit(z, y, 3, 1e-3, lp.probe_rngs(7, Arm.SUP, 1, 2), epochs=3)
    h3 = lp.fit(z, y, 3, 1e-3, lp.probe_rngs(7, Arm.SUP, 1, 0), epochs=3)
    assert torch.equal(h1.linear.weight, h2.linear.weight)
    assert not torch.equal(h1.linear.weight, h3.linear.weight)


def test_lrs_share_init_and_order(monkeypatch):
    zs, ys, c = _splits()
    records = []
    orig = lp.fit

    def spy(z_tr, y_tr, n_classes, lr, rngs, **kw):
        records.append((lr, rngs[0].get_state().clone(), dict(rngs[1].bit_generator.state)))
        return orig(z_tr, y_tr, n_classes, lr, rngs, **kw)

    inits = []
    orig_init = lp._init_linear

    def init_spy(lin, gen):
        orig_init(lin, gen)
        inits.append((lin.weight.detach().clone(), lin.bias.detach().clone()))

    monkeypatch.setattr(lp, "fit", spy)
    monkeypatch.setattr(lp, "_init_linear", init_spy)
    lp.run_protocol(zs, ys, c, KEY, use_test=False, threads=1)
    assert len(records) == 9 and len(inits) == 9
    for s in range(3):  # the 3 LR heads of one probe seed start from identical weights
        grp = inits[3 * s : 3 * s + 3]
        assert all(torch.equal(grp[0][0], w) and torch.equal(grp[0][1], b) for w, b in grp)
    assert not torch.equal(inits[0][0], inits[3][0])  # different probe seeds differ
    assert [r[0] for r in records[:3]] == list(protocol.PROBE_LRS)
    for s in range(3):
        grp = records[3 * s : 3 * s + 3]
        assert all(torch.equal(grp[0][1], g[1]) and grp[0][2] == g[2] for g in grp)
    firsts = [records[3 * s] for s in range(3)]
    assert len({r[2]["state"]["state"] for r in firsts}) == 3
    assert not torch.equal(firsts[0][1], firsts[1][1])


def test_test_read_once(monkeypatch):
    zs, ys, c = _splits()
    seen = []
    orig = lp.correct

    def spy(head, z, y):
        seen.append("test" if z is zs["test"] else "val" if z is zs["val"] else "other")
        return orig(head, z, y)

    monkeypatch.setattr(lp, "correct", spy)
    res = lp.run_protocol(zs, ys, c, KEY, use_test=True, threads=1)
    assert seen.count("test") == 3 and seen.count("val") == 9 and "other" not in seen
    assert res.test_correct is not None and len(res.test_correct) == 3
    assert res.n_test == len(ys["test"]) and res.n_val == len(ys["val"])
    assert set(res.val_correct) == set(protocol.PROBE_LRS)
    assert all(len(v) == 3 for v in res.val_correct.values())
    assert res.chosen_lr == lp.select_lr(res.val_correct)

    seen.clear()
    res0 = lp.run_protocol(zs, ys, c, KEY, use_test=False, threads=1)
    assert "test" not in seen
    assert res0.test_correct is None and res0.n_test is None
    assert res0.val_correct == res.val_correct


def test_cpu_deterministic_and_thread_count_restored():
    zs, ys, c = _splits()
    before = torch.get_num_threads()
    r1 = lp.run_protocol(zs, ys, c, KEY, use_test=True, threads=1)
    assert torch.get_num_threads() == before
    r2 = lp.run_protocol(zs, ys, c, KEY, use_test=True, threads=1)
    assert r1 == r2
    assert torch.get_num_threads() == before


def test_rejects_wrong_dtype_and_unit_tail_batch():
    z, y = _random_task(64, 4, 3, seed=6)
    with pytest.raises(TypeError, match="float32"):
        lp.fit(z.astype(np.float64), y, 3, 1e-3, lp.probe_rngs(0, Arm.JEPA, 0, 0), epochs=1)
    z, y = _random_task(1025, 4, 3, seed=7)  # last batch has 1 row: BN train cannot take it
    with pytest.raises(ValueError, match="one row"):
        lp.fit(z, y, 3, 1e-3, lp.probe_rngs(0, Arm.JEPA, 0, 0), epochs=1)
