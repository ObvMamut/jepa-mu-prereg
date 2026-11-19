"""Task 11: the +BN linear probe protocol (prereg §10.2; digest 04 §1.2, G10-G12). CPU only."""

import hashlib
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
    calls = []  # one entry per fit_heads call: (lrs, [stream state per rngs() call])
    orig = lp.fit_heads

    def spy(make_head, x, y, n_classes, lrs, rngs, **kw):
        states = []

        def recording():
            r = rngs()
            states.append((r[0].get_state().clone(), dict(r[1].bit_generator.state)))
            return r

        calls.append((list(lrs), states))
        return orig(make_head, x, y, n_classes, lrs, recording, **kw)

    inits = []
    orig_init = lp._init_linear

    def init_spy(lin, gen):
        orig_init(lin, gen)
        inits.append((lin.weight.detach().clone(), lin.bias.detach().clone()))

    monkeypatch.setattr(lp, "fit_heads", spy)
    monkeypatch.setattr(lp, "_init_linear", init_spy)
    lp.run_protocol(zs, ys, c, KEY, use_test=False, threads=1)
    assert len(calls) == 3 and len(inits) == 9  # one lockstep call per probe seed
    for s in range(3):  # the 3 LR heads of one probe seed start from identical weights
        grp = inits[3 * s : 3 * s + 3]
        assert all(torch.equal(grp[0][0], w) and torch.equal(grp[0][1], b) for w, b in grp)
    assert not torch.equal(inits[0][0], inits[3][0])  # different probe seeds differ
    for lrs, states in calls:
        assert lrs == list(protocol.PROBE_LRS)  # LR order in every call
        assert len(states) == 3  # a fresh stream per LR ...
        assert all(  # ... and the 3 streams are identical (G10)
            torch.equal(states[0][0], g) and states[0][1] == n for g, n in states
        )
    firsts = [states[0] for _, states in calls]
    assert len({f[1]["state"]["state"] for f in firsts}) == 3  # probe seeds differ
    assert not torch.equal(firsts[0][0], firsts[1][0])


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


# ---------------------------------------------------------------------------------------------
# Phase 3, Task 3: head-generic lockstep fits, probe_seeds and device. The two goldens below were
# computed on the PRE-refactor module (before `fit_heads` existed), so they pin that the refactor
# changed no bit of `fit` or of the default `run_protocol`.
# ---------------------------------------------------------------------------------------------

LRS = protocol.PROBE_LRS


def _state_sha(module: nn.Module) -> str:
    """sha256 over the raw bytes of every state_dict tensor, in sorted-key (canonical) order."""
    sd = module.state_dict()
    h = hashlib.sha256()
    for name in sorted(sd):
        h.update(sd[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _golden_task():
    """n=3241 (4 batches/epoch, a 169-row tail), d=192, C=2; ``default_rng(0)`` float32."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=(3241, 192)).astype(np.float32)
    y = rng.integers(0, 2, size=3241).astype(np.int64)
    return z, y


def _protocol_fixture():
    """A small 3-class task hard enough that the three LRs and three probe seeds disagree."""
    rng = np.random.default_rng(11)
    d, c = 12, 3
    centers = rng.normal(0.0, 0.5, size=(c, d))
    z, y = {}, {}
    for name, n in (("train", 400), ("val", 300), ("test", 250)):
        lab = rng.integers(0, c, size=n)
        z[name] = (centers[lab] + rng.normal(size=(n, d))).astype(np.float32)
        y[name] = lab.astype(np.int64)
    return z, y, c


GOLDEN_FIT_SHA = {  # by thread count: the CPU matmul reduction order depends on it (not on the fit)
    1: "bf186faadaf5850a1d623fbb024bc31c2fd78b168a56c52cf5210ed5db60bec0",
    4: "383d6c907a953dd2da2936b211434120af60632ae3911b43b68631b3961fe5bc",
}  # fmt: skip
GOLDEN_PROTOCOL = {  # run_protocol(_protocol_fixture(), KEY, use_test=True, threads=1), pre-refactor
    "chosen_lr": 0.003,
    "val": {"0.0003": [133, 98, 89], "0.001": [157, 131, 105], "0.003": [201, 187, 170]},
    "n_val": 300,
    "test": [167, 164, 132],
    "n_test": 250,
}


def test_fit_golden_bitwise():
    """``fit`` on fixed synthetic data is byte-identical to the pre-refactor code (A T13).

    GOLDEN_FIT_SHA was produced on the code before ``fit_heads`` existed (commit 79adaa8's
    ``linear_probe.py``). To reproduce, check that module out and run, from the repo root::

        CUDA_VISIBLE_DEVICES= uv run --frozen --offline --no-sync python -I -c "
        import sys; sys.path.insert(0, 'tests/eval')
        import test_eval_linear_probe as t
        z, y = t._golden_task()
        for th in (1, 4):
            with t.lp._threads(th):
                head = t.lp.fit(z, y, 2, 1e-3, t.lp.probe_rngs(0, t.Arm.JEPA, 0, 0))
            print(th, t._state_sha(head))"

    (the test module only needs ``lp.fit``, ``_threads`` and ``probe_rngs``, which exist in the old
    module; state_dict = bn.running_mean, bn.running_var, bn.num_batches_tracked, linear.weight,
    linear.bias; sorted keys; raw tensor bytes).

    The goldens are tied to this machine's CPU/BLAS kernels (and the pinned torch build): a
    different CPU or BLAS may reduce in another order and change the bits. If they ever fail on a
    new machine, regenerate them from the old module as above before suspecting the code.

    ``fit`` must also leave the streams exactly where the pre-refactor code did: the numpy stream
    advanced by one permutation per epoch and nothing else, and torch's *global* RNG advanced only
    by the ``nn.Linear`` constructor's own reset (which the old code also did; the head is a
    plain ``LinearProbe``), never by a fit step.
    """
    z, y = _golden_task()
    for threads, sha in GOLDEN_FIT_SHA.items():  # 4 = CPU_PROBE_THREADS, the grid's pin
        rngs = lp.probe_rngs(0, Arm.JEPA, 0, 0)
        torch.manual_seed(1234)
        lp.LinearProbe(192, 2)
        after_ctor = torch.get_rng_state()
        torch.manual_seed(1234)
        with lp._threads(threads):
            head = lp.fit(z, y, 2, 1e-3, rngs)
        assert _state_sha(head) == sha
        assert torch.equal(torch.get_rng_state(), after_ctor)
        ref = lp.probe_rngs(0, Arm.JEPA, 0, 0)[1]
        for _ in range(protocol.PROBE_EPOCHS):
            ref.permutation(len(y))
        assert rngs[1].bit_generator.state == ref.bit_generator.state


def test_total_steps():
    for n, expect in ((3241, 400), (84843, 8300), (900, 100), (1075, 200), (45000, 4400)):
        assert lp.total_steps(n, 100, 1024) == expect


def _protocol_summary(res: lp.ProbeResult) -> dict:
    return {
        "chosen_lr": res.chosen_lr,
        "val": {repr(k): list(v) for k, v in res.val_correct.items()},
        "n_val": res.n_val,
        "test": list(res.test_correct) if res.test_correct is not None else None,
        "n_test": res.n_test,
    }


def test_run_protocol_default_unchanged():
    """The default 9-fit ``run_protocol`` equals the pre-refactor result (pinned like the golden)."""
    z, y, c = _protocol_fixture()
    res = lp.run_protocol(z, y, c, KEY, use_test=True, threads=1)
    assert _protocol_summary(res) == GOLDEN_PROTOCOL
    assert lp.run_protocol(z, y, c, KEY, use_test=False, threads=1).val_correct == res.val_correct


def test_lockstep_equals_sequential():
    """``fit_heads`` over the 3 LRs equals 3 separate ``fit`` calls, bitwise (G10, A G-A6)."""
    z, y = _golden_task()
    z, y = z[:1500, :16], y[:1500]

    def mk():
        return lp.probe_rngs(5, Arm.SUP, 1, 2)

    heads = lp.fit_heads(lp.linear_head, z, y, 2, LRS, mk, epochs=7)
    assert list(heads) == list(LRS)
    for lr in LRS:
        ref = lp.fit(z, y, 2, lr, mk(), epochs=7)
        assert _state_sha(heads[lr]) == _state_sha(ref)
        assert heads[lr].training  # still in train mode, like fit
    assert len({_state_sha(h) for h in heads.values()}) == 3  # the LR is the only difference


def test_fit_heads_rejects_unequal_rngs():
    z, y = _random_task(200, 4, 3, seed=8)
    seeds = iter(range(2))
    with pytest.raises(ValueError, match="identical"):
        lp.fit_heads(
            lp.linear_head,
            z,
            y,
            3,
            LRS[:2],
            lambda: lp.probe_rngs(0, Arm.JEPA, 0, next(seeds)),
            epochs=1,
        )


def test_fit_heads_rejects_duplicate_lrs():
    z, y = _random_task(64, 4, 3, seed=10)
    with pytest.raises(ValueError, match="duplicate"):
        lp.fit_heads(
            lp.linear_head, z, y, 3, (1e-3, 3e-3, 1e-3), lambda: lp.probe_rngs(0, Arm.JEPA, 0, 0)
        )


def test_unit_tail_batch_refused_for_every_head():
    """One n-eligibility rule across heads: a head without BatchNorm is refused too."""
    z, y = _random_task(1025, 4, 3, seed=12)  # n % 1024 == 1

    def no_bn(d, c, gen):
        return nn.Linear(d, c)

    with pytest.raises(ValueError, match="one row"):
        lp.fit_heads(no_bn, z, y, 3, (1e-3,), lambda: lp.probe_rngs(0, Arm.JEPA, 0, 0), epochs=1)


def test_fit_heads_token_input_and_device():
    """(n, T, d) inputs reach the head as (b, T, d); batches move to ``device`` (CPU here)."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(150, 5, 6)).astype(np.float32)
    y = rng.integers(0, 3, size=150).astype(np.int64)
    shapes = []

    class MeanPool(nn.Module):
        def __init__(self, d, c):
            super().__init__()
            self.fc = nn.Linear(d, c)

        def forward(self, t):
            shapes.append(tuple(t.shape))
            return self.fc(t.mean(dim=1))

    def make(d, c, gen):
        head = MeanPool(d, c)
        nn.init.normal_(head.fc.weight, generator=gen)
        return head

    heads = lp.fit_heads(
        make, x, y, 3, (1e-3,), lambda: lp.probe_rngs(0, Arm.JEPA, 0, 0),
        device=torch.device("cpu"), epochs=2, batch=64,
    )  # fmt: skip
    assert set(shapes) == {(64, 5, 6), (22, 5, 6)}
    assert 0 <= lp.correct(heads[1e-3], x, y) <= 150  # `correct` takes 3-d arrays too


def test_as_tensors_ndim():
    z, y = _random_task(10, 4, 3, seed=9)
    lp._as_tensors(z, y)
    lp._as_tensors(z.reshape(10, 2, 2), y)
    with pytest.raises(ValueError):
        lp._as_tensors(z.reshape(10, 2, 1, 2), y)
    with pytest.raises(ValueError):
        lp._as_tensors(z[0], y)


def test_sweep_probe_seeds(monkeypatch):
    """``probe_seeds=(0,)``: 1-tuples, one lockstep call, no test read, and ``z`` needs no "test"
    key (A T14)."""
    z, y, c = _protocol_fixture()
    full = lp.run_protocol(z, y, c, KEY, use_test=False, threads=1)
    zs = {k: v for k, v in z.items() if k != "test"}
    ys = {k: v for k, v in y.items() if k != "test"}
    calls = []
    orig = lp.fit_heads

    def spy(*a, **k):
        calls.append(list(a[4]))  # lrs
        return orig(*a, **k)

    monkeypatch.setattr(lp, "fit_heads", spy)
    res = lp.run_protocol(zs, ys, c, KEY, use_test=False, probe_seeds=(0,), threads=1)
    assert calls == [list(LRS)]
    assert res.test_correct is None and res.n_test is None
    assert all(len(v) == 1 for v in res.val_correct.values())
    # probe seed 0 of the sweep is exactly probe seed 0 of the full protocol (shared streams)
    assert {lr: v[0] for lr, v in res.val_correct.items()} == {
        lr: v[0] for lr, v in full.val_correct.items()
    }
    assert res.chosen_lr == lp.select_lr(res.val_correct)
    with pytest.raises(KeyError):
        lp.run_protocol(zs, ys, c, KEY, use_test=True, threads=1)


def test_run_protocol_generic_head_matches_linear_default():
    """``make_head`` is honoured (one head per LR per probe seed); a factory equal to the default
    gives the default result, and ``test_correct`` follows ``probe_seeds``."""
    z, y, c = _protocol_fixture()
    ref = lp.run_protocol(z, y, c, KEY, use_test=True, threads=1)
    made = []

    def same_as_linear(d, n_classes, gen):
        made.append((d, n_classes))
        return lp.linear_head(d, n_classes, gen)

    got = lp.run_protocol(z, y, c, KEY, use_test=True, make_head=same_as_linear, threads=1)
    assert got == ref
    assert made == [(12, 3)] * 9
    two = lp.run_protocol(z, y, c, KEY, use_test=True, probe_seeds=(1, 2), threads=1)
    assert two.test_correct is not None and len(two.test_correct) == 2
    assert two.val_correct == {lr: v[1:] for lr, v in ref.val_correct.items()}


def test_on_epoch_changes_no_bit():
    """Task 27 (R-T27a): ``on_epoch`` runs once per epoch of every lockstep LR group, and the fit
    is the golden one bit for bit, at 1 and at 4 threads, with the same streams left behind."""
    z, y = _golden_task()
    for threads, sha in GOLDEN_FIT_SHA.items():
        rngs = lp.probe_rngs(0, Arm.JEPA, 0, 0)
        calls = []
        torch.manual_seed(1234)
        lp.LinearProbe(192, 2)
        after_ctor = torch.get_rng_state()
        torch.manual_seed(1234)
        with lp._threads(threads):
            heads = lp.fit_heads(
                lp.linear_head,
                z,
                y,
                2,
                (1e-3,),
                lambda r=rngs: r,
                on_epoch=lambda c=calls: c.append(1),
            )
        assert _state_sha(heads[1e-3]) == sha
        assert len(calls) == protocol.PROBE_EPOCHS
        assert torch.equal(torch.get_rng_state(), after_ctor)
        ref = lp.probe_rngs(0, Arm.JEPA, 0, 0)[1]
        for _ in range(protocol.PROBE_EPOCHS):
            ref.permutation(len(y))
        assert rngs[1].bit_generator.state == ref.bit_generator.state
    zs, ys, c = _protocol_fixture()
    calls = []
    res = lp.run_protocol(
        zs, ys, c, KEY, use_test=True, threads=1, on_epoch=lambda: calls.append(1)
    )
    assert _protocol_summary(res) == GOLDEN_PROTOCOL
    assert len(calls) == protocol.PROBE_EPOCHS * len(protocol.PROBE_SEEDS)
