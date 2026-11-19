"""The attentive probe (RD-A7, G-A6): pinned internals, the folded forward, and the protocol seam."""

import math

import numpy as np
import pytest
import torch
from torch import nn

from jepa_mu.eval import attentive, protocol
from jepa_mu.eval import linear_probe as lp
from jepa_mu.utils.seeding import Arm

KEY = (1009, Arm.JEPA, 0)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


@pytest.mark.parametrize(
    ("d", "c", "att", "lin"),
    [
        (192, 2, 150_914, 386),
        (128, 35, 84_771, 4_515),
        (256, 35, 300_579, 8_995),
        (256, 100, 367_204, 25_700),
        (192, 10, 157_066, 1_930),
    ],
)
def test_attentive_param_counts(d, c, att, lin):
    """A T9: every parameter counts, b_k included (its gradient is zero)."""
    head = attentive.attentive_head(d, c, _gen())
    assert head.n_params == att
    assert sum(p.numel() for p in head.parameters()) == att
    assert sum(p.numel() for p in lp.linear_head(d, c, _gen()).parameters()) == lin


class _Reference(nn.Module):
    """The full recipe, via ``nn.MultiheadAttention.forward``, sharing the probe's parameters."""

    def __init__(self, probe: attentive.AttentiveProbe):
        super().__init__()
        self.p = probe

    def forward(self, tokens):
        p = self.p
        x = p.ln(tokens)
        q = p.queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        out, _ = p.mha(q, x, x, need_weights=False)
        return p.head(p.bn(out.flatten(1)))


def _random_probe(d: int, c: int) -> attentive.AttentiveProbe:
    probe = attentive.attentive_head(d, c, _gen(3))
    g = _gen(4)
    with torch.no_grad():
        for p in probe.parameters():
            if p.ndim == 1:  # every bias and the LN affine: no zeros left to hide behind
                p.add_(torch.randn(p.shape, generator=g) * 0.3)
    return probe


def test_folded_matches_reference():
    """Float32 smoke test only (A T10 shape: d=64, H=4, Q=4, T=31, B=5, random biases); the proof
    of equivalence is ``test_folded_matches_reference_f64``, where rounding cannot hide a bug."""
    d, c, t, b = 64, 7, 31, 5
    probe = _random_probe(d, c)
    ref = _Reference(probe)
    x = torch.randn(b, t, d, generator=_gen(5), dtype=torch.float32)
    probe.train()
    out_f = probe(x)
    out_r = ref(x)
    assert out_f.shape == (b, c)
    assert (out_f - out_r).abs().max() < 1e-4
    w = 0.1 * torch.randn(b, c, generator=_gen(6))
    names = [n for n, _ in probe.named_parameters()]
    gf = torch.autograd.grad((out_f * w).sum(), list(probe.parameters()), allow_unused=True)
    gr = torch.autograd.grad((out_r * w).sum(), list(probe.parameters()), allow_unused=True)
    for n, a, r in zip(names, gf, gr, strict=True):
        a = torch.zeros_like(r) if a is None else a
        r = torch.zeros_like(a) if r is None else r
        if n == "mha.in_proj_bias":
            # b_k is the middle third: constant over t, so it cancels in the softmax
            k = slice(d, 2 * d)
            assert a[k].abs().max() <= 1e-6 and r[k].abs().max() <= 1e-6
        assert (a - r).abs().max() < 1e-4, n


def test_folded_matches_reference_f64():
    """The proof (A T10, controller-approved float64 form): every parameter randomised (1-D at
    N(0, 0.3^2), matrices and queries at N(0, 1/fan_in)), no cotangent scaling, forward and every
    gradient within 1e-10 of ``nn.MultiheadAttention.forward``; the reference's b_k gradient is
    zero (it cancels in the softmax) to 1e-12 and the folded form never uses it."""
    d, c, t, b = 64, 7, 31, 5
    probe = attentive.attentive_head(d, c, _gen(3)).double()
    g = _gen(4)
    with torch.no_grad():
        for p in probe.parameters():
            std = 0.3 if p.ndim == 1 else 1.0 / math.sqrt(p.shape[-1])
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * std)
    ref = _Reference(probe)
    x = torch.randn(b, t, d, generator=_gen(5), dtype=torch.float64)
    w = torch.randn(b, c, generator=_gen(6), dtype=torch.float64)
    probe.train()
    out_f, out_r = probe(x), ref(x)
    assert out_f.dtype == torch.float64 and (out_f - out_r).abs().max() < 1e-10
    params = dict(probe.named_parameters())
    names = list(params)
    gf = torch.autograd.grad((out_f * w).sum(), list(params.values()), allow_unused=True)
    gr = torch.autograd.grad((out_r * w).sum(), list(params.values()), allow_unused=True)
    for n, a, r in zip(names, gf, gr, strict=True):
        assert r is not None, n
        a = torch.zeros_like(r) if a is None else a
        if n == "mha.in_proj_bias":
            assert r[d : 2 * d].abs().max() <= 1e-12 and a[d : 2 * d].abs().max() <= 1e-12
        assert (a - r).abs().max() < 1e-10, n


def test_eval_mode_uses_running_stats_like_reference():
    # The only test that pins the value bias b_v: train-mode BN cancels its constant shift, so
    # both train-mode equivalence tests pass with b_v zeroed. Do not delete as redundant.
    d, c = 16, 3
    probe = _random_probe(d, c)
    x = torch.randn(9, 5, d, generator=_gen(7))
    probe.train()
    probe(x)  # one train pass fills the running stats
    probe.eval()
    assert (probe(x) - _Reference(probe)(x)).abs().max() < 1e-5


def _redraw(d: int, c: int, gen: torch.Generator, order=(0, 1, 2, 3)) -> dict[str, torch.Tensor]:
    """Re-draw the RD-A7 init by hand (in ``order``) into plain tensors."""
    out: dict[str, torch.Tensor] = {}
    probe = attentive.AttentiveProbe(d, c)  # shapes only; the values below come from ``gen``

    def queries():
        t = torch.empty_like(probe.queries)
        nn.init.normal_(t, 0.0, protocol.ATT_QUERY_STD, generator=gen)
        out["queries"] = t

    def in_proj():
        t = torch.empty_like(probe.mha.in_proj_weight)
        nn.init.xavier_uniform_(t, generator=gen)
        out["mha.in_proj_weight"] = t

    def out_proj():
        t = torch.empty_like(probe.mha.out_proj.weight)
        nn.init.kaiming_uniform_(t, a=math.sqrt(5), generator=gen)
        out["mha.out_proj.weight"] = t

    def head():
        lin = nn.Linear(4 * d, c)
        lp._init_linear(lin, gen)
        out["head.weight"], out["head.bias"] = lin.weight.detach(), lin.bias.detach()

    steps = (queries, in_proj, out_proj, head)
    for i in order:
        steps[i]()
    return out


def test_rd_a7_init_order():
    """RD-A7: queries, in_proj (xavier), out_proj (kaiming, a=sqrt5), head (``_init_linear``), in
    that order from one generator; biases 0, LN 1/0. Swapping two draws changes the result."""
    d, c = 32, 5
    probe = attentive.attentive_head(d, c, _gen(11))
    drawn = _redraw(d, c, _gen(11))
    params = dict(probe.named_parameters())
    for name, ref in drawn.items():
        assert torch.equal(params[name], ref), name
    for name in ("mha.in_proj_bias", "mha.out_proj.bias", "ln.bias"):
        assert not params[name].any(), name
    assert (params["ln.weight"] == 1).all()
    assert not any(n.startswith("bn") for n in params)  # affine=False
    assert probe.bn.momentum == protocol.BN_MOMENTUM and not probe.bn.affine
    assert probe.ln.eps == protocol.ATT_LN_EPS and probe.ln.elementwise_affine
    assert probe.queries.shape == (protocol.ATT_QUERIES, d)
    assert probe.mha.num_heads == protocol.ATT_HEADS and probe.mha.batch_first
    # a different draw order gives different values
    swapped = _redraw(d, c, _gen(11), order=(1, 0, 2, 3))
    assert not torch.equal(swapped["queries"], drawn["queries"])
    assert not torch.equal(swapped["mha.in_proj_weight"], drawn["mha.in_proj_weight"])
    # and the same generator seed reproduces it bitwise
    again = attentive.attentive_head(d, c, _gen(11))
    for (n, a), (_, b) in zip(probe.named_parameters(), again.named_parameters(), strict=True):
        assert torch.equal(a, b), n


def test_head_forward_is_deterministic_and_avoids_global_rng():
    """The head contract (``fit_heads`` docstring): no global-RNG draws in forward."""
    probe = attentive.attentive_head(16, 3, _gen(1))
    x = torch.randn(6, 4, 16, generator=_gen(2))
    probe.train()
    torch.manual_seed(0)
    before = torch.get_rng_state()
    probe(x)
    assert torch.equal(before, torch.get_rng_state())


def test_d_must_split_into_heads():
    with pytest.raises(ValueError, match="divisible"):
        attentive.AttentiveProbe(10, 3)


def _token_splits(n_tr=64, n_va=40, n_te=40, t=3, d=8, c=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, c, size=n_tr + n_va + n_te).astype(np.int64)
    x = rng.normal(size=(len(y), t, d)).astype(np.float32)
    x[:, 0, :] += y[:, None].astype(np.float32)  # class signal in token 0
    s = {"train": slice(0, n_tr), "val": slice(n_tr, n_tr + n_va), "test": slice(n_tr + n_va, None)}
    return {k: x[v] for k, v in s.items()}, {k: y[v] for k, v in s.items()}, c


def test_attentive_through_run_protocol(monkeypatch):
    """The head plugs into ``run_protocol``: 3 LRs x 3 seeds by default, 3 fits for ``(0,)``."""
    z, y, c = _token_splits()
    made = []

    def spy(d, n_classes, gen):
        made.append((d, n_classes))
        return attentive.attentive_head(d, n_classes, gen)

    res = lp.run_protocol(z, y, c, KEY, use_test=True, make_head=spy, threads=1)
    assert len(made) == 9 and set(made) == {(8, 3)}
    assert set(res.val_correct) == set(protocol.PROBE_LRS)
    assert all(len(v) == 3 for v in res.val_correct.values())
    assert res.test_correct is not None and len(res.test_correct) == 3

    made.clear()
    one = lp.run_protocol(z, y, c, KEY, use_test=True, probe_seeds=(0,), make_head=spy, threads=1)
    assert len(made) == 3
    assert all(len(v) == 1 for v in one.val_correct.values())
    assert one.test_correct is not None and len(one.test_correct) == 1
    # probe seed 0 is the same stream in both calls, so the fits agree exactly
    assert {lr: v[0] for lr, v in one.val_correct.items()} == {
        lr: v[0] for lr, v in res.val_correct.items()
    }


def test_attentive_refuses_unit_tail_batch():
    """The ``n % batch == 1`` refusal applies to the attentive head too."""
    z, y, c = _token_splits(n_tr=1025)
    with pytest.raises(ValueError, match="last batch of one row"):
        lp.fit_heads(
            attentive.attentive_head,
            z["train"],
            y["train"],
            c,
            (1e-3,),
            lambda: lp.probe_rngs(*KEY, 0),
        )


def test_attentive_fit_independent_of_global_seed():
    """Head contract at fit level: the fitted weights do not depend on torch's global RNG."""
    z, y, c = _token_splits()

    def run(global_seed: int):
        torch.manual_seed(global_seed)
        heads = lp.fit_heads(
            attentive.attentive_head,
            z["train"],
            y["train"],
            c,
            (1e-3, 1e-2),
            lambda: lp.probe_rngs(*KEY, 0),
            epochs=3,
        )
        return {lr: h.state_dict() for lr, h in heads.items()}

    a, b = run(0), run(12345)
    assert a.keys() == b.keys()
    for lr in a:
        assert a[lr].keys() == b[lr].keys()
        for k in a[lr]:
            assert torch.equal(a[lr][k], b[lr][k]), (lr, k)
