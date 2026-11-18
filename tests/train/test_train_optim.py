"""Task 3: AdamW groups by module type, warmup-cosine schedule, EMA teacher (02 §1.0, §1.2, §1.3).

CPU only. Models are the real Phase-1 encoders / predictors, built from the frozen recipes.
"""

import copy
import functools
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from torch import nn

from jepa_mu.data.tokenizers import TOKENIZER_SPECS, spec_for
from jepa_mu.models.ema import EMATeacher, ema_momentum
from jepa_mu.models.encoders import TokenwiseLinear, build_encoder
from jepa_mu.models.predictors import build_predictor
from jepa_mu.models.recipes import load_recipe
from jepa_mu.train.optim import (
    build_adamw,
    lr_at,
    param_groups,
    set_lr,
    total_steps,
    warmup_epochs,
    warmup_steps,
)

REPO = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Cfg:
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.05


@functools.cache
def _spec(slug: str):
    if slug == "adult":
        return spec_for("adult", json.loads((REPO / "data/manifests/adult.json").read_text()))
    return TOKENIZER_SPECS[slug]


def _build(backbone: str, slug: str):
    recipe = load_recipe(backbone, root=REPO / "configs" / "backbones")
    spec = _spec(slug)
    return build_encoder(recipe, spec), build_predictor(recipe, spec.n_tokens)


GRID = [(b, s) for b in ("b1", "b2", "b3") for s in ("forda", "cifar100", "adult")]


def test_total_steps():
    assert total_steps(12, 300) == 3600


def test_warmup_steps():
    for (spe, ep), want in {
        (12, 300): 180,
        (331, 80): 1324,
        (175, 200): 1750,
        (175, 75): 656,
        (137, 57): 411,
    }.items():
        assert warmup_steps(spe, ep) == want, (spe, ep)


def test_warmup_steps_min_epochs_floor_and_exact_half():
    # 3*spe floor binds when 5% of S is smaller: (137, 70) -> max(411, 479.5 -> 480) = 480.
    assert warmup_steps(137, 70) == 480
    assert warmup_steps(10, 10) == 30  # 5 < 3*10
    # exact tie 0.05 * S = x.5 rounds up, never to even: S = 790 -> 39.5 -> 40 (floor 3 does not bind)
    assert warmup_steps(1, 790) == 40
    assert warmup_steps(1, 770) == 39  # 38.5 -> 39 (banker's rounding would give 38)


def test_warmup_epochs():
    assert warmup_epochs(12, 300) == 15
    assert warmup_epochs(175, 75) == 4  # 656 / 175 = 3.75
    assert warmup_epochs(137, 70) == 4  # W = 480


def test_lr_at():
    base, spe, ep = 1e-3, 12, 300
    assert lr_at(0, base, spe, ep) == 1e-3 / 180
    assert lr_at(179, base, spe, ep) == 1e-3
    assert lr_at(180, base, spe, ep) == 1e-3
    last = lr_at(3599, base, spe, ep)
    assert 1e-5 < last < 1e-5 + 1e-9
    assert lr_at(3600, base, spe, ep) == lr_at(3700, base, spe, ep) == pytest.approx(1e-5)
    tail = [lr_at(k, base, spe, ep) for k in range(180, 3700)]
    assert all(a >= b for a, b in itertools.pairwise(tail))
    # midpoint of the cosine is the arithmetic mean of base and eta_min
    mid = lr_at(180 + (3600 - 180) // 2, base, spe, ep)
    assert mid == pytest.approx((base + 1e-5) / 2, rel=1e-9)


@pytest.mark.parametrize("base", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 7e-4])
def test_eta_min_is_bitwise_base_over_100(base):
    # prereg §10.7 states eta_min = base / 100; base * 0.01 differs by 1 ulp at base 1e-4.
    assert lr_at(10**6, base, 12, 300) == base / 100


def test_shape_horizon_warmup_longer_than_schedule():
    # 1-epoch shape pass: W = 3*spe > S = spe. Every step it runs (k < S) is in warmup;
    # past S the LR is eta_min.
    spe = 26
    w, s = warmup_steps(spe, 1), spe
    assert w == 3 * spe > s
    assert [lr_at(k, 1e-3, spe, 1) for k in range(s)] == [1e-3 * (k + 1) / w for k in range(s)]
    assert lr_at(s, 1e-3, spe, 1) == 1e-3 / 100


def test_lr_at_warmup_is_linear_from_first_step():
    base = 3e-4
    w = warmup_steps(175, 75)
    got = [lr_at(k, base, 175, 75) for k in range(w)]
    assert got[0] == pytest.approx(base / w)
    assert all(math.isclose(g, base * (k + 1) / w) for k, g in enumerate(got))


def _check_partition(modules):
    decay, no_decay = param_groups(*modules)
    ids_d, ids_n = {id(p) for p in decay}, {id(p) for p in no_decay}
    assert len(ids_d) == len(decay) and len(ids_n) == len(no_decay)
    assert not ids_d & ids_n
    everything = {id(p) for m in modules for p in m.parameters()}
    assert ids_d | ids_n == everything
    return decay, no_decay


@pytest.mark.parametrize(("backbone", "slug"), GRID)
def test_param_groups_by_type(backbone, slug):
    enc, pred = _build(backbone, slug)
    decay, no_decay = _check_partition((enc, pred))
    assert decay and no_decay
    ids_d = {id(p) for p in decay}
    names = {}
    for pre, m in (("enc", enc), ("pred", pred)):
        for n, p in m.named_parameters():
            names[f"{pre}.{n}"] = id(p)

    for pre, root in (("enc", enc), ("pred", pred)):
        for mname, m in root.named_modules():
            for pname, p in m.named_parameters(recurse=False):
                full = f"{pre}.{mname}.{pname}"
                want = isinstance(m, nn.Linear | nn.Conv1d | nn.Conv2d) and pname == "weight"
                assert (id(p) in ids_d) == want, full
                if isinstance(m, TokenwiseLinear | nn.LayerNorm | nn.GroupNorm):
                    assert id(p) not in ids_d, full
                if pname in ("pos", "channel", "mask_vector", "mask_query", "bias"):
                    assert id(p) not in ids_d, full
    # named examples from the brief
    assert names["enc.embed.pos"] not in ids_d
    assert names["pred.pos"] not in ids_d
    assert names["pred.mask_query"] not in ids_d
    assert names["pred.in_proj.weight"] in ids_d
    assert names["pred.out_proj.weight"] in ids_d
    if slug == "adult":  # TokenwiseLinear: weight AND bias are no-decay
        assert names["enc.embed.proj.weight"] not in ids_d
        assert names["enc.embed.proj.bias"] not in ids_d
    else:
        assert names["enc.embed.proj.weight"] in ids_d
    if backbone == "b2":
        convs = [n for n in names if n.startswith("enc.trunk") and "conv" in n]
        convs = [n for n in convs if n.endswith(".weight")]
        assert convs and all(names[n] in ids_d for n in convs)
    if slug == "forda" and backbone == "b1":
        assert "enc.embed.mask_vector" not in names  # B1 has no mask vector
    if backbone != "b1":
        assert names["enc.embed.mask_vector"] not in ids_d


def test_param_groups_rejects_duplicate_parameter():
    a = nn.Linear(2, 2)
    # passing the same parameters through two roots must fail loudly, not double-register them
    with pytest.raises(AssertionError):
        param_groups(a, nn.Sequential(a))


def test_param_groups_ndim_is_irrelevant():
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Parameter(torch.zeros(4, 4))  # 2-D, but not a Linear weight
            self.emb = nn.Embedding(3, 4)
            self.lin = nn.Linear(4, 4)

    m = M()
    decay, no_decay = param_groups(m)
    assert [id(p) for p in decay] == [id(m.lin.weight)]
    assert {id(m.table), id(m.emb.weight), id(m.lin.bias)} == {id(p) for p in no_decay}


def test_adamw_hparams():
    enc, pred = _build("b1", "forda")
    opt = build_adamw([enc, pred], 1e-3, Cfg())
    assert isinstance(opt, torch.optim.AdamW)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.05, 0.0]
    for g in opt.param_groups:
        assert g["betas"] == (0.9, 0.999)
        assert g["eps"] == 1e-8
        assert g["lr"] == 1e-3
    n = sum(len(g["params"]) for g in opt.param_groups)
    assert n == len(list(enc.parameters())) + len(list(pred.parameters()))


def test_set_lr_sets_every_group():
    enc, pred = _build("b1", "forda")
    opt = build_adamw([enc, pred], 1e-3, Cfg())
    set_lr(opt, 5e-5)
    assert [g["lr"] for g in opt.param_groups] == [5e-5, 5e-5]


def test_ema_momentum():
    assert ema_momentum(0, 1000, 0.996, 1.0) == 0.996
    assert ema_momentum(500, 1000, 0.996, 1.0) == pytest.approx(0.998)
    assert ema_momentum(999, 1000, 0.996, 1.0) < 1.0


@pytest.mark.parametrize(("backbone", "slug"), GRID)
def test_ema_init_exact(backbone, slug):
    enc, pred = _build(backbone, slug)
    teacher = EMATeacher(enc)
    online = dict(enc.named_parameters())
    tp = dict(teacher.encoder.named_parameters())
    assert tp.keys() == online.keys()
    for n, p in tp.items():
        assert p.dtype == torch.float32 and not p.requires_grad
        assert torch.equal(p, online[n])
        assert p.data_ptr() != online[n].data_ptr()
    assert not teacher.training and not teacher.encoder.training
    assert not teacher.train().training and not teacher.encoder.training
    for (n, b), (n2, b2) in zip(teacher.encoder.named_buffers(), enc.named_buffers(), strict=True):
        assert n == n2 and torch.equal(b, b2)
    # the online encoder is untouched (still trainable)
    assert all(p.requires_grad for p in enc.parameters())
    opt = build_adamw([enc, pred], 1e-3, Cfg())
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not in_opt & {id(p) for p in teacher.parameters()}


def test_ema_init_casts_to_float32():
    enc, _ = _build("b1", "forda")
    enc = enc.to(torch.float64)
    teacher = EMATeacher(enc)
    assert all(p.dtype == torch.float32 for p in teacher.parameters())
    assert all(p.dtype == torch.float64 for p in enc.parameters())  # online not mutated


@pytest.mark.parametrize(("backbone", "slug"), [("b1", "forda"), ("b2", "forda"), ("b3", "adult")])
def test_ema_update_formula(backbone, slug):
    enc, _ = _build(backbone, slug)
    teacher = EMATeacher(enc)
    old = {n: p.detach().clone() for n, p in teacher.encoder.named_parameters()}
    with torch.no_grad():  # move online away from the teacher
        for p in enc.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    new = {n: p.detach().clone() for n, p in enc.named_parameters()}
    teacher.update(enc, 0.9)
    for n, p in teacher.encoder.named_parameters():
        want = 0.9 * old[n] + 0.1 * new[n]
        torch.testing.assert_close(p, want, rtol=1e-6, atol=1e-7)
        assert not p.requires_grad
    # online params are not modified by the update
    for n, p in enc.named_parameters():
        assert torch.equal(p, new[n])


def test_ema_update_copies_buffers():
    enc, _ = _build("b2", "adult")
    teacher = EMATeacher(enc)
    with torch.no_grad():
        for b in enc.buffers():
            b.add_(1.0)
    teacher.update(enc, 0.9)
    for b, tb in zip(enc.buffers(), teacher.encoder.buffers(), strict=True):
        assert torch.equal(b, tb)


def test_ema_update_m_one_keeps_teacher_and_m_zero_copies():
    enc, _ = _build("b1", "forda")
    teacher = EMATeacher(enc)
    old = copy.deepcopy(teacher.state_dict())
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(1.0)
    teacher.update(enc, 1.0)
    assert all(torch.equal(v, teacher.state_dict()[k]) for k, v in old.items())
    teacher.update(enc, 0.0)
    for tp, p in zip(teacher.encoder.parameters(), enc.parameters(), strict=True):
        assert torch.equal(tp, p)


def test_ema_update_rejects_mismatched_online():
    enc, _ = _build("b1", "forda")
    teacher = EMATeacher(enc)
    other, _ = _build("b3", "forda")
    with pytest.raises(ValueError):
        teacher.update(other, 0.9)


def test_ema_forward_is_unmasked_and_matches_online():
    enc, _ = _build("b1", "forda")
    teacher = EMATeacher(enc)
    spec = _spec("forda")
    x = torch.randn(2, spec.n_tokens, max(spec.width))
    out = teacher(x)
    assert out.shape == (2, spec.n_tokens, 192)
    assert not out.requires_grad
    with torch.no_grad():
        assert torch.equal(out, enc(x, visible_idx=None))


def test_ema_no_grad_reaches_teacher():
    enc, _ = _build("b1", "forda")
    teacher = EMATeacher(enc)
    spec = _spec("forda")
    x = torch.randn(2, spec.n_tokens, max(spec.width))
    loss = teacher(x).pow(2).mean() + enc(x).pow(2).mean()
    loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None for p in enc.parameters())
