"""Model tests: the frozen recipe values, exact parameter counts derived from 01's dims, forward
shapes, the context interface (01 §4.3), the D6 predictor init, CPU-only, and the param report.

Every expected count is written as the arithmetic of 01 §4.4-§4.6 rather than a bare number, so a
failing count names the term that moved. All of it runs on the CPU (global constraint: no GPU run
in Phase 1).
"""

import csv
import functools
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from jepa_mu.data.tokenizers import TAB_SLUGS, TOKENIZER_SPECS, TokenizerSpec, spec_for
from jepa_mu.models import param_report
from jepa_mu.models.encoders import build_encoder, n_params
from jepa_mu.models.predictors import (
    apply_pred_init_gain,
    build_predictor,
    predictor_linear_path,
)
from jepa_mu.models.recipes import RECIPE_NAMES, Recipe, load_recipe

ROOT = Path(__file__).resolve().parents[2] / "configs" / "backbones"
B = 2


@functools.cache
def _recipe(name: str) -> Recipe:
    return load_recipe(name, ROOT)


def _tab_manifest(n_numeric: int, cat_counts: dict[str, list[int]]) -> dict:
    """A manifest with a schema-v1 ``tabular`` object (tabular.py docstring); fixture values."""
    return {
        "tabular": {
            "schema_version": 1,
            "numeric_columns": [f"x{i}" for i in range(n_numeric)],
            "categorical_columns": list(cat_counts),
            "levels": {c: [f"l{k}" for k in range(len(v))] for c, v in cat_counts.items()},
            "train_level_counts": cat_counts,
        }
    }


# 3 numeric tokens (width 1), then a 2-level column (width 3: two slots + the pool slot) and a
# 20-level column (width 16: 15 slots + the pool slot), per 03 R6.
TAB = spec_for("adult", _tab_manifest(3, {"a": [5, 0, 2], "b": [1] * 20}))
GEOMETRIES: dict[str, TokenizerSpec] = {
    "forda": TOKENIZER_SPECS["forda"],  # ts, T = 31, width 16
    "elecdev": TOKENIZER_SPECS["elecdev"],  # ts, T = 12 (the smallest T)
    "pendigits": TOKENIZER_SPECS["pendigits"],  # ts, 2 channels × 8 steps, width 1
    "sc35": TOKENIZER_SPECS["sc35"],  # spec, 8×8 grid, width 16
    "cifar100": TOKENIZER_SPECS["cifar100"],  # img, 8×8 grid, width 48
    "tab": TAB,  # tab, T = 5, widths (1, 1, 1, 3, 16)
}


def _values(spec: TokenizerSpec, seed: int = 0) -> torch.Tensor:
    """(B, T, D_max) float32 tokens, zero beyond each token's width (as ``tokenize`` returns)."""
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(B, spec.n_tokens, max(spec.width), generator=g)
    valid = torch.arange(max(spec.width))[None, :] < torch.tensor(spec.width)[:, None]
    return v * valid


def _split(n_tokens: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Per sample, a sorted random half of the tokens as context and the rest as targets."""
    g = torch.Generator().manual_seed(seed)
    perms = [torch.randperm(n_tokens, generator=g) for _ in range(B)]
    half = n_tokens // 2
    vis = torch.stack([p[:half].sort().values for p in perms])
    tgt = torch.stack([p[half:].sort().values for p in perms])
    return vis, tgt


def _keep(vis: torch.Tensor, n_tokens: int) -> torch.Tensor:
    return torch.zeros(B, n_tokens, dtype=torch.bool).scatter_(1, vis, True)


# ------------------------------------------------------------------ the frozen recipe values


def test_recipe_values_match_spec():
    """configs/backbones/*.yaml == 01 §4.4-§4.6 dims, 07 D6 init, 02 §1.4 EMA."""
    dims = {
        "b1": {"d_fam": 192, "pred_dim": 96, "pred_depth": 6, "pred_heads": 3, "mlp_ratio": 4,
               "trunk": {"kind": "vit", "depth": 12, "heads": 3, "mlp_ratio": 4}},
        "b2": {"d_fam": 128, "pred_dim": 128, "pred_depth": 3, "pred_heads": 4, "mlp_ratio": 4,
               "trunk": {"kind": "conv", "stages": 4, "blocks_per_stage": 3, "groups": 8,
                         "kernel_2d": 3, "kernel_1d": 9, "dilation_ts": (1, 2, 4, 8),
                         "dilation_tab": (1, 1, 2, 2)}},
        "b3": {"d_fam": 256, "pred_dim": 256, "pred_depth": 2, "pred_heads": 8, "mlp_ratio": 4,
               "trunk": {"kind": "mixer", "depth": 8, "token_hidden": 128,
                         "channel_hidden": 1024}},
    }  # fmt: skip
    init = {
        "pred_proj": {"std": 0.02, "a": -2.0, "b": 2.0, "bias": 0.0},
        "tables": {"std": 0.02, "a": -2.0, "b": 2.0},
        "modules": "torch_default",
    }
    ema = {"m0": 0.996, "m_end": 1.0, "schedule": "linear", "steps": "epoch_cap"}
    for name, want in dims.items():
        r = _recipe(name)
        assert r.name == name
        assert {k: (dict(r.trunk) if k == "trunk" else getattr(r, k)) for k in want} == want
        assert {k: (dict(v) if k != "modules" else v) for k, v in r.init.items()} == init
        assert dict(r.ema) == ema


def test_recipe_is_read_only():
    r = _recipe("b2")
    with pytest.raises(TypeError):
        r.trunk["depth"] = 5  # type: ignore[index]
    assert isinstance(r.trunk["dilation_ts"], tuple)


def test_recipes_module_is_torch_free():
    """The frozen μ core imports recipes.py, and the μ core never imports torch (01 §6.6)."""
    code = (
        "import sys; from pathlib import Path; import jepa_mu.models.recipes as r; "
        f"r.load_recipe('b1', Path({str(ROOT)!r})); "
        "assert 'torch' not in sys.modules, 'torch was imported'"
    )
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda b: b.update(extra=1), "keys"),
        (lambda b: b.pop("ema"), "keys"),
        (lambda b: b.update(name="b2"), "name"),
        (lambda b: b.update(pred_heads=5), "divisible"),
        (lambda b: b["trunk"].update(depth=0), "positive int"),
        (lambda b: b["trunk"].update(heads=True), "positive int"),
        (lambda b: b["init"].update(modules="xavier"), "torch_default"),
        (lambda b: b["ema"].update(m0=float("nan")), "finite"),
        (lambda b: b["ema"].update(schedule="cosine"), "'linear'"),
        (lambda b: b["ema"].update(steps="realized"), "'epoch_cap'"),
        (lambda b: b["ema"].update(m0=1.5), "m0 <= m_end <= 1"),
        (lambda b: b["ema"].update(m_end=0.2), "m0 <= m_end <= 1"),
        (lambda b: b["ema"].update(m0=0.0), "m0 <= m_end <= 1"),
        (lambda b: b["ema"].update(m_end=1.5), "m0 <= m_end <= 1"),
    ],
)
def test_load_recipe_rejects(tmp_path, edit, match):
    import yaml

    doc = yaml.safe_load((ROOT / "b1.yaml").read_text(encoding="utf-8"))
    edit(doc["backbone"])
    (tmp_path / "b1.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_recipe("b1", tmp_path)


@pytest.mark.parametrize(
    ("line", "duplicate"),
    [("  d_fam: 192", "  d_fam: 384"), ("    depth: 12", "    depth: 6")],  # top level, nested
)
def test_load_recipe_rejects_duplicate_keys(tmp_path, line, duplicate):
    """A repeated key is an error, not "the last value wins" (plain ``yaml.safe_load``)."""
    import yaml

    lines = (ROOT / "b1.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
    hits = [i for i, text in enumerate(lines) if text.split("#")[0].rstrip() == line]
    assert len(hits) == 1
    lines.insert(hits[0] + 1, duplicate + "\n")  # the repeated key, right below the original
    dup = "".join(lines)
    assert yaml.safe_load(dup)  # valid YAML: plain safe_load would keep the last value silently
    (tmp_path / "b1.yaml").write_text(dup, encoding="utf-8")
    key = line.split(":")[0].strip()
    with pytest.raises(yaml.YAMLError, match=f"duplicate key '{key}'"):
        load_recipe("b1", tmp_path)


# ------------------------------------------------------------------ exact parameter counts


def test_b1_counts():
    """01 §4.4: trunk 12 × 444,864 + final LN 384; predictor block 111,840."""
    enc = build_encoder(_recipe("b1"), GEOMETRIES["cifar100"])
    pred = build_predictor(_recipe("b1"), 64)
    assert n_params(enc.trunk.blocks[0]) == 444_864
    assert n_params(enc.trunk) == 5_338_752 == 12 * 444_864 + 2 * 192
    assert n_params(pred.transformer.blocks[0]) == 111_840
    # blocks + in_proj + out_proj + mask query + positional (T = 64) + final LayerNorm(96)
    assert (
        n_params(pred) == 6 * 111_840 + (192 * 96 + 96) + (96 * 192 + 192) + 96 + 64 * 96 + 2 * 96
    )


@pytest.mark.parametrize(
    ("geometry", "kernel", "dilations"),
    [
        ("cifar100", (3, 3), [1] * 24),  # 2D: 3×3, padding 1, every stage
        ("sc35", (3, 3), [1] * 24),
        ("forda", (9,), [1] * 6 + [2] * 6 + [4] * 6 + [8] * 6),  # 1D TS: TCN dilations per stage
        ("tab", (9,), [1] * 6 + [1] * 6 + [2] * 6 + [2] * 6),  # 1D tab: 1, 1, 2, 2
    ],
)
def test_b2_counts(geometry, kernel, dilations):
    """01 §4.5: 24 convs of 128·128·9 + 128 = 147,584 in 1D and 2D alike; predictor block 198,272."""
    enc = build_encoder(_recipe("b2"), GEOMETRIES[geometry])
    convs = [m for m in enc.trunk.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d))]
    assert len(convs) == 24
    assert [n_params(c) for c in convs] == [147_584] * 24
    assert all(c.kernel_size == kernel for c in convs)
    assert [c.dilation[0] for c in convs] == dilations
    assert [c.padding[0] for c in convs] == [d * (kernel[0] // 2) for d in dilations]  # "same"
    assert n_params(enc.trunk) == 24 * 147_584 + 24 * 2 * 128  # + 24 GroupNorm affines ≈ 3.55 M
    pred = build_predictor(_recipe("b2"), 64)
    assert n_params(pred.transformer.blocks[0]) == 198_272
    assert n_params(pred) == 3 * 198_272 + 2 * (128 * 128 + 128) + 128 + 64 * 128 + 2 * 128


def test_b3_counts():
    """01 §4.6: mixer block (T = 64) 543,168; trunk ≈ 4.35 M (T = 64), ≈ 4.24 M (T = 12)."""
    enc64 = build_encoder(_recipe("b3"), GEOMETRIES["cifar100"])
    assert n_params(enc64.trunk.blocks[0]) == 543_168
    assert n_params(enc64.trunk) == 8 * 543_168 + 2 * 256
    # LN, token MLP 12 -> 128 -> 12, LN, channel MLP 256 -> 1024 -> 256
    block12 = (
        512 + (12 * 128 + 128) + (128 * 12 + 12) + 512 + (256 * 1024 + 1024) + (1024 * 256 + 256)
    )
    enc12 = build_encoder(_recipe("b3"), GEOMETRIES["elecdev"])
    assert n_params(enc12.trunk) == 8 * block12 + 2 * 256
    pred = build_predictor(_recipe("b3"), 64)
    assert n_params(pred.transformer.blocks[0]) == 789_760
    assert n_params(pred) == 2 * 789_760 + 2 * (256 * 256 + 256) + 256 + 64 * 256 + 2 * 256


@pytest.mark.parametrize("name", RECIPE_NAMES)
def test_embedding_stage_counts(name):
    """01 §4.2: Linear(D_raw -> d) + positional (T × d) [+ channel (C × d)] [+ mask vector (d)].

    Tabular: one Linear(width_t -> d) per token, so Σ width_t · d weights + T · d biases; the
    padded entries of the (T, D_max, d) weight are not parameters (01 §2.2).
    """
    r = _recipe(name)
    d, mask = r.d_fam, (0 if r.trunk["kind"] == "vit" else r.d_fam)
    expect = {
        "cifar100": (48 * d + d) + 64 * d + mask,
        "pendigits": (1 * d + d) + 16 * d + 2 * d + mask,
        "tab": sum(TAB.width) * d + TAB.n_tokens * d + TAB.n_tokens * d + mask,
    }
    for geometry, count in expect.items():
        assert n_params(build_encoder(r, GEOMETRIES[geometry]).embed) == count, geometry


def test_tab_embedding_is_per_token_linear():
    """Token t is Linear(width_t -> d) of its own width_t valid values; padding is inert."""
    torch.manual_seed(0)
    enc = build_encoder(_recipe("b1"), TAB)
    lin = enc.embed.proj
    values = _values(TAB)
    with torch.no_grad():
        got = lin(values)
        for t, w in enumerate(TAB.width):
            assert torch.allclose(got[:, t], values[:, t, :w] @ lin.weight[t, :w] + lin.bias[t])
        assert torch.count_nonzero(lin.weight * (1 - lin.weight_mask)) == 0  # zero at init
        lin.weight.add_(1 - lin.weight_mask)  # garbage in the padding ...
        dirty = values + 7.0 * (values == 0)  # ... and in the padded inputs
        assert torch.equal(lin(dirty), got)  # ... reaches nothing


# ------------------------------------------------------------------ forward passes


@pytest.mark.parametrize("geometry", list(GEOMETRIES))
@pytest.mark.parametrize("name", RECIPE_NAMES)
def test_forward_shapes(name, geometry):
    torch.manual_seed(0)
    r, spec = _recipe(name), GEOMETRIES[geometry]
    t, d = spec.n_tokens, r.d_fam
    enc, pred = build_encoder(r, spec), build_predictor(r, t)
    values = _values(spec)
    vis, tgt = _split(t)
    with torch.no_grad():
        full = enc(values)  # the EMA teacher's view: every token
        ctx = enc(values, vis)  # the context view
        assert full.shape == (B, t, d)
        assert ctx.shape == ((B, vis.shape[1], d) if r.trunk["kind"] == "vit" else (B, t, d))
        if r.trunk["kind"] != "vit":  # B2/B3: outputs at filled positions are discarded (01 §5.2)
            ctx = ctx.gather(1, vis[..., None].expand(-1, -1, d))
        out = pred(ctx, vis, tgt)
    assert out.shape == (B, tgt.shape[1], d)
    assert torch.isfinite(full).all() and torch.isfinite(out).all()


def test_b1_context_visible_only():
    """01 §4.3: B1's context encoder runs on the visible tokens alone (I-JEPA's interface)."""
    torch.manual_seed(0)
    spec = GEOMETRIES["cifar100"]
    enc = build_encoder(_recipe("b1"), spec)
    values = _values(spec)
    vis, _ = _split(spec.n_tokens)
    hidden = ~_keep(vis, spec.n_tokens)
    vis_d = vis[..., None].expand(-1, -1, 192)
    with torch.no_grad():
        ctx = enc(values, vis)
        assert ctx.shape == (B, vis.shape[1], 192)
        # A masked token cannot influence the context, bit for bit: it is dropped, not attended.
        poisoned = values.clone()
        poisoned[hidden] = 1e3 * torch.randn(int(hidden.sum()), values.shape[-1])
        assert torch.equal(enc(poisoned, vis), ctx)
        # It is the trunk on the visible subsequence, not a full forward followed by a gather.
        assert torch.equal(enc.trunk(enc.embed(values).gather(1, vis_d)), ctx)
        assert not torch.allclose(enc(values).gather(1, vis_d), ctx, atol=1e-3)
        # Every token visible is the full sequence.
        everything = torch.arange(spec.n_tokens).expand(B, -1)
        assert torch.allclose(enc(values, everything), enc(values), atol=1e-6)


@pytest.mark.parametrize("name", ["b2", "b3"])
def test_b2_b3_mask_fill(name):
    """01 §4.3: B2/B3 keep the full lattice; every masked position holds the learned mask vector."""
    torch.manual_seed(0)
    spec = GEOMETRIES["cifar100"]
    enc = build_encoder(_recipe(name), spec)
    values = _values(spec)
    vis, _ = _split(spec.n_tokens)
    hidden = ~_keep(vis, spec.n_tokens)
    with torch.no_grad():
        filled = enc.embed(values, vis)
        assert filled.shape == (B, spec.n_tokens, _recipe(name).d_fam)
        assert torch.equal(filled[hidden], enc.embed.mask_vector.expand(int(hidden.sum()), -1))
        assert torch.equal(filled[~hidden], enc.embed(values)[~hidden])
        ctx = enc(values, vis)
        poisoned = values.clone()
        poisoned[hidden] = 1e3 * torch.randn(int(hidden.sum()), values.shape[-1])
        assert torch.equal(enc(poisoned, vis), ctx)


def _is_layer_normed(x: torch.Tensor) -> bool:
    """Per token mean 0 and population variance 1: LayerNorm's output at init (weight 1, bias 0)."""
    mean, var = x.mean(-1), x.var(-1, unbiased=False)
    return bool(torch.allclose(mean, torch.zeros_like(mean), atol=1e-5)
                and torch.allclose(var, torch.ones_like(var), atol=1e-3))  # fmt: skip


@pytest.mark.parametrize("name", RECIPE_NAMES)
def test_final_layernorm_applied(name):
    """01 §4.4-§4.6 (Flag 17): every predictor applies LayerNorm(d_pred) right before out_proj;
    the B1 and B3 trunks end in a LayerNorm, B2's does not (01 §4.5 specifies none)."""
    torch.manual_seed(0)
    r, spec = _recipe(name), GEOMETRIES["cifar100"]
    enc, pred = build_encoder(r, spec), build_predictor(r, spec.n_tokens)
    seen = []
    pred.out_proj.register_forward_hook(lambda _m, args, _out: seen.append(args[0]))
    vis, tgt = _split(spec.n_tokens)
    with torch.no_grad():
        latents = enc(_values(spec))
        pred(latents.gather(1, vis[..., None].expand(-1, -1, r.d_fam)), vis, tgt)
    assert _is_layer_normed(seen[0])
    assert _is_layer_normed(latents) == (r.trunk["kind"] != "conv")


def test_predictor_uses_positions():
    """Context and target tokens carry the predictor's positional table (upstream's predictor):
    the same features at other positions, or other target positions, give other predictions."""
    torch.manual_seed(0)
    pred = build_predictor(_recipe("b2"), 64)
    ctx = torch.randn(B, 8, 128)
    ctx_idx = torch.arange(8).expand(B, -1)
    tgt_idx = torch.arange(8, 12).expand(B, -1)
    with torch.no_grad():
        out = pred(ctx, ctx_idx, tgt_idx)
        assert not torch.allclose(pred(ctx, ctx_idx + 40, tgt_idx), out, atol=1e-4)
        assert not torch.allclose(pred(ctx, ctx_idx, tgt_idx + 40), out, atol=1e-4)
        # Reordering the targets only reorders the predictions (one query per target position).
        flipped = pred(ctx, ctx_idx, tgt_idx.flip(1))
        assert torch.allclose(flipped, out.flip(1), atol=1e-5)


# ------------------------------------------------------------------ predictor init (07 D6)


@pytest.mark.parametrize("name", RECIPE_NAMES)
def test_predictor_init_matches_recipe(name):
    """in_proj / out_proj weights ~ trunc_normal_(std=0.02, a=-2, b=2), biases 0 (07 D6)."""
    torch.manual_seed(0)
    r = _recipe(name)
    init = r.init["pred_proj"]
    pred = build_predictor(r, 64)
    shapes = {"in_proj": (r.pred_dim, r.d_fam), "out_proj": (r.d_fam, r.pred_dim)}
    for attr, shape in shapes.items():
        lin = getattr(pred, attr)
        assert isinstance(lin, nn.Linear)
        w = lin.weight.detach().double()
        assert w.shape == shape
        assert abs(w.std().item() / init["std"] - 1) < 0.02
        assert abs(w.mean().item()) < 5 * init["std"] / np.sqrt(w.numel())
        # Normal, not torch's default kaiming-uniform: excess kurtosis ≈ 0 (uniform: -1.2).
        assert abs(((w - w.mean()) ** 4).mean().item() / w.var().item() ** 2 - 3) < 0.2
        assert w.abs().max().item() < init["b"]
        assert torch.count_nonzero(lin.bias) == 0


def test_predictor_linear_path():
    """float64 out_proj.weight @ in_proj.weight; B1's has rank 96 < 192 (07 D7)."""
    torch.manual_seed(0)
    for name in RECIPE_NAMES:
        r = _recipe(name)
        pred = build_predictor(r, 64)
        w_p = predictor_linear_path(pred)
        assert w_p.dtype == np.float64 and w_p.shape == (r.d_fam, r.d_fam)
        w_out = pred.out_proj.weight.detach().numpy().astype(np.float64)
        w_in = pred.in_proj.weight.detach().numpy().astype(np.float64)
        assert np.array_equal(w_p, w_out @ w_in)
    assert np.linalg.matrix_rank(predictor_linear_path(build_predictor(_recipe("b1"), 64))) == 96


def test_apply_pred_init_gain():
    """07 D6 / 02 §1.8: g multiplies in_proj.weight and out_proj.weight once, nothing else."""
    torch.manual_seed(0)
    pred = build_predictor(_recipe("b1"), 64)
    before = {k: v.clone() for k, v in pred.state_dict().items()}
    w_p = predictor_linear_path(pred)
    apply_pred_init_gain(pred, 4.0)
    after = pred.state_dict()
    scaled = {"in_proj.weight", "out_proj.weight"}
    for k, value in before.items():
        assert torch.equal(after[k], 4.0 * value if k in scaled else value), k
    assert np.allclose(predictor_linear_path(pred), 16.0 * w_p, rtol=1e-12, atol=0)
    assert not any(p.grad is not None for p in pred.parameters())


@pytest.mark.parametrize("gain", [0.0, -1.0, float("inf"), float("nan"), True, "2.0", None])
def test_apply_pred_init_gain_rejects(gain):
    """Only a finite real g > 0 (not a bool) is a gain; a rejected call changes nothing."""
    pred = build_predictor(_recipe("b1"), 64)
    before = {k: v.clone() for k, v in pred.state_dict().items()}
    with pytest.raises(ValueError, match="pred_init_gain"):
        apply_pred_init_gain(pred, gain)  # type: ignore[arg-type]
    assert all(torch.equal(v, before[k]) for k, v in pred.state_dict().items())


def test_all_params_on_cpu():
    """Phase 1 runs nothing on CUDA: every tensor is built on the CPU and CUDA stays untouched."""
    for name, geometry in itertools.product(RECIPE_NAMES, ["cifar100", "forda", "tab"]):
        r, spec = _recipe(name), GEOMETRIES[geometry]
        enc, pred = build_encoder(r, spec), build_predictor(r, spec.n_tokens)
        for module in (enc, pred):
            for tensor in itertools.chain(module.parameters(), module.buffers()):
                assert tensor.device.type == "cpu"
        with torch.no_grad():
            enc(_values(spec))
    assert not torch.cuda.is_initialized()


# ------------------------------------------------------------------ the parameter report CLI


def _fake_data_root(root: Path) -> Path:
    """Tabular manifests only: every other row's tokenizer is a code table (TOKENIZER_SPECS)."""
    (root / "manifests").mkdir(parents=True)
    for i, slug in enumerate(TAB_SLUGS):
        manifest = _tab_manifest(2 + i, {"c": [3, 1, 0, 2]} if i % 2 else {})
        (root / "manifests" / f"{slug}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_param_report_cli(tmp_path):
    data_root = _fake_data_root(tmp_path / "data")
    out = tmp_path / "prereg" / "recipes-v1.csv"
    argv = ["--out", str(out), "--data-root", str(data_root), "--recipes-root", str(ROOT)]
    assert param_report.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    rows = list(csv.DictReader(text.splitlines()))
    assert list(rows[0]) == list(param_report.COLUMNS)
    # 03 §1b: 20 dataset rows (the 17 smoke rows reuse cifar100's model) × 3 families.
    assert len(rows) == 60
    assert [r["cell_id"] for r in rows] == sorted(f"{s}__{b}" for s in param_report.DATASETS
                                                  for b in RECIPE_NAMES)  # fmt: skip
    for row in rows:
        parts = ("embed_params", "trunk_params", "predictor_params")
        assert int(row["total_params"]) == sum(int(row[p]) for p in parts)
    by_id = {r["cell_id"]: r for r in rows}
    # 01 §8's worst-case (T = 64) cells, exactly.
    assert by_id["cifar100__b1"] == {
        "cell_id": "cifar100__b1",
        "dataset": "cifar100",
        "backbone": "b1",
        "kind": "img",
        "n_tokens": "64",
        "n_coords": "3072",
        "embed_params": str(48 * 192 + 192 + 64 * 192),
        "trunk_params": "5338752",
        "predictor_params": "714624",
        "total_params": str(48 * 192 + 192 + 64 * 192 + 5_338_752 + 714_624),
    }
    assert by_id["cifar100__b2"]["trunk_params"] == str(24 * 147_584 + 24 * 256)
    assert by_id["cifar100__b3"]["predictor_params"] == "1728256"
    # A tabular row reads its widths from the manifest: helena got 3 numeric + c (width 4).
    assert by_id["helena__b2"]["n_coords"] == "7"
    assert by_id["helena__b2"]["embed_params"] == str(7 * 128 + 4 * 128 + 4 * 128 + 128)
    # Deterministic bytes: a second run (--force, as the first left the file) writes the same file.
    assert param_report.main([*argv, "--force"]) == 0
    assert out.read_text(encoding="utf-8") == text


def test_param_report_refuses_an_existing_out(tmp_path, capsys):
    """The CSV is certified: an existing --out is one error line and exit 1, its bytes untouched,
    and nothing is built; --force replaces it (final branch review, M5)."""
    data_root = _fake_data_root(tmp_path / "data")
    out = tmp_path / "recipes-v1.csv"
    out.write_bytes(b"certified\n")
    argv = ["--out", str(out), "--data-root", str(data_root), "--recipes-root", str(ROOT)]
    assert param_report.main(argv) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 1 and str(out) in err[0] and "--force" in err[0]
    assert out.read_bytes() == b"certified\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "recipes-v1.csv"]  # no .tmp
    assert param_report.main([*argv, "--force"]) == 0
    assert out.read_text(encoding="utf-8").startswith(",".join(param_report.COLUMNS) + "\n")


def test_param_report_recipes_root_ignores_the_cwd(tmp_path, monkeypatch):
    """The --recipes-root default is <repo>/configs/backbones from any working directory, and a run
    from elsewhere writes the bytes an explicit-root run writes (final branch review, M5)."""
    assert param_report.RECIPES_ROOT == ROOT
    data_root = _fake_data_root(tmp_path / "data")
    explicit, default = tmp_path / "explicit.csv", tmp_path / "default.csv"
    assert param_report.main(["--out", str(explicit), "--data-root", str(data_root),
                              "--recipes-root", str(ROOT)]) == 0  # fmt: skip
    elsewhere = tmp_path / "elsewhere"  # no configs/ here: a cwd-relative default would fail
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert param_report.main(["--out", str(default), "--data-root", str(data_root)]) == 0
    assert default.read_bytes() == explicit.read_bytes()


def test_param_report_needs_tab_manifests(tmp_path):
    data_root = _fake_data_root(tmp_path / "data")
    (data_root / "manifests" / "jannis.json").unlink()
    out = tmp_path / "recipes.csv"
    argv = ["--out", str(out), "--data-root", str(data_root), "--recipes-root", str(ROOT)]
    with pytest.raises(FileNotFoundError, match="jannis"):
        param_report.main(argv)
    assert not out.exists()
