"""Context / target encoders of the three backbone families (01 §4.1-§4.6) [torch, CPU in Phase 1].

Phase 1 builds these modules for two things only: the gate-1 parameter report (``param_report``)
and the check that the mu core's numpy predictor draws match the real predictor (Task 11). No GPU
run happens before gate 1, and nothing here moves a tensor to CUDA.

**The input stage (01 §4.2), shared by every family.** It is the learned, family-side half of the
token interface; the tokenizer (``data/tokenizers.py``) is the raw, frozen half, and mu sees only
that one, never these parameters.

    raw tokens (B, T, D_max)                Tokens.values; zero beyond each token's width
      -> Linear(width -> d_fam)             ts / spec / img: one Linear(D_raw -> d_fam) shared by
                                            all tokens; tab: one Linear(width_t -> d_fam) PER
                                            TOKEN, as a (T, D_max, d_fam) weight masked to width_t
      -> + positional embedding (T, d_fam)  learned; for tab it is the column identity embedding
      -> + channel embedding (C, d_fam)     multichannel ts only (PenDigits: C = 2); token
                                            T_c·c + t belongs to channel c (tokenizers.py layout)
      -> context interface (01 §4.3)        visible_idx None: the full sequence (EMA teacher)
                                            B1: keep the visible tokens only -> T_out = T_vis
                                            B2/B3: replace every other token by the learned mask
                                            vector -> T_out = T
      -> trunk

**Why the interface differs (01 §4.3).** B1 is I-JEPA's interface: masked tokens are dropped, so
attention never sees them. A convolution needs its lattice and the mixer's token MLP has a fixed
input length, so B2/B3 cannot drop tokens; they see the mask vector instead. For B2/B3 the
caller discards the trunk outputs at filled positions before the predictor (01 §5.2).

**The trunks.**

* B1 ``Transformer``: pre-norm blocks [LN -> MHSA -> +x, LN -> MLP(GELU) -> +x], biases on, no
  dropout, no CLS token, then a final LayerNorm. Same dims and parameter count as the benchmarked
  ``tools/bench_gpu.py`` stack; the predictor reuses this module.
* B2 ``ConvTrunk``: stages × blocks pre-activation residual blocks [GN -> GELU -> conv -> GN ->
  GELU -> conv] + identity, width d_fam throughout. spec / img reshape tokens to their 8×8 grid
  (token 8·i + j at row i, column j) for 3×3 convs; ts / tab run 1D convs of kernel 9 over the
  token sequence ("same" padding = dilation · 4) with one dilation per stage. The tab sequence is
  the tokenizer's order: numeric columns, then categorical, each in manifest order (01 Flag 18).
  There is no final norm: 01 §4.5 specifies none.
* B3 ``MixerTrunk``: blocks [LN -> token MLP (T -> h -> T) -> +x, LN -> channel MLP -> +x], then a
  final LayerNorm.

**Init** (``recipe.init``): learned tables (positional, channel, mask vector) take
``trunc_normal_(std, a, b)`` from ``init["tables"]``; every module keeps torch's own init
(``"torch_default"``), and the tab per-token Linear reproduces ``nn.Linear``'s default per token
(U(±1/√width_t) for weight and bias). LayerNorm keeps torch's eps (1e-5); GELU is the exact erf form.

``forward`` returns token latents, not the mean-pooled readout: the probe and Arm S pool them.
``n_params`` counts trainable parameters, leaving out the tab weight's masked padding.
"""

from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from jepa_mu.data.tokenizers import TokenizerSpec
from jepa_mu.models.recipes import Recipe


def learned_table(shape: tuple[int, ...], init: Mapping) -> nn.Parameter:
    """A learned vector or table, ``trunc_normal_(std, a, b)`` from ``recipe.init["tables"]``."""
    p = nn.Parameter(torch.empty(shape))
    nn.init.trunc_normal_(p, std=init["std"], a=init["a"], b=init["b"])
    return p


def n_params(module: nn.Module) -> int:
    """Trainable parameters; a ``TokenwiseLinear``'s masked weight padding is not counted."""
    total = sum(p.numel() for p in module.parameters())
    for m in module.modules():
        if isinstance(m, TokenwiseLinear):
            total -= m.weight.numel() - int(m.weight_mask.sum().item()) * m.weight.shape[-1]
    return total


class TokenwiseLinear(nn.Module):
    """T independent ``Linear(width_t -> d)`` maps as one masked (T, D_max, d) weight (tab, 01 §2.2).

    The weight's entries beyond width_t are zero at init and multiplied by a fixed 0/1 mask in
    every forward, so neither stray input values nor stray weight values beyond a token's width can
    reach its embedding. The bias is per token, (T, d), as each per-token Linear has its own.
    """

    def __init__(self, width: Sequence[int], d: int):
        super().__init__()
        w = torch.tensor(width)
        mask = (torch.arange(max(width))[None, :] < w[:, None]).float()[..., None]  # (T, D_max, 1)
        self.register_buffer("weight_mask", mask, persistent=False)
        self.weight = nn.Parameter(torch.empty(len(width), max(width), d))
        self.bias = nn.Parameter(torch.empty(len(width), d))
        bound = w.double().rsqrt().float()  # nn.Linear's default: U(±1/√fan_in), fan_in = width_t
        with torch.no_grad():
            self.weight.uniform_(-1.0, 1.0).mul_(bound[:, None, None]).mul_(mask)
            self.bias.uniform_(-1.0, 1.0).mul_(bound[:, None])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return torch.einsum("btj,tjd->btd", values, self.weight * self.weight_mask) + self.bias


class InputStage(nn.Module):
    """01 §4.2: per-domain embedding + positional [+ channel] embedding, then the 01 §4.3 rule."""

    def __init__(self, spec: TokenizerSpec, d: int, fill: bool, tables: Mapping):
        super().__init__()
        self.n_tokens, self.d_max = spec.n_tokens, max(spec.width)
        if spec.kind == "tab":
            self.proj: nn.Module = TokenwiseLinear(spec.width, d)
        else:
            self.proj = nn.Linear(spec.width[0], d)
        self.pos = learned_table((spec.n_tokens, d), tables)
        p = dict(spec.params)
        channels = p["channels"] if spec.kind == "ts" else 1  # img "channels" are inside a patch
        self.channel = learned_table((channels, d), tables) if channels > 1 else None
        if self.channel is not None:
            channel_of_token = torch.arange(spec.n_tokens) // p["steps"]
            self.register_buffer("channel_of_token", channel_of_token, persistent=False)
        self.mask_vector = learned_table((d,), tables) if fill else None

    def forward(
        self, values: torch.Tensor, visible_idx: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.proj(values) + self.pos
        if self.channel is not None:
            x = x + self.channel[self.channel_of_token]
        if visible_idx is None:
            return x
        if visible_idx.ndim != 2 or visible_idx.shape[0] != x.shape[0]:
            raise ValueError(f"visible_idx shape {tuple(visible_idx.shape)}, want (B, T_vis)")
        if self.mask_vector is None:  # B1: drop every token that is not visible
            return x.gather(1, visible_idx[..., None].expand(-1, -1, x.shape[-1]))
        keep = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        keep.scatter_(1, visible_idx, True)
        return torch.where(keep[..., None], x, self.mask_vector)  # B2/B3: mask-fill


class MLP(nn.Module):
    """``Linear(d -> hidden) -> GELU -> Linear(hidden -> d)`` over the last axis."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Attention(nn.Module):
    """Multi-head self-attention over the whole sequence: one qkv Linear, one output Linear."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])  # (b, heads, n, d / heads)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class ViTBlock(nn.Module):
    """Pre-norm transformer block: x + Attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, d: int, heads: int, mlp_ratio: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn = Attention(d, heads)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = MLP(d, mlp_ratio * d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    """``depth`` pre-norm blocks, then a final LayerNorm over the whole sequence (01 §4.4)."""

    def __init__(self, d: int, depth: int, heads: int, mlp_ratio: int):
        super().__init__()
        self.blocks = nn.ModuleList(ViTBlock(d, heads, mlp_ratio) for _ in range(depth))
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class ResBlock(nn.Module):
    """Pre-activation residual block: x + conv(GELU(GN(conv(GELU(GN(x)))))) (01 §4.5)."""

    def __init__(self, d: int, groups: int, conv1: nn.Module, conv2: nn.Module):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, d)
        self.conv1 = conv1
        self.norm2 = nn.GroupNorm(groups, d)
        self.conv2 = conv2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        return x + self.conv2(F.gelu(self.norm2(h)))


class ConvTrunk(nn.Module):
    """B2 over the embedded token lattice: a 2D grid for spec / img, a 1D sequence for ts / tab."""

    def __init__(self, d: int, trunk: Mapping, spec: TokenizerSpec):
        super().__init__()
        p = dict(spec.params)
        self.grid: tuple[int, int] | None = None
        if spec.kind in ("spec", "img"):
            h, w = (
                (p["n_mels"], p["n_frames"]) if spec.kind == "spec" else (p["height"], p["width"])
            )
            self.grid = (h // p["patch"], w // p["patch"])
            conv, k, dilations = nn.Conv2d, trunk["kernel_2d"], (1,) * trunk["stages"]
        else:
            conv, k, dilations = nn.Conv1d, trunk["kernel_1d"], trunk[f"dilation_{spec.kind}"]
        blocks = []
        for stage in range(trunk["stages"]):
            dil = dilations[stage]
            for _ in range(trunk["blocks_per_stage"]):
                pair = [conv(d, d, k, padding=dil * (k // 2), dilation=dil) for _ in range(2)]
                blocks.append(ResBlock(d, trunk["groups"], *pair))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = x.transpose(1, 2)  # (B, d, T)
        if self.grid is not None:
            h = h.reshape(b, d, *self.grid)  # token 8·i + j -> row i, column j
        for block in self.blocks:
            h = block(h)
        return h.reshape(b, d, t).transpose(1, 2)


class MixerBlock(nn.Module):
    """x + TokenMLP(LN(x)) over the token axis, then x + ChannelMLP(LN(x)) (01 §4.6)."""

    def __init__(self, d: int, n_tokens: int, token_hidden: int, channel_hidden: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.token_mlp = MLP(n_tokens, token_hidden)
        self.norm2 = nn.LayerNorm(d)
        self.channel_mlp = MLP(d, channel_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mlp(self.norm2(x))


class MixerTrunk(nn.Module):
    """B3: ``depth`` mixer blocks, then a final LayerNorm."""

    def __init__(self, d: int, trunk: Mapping, n_tokens: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            MixerBlock(d, n_tokens, trunk["token_hidden"], trunk["channel_hidden"])
            for _ in range(trunk["depth"])
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class Encoder(nn.Module):
    """``embed`` (the input stage) then ``trunk``; ``forward(values, visible_idx=None)``."""

    def __init__(self, recipe: Recipe, spec: TokenizerSpec):
        super().__init__()
        trunk, d = recipe.trunk, recipe.d_fam
        self.embed = InputStage(spec, d, fill=trunk["kind"] != "vit", tables=recipe.init["tables"])
        if trunk["kind"] == "vit":
            self.trunk: nn.Module = Transformer(
                d, trunk["depth"], trunk["heads"], trunk["mlp_ratio"]
            )
        elif trunk["kind"] == "conv":
            self.trunk = ConvTrunk(d, trunk, spec)
        else:
            self.trunk = MixerTrunk(d, trunk, spec.n_tokens)

    def forward(
        self, values: torch.Tensor, visible_idx: torch.Tensor | None = None
    ) -> torch.Tensor:
        want = (self.embed.n_tokens, self.embed.d_max)
        if values.ndim != 3 or tuple(values.shape[1:]) != want:
            raise ValueError(f"values shape {tuple(values.shape)}, want (B, *{want})")
        return self.trunk(self.embed(values, visible_idx))


def build_encoder(recipe: Recipe, spec: TokenizerSpec) -> nn.Module:
    """The family's encoder for one tokenizer geometry, on the CPU.

    ``forward(values (B, T, D_max), visible_idx: LongTensor (B, T_vis) | None) -> (B, T_out,
    d_fam)``: T_out = T without ``visible_idx`` and for B2/B3; T_out = T_vis for B1.
    """
    return Encoder(recipe, spec)
