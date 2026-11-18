"""Domain tokenizers: processed arrays -> raw tokens, for every 03 §1b pool row [FROZEN, gate 1].

Spec: 01 §2.1-§2.3 (per-domain rows, the one-hot width rule, purity), 03 §1b.1 R3/R4b/R6, §1b.4
(T, width and N per row) and §3 (preprocessing), 07 D2-D3 and §7.1 (how μ reads the output).

**Why this module is frozen.** A token here is a *raw vector of input values*, not an embedding
(01 §2.1). μ's data side is the second moment of ``flatten``'s output, the training stack embeds
``tokenize``'s output, and the mask acts on the same token index, so one layout mistake here would
silently corrupt every μ prediction and every run. That is why every function is pure (no RNG,
no learned parameter, no family-specific logic, 01 §2.3), why the layouts below are spelled out
coordinate by coordinate, and why the tests pin each of them on inputs whose values are their own
positions.

The processed inputs (the registry's ``x`` arrays, plus tabular ``cat``):

    kind  input                                   tokens and layout
    ts    (n, C, L)  float32                      p from R3; T_c = L // p per channel; token
                                                  T_c·c + t = x[:, c, p·t : p·t + p]; the trailing
                                                  L - p·T_c samples are dropped (FordA: 4)
    spec  (n, 32 mel, 32 frame)  float16          4×4 patches; token 8·i_mel + j_frame; coordinate
                                                  4·a + b = x[:, 4i + a, 4j + b] (row-major in
                                                  (mel, frame))
    img   (n, 3, 32, 32)  float32 (C, H, W)       4×4×3 patches; token 8·i + j; coordinate
                                                  12·r + 3·s + c = x[:, c, 4i + r, 4j + s], i.e.
                                                  the patch flattened as (row, col, channel) -> 48
    tab   (x (n, Fn) float32, cat (n, Fc) int64)  one token per feature: the Fn numeric tokens
                                                  (width 1) first, then the Fc categorical one-hot
                                                  tokens, each block in manifest column order

``Tokens.values`` is ``(n, T, D_max)`` in the input's dtype (the numeric block's for tab) and is
zero beyond each token's width; only tab has unequal widths. Training embeds ``Tokens.values``.
``flatten`` drops that padding and concatenates the tokens in token order: x ∈ ℝᴺ with
N = Σ width (07 D2), returned as a C-contiguous float64 (n, N) array, which is exactly the ``x``
that ``data_side_from_x`` asserts (07 §7.1 step 1) and that the subsample hash reads. The cast is
exact from float16/32, so it changes no value.
``coord_token_index`` names the token of each flat coordinate, which is how ``expand_moments``
repeats each token's mask bit over its coordinates (07 D3).

**R3, the time-series patch rule.** p = the largest of {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L);
T_c = ⌊L/p⌋ tokens per channel; the first p·T_c samples are kept. It is computed from (C, L)
here rather than copied from the table, and the tests compare the result with 03 §1b.4's table.
Multichannel rows put a channel's tokens contiguously (token T_c·c + t: PenDigits 8·c + t,
SpokenArabicDigits 23·c + t). SpokenArabicDigits' L = 93 is R4b's train maximum, which prep
asserts, so the tokenizer can be a pure function of (C, L).

**R6, the tabular one-hot rule** (01 §2.2, 03 §1b.1). The tab spec is built from the manifest's
``tabular`` object, schema v1 (see ``tabular.py``'s docstring), by ``spec_for``. For each
categorical column, from ``train_level_counts`` (one count per code, in code order):

- n_levels_train = the number of codes with train count > 0 (``__missing__`` included when it
  occurs in train; a declared level absent from train is not a level);
- width = min(n_levels_train, 15) + 1;
- the 15 most frequent train levels, ordered by (count descending, code ascending), take slots
  0…14 in that order (fewer when there are fewer levels);
- the last slot, width − 1, pools every other code: rarer train levels, declared levels absent
  from train, and so every level unseen at eval time. With ≤ 15 levels it exists but is empty in
  train, a zero-variance coordinate that 07 D7 excludes and reports.

A code outside the declared range [0, len(levels)) cannot come from the loader, so ``tokenize``
raises on it instead of pooling it.

**Tabular token order (ruling, 2026-11-18).** ``numeric_columns`` in manifest order, then
``categorical_columns`` in manifest order. This is the order of the stored ``x`` and ``cat``
blocks and so 01's "dataset-manifest column order" (01 §4.5, Flag 10); the interleaved OpenML frame
order is not recorded. μ is invariant to a consistent permutation of the tokens; only B2's 1D
tabular convolution sees the order.

``detokenize`` inverts ``tokenize`` on the covered span for ts, spec and img (TS returns the
covered (n, C, p·T_c) samples, not a padded length-L array, so a dropped sample is never shown as
a value). Tab is not invertible (pooled levels) and is rejected.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

TokenizerKind = Literal["ts", "spec", "tab", "img"]

ONEHOT_CAP = 15  # 03 R6: the 15 most frequent train levels keep their own slots
TS_PATCHES = (16, 8, 4, 2, 1)  # 03 R3, tried largest first
TS_MIN_TOKENS = 12  # 03 R3: ⌊L/p⌋ ≥ min(12, L)
TAB_SCHEMA_VERSION = 1  # manifest["tabular"]["schema_version"] this module reads
GRID_PATCH = 4  # spec and img: 4×4 patches on a 32×32 grid -> 8×8 = 64 tokens
TAB_SLUGS = ("adult", "helena", "jannis", "higgs", "aloi")  # 03 §1b.2; their spec is spec_for's


@dataclass(frozen=True)
class TokenizerSpec:
    """One pool row's tokenizer. ``width[t]`` is token t's raw dimension; ``N = sum(width)``.

    ``params`` is a tuple of ``(name, value)`` pairs, so a spec stays hashable and comparable.
    Read it with ``dict(spec.params)``. The keys per kind are:

    * ``ts``: ``channels``, ``length`` (L), ``patch`` (p), ``steps`` (T_c, tokens per channel);
    * ``spec``: ``n_mels``, ``n_frames``, ``patch``;
    * ``img``: ``channels``, ``height``, ``width``, ``patch``;
    * ``tab``: ``numeric_columns``, ``categorical_columns`` (names, token order) and
      ``slot_of_code`` (per categorical column, the one-hot slot of each code).
    """

    name: str
    kind: TokenizerKind
    n_tokens: int
    width: tuple[int, ...]
    params: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        if len(self.width) != self.n_tokens or min(self.width, default=1) < 1:
            raise ValueError(f"{self.name}: width must give n_tokens={self.n_tokens} sizes >= 1")


@dataclass(frozen=True, eq=False)
class Tokens:
    """``n`` samples as raw tokens: ``values`` (n, T, D_max), zero beyond ``width`` (T,) int64."""

    values: np.ndarray
    width: np.ndarray


# ------------------------------------------------------------------ specs


def _ts_patch(length: int) -> int:
    """R3: the largest p in {16, 8, 4, 2, 1} with ⌊L/p⌋ ≥ min(12, L)."""
    return next(p for p in TS_PATCHES if length // p >= min(TS_MIN_TOKENS, length))


def _ts(name: str, channels: int, length: int) -> TokenizerSpec:
    p = _ts_patch(length)
    steps = length // p
    params = (("channels", channels), ("length", length), ("patch", p), ("steps", steps))
    return TokenizerSpec(name, "ts", channels * steps, (p,) * (channels * steps), params)


def _grid(name: str, kind: TokenizerKind, channels: int) -> TokenizerSpec:
    """A 32×32 grid with ``channels`` values per pixel (spec: 1, img: 3), 4×4 patches."""
    n_tokens, width = (32 // GRID_PATCH) ** 2, GRID_PATCH * GRID_PATCH * channels
    if kind == "spec":
        params = (("n_mels", 32), ("n_frames", 32), ("patch", GRID_PATCH))
    else:
        params = (("channels", channels), ("height", 32), ("width", 32), ("patch", GRID_PATCH))
    return TokenizerSpec(name, kind, n_tokens, (width,) * n_tokens, params)


_TS_ROWS = {  # 03 §1b.3: (channels, length) of each processed TS array
    "forda": (1, 500),
    "elecdev": (1, 96),
    "pendigits": (2, 8),
    "starlightcurves": (1, 1024),
    "wafer": (1, 152),
    "twopatterns": (1, 128),
    "crop": (1, 46),
    "melbournepedestrian": (1, 24),
    "spokenarabicdigits": (13, 93),  # R4b: L = max train length, asserted = 93 at prep
}
_SPEC_ROWS = ("sc35", "audiomnist", "sc35b", "sc35c", "sc11")
# The anchor and its 17 smoke settings (03 §1b.5): the smoke rows use the anchor's tokenizer.
_IMG_ROWS = (
    "cifar100",
    *(f"cifar100ctx{k}" for k in ("20", "30", "40", "50", "60", "70", "85")),
    *(f"cifar100pis{k}" for k in ("0002", "0005", "0010", "0020", "0050", "0080", "0100",
                                  "0200", "0500", "1000")),
)  # fmt: skip

TOKENIZER_SPECS: dict[str, TokenizerSpec] = {
    **{s: _ts(s, c, length) for s, (c, length) in _TS_ROWS.items()},
    **{s: _grid(s, "spec", 1) for s in _SPEC_ROWS},
    **{s: _grid(s, "img", 3) for s in _IMG_ROWS},
}


def _onehot(counts: list[int]) -> tuple[int, tuple[int, ...]]:
    """R6 for one categorical column, from its train counts (one per code, in code order):
    ``(width, slot of each code)``."""
    seen = [code for code, count in enumerate(counts) if count > 0]
    width = min(len(seen), ONEHOT_CAP) + 1
    slot = [width - 1] * len(counts)  # the pooled slot, unless ranked below
    for rank, code in enumerate(sorted(seen, key=lambda code: (-counts[code], code))[: width - 1]):
        slot[code] = rank
    return width, tuple(slot)


def spec_for(slug: str, manifest: Mapping[str, Any]) -> TokenizerSpec:
    """The tokenizer of any pool row: tabular rows from ``manifest["tabular"]`` (schema v1, R6),
    every other row from ``TOKENIZER_SPECS`` (the manifest is not read)."""
    if slug in TOKENIZER_SPECS:
        return TOKENIZER_SPECS[slug]
    if slug not in TAB_SLUGS:
        raise KeyError(f"{slug!r} is not a 03 §1b pool row")
    tab = manifest["tabular"]
    if tab["schema_version"] != TAB_SCHEMA_VERSION:
        raise ValueError(f"{slug}: tabular schema_version {tab['schema_version']!r}, "
                         f"this tokenizer reads {TAB_SCHEMA_VERSION}")  # fmt: skip
    numeric = tuple(tab["numeric_columns"])
    categorical = tuple(tab["categorical_columns"])
    widths, slots = [], []
    for col in categorical:
        counts = [int(c) for c in tab["train_level_counts"][col]]
        if len(tab["levels"][col]) != len(counts):
            raise ValueError(f"{slug}: column {col!r} has {len(tab['levels'][col])} levels but "
                             f"{len(counts)} train_level_counts")  # fmt: skip
        w, slot = _onehot(counts)
        widths.append(w)
        slots.append(slot)
    width = (1,) * len(numeric) + tuple(widths)
    params = (
        ("numeric_columns", numeric),
        ("categorical_columns", categorical),
        ("slot_of_code", tuple(slots)),
    )
    return TokenizerSpec(slug, "tab", len(width), width, params)


# ------------------------------------------------------------------ tokenize and inverse


def _input_shape(spec: TokenizerSpec) -> tuple[int, ...]:
    """The per-sample shape a non-tab spec accepts."""
    p = dict(spec.params)
    if spec.kind == "ts":
        return (p["channels"], p["length"])
    if spec.kind == "spec":
        return (p["n_mels"], p["n_frames"])
    return (p["channels"], p["height"], p["width"])


def _check_shape(spec: TokenizerSpec, x: np.ndarray) -> None:
    want = _input_shape(spec)
    if x.ndim != len(want) + 1 or x.shape[1:] != want:
        raise ValueError(f"{spec.name}: input shape {x.shape}, want (n, *{want})")


def _patch_grid(x: np.ndarray, patch: int) -> np.ndarray:
    """(n, H, W, C) -> (n, (H/p)(W/p), p·p·C) view-or-copy: token i·(W/p) + j, coordinate
    (r·p + s)·C + c = x[:, i·p + r, j·p + s, c]."""
    n, h, w, c = x.shape
    g = x.reshape(n, h // patch, patch, w // patch, patch, c).transpose(0, 1, 3, 2, 4, 5)
    return g.reshape(n, (h // patch) * (w // patch), patch * patch * c)


def _unpatch_grid(v: np.ndarray, h: int, w: int, patch: int, c: int) -> np.ndarray:
    """The inverse of ``_patch_grid``: (n, T, p·p·C) -> (n, H, W, C)."""
    n = v.shape[0]
    g = v.reshape(n, h // patch, w // patch, patch, patch, c).transpose(0, 1, 3, 2, 4, 5)
    return g.reshape(n, h, w, c)


def _tokenize_tab(spec: TokenizerSpec, x: Any) -> Tokens:
    p = dict(spec.params)
    num, cat = (np.asarray(a) for a in x)
    fn, fc = len(p["numeric_columns"]), len(p["categorical_columns"])
    if num.ndim != 2 or cat.ndim != 2 or num.shape != (cat.shape[0], fn) or cat.shape[1] != fc:
        raise ValueError(f"{spec.name}: input shapes num {num.shape}, cat {cat.shape}, "
                         f"want (n, {fn}) and (n, {fc})")  # fmt: skip
    if not np.issubdtype(num.dtype, np.floating) or not np.issubdtype(cat.dtype, np.integer):
        raise ValueError(f"{spec.name}: want floating num and integer cat codes, "
                         f"got {num.dtype} and {cat.dtype}")  # fmt: skip
    n = num.shape[0]
    values = np.zeros((n, spec.n_tokens, max(spec.width)), dtype=num.dtype)
    values[:, :fn, 0] = num
    rows = np.arange(n)
    for j, slot_of_code in enumerate(p["slot_of_code"]):
        codes = cat[:, j]
        if codes.size and (codes.min() < 0 or codes.max() >= len(slot_of_code)):
            raise ValueError(f"{spec.name}: column {p['categorical_columns'][j]!r} has a code "
                             f"outside [0, {len(slot_of_code)})")  # fmt: skip
        values[rows, fn + j, np.asarray(slot_of_code, dtype=np.int64)[codes]] = 1
    return Tokens(values, np.asarray(spec.width, dtype=np.int64))


def tokenize(spec: TokenizerSpec, x: Any) -> Tokens:
    """Raw tokens of ``n`` samples (layouts: module docstring). Tab takes ``x = (num, cat)``.

    The result never shares memory with the input, and the input is not modified.
    """
    if spec.kind == "tab":
        return _tokenize_tab(spec, x)
    x = np.asarray(x)
    _check_shape(spec, x)
    p = dict(spec.params)
    if spec.kind == "ts":
        n, c = x.shape[0], p["channels"]
        covered = p["patch"] * p["steps"]
        patches = x[:, :, :covered].reshape(n, c * p["steps"], p["patch"])
    elif spec.kind == "spec":
        patches = _patch_grid(x[..., None], p["patch"])
    else:
        patches = _patch_grid(x.transpose(0, 2, 3, 1), p["patch"])
    values = np.empty(patches.shape, dtype=x.dtype)
    values[...] = patches  # always a fresh array: tokens never alias the caller's input
    return Tokens(values, np.asarray(spec.width, dtype=np.int64))


def detokenize(spec: TokenizerSpec, tokens: Tokens) -> np.ndarray:
    """The inverse of ``tokenize`` on the covered span: ts (n, C, p·T_c), spec and img the input
    shape, as a fresh array. Raises for tab, whose pooled one-hot slots are not invertible."""
    if spec.kind == "tab":
        raise ValueError(f"{spec.name}: a tab tokenizer pools levels and has no inverse")
    v = tokens.values
    if v.ndim != 3 or v.shape[1:] != (spec.n_tokens, spec.width[0]):
        raise ValueError(f"{spec.name}: tokens shape {v.shape}, want (n, {spec.n_tokens}, "
                         f"{spec.width[0]})")  # fmt: skip
    p = dict(spec.params)
    if spec.kind == "ts":
        out = v.reshape(v.shape[0], p["channels"], p["steps"] * p["patch"])
    elif spec.kind == "spec":
        out = _unpatch_grid(v, p["n_mels"], p["n_frames"], p["patch"], 1)[..., 0]
    else:
        out = _unpatch_grid(v, p["height"], p["width"], p["patch"], p["channels"])
        out = out.transpose(0, 3, 1, 2)
    return out.copy()  # C order, never a view of tokens.values


# ------------------------------------------------------------------ flat coordinates


def flatten(tokens: Tokens) -> np.ndarray:
    """(n, T, D_max) -> (n, N) C-contiguous float64: each token's ``width`` valid coordinates,
    token-major (07 D2). The cast is exact from float16/32."""
    v, width = tokens.values, tokens.width
    if v.ndim != 3 or width.shape != (v.shape[1],) or width.max(initial=0) > v.shape[2]:
        raise ValueError(f"tokens of shape {v.shape} do not fit widths of shape {width.shape}")
    valid = np.arange(v.shape[2])[None, :] < width[:, None]  # (T, D_max), row-major = token-major
    # Boolean indexing over the trailing axes returns an F-ordered array (and astype keeps that
    # order), while data_side_from_x asserts C order and the subsample is sha256-hashed.
    return np.ascontiguousarray(v[:, valid], dtype=np.float64)


def coord_token_index(spec: TokenizerSpec) -> np.ndarray:
    """(N,) int64: the token of each ``flatten`` coordinate (``expand_moments``, 07 D3)."""
    return np.repeat(np.arange(spec.n_tokens, dtype=np.int64), spec.width)
