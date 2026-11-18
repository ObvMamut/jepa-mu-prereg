"""Backbone recipes: the frozen per-family parametrization (01 §4.4-§4.6, 07 D6, 02 §1.4).

A *recipe* is a whole backbone family as a practitioner adopts it (01 §1): the embedding width
d_fam, the trunk, the predictor's proportions, the init of the predictor's two linear maps, and
the EMA schedule. Its values live in ``configs/backbones/{b1,b2,b3}.yaml`` [FROZEN, gate 1]
because two consumers read them:

* the frozen mu core (07 D5-D6) reads ``d_fam``, ``pred_dim`` and ``init["pred_proj"]`` to draw
  W_in (pred_dim × d_fam) and W_out (d_fam × pred_dim). The mu core is numpy-only, so **this
  module never imports torch** (and ``jepa_mu.models`` imports nothing), which a test checks;
* the torch modules (``encoders.py``, ``predictors.py``), which read the rest.

File layout: one top-level key, ``backbone``, holding exactly the ``Recipe`` fields below. Phase 2
deep-merges this file with the dataset, arm and base configs (05 §3), and a single namespace key
cannot collide with theirs. ``load_recipe`` is strict, so a typo can never be silently ignored by
a frozen recipe. It rejects:

* a missing, unknown or repeated key at any level (plain YAML keeps a repeated key's last value);
* a value the code does not implement: ``init.modules``, ``ema.schedule`` and ``ema.steps`` each
  have exactly one (``torch_default``, ``linear``, ``epoch_cap``);
* a non-positive or non-int dim, a non-finite number, and EMA momenta outside
  0 < m0 <= m_end <= 1.

``trunk`` keys per ``kind``:

* ``vit`` (B1): ``depth``, ``heads``, ``mlp_ratio``; pre-norm blocks, GELU, then a final LayerNorm.
* ``conv`` (B2): ``stages`` × ``blocks_per_stage`` residual blocks, ``groups`` (GroupNorm),
  ``kernel_2d`` (spec / img grids), ``kernel_1d`` (ts / tab sequences), and one dilation per stage
  for ts (``dilation_ts``) and tab (``dilation_tab``); 2D convs are undilated.
* ``mixer`` (B3): ``depth``, ``token_hidden`` (token MLP T -> h -> T), ``channel_hidden``.

``init``: ``pred_proj`` = {std, a, b, bias} for the predictor's in_proj / out_proj (07 D6;
``a``, ``b`` are absolute truncation bounds); ``tables`` = {std, a, b} for the learned positional /
channel embeddings, mask vector and mask query (an executor pin: 01 specifies none);
``modules`` = ``"torch_default"``: every other module keeps torch's own init (02 §1.8 for the
predictor, the controller ruling of 2026-11-18 for the rest). ``ema`` = {m0, m_end, schedule, steps} (02 §1.4); it is a recipe pin, not a mu input
(07 D12), so only the Phase-2 training stack reads it.

Mappings come back read-only (``MappingProxyType``) and lists as tuples, so a loaded recipe cannot
drift from the file it was read from.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import yaml

RecipeName = Literal["b1", "b2", "b3"]
RECIPE_NAMES: tuple[RecipeName, ...] = ("b1", "b2", "b3")

_TRUNK_INTS = {
    "vit": ("depth", "heads", "mlp_ratio"),
    "conv": ("stages", "blocks_per_stage", "groups", "kernel_2d", "kernel_1d"),
    "mixer": ("depth", "token_hidden", "channel_hidden"),
}
_TRUNK_LISTS = {"vit": (), "conv": ("dilation_ts", "dilation_tab"), "mixer": ()}  # one per stage
_TOP_INTS = ("d_fam", "pred_dim", "pred_depth", "pred_heads", "mlp_ratio")
_INIT_KEYS = {"pred_proj": ("std", "a", "b", "bias"), "tables": ("std", "a", "b")}
_EMA_KEYS = ("m0", "m_end", "schedule", "steps")
# String values with exactly one implementation: anything else would load and then be ignored.
_PINNED = {
    ("init", "modules"): "torch_default",  # torch's own init for every other module
    ("ema", "schedule"): "linear",  # 02 §1.4: m0 -> m_end linearly
    ("ema", "steps"): "epoch_cap",  # 02 §1.4: over the epoch cap's step count
}


@dataclass(frozen=True)
class Recipe:
    """One backbone family (fields: module docstring; values: ``configs/backbones``)."""

    name: str
    d_fam: int  # embedding width = trunk width = probe feature dim
    trunk: Mapping[str, Any]
    pred_dim: int  # the predictor's width (d_pred)
    pred_depth: int
    pred_heads: int
    mlp_ratio: int  # the predictor's MLP ratio
    init: Mapping[str, Any]
    ema: Mapping[str, Any]


class _StrictLoader(yaml.SafeLoader):
    """``SafeLoader`` that rejects a repeated mapping key; plain YAML keeps the last value."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping",
                    node.start_mark,
                    f"found duplicate key {key!r}",
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def strict_yaml_load(path: Path) -> dict:
    """Parse a YAML file whose top level is a mapping, rejecting a repeated key at any depth.

    ``yaml.safe_load`` semantics (no arbitrary objects), through ``_StrictLoader``. Used for the
    backbone recipes and for ``configs/mu/pipeline.yaml``.
    """
    doc = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_StrictLoader)
    if not isinstance(doc, dict):
        raise TypeError(f"{path}: top level is {type(doc).__name__}, want a mapping")
    return doc


def _keys(where: str, got: Any, want: tuple[str, ...]) -> None:
    if not isinstance(got, dict) or set(got) != set(want):
        keys = sorted(got) if isinstance(got, dict) else type(got).__name__
        raise ValueError(f"{where}: keys {keys}, want exactly {sorted(want)}")


def _positive_int(where: str, v: Any) -> None:
    if not isinstance(v, int) or isinstance(v, bool) or v < 1:
        raise ValueError(f"{where}: {v!r} is not a positive int")


def _real(where: str, v: Any) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"{where}: {v!r} is not a finite number")


def _freeze(v: Any) -> Any:
    if isinstance(v, dict):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, list):
        return tuple(_freeze(x) for x in v)
    return v


def _check(where: str, b: dict) -> None:
    _keys(where, b, tuple(f.name for f in fields(Recipe)))
    for key in _TOP_INTS:
        _positive_int(f"{where}.{key}", b[key])
    if b["pred_dim"] % b["pred_heads"]:
        raise ValueError(f"{where}: pred_dim {b['pred_dim']} not divisible by pred_heads")
    trunk = b["trunk"]
    kind = trunk.get("kind") if isinstance(trunk, dict) else None
    if kind not in _TRUNK_INTS:
        raise ValueError(f"{where}.trunk.kind: {kind!r}, want one of {sorted(_TRUNK_INTS)}")
    _keys(f"{where}.trunk", trunk, ("kind", *_TRUNK_INTS[kind], *_TRUNK_LISTS[kind]))
    for key in _TRUNK_INTS[kind]:
        _positive_int(f"{where}.trunk.{key}", trunk[key])
    for key in _TRUNK_LISTS[kind]:
        if not isinstance(trunk[key], list) or len(trunk[key]) != trunk["stages"]:
            raise ValueError(f"{where}.trunk.{key}: want a list of one dilation per stage")
        for v in trunk[key]:
            _positive_int(f"{where}.trunk.{key}", v)
    if kind == "vit" and b["d_fam"] % trunk["heads"]:
        raise ValueError(f"{where}: d_fam {b['d_fam']} not divisible by trunk.heads")
    _keys(f"{where}.init", b["init"], (*_INIT_KEYS, "modules"))
    for group, keys in _INIT_KEYS.items():
        _keys(f"{where}.init.{group}", b["init"][group], keys)
        for key in keys:
            _real(f"{where}.init.{group}.{key}", b["init"][group][key])
        g = b["init"][group]
        if not g["a"] < 0 < g["b"] or not g["std"] > 0:
            raise ValueError(f"{where}.init.{group}: want std > 0 and a < 0 < b")
    ema = b["ema"]
    _keys(f"{where}.ema", ema, _EMA_KEYS)
    for (group, key), want in _PINNED.items():
        if b[group][key] != want:
            raise ValueError(f"{where}.{group}.{key}: {b[group][key]!r}, want {want!r}")
    _real(f"{where}.ema.m0", ema["m0"])
    _real(f"{where}.ema.m_end", ema["m_end"])
    if not 0 < ema["m0"] <= ema["m_end"] <= 1:
        raise ValueError(f"{where}.ema: m0 {ema['m0']!r}, m_end {ema['m_end']!r}; "
                         "want 0 < m0 <= m_end <= 1")  # fmt: skip


def load_recipe(name: RecipeName, root: Path = Path("configs/backbones")) -> Recipe:
    """Read and check ``root/{name}.yaml``; ``root`` is relative to the working directory."""
    if name not in RECIPE_NAMES:
        raise ValueError(f"unknown recipe {name!r}; want one of {RECIPE_NAMES}")
    path = Path(root) / f"{name}.yaml"
    doc = strict_yaml_load(path)
    _keys(str(path), doc, ("backbone",))
    b = doc["backbone"]
    _check(f"{path}: backbone", b)
    if b["name"] != name:
        raise ValueError(f"{path}: backbone.name is {b['name']!r}, want {name!r}")
    return Recipe(**{k: _freeze(v) for k, v in b.items()})
