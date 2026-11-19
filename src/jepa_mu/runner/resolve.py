"""Run configs: YAML layers, one deep-merge, frozen typed dataclasses (05 §3, 06 §3).

Why plain YAML + dataclasses and not Hydra (06 §3): "what ran is what was registered". Every knob
is a committed file or it does not exist; there are no CLI overrides anywhere (05:203-205).

Layers, merged last-wins (05:173)::

    configs/base.yaml  <-  datasets/{slug}.yaml  <-  backbones/{b1,b2,b3}.yaml  <-  arms/{arm}.yaml
                       <-  the per-run fields (runner.p1.run_fields; the grid generator at G3)

``tools/gen_configs.py`` writes the merged result to ``configs/runs/{run_id}.yaml``: flat and
self-contained, so a run never needs the layers again (05:174-175).

Ownership. ``dataset``, ``backbone`` and ``arm`` each belong to their own layer file, and no other
layer may set them. The backbone layer is the gate-1-frozen recipe: the resolved ``backbone``
block equals ``strict_yaml_load(configs/backbones/<bb>.yaml)["backbone"]``, and
``read_run_config`` re-checks that against the frozen file every time a config is read.

Strictness (06:329-331). ``from_dict`` rejects an unknown key, a missing key (a dataclass default
does not excuse it: the file states every value) and a wrong type. Two traps it exists for:

* PyYAML reads ``lr: 3e-4`` as the *string* ``"3e-4"`` (YAML 1.1 floats need a dot), while
  ``lr: 1.0e-03`` is a float. A str where a float is expected is an error. An int is accepted
  for a float and converted (YAML ``600`` for 600 s), so the emitted file says ``600.0``.
* ``True`` is an ``int`` in Python; here a bool is never an int and an int never a bool.

It also checks the run's identity, because a wrong value there silently changes seeds or data:
the ``run`` fields agree with the run id, ``cell_int`` is ``plan.seed_cell_int``, the kind
matches the suffix, only the smoke pair carries a predictor gain (every other run states 1.0,
05:185), and the dataset / backbone / arm blocks are the ones the run id names.

One emitter. ``dump_yaml`` (sorted keys, block style, ASCII) writes every generated file, and
``python -m jepa_mu.runner.resolve --print PATH`` re-emits a config through the same path, so a
generated file and its ``--print`` are byte-identical (a unit test checks every committed one).

Paths. A relative path resolves against the repository root, never the working directory: a run
child's cwd is its run directory (same rule as ``runner.plan``).
"""

import argparse
import copy
import dataclasses
import functools
import math
import re
import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import yaml

from jepa_mu.models.recipes import RECIPE_NAMES, load_recipe, strict_yaml_load
from jepa_mu.models.recipes import _freeze as freeze_recipe
from jepa_mu.runner.plan import ARMS, parse_run_id, prediction_rows, seed_cell_int
from jepa_mu.utils.hashing import sha256_file

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS = Path("configs")
# Top-level keys owned by one layer file each; no other layer may set them.
OWNED_LAYERS = {"dataset": "datasets", "backbone": "backbones", "arm": "arms"}
_SLUG_RE = re.compile(r"[a-z0-9]+")
# Kinds that carry a run-id suffix, and which suffixes; every other kind carries none.
_KIND_SUFFIXES = {"smoke": ("mulo", "muhi"), "shape": ("shape",), "sweep": ("lrA", "lrB", "lrC")}
# An unsuffixed P1 run is a timing run (Arm P) or an Arm S plateau pilot (runner.p1).
_P1_UNSUFFIXED_KIND = {"jepa": "timing", "sup": "s_pilot"}


class ConfigError(ValueError):
    """A config layer or a resolved config is malformed, inconsistent or mistyped."""


# --------------------------------------------------------------------------- the schema


@dataclass(frozen=True)
class RunMeta:
    """Who the run is. ``dataset`` names the data files; ``pool_slug`` the tokenizer and
    ``MASK_SPECS`` key; ``mu_cell`` the predictions row ``step0_mu.json`` compares to (smoke:
    ``cifar100pis0020__b1``); ``cell_int`` the seed key's cell slot (ruling R3)."""

    run_id: str
    phase: str
    kind: Literal["timing", "smoke", "shape", "s_pilot", "sweep", "final", "anchor"]
    dataset: str
    pool_slug: str
    mu_cell: str
    backbone: str
    arm: str
    seed: int
    suffix: str | None
    cell_int: int
    pred_init_gain: float = 1.0


@dataclass(frozen=True)
class TrainerCfg:
    """Optimizer and schedule (prereg §10.7; 02 §1.0). ``batch`` is the optimizer batch,
    ``micro_batch`` the forward chunk (256, or 128/64 on OOM); it must divide ``batch``."""

    batch: int
    micro_batch: int
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    grad_clip: float
    eta_min_ratio: float
    warmup_min_epochs: int
    warmup_frac: float


@dataclass(frozen=True)
class PrecisionCfg:
    autocast_dtype: Literal["bfloat16"]
    tf32: bool


@dataclass(frozen=True)
class ValidationCfg:
    """Every epoch, full val split, ``n_draws`` mask draws from ``default_rng(seed_base + d)``."""

    n_draws: int
    seed_base: int
    batch: int


@dataclass(frozen=True)
class CheckpointCfg:
    """Epoch boundary >= ``min_interval_s`` after the previous one, plus ``force_epochs``."""

    min_interval_s: float
    force_epochs: tuple[int, ...]


@dataclass(frozen=True)
class DataCfg:
    num_workers: int
    persistent_workers: bool
    pin_memory: bool


@dataclass(frozen=True)
class DatasetCfg:
    """The dataset's own facts, the same for every run on it.

    ``epoch_cap`` is the dataset's *planned* Arm P cap (pr:1970: TS 300, AudioMNIST 100, SC 80,
    anchor 200), and ``None`` for tabular (the time-cap rule). It is NOT the run's schedule
    length. That is ``HorizonCfg.schedule_epochs``: the smoke pair trains 75 epochs on cifar100,
    whose cap is 200, a timing run 30 against a cap of 300, and a tabular cap is null. The
    trainer (Tasks 9-10) takes both the LR schedule and the EMA horizon,
    S = spe x schedule_epochs, from ``horizon.schedule_epochs``, never from this field.
    """

    slug: str
    domain: Literal["ts", "audio", "tab", "anchor"]
    epoch_cap: int | None
    n_classes: int


@dataclass(frozen=True)
class ArmCfg:
    name: Literal["jepa", "sup", "rand"]
    mediators: bool


@dataclass(frozen=True)
class HorizonCfg:
    """``schedule_epochs`` sets the LR/EMA schedule length S = spe x schedule_epochs; the run
    stops at the first of ``max_epochs``, ``max_steps`` and (if ``plateau_stop``) the plateau
    rule. ``hfix`` marks the seed-0 fixed-horizon snapshot (grid only)."""

    schedule_epochs: int
    max_epochs: int | None
    max_steps: int | None
    plateau_stop: bool
    hfix: bool


@dataclass(frozen=True)
class RunConfig:
    """One run's whole resolved config. Frozen, so "the config" means one thing for the whole
    process (06 §3).

    ``backbone`` is a read-only view of the gate-1-frozen recipe block: mappings are
    ``MappingProxyType`` and lists become tuples. It is in the config so that the file is
    self-contained and can be checked against the frozen recipe (``read_run_config``). Build
    models from ``models.recipes.load_recipe(cfg.run.backbone)``, never from ``cfg.backbone``.
    """

    run: RunMeta
    trainer: TrainerCfg
    precision: PrecisionCfg
    validation: ValidationCfg
    checkpoint: CheckpointCfg
    data: DataCfg
    dataset: DatasetCfg
    arm: ArmCfg
    horizon: HorizonCfg
    backbone: Mapping[str, Any]
    lr: float
    compute_cap_gpu_s: float | None
    heartbeat_s: float


# --------------------------------------------------------------------------- merging


def repo_path(path: Path | str) -> Path:
    """``path`` if absolute, else ``REPO_ROOT / path`` (never the working directory)."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _merge_into(dst: dict, src: Mapping[str, Any], where: str) -> None:
    for key, new in src.items():
        if not isinstance(key, str):
            raise ConfigError(f"{where}{key!r}: config keys must be strings")
        if key not in dst:
            dst[key] = copy.deepcopy(new)
            continue
        old_map, new_map = isinstance(dst[key], Mapping), isinstance(new, Mapping)
        if old_map and new_map:
            _merge_into(dst[key], new, f"{where}{key}.")
        elif old_map or new_map:
            was, now = ("mapping", "value") if old_map else ("value", "mapping")
            raise ConfigError(f"{where}{key}: a later layer replaces a {was} with a {now}")
        else:
            dst[key] = copy.deepcopy(new)  # scalars and lists replace; an explicit None too


def deep_merge(*layers: Mapping[str, Any]) -> dict:
    """Merge ``layers`` left to right into a new dict; the layers are never aliased.

    mapping over mapping recurses; a scalar or list replaces; an explicit ``None`` replaces a
    scalar; an absent key keeps the earlier value; mapping <-> non-mapping is a ``ConfigError``.
    """
    out: dict = {}
    for layer in layers:
        if not isinstance(layer, Mapping):
            raise ConfigError(f"a layer is a {type(layer).__name__}, want a mapping")
        _merge_into(out, layer, "")
    return out


def _load(path: Path, only: str | None = None) -> dict:
    try:
        doc = strict_yaml_load(path)
    except FileNotFoundError:
        raise ConfigError(f"no config file {path}") from None
    except TypeError as e:  # strict_yaml_load's message already names the path
        raise ConfigError(str(e)) from None
    except yaml.YAMLError as e:  # parsed from a string: PyYAML's marks say "<unicode string>"
        raise ConfigError(f"{path}: {e}") from None
    if only is not None and set(doc) != {only}:
        raise ConfigError(f"{path}: top-level keys {sorted(doc)}, want exactly [{only!r}]")
    return doc


def _backbone_block(name: str, root: Path) -> dict:
    """The frozen recipe block, after ``load_recipe``'s checks."""
    if name not in RECIPE_NAMES:
        raise ConfigError(f"unknown backbone {name!r}; want one of {RECIPE_NAMES}")
    try:
        load_recipe(name, root / "backbones")
    except (ValueError, TypeError, OSError, yaml.YAMLError) as e:
        raise ConfigError(f"backbone {name}: {e}") from None
    return _load(root / "backbones" / f"{name}.yaml", "backbone")["backbone"]


def load_layers(dataset: str, backbone: str, arm: str, root: Path = CONFIGS) -> list[dict]:
    """``[base, datasets/X, backbones/Y, arms/Z]``, each strictly loaded; each named layer holds
    exactly its own key, and ``base`` holds none of them."""
    root = repo_path(root)
    if not isinstance(dataset, str) or not _SLUG_RE.fullmatch(dataset):
        raise ConfigError(f"dataset {dataset!r} is not a slug [a-z0-9]+")
    if arm not in ARMS:
        raise ConfigError(f"unknown arm {arm!r}; want one of {ARMS}")
    base = _load(root / "base.yaml")
    if owned := sorted(set(base) & set(OWNED_LAYERS)):
        raise ConfigError(f"{root / 'base.yaml'}: sets {owned}, which belong to their own layers")
    return [
        base,
        _load(root / "datasets" / f"{dataset}.yaml", "dataset"),
        {"backbone": _backbone_block(backbone, root)},
        _load(root / "arms" / f"{arm}.yaml", "arm"),
    ]


def resolve_dict(run_fields: Mapping[str, Any], root: Path = CONFIGS) -> dict:
    """``deep_merge(base, datasets/X, backbones/Y, arms/Z, run_fields)``; X, Y, Z are read from
    ``run_fields["run"]``. The run layer may not set ``dataset``, ``backbone`` or ``arm``."""
    if owned := sorted(set(run_fields) & set(OWNED_LAYERS)):
        raise ConfigError(f"the run layer sets {owned}: those belong to their own layer files")
    run = run_fields.get("run")
    if not isinstance(run, Mapping) or not {"dataset", "backbone", "arm"} <= set(run):
        raise ConfigError("the run layer needs a `run` mapping with dataset, backbone and arm")
    layers = load_layers(run["dataset"], run["backbone"], run["arm"], root)
    return deep_merge(*layers, run_fields)


# --------------------------------------------------------------------------- typing


def _fail(where: str, want: str, v: Any) -> ConfigError:
    return ConfigError(f"{where}: {v!r} ({type(v).__name__}) is not {want}")


def _build(where: str, tp: Any, v: Any) -> Any:
    origin = get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(v, Mapping):
            raise _fail(where, f"a mapping for {tp.__name__}", v)
        names = [f.name for f in dataclasses.fields(tp)]
        if unknown := sorted(map(str, set(v) - set(names))):
            raise ConfigError(f"{where or 'top level'}: unknown key(s) {unknown}")
        if missing := [n for n in names if n not in v]:
            raise ConfigError(f"{where or 'top level'}: missing key(s) {missing}")
        hints = get_type_hints(tp)
        prefix = f"{where}." if where else ""
        return tp(**{n: _build(f"{prefix}{n}", hints[n], v[n]) for n in names})
    if origin in (Union, types.UnionType):
        args = get_args(tp)
        if v is None and type(None) in args:
            return None
        (inner,) = (a for a in args if a is not type(None))
        return _build(where, inner, v)
    if origin is Literal:
        if not any(type(v) is type(a) and v == a for a in get_args(tp)):
            raise _fail(where, f"one of {list(get_args(tp))}", v)
        return v
    if origin is tuple:
        args = get_args(tp)
        if not isinstance(v, list | tuple):
            raise _fail(where, "a list", v)
        if len(args) == 2 and args[1] is Ellipsis:
            args = (args[0],) * len(v)
        if len(v) != len(args):
            raise _fail(where, f"a list of {len(args)}", v)
        return tuple(_build(f"{where}[{i}]", a, x) for i, (a, x) in enumerate(zip(args, v)))
    if origin is Mapping:
        if not isinstance(v, Mapping) or not all(isinstance(k, str) for k in v):
            raise _fail(where, "a mapping with string keys", v)
        # the recipes' own freeze (dicts -> proxies, lists -> tuples), on a plain copy
        return freeze_recipe(_plain(v))
    if tp is bool:
        if type(v) is not bool:
            raise _fail(where, "a bool", v)
        return v
    if tp is int:
        if type(v) is not int:
            raise _fail(where, "an int", v)
        return v
    if tp is float:
        if type(v) not in (int, float) or not math.isfinite(v):
            raise _fail(where, "a finite float", v)
        return float(v)
    if tp is str:
        if type(v) is not str:
            raise _fail(where, "a str", v)
        return v
    raise TypeError(f"{where}: unsupported annotation {tp!r}")  # a schema bug, not a config one


@functools.cache
def _rows() -> tuple[str, ...]:
    return tuple(prediction_rows())


def _check(cfg: RunConfig) -> None:
    """Cross-field identity checks (module docstring, "Strictness")."""
    r = cfg.run
    try:
        rid = parse_run_id(r.run_id)
    except ValueError as e:
        raise ConfigError(f"run.run_id: {e}") from None
    want = (rid.phase, rid.dataset, rid.backbone, rid.arm, rid.seed, rid.suffix)
    got = (r.phase, r.dataset, r.backbone, r.arm, r.seed, r.suffix)
    if got != want:
        raise ConfigError(
            f"run: (phase, dataset, backbone, arm, seed, suffix) = {got}, "
            f"but run_id {r.run_id!r} says {want}"
        )
    if r.suffix not in _KIND_SUFFIXES.get(r.kind, (None,)):
        raise ConfigError(f"run: kind {r.kind!r} does not go with suffix {r.suffix!r}")
    if r.phase == "p1" and r.suffix is None and r.kind != _P1_UNSUFFIXED_KIND.get(r.arm):
        want = _P1_UNSUFFIXED_KIND.get(r.arm, "no P1 kind")
        raise ConfigError(f"run: an unsuffixed p1 {r.arm} run is {want!r}, not {r.kind!r}")
    try:
        cell_int = seed_cell_int(rid, _rows())
    except ValueError as e:
        raise ConfigError(f"run.cell_int: {e}") from None
    if r.cell_int != cell_int:
        raise ConfigError(f"run.cell_int: {r.cell_int}, but the seed key of {rid} is {cell_int}")
    if r.mu_cell not in _rows():
        raise ConfigError(f"run.mu_cell: {r.mu_cell!r} is not a row of the P0 predictions")
    if r.kind == "smoke":
        if not r.pred_init_gain > 0:
            raise ConfigError(f"run.pred_init_gain: {r.pred_init_gain}, want > 0")
    elif (r.pool_slug, r.mu_cell, r.pred_init_gain) != (r.dataset, rid.cell_id, 1.0):
        raise ConfigError(
            f"run: a {r.kind} run has pool_slug = dataset, mu_cell = its own cell "
            f"and pred_init_gain 1.0; got {r.pool_slug!r}, {r.mu_cell!r}, "
            f"{r.pred_init_gain}"
        )
    if cfg.dataset.slug != r.dataset:
        raise ConfigError(f"dataset.slug {cfg.dataset.slug!r} != run.dataset {r.dataset!r}")
    if cfg.backbone.get("name") != r.backbone:
        raise ConfigError(f"backbone.name {cfg.backbone.get('name')!r} != {r.backbone!r}")
    if cfg.arm.name != r.arm:
        raise ConfigError(f"arm.name {cfg.arm.name!r} != run.arm {r.arm!r}")
    t = cfg.trainer
    if not 0 < t.micro_batch <= t.batch or t.batch % t.micro_batch:
        raise ConfigError(f"trainer: micro_batch {t.micro_batch} must divide batch {t.batch}")


def from_dict(d: Mapping[str, Any]) -> RunConfig:
    """Type-check ``d`` against ``RunConfig`` and its parts, then the identity checks."""
    cfg = _build("", RunConfig, d)
    _check(cfg)
    return cfg


def _plain(v: Any) -> Any:
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: _plain(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, Mapping):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_plain(x) for x in v]
    return v


def to_dict(cfg: RunConfig) -> dict:
    """Plain dicts, lists and scalars: ``from_dict``'s inverse and ``dump_yaml``'s input."""
    return _plain(cfg)


def dump_yaml(d: Mapping[str, Any]) -> str:
    """The ONE emitter for generated configs (sorted keys, block style, ASCII)."""
    return yaml.safe_dump(d, sort_keys=True, default_flow_style=False, allow_unicode=False)


def read_run_config(path: Path, *, root: Path = CONFIGS) -> RunConfig:
    """Strictly load a resolved config and type it; its ``backbone`` block must still be the
    frozen ``root/backbones/<bb>.yaml`` block, value for value and type for type."""
    path = repo_path(path)
    cfg = from_dict(_load(path))
    frozen = _backbone_block(cfg.run.backbone, repo_path(root))
    if dump_yaml(to_dict(cfg)["backbone"]) != dump_yaml(frozen):
        raise ConfigError(
            f"{path}: the backbone block differs from the frozen recipe "
            f"configs/backbones/{cfg.run.backbone}.yaml"
        )
    return cfg


def config_hash(path: Path) -> str:
    """sha256-12 of the config file's bytes (05:1005 col 27)."""
    return sha256_file(repo_path(path))[:12]


# --------------------------------------------------------------------------- CLI


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m jepa_mu.runner.resolve",
        description="Re-emit a resolved run config through the one emitter (byte-identical to "
        "what gen_configs wrote). A relative path resolves against the repository root.",
    )
    ap.add_argument("--print", dest="path", type=Path, required=True, metavar="CONFIG")
    args = ap.parse_args(argv)
    try:
        cfg = read_run_config(args.path)
    except (ConfigError, OSError) as e:
        print(f"resolve: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(dump_yaml(to_dict(cfg)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
