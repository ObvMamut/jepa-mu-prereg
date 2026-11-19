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

The one exception to "every key present" is ``_ABSENT_OK``: ``run.amendment`` is absent when it
is None, and ``to_dict`` omits it then (plan R1). P1 configs predate the field, so this keeps
every committed P1 file byte-identical (X0.4).

It also checks the run's identity, because a wrong value there silently changes seeds or data:
the ``run`` fields agree with the run id, ``cell_int`` is ``plan.seed_cell_int``, the kind
matches the suffix, only the smoke pair carries a predictor gain (every other run states 1.0,
05:185), the dataset / backbone / arm blocks are the ones the run id names, and
``trainer.micro_batch`` is an ``-mb`` id's value (256 for every other p1 id).

Grid kinds (``_check_kind``). ``sweep``, ``final``, ``anchor`` and ``rand`` carry their horizon
rules (digest C G-11; plan R2), stated relative to E = ``dataset.epoch_cap`` so a scratch
datasets layer with a short cap stays checkable (R22). Tabular has E null; its schedule is a
G3 time-cap, so the checkable predicate is ``>= TABULAR_CAP_FLOOR``. Every grid config names
its amendment (``run.amendment >= 1``, D G-21); sweep, final and rand run in p2-p5, the anchor
in p6. P1's kinds keep their Phase-2 rules, plus ``hfix: false``.

Two layers (C G-11, D G-11; R20). A grid final's LR and Arm S's cap_S are known only mid-grid,
so the committed (frozen) config carries them as null, and ``configs/derived/{run_id}.json``
supplies them before the run starts. ``required_derived`` says which keys a kind takes;
``read_run_config(path, derived=...)`` types the frozen file (``_check`` applies to that layer),
then merges the derived values and types the result again. ``identity_hash`` covers both files.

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
import hashlib
import json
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
from jepa_mu.runner.plan import (
    ARMS,
    GRID_ANCHORS,
    RunId,
    parse_run_id,
    prediction_rows,
    seed_cell_int,
)
from jepa_mu.train.stopping import p_sweep_epochs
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
# Dotted keys a config file may leave out; absent means None, and ``to_dict`` omits a None (R1).
_ABSENT_OK = frozenset({"run.amendment"})
P1_MICRO_BATCH = 256  # P1 measures at 256 only (D G-9; base.yaml); an -mb id is the fallback

# Grid kinds and where they run. P1's kinds (timing, smoke, shape, s_pilot) are the others.
GRID_KINDS = ("sweep", "final", "anchor", "rand")
# The phases that run the grid cells: sweep, final and Arm R (in-phase with its cell, X2) run
# here. P6 is the anchors only, so it has no sweep, final or anchor R; P7 trains nothing.
CELL_PHASES = ("p2", "p3", "p4", "p5")
ANCHOR_PHASE = "p6"
ANCHOR_LR = 1e-3  # pr:1966: the anchor trains at the base LR, never swept
SWEEP_LRS = {"lrA": 3e-4, "lrB": 1e-3, "lrC": 3e-3}  # C G-9: the point labels, ascending
# The derived layer: values known only mid-grid, null in the frozen layer (R20; D G-11).
DERIVED_KEYS = ("lr", "compute_cap_gpu_s")
_DERIVED_BY_KIND_ARM = {
    ("final", "jepa"): frozenset({"lr"}),  # the P finals' LR, chosen by the P sweep
    ("sweep", "sup"): frozenset({"compute_cap_gpu_s"}),  # cap_S itself (R3); lr is a grid point
    ("final", "sup"): frozenset({"lr", "compute_cap_gpu_s"}),
}


class ConfigError(ValueError):
    """A config layer or a resolved config is malformed, inconsistent or mistyped."""


# --------------------------------------------------------------------------- the schema


@dataclass(frozen=True)
class RunMeta:
    """Who the run is. ``dataset`` names the data files; ``pool_slug`` the tokenizer and
    ``MASK_SPECS`` key; ``mu_cell`` the predictions row ``step0_mu.json`` compares to (smoke:
    ``cifar100pis0020__b1``); ``cell_int`` the seed key's cell slot (ruling R3).

    ``kind: rand`` is Arm R's eval-only child (plan R2). ``amendment`` is the prereg amendment
    that froze the config (grid configs: 1, D G-21; a mid-grid fix is a new config under a new
    amendment, never an edit). It is the one key a file may leave out, and P1 files do (R1)."""

    run_id: str
    phase: str
    kind: Literal["timing", "smoke", "shape", "s_pilot", "sweep", "final", "anchor", "rand"]
    dataset: str
    pool_slug: str
    mu_cell: str
    backbone: str
    arm: str
    seed: int
    suffix: str | None
    cell_int: int
    pred_init_gain: float = 1.0
    amendment: int | None = None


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

    ``lr`` is null in the frozen layer of a grid final and of Arm R (``required_derived``);
    every other kind states it.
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
    lr: float | None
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
        prefix = f"{where}." if where else ""
        if unknown := sorted(map(str, set(v) - set(names))):
            raise ConfigError(f"{where or 'top level'}: unknown key(s) {unknown}")
        if missing := [n for n in names if n not in v and f"{prefix}{n}" not in _ABSENT_OK]:
            raise ConfigError(f"{where or 'top level'}: missing key(s) {missing}")
        for n in names:  # one spelling of None for an optional key: its absence (R1)
            if f"{prefix}{n}" in _ABSENT_OK and n in v and v[n] is None:
                raise ConfigError(f"{prefix}{n}: null; leave the key out instead")
        hints = get_type_hints(tp)
        return tp(**{n: _build(f"{prefix}{n}", hints[n], v[n]) for n in names if n in v})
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


def _check(cfg: RunConfig, *, cells_csv: Path | None = None) -> None:
    """Cross-field identity checks (module docstring, "Strictness"), then the kind's rules.
    ``cells_csv`` reaches ``seed_cell_int``: a G3-swapped cell's position lives there (None:
    ``plan.CELLS_CSV``, resolved there at call time)."""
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
        cell_int = seed_cell_int(rid, _rows(), cells_csv=cells_csv)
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
    if rid.micro_batch is not None and t.micro_batch != rid.micro_batch:
        raise ConfigError(
            f"trainer.micro_batch: {t.micro_batch}, but the -mb id {rid} trains at "
            f"{rid.micro_batch}"
        )
    if rid.phase == "p1" and rid.micro_batch is None and t.micro_batch != P1_MICRO_BATCH:
        raise ConfigError(
            f"trainer.micro_batch: {t.micro_batch}; a p1 id without -mb trains at "
            f"{P1_MICRO_BATCH} (the fallback is an -mb{t.micro_batch} id)"
        )
    if r.amendment is not None and r.amendment < 1:
        raise ConfigError(f"run.amendment: {r.amendment}, want >= 1 (no amendment: leave it out)")
    _check_kind(cfg, rid)


def _need(rule: str, ok: bool, what: str) -> None:
    if not ok:
        raise ConfigError(f"{rule}: {what}")


def _grid_rule(cfg: RunConfig) -> str:
    """The rule name a grid config's errors carry: P/S final, P/S sweep, anchor, rand."""
    r = cfg.run
    if r.kind in ("sweep", "final"):
        return f"{'P' if r.arm == 'jepa' else 'S'} {r.kind}"
    return r.kind


def _check_kind(cfg: RunConfig, rid: RunId) -> None:
    """Each kind's horizon and value rules (digest C G-11, plan R2), relative to E =
    ``dataset.epoch_cap`` (R22). A tabular E is null: its cap is G3's time-cap, so the checkable
    form of "schedule = E" there is "schedule >= TABULAR_CAP_FLOOR" (``tabular_time_cap`` never
    gives less). Errors start with the rule's name, then the field, e.g. ``P final: lr ...``."""
    # Function-level, as run.py does for resolve: budget is a higher-level module, and an
    # import at the top would turn any later budget -> resolve import into a cycle.
    from jepa_mu.runner.budget import TABULAR_CAP_FLOOR

    r, h, e_cap = cfg.run, cfg.horizon, cfg.dataset.epoch_cap
    if (r.kind == "rand") != (r.arm == "rand"):  # Arm R is exactly kind rand (R2)
        raise ConfigError(
            f"rand: run.arm {r.arm!r} with run.kind {r.kind!r}; Arm R is the rand kind on "
            f"the rand arm, and nothing else is"
        )
    if r.kind not in GRID_KINDS:
        # P1's kinds keep their Phase-2 rules: a stated float lr (the widened type must not
        # admit a null there) and no seed-0 continuation.
        _need(r.kind, not h.hfix, "horizon.hfix is true; the seed-0 continuation is grid-only")
        _need(r.kind, cfg.lr is not None, "lr is null; this kind states its lr")
        return
    rule = _grid_rule(cfg)
    need = functools.partial(_need, rule)
    phases = (ANCHOR_PHASE,) if r.kind == "anchor" else CELL_PHASES
    need(r.phase in phases, f"run.phase {r.phase!r}, want one of {phases}")
    # D G-21 (R-T2b): every grid config is frozen under an amendment; P1's kinds never are
    need(
        r.amendment is not None and r.amendment >= 1,
        f"run.amendment = {r.amendment}, want >= 1 (D G-21: a grid config names its amendment)",
    )
    need(h.max_steps is None, f"horizon.max_steps = {h.max_steps}, want null")
    if r.kind == "anchor":  # the anchor's E is cifar100's 200, never null
        sched_ok, sched_want = h.schedule_epochs == e_cap, f"dataset.epoch_cap = {e_cap}"
    elif e_cap is None:
        sched_ok = h.schedule_epochs >= TABULAR_CAP_FLOOR
        sched_want = f">= {TABULAR_CAP_FLOOR} (tabular: E is null, the time-cap floor)"
    else:
        sched_ok, sched_want = h.schedule_epochs == e_cap, f"dataset.epoch_cap = {e_cap}"
    sched = f"horizon.schedule_epochs = {h.schedule_epochs}, want {sched_want}"
    max_is = f"horizon.max_epochs = {h.max_epochs}, want"
    lr_is, cap_is = f"lr = {cfg.lr}, want", f"compute_cap_gpu_s = {cfg.compute_cap_gpu_s}, want"
    derived = "null (the derived layer supplies it)"

    def seed0_continuation() -> None:
        # R-T2a, the P final and the anchor: hfix => seed 0 (C §6 item 15), and seed 0 without
        # hfix => amendment >= 2. Ladder item 3 drops the seed-0 continuation by amendment (C G-15;
        # 05:1052-1054; Task 23's drop_continuation(..., amendment=N)); amendment 1 freezes it on.
        need(
            not h.hfix or r.seed == 0,
            f"horizon.hfix is true at seed {r.seed}; only seed 0 continues (C §6 item 15)",
        )
        need(
            h.hfix or r.seed != 0 or r.amendment >= 2,
            f"horizon.hfix is false at seed 0 under amendment {r.amendment}; dropping the "
            f"continuation is ladder item 3, from amendment 2 on (C G-15)",
        )

    if rule == "P final":
        need(sched_ok, sched)
        need(h.max_epochs == h.schedule_epochs, f"{max_is} horizon.schedule_epochs")
        need(h.plateau_stop, "horizon.plateau_stop is false, want true")
        seed0_continuation()
        need(cfg.lr is None, f"{lr_is} {derived}")
        need(cfg.compute_cap_gpu_s is None, f"{cap_is} null (Arm P has no compute cap)")
    elif rule == "S final":
        need(sched_ok, sched)
        need(h.max_epochs == 3 * h.schedule_epochs, f"{max_is} 3 x schedule_epochs")
        need(h.plateau_stop, "horizon.plateau_stop is false, want true")
        need(not h.hfix, "horizon.hfix is true, want false (Arm S has no continuation)")
        need(cfg.lr is None, f"{lr_is} {derived}")
        need(cfg.compute_cap_gpu_s is None, f"{cap_is} {derived}")
    elif r.kind == "sweep":
        need(sched_ok, sched)
        if r.arm == "jepa":
            want_max = p_sweep_epochs(h.schedule_epochs)
            need(h.max_epochs == want_max, f"{max_is} ceil(schedule / 4) = {want_max}")
        else:
            need(h.max_epochs == 3 * h.schedule_epochs, f"{max_is} 3 x schedule_epochs")
        need(not h.plateau_stop, "horizon.plateau_stop is true; a sweep is read at truncation")
        need(not h.hfix, "horizon.hfix is true, want false")
        need(r.seed == 0, f"run.seed {r.seed}; sweeps run at seed 0")
        lr = SWEEP_LRS[r.suffix]
        need(cfg.lr == lr, f"lr = {cfg.lr}, but point {r.suffix} is {lr} (C G-9)")
        cap_want = derived if r.arm == "sup" else "null (Arm P has no compute cap)"
        need(cfg.compute_cap_gpu_s is None, f"{cap_is} {cap_want}")
    elif rule == "anchor":
        need(r.arm == "jepa", f"run.arm {r.arm!r}, want jepa (the anchor trains Arm P only)")
        need(rid.cell_id in GRID_ANCHORS, f"cell {rid.cell_id} is not one of {GRID_ANCHORS}")
        need(sched_ok, sched)
        need(h.max_epochs == h.schedule_epochs, f"{max_is} horizon.schedule_epochs")
        need(h.plateau_stop, "horizon.plateau_stop is false, want true (the P protocol)")
        seed0_continuation()
        need(cfg.lr == ANCHOR_LR, f"{lr_is} {ANCHOR_LR} (never swept)")
        need(cfg.compute_cap_gpu_s is None, f"{cap_is} null (Arm P has no compute cap)")
    else:  # rand: an eval-only child that trains nothing (R2)
        need(cfg.lr is None, f"{lr_is} null (Arm R trains nothing)")
        need(cfg.compute_cap_gpu_s is None, f"{cap_is} null")
        need(sched_ok, sched)
        need(h.max_epochs == 0, f"{max_is} 0")
        need(not h.plateau_stop, "horizon.plateau_stop is true, want false")
        need(not h.hfix, "horizon.hfix is true, want false")


def required_derived(cfg: RunConfig) -> frozenset[str]:
    """The ``DERIVED_KEYS`` this config's derived file holds, by kind and arm (R20; D G-11):
    P final {lr}; S sweep {compute_cap_gpu_s}; S final {lr, compute_cap_gpu_s}; P sweep, anchor,
    rand and every P1 kind none. Never "the fields that are null": a P final's
    ``compute_cap_gpu_s`` is null by design and is not derived."""
    return _DERIVED_BY_KIND_ARM.get((cfg.run.kind, cfg.run.arm), frozenset())


def derived_path(run_id: str, root: Path = REPO_ROOT) -> Path:
    """``root/configs/derived/{run_id}.json``, the run's derived layer (written once, mid-grid,
    by ``runner.sweep``). ``run_id`` must be a run id, so the path cannot leave that folder."""
    try:
        parse_run_id(run_id)
    except (ValueError, TypeError) as e:
        raise ConfigError(f"derived_path: {e}") from None
    return repo_path(root) / "configs" / "derived" / f"{run_id}.json"


def merge_derived(
    cfg: Mapping[str, Any], derived: Mapping[str, Any], *, required: frozenset[str]
) -> dict:
    """``cfg`` (a frozen config dict) with ``derived``'s values filled in, as a new dict.

    ``set(derived)`` must equal ``required`` (from ``required_derived``), every key one of
    ``DERIVED_KEYS``, every target null in ``cfg`` (a derived value fills a frozen null and
    never overrides a frozen value), and every value a finite number > 0. Anything else is a
    ``ConfigError``.
    """
    if not isinstance(derived, Mapping):
        raise ConfigError(f"derived layer: a {type(derived).__name__}, want a mapping")
    if extra := sorted(map(str, set(required) - set(DERIVED_KEYS))):
        raise ConfigError(f"derived layer: {extra} are not derived keys {DERIVED_KEYS}")
    if set(derived) != set(required):
        raise ConfigError(
            f"derived layer: keys {sorted(map(str, derived))}, want exactly {sorted(required)} "
            f"for this kind (R20)"
        )
    out = copy.deepcopy(dict(cfg))
    for key in sorted(required):
        if key not in out or out[key] is not None:
            raise ConfigError(
                f"derived layer: {key} is {out.get(key, '<absent>')!r} in the frozen layer; a "
                f"derived value fills a frozen null only"
            )
        v = derived[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
            raise ConfigError(f"derived layer: {key} = {v!r}, want a finite number > 0")
        out[key] = v
    return out


def _no_constant(name: str) -> Any:
    raise ConfigError(f"{name} is not a derived value")


def _unique_keys(items: list[tuple[str, Any]]) -> dict:
    out: dict = {}
    for k, v in items:
        if k in out:
            raise ConfigError(f"key {k!r} appears twice")
        out[k] = v
    return out


def _load_derived(path: Path) -> dict:
    """A derived file: one JSON object, no repeated key, no NaN/Infinity."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"no derived file {path}") from None
    try:
        doc = json.loads(text, object_pairs_hook=_unique_keys, parse_constant=_no_constant)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None
    except ConfigError as e:
        raise ConfigError(f"{path}: {e}") from None
    if not isinstance(doc, dict):
        raise ConfigError(f"{path}: a JSON {type(doc).__name__}, want an object")
    return doc


def from_dict(d: Mapping[str, Any], *, cells_csv: Path | None = None) -> RunConfig:
    """Type-check ``d`` (a frozen layer) against ``RunConfig`` and its parts, then the identity
    and kind checks. ``cells_csv`` is where ``_check`` reads grid positions from (G3's file)."""
    cfg = _build("", RunConfig, d)
    _check(cfg, cells_csv=cells_csv)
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
    """Plain dicts, lists and scalars: ``from_dict``'s inverse and ``dump_yaml``'s input. A None
    ``_ABSENT_OK`` key is left out, as the file spells it (R1)."""
    d = _plain(cfg)
    for dotted in _ABSENT_OK:
        *head, last = dotted.split(".")
        node = d
        for k in head:
            node = node[k]
        if node[last] is None:
            del node[last]
    return d


def dump_yaml(d: Mapping[str, Any]) -> str:
    """The ONE emitter for generated configs (sorted keys, block style, ASCII)."""
    return yaml.safe_dump(d, sort_keys=True, default_flow_style=False, allow_unicode=False)


def read_run_config(
    path: Path,
    *,
    root: Path = CONFIGS,
    derived: Path | None = None,
    cells_csv: Path | None = None,
) -> RunConfig:
    """Strictly load a resolved config and type it; its ``backbone`` block must still be the
    frozen ``root/backbones/<bb>.yaml`` block, value for value and type for type.

    That types the frozen layer, with every ``_check`` rule (``cells_csv`` reaches the grid
    positions). With ``derived`` (a derived file, e.g. ``derived_path(run_id)``), its values
    are merged by ``merge_derived`` against ``required_derived`` and the result typed again: a
    derived file for a kind that takes none is refused, never ignored. Without it, a grid
    final's ``lr`` is None, and whoever trains it must refuse that.
    """
    path = repo_path(path)
    doc = _load(path)
    cfg = from_dict(doc, cells_csv=cells_csv)
    frozen = _backbone_block(cfg.run.backbone, repo_path(root))
    if dump_yaml(to_dict(cfg)["backbone"]) != dump_yaml(frozen):
        raise ConfigError(
            f"{path}: the backbone block differs from the frozen recipe "
            f"configs/backbones/{cfg.run.backbone}.yaml"
        )
    if derived is not None:
        values = _load_derived(repo_path(derived))
        try:
            merged = merge_derived(doc, values, required=required_derived(cfg))
        except ConfigError as e:
            raise ConfigError(f"{repo_path(derived)}: {e}") from None
        # The frozen layer passed _check; the merge changed only `required` keys, each from a
        # frozen null to a positive finite number, so typing again is all that is left.
        cfg = _build("", RunConfig, merged)
    return cfg


def config_hash(path: Path) -> str:
    """sha256-12 of the config file's bytes (05:1005 col 27)."""
    return sha256_file(repo_path(path))[:12]


def identity_hash(config_path: Path, derived: Path | None = None) -> str:
    """The run's config identity. Without a derived file it is ``config_hash`` (so every P1,
    P sweep, anchor and rand identity is the frozen file's, unchanged); with one it is
    sha256-12 of ``frozen bytes + b"\\0" + derived bytes`` (C G-11), so a changed derived value
    is a different identity."""
    if derived is None:
        return config_hash(config_path)
    blob = repo_path(config_path).read_bytes() + b"\0" + repo_path(derived).read_bytes()
    return hashlib.sha256(blob).hexdigest()[:12]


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
