"""Config layers and the typed resolver (05 §3, 06 §3; digest 05 §1.4).

The resolver deep-merges ``base <- datasets/X <- backbones/Y <- arms/Z <- run fields`` into one
flat dict, checks it against frozen dataclasses (unknown, missing or mistyped keys are errors at
resolve time, not at hour 3 of a run) and emits it through one YAML emitter, so that
``--print`` reproduces a generated file byte for byte.

Phase 3 (digest C G-11, D G-11/G-21; plan R1, R2, R20, R22): the grid kinds' ``_check`` rules,
``run.amendment`` (absent when None, so P1 bytes are unchanged), Arm R's ``kind: rand``, and the
two-layer freeze (a frozen config with null ``lr``/``compute_cap_gpu_s`` plus a derived file).
"""

import copy
import dataclasses
import hashlib
import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from fixtures.cells import write_cells

from jepa_mu.models.recipes import strict_yaml_load
from jepa_mu.runner import plan
from jepa_mu.runner.p1 import P1_SLOTS, p1a_runs, p1b_runs, run_fields, steps_per_epoch
from jepa_mu.runner.plan import (
    GRID_CELLS_PRE_G3,
    parse_run_id,
    prediction_rows,
    seed_cell_int,
)
from jepa_mu.runner.resolve import (
    CONFIGS,
    DERIVED_KEYS,
    SWEEP_LRS,
    ConfigError,
    RunConfig,
    config_hash,
    deep_merge,
    derived_path,
    dump_yaml,
    from_dict,
    identity_hash,
    load_layers,
    merge_derived,
    read_run_config,
    required_derived,
    resolve_dict,
    to_dict,
)
from jepa_mu.utils.hashing import canonical_json, sha256_file

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "configs" / "runs"
SMOKE_PAIR = REPO / "prereg" / "mu-v1" / "smoke_pair.json"


@pytest.fixture(scope="module")
def spe() -> dict[str, int]:
    return {s: steps_per_epoch(s) for s in (*P1_SLOTS, "cifar100")}


@pytest.fixture(scope="module")
def runs(spe):
    pair = json.loads(SMOKE_PAIR.read_text(encoding="utf-8"))
    return {str(r.run_id): r for r in p1a_runs(pair, spe)}


@pytest.fixture(scope="module")
def rows():
    return prediction_rows()


@pytest.fixture
def valid(runs, rows) -> dict:
    """A resolved dict that ``from_dict`` accepts: the b2 jepa shape run on forda."""
    return resolve_dict(run_fields(runs["p1-forda-b2-jepa-s0-shape"], rows))


# --------------------------------------------------------------------------- deep_merge


def test_deep_merge_semantics():
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}
    assert deep_merge({"a": [1, 2, 3]}, {"a": [4]}) == {"a": [4]}  # lists replace
    assert deep_merge({"a": 1, "b": 2}, {"a": None}) == {"a": None, "b": 2}  # explicit None
    assert deep_merge({"a": 1, "b": 2}, {}) == {"a": 1, "b": 2}  # absent keeps
    assert deep_merge({"a": {"x": 1}}, {"b": 2}, {"a": {"z": 3}}) == {"a": {"x": 1, "z": 3}, "b": 2}
    with pytest.raises(ConfigError, match="a"):
        deep_merge({"a": {"x": 1}}, {"a": 5})  # dict -> scalar
    with pytest.raises(ConfigError):
        deep_merge({"a": 5}, {"a": {"x": 1}})  # scalar -> dict
    with pytest.raises(ConfigError):
        deep_merge({"a": {"x": 1}}, {"a": None})  # None is a scalar too


def test_deep_merge_copies():
    base = {"a": {"x": [1, 2]}}
    out = deep_merge(base, {"b": {"y": 1}})
    out["a"]["x"].append(3)
    out["b"]["y"] = 2
    assert base == {"a": {"x": [1, 2]}}  # the layers are never aliased into the result


# --------------------------------------------------------------------------- from_dict


def _set(d: dict, dotted: str, value) -> dict:
    d = copy.deepcopy(d)
    *head, last = dotted.split(".")
    node = d
    for k in head:
        node = node[k]
    node[last] = value
    return d


def _drop(d: dict, dotted: str) -> dict:
    d = copy.deepcopy(d)
    *head, last = dotted.split(".")
    node = d
    for k in head:
        node = node[k]
    del node[last]
    return d


def test_from_dict_accepts_the_resolved_dict(valid):
    cfg = from_dict(valid)
    assert isinstance(cfg, RunConfig)
    assert cfg.run.run_id == "p1-forda-b2-jepa-s0-shape"
    assert cfg.trainer.betas == (0.9, 0.999)
    assert type(cfg.checkpoint.min_interval_s) is float  # YAML `600` is an int; the field is float
    assert to_dict(cfg) == to_dict(from_dict(to_dict(cfg)))


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: _set(d, "trainer.momentum", 0.9),  # unknown nested key
        lambda d: _set(d, "extra", 1),  # unknown top-level key
        lambda d: _drop(d, "trainer.eps"),  # missing nested key
        lambda d: _drop(d, "heartbeat_s"),  # missing top-level key
        lambda d: _drop(d, "run.pred_init_gain"),  # a dataclass default does not excuse it
        lambda d: _set(d, "lr", "3e-4"),  # what PyYAML gives for `lr: 3e-4`
        lambda d: _set(d, "trainer.batch", True),  # bool is not an int
        lambda d: _set(d, "trainer.batch", 256.0),
        lambda d: _set(d, "precision.tf32", 0),  # int is not a bool
        lambda d: _set(d, "precision.autocast_dtype", "float16"),  # Literal
        lambda d: _set(d, "trainer.betas", [0.9]),  # fixed-length tuple
        lambda d: _set(d, "checkpoint.force_epochs", [10, "20"]),
        lambda d: _set(d, "lr", float("nan")),
        lambda d: _set(d, "trainer", 5),
        lambda d: _set(d, "dataset.domain", "image"),
    ],
)
def test_from_dict_rejects(valid, edit):
    with pytest.raises(ConfigError):
        from_dict(edit(valid))


def test_from_dict_rejects_str_float_from_yaml(valid):
    text = dump_yaml(valid).replace("lr: 0.001\n", "lr: 3e-4\n")
    assert "lr: 3e-4\n" in text
    loaded = yaml.safe_load(text)
    assert loaded["lr"] == "3e-4"  # the PyYAML trap the type check exists for
    with pytest.raises(ConfigError, match="lr"):
        from_dict(loaded)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: _set(d, "run.run_id", "p1-forda-b2-jepa-s0"),  # id disagrees with suffix/kind
        lambda d: _set(d, "run.seed", 1),  # id says s0
        lambda d: _set(d, "run.cell_int", 1009),  # forda__b2 is 1000 + its predictions row
        lambda d: _set(d, "run.pred_init_gain", 10.0),  # only the smoke pair carries a gain
        lambda d: _set(d, "run.kind", "timing"),  # a -shape run is a shape run
        lambda d: _set(d, "run.mu_cell", "forda__b1"),
        lambda d: _set(d, "run.pool_slug", "cifar100"),
        lambda d: _set(d, "dataset.slug", "elecdev"),
        lambda d: _set(d, "arm.name", "sup"),
        lambda d: _set(d, "trainer.micro_batch", 100),  # must divide the batch
    ],
)
def test_from_dict_rejects_inconsistent_identity(valid, edit):
    with pytest.raises(ConfigError):
        from_dict(edit(valid))


def test_unsuffixed_p1_kind_follows_the_arm(runs, rows, spe):
    # an unsuffixed p1 run is the jepa timing run or the sup S pilot, nothing else
    timing = resolve_dict(run_fields(runs["p1-forda-b1-jepa-s0"], rows))
    caps = {"adult": 57, "helena": 60, "jannis": 52}
    pilot = resolve_dict(run_fields(p1b_runs(caps, spe)[0], rows))
    assert pilot["run"]["run_id"] == "p1-forda-b1-sup-s0"
    assert from_dict(timing).run.kind == "timing" and from_dict(pilot).run.kind == "s_pilot"
    for d, wrong in ((timing, "s_pilot"), (timing, "final"), (pilot, "timing"), (pilot, "anchor")):
        with pytest.raises(ConfigError, match="unsuffixed p1"):
            from_dict(_set(d, "run.kind", wrong))


def test_file_errors_name_the_path_once(tmp_path):
    p = tmp_path / "bad.yaml"
    for text in ("- 1\n", "a: [\n"):  # not a mapping; a YAML syntax error
        p.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError) as e:
            read_run_config(p)
        assert str(e.value).count(str(p)) == 1, str(e.value)


def test_runconfig_frozen(valid):
    cfg = from_dict(valid)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.lr = 3e-4
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.trainer.batch = 128
    with pytest.raises(TypeError):
        cfg.backbone["d_fam"] = 64
    with pytest.raises(TypeError):
        cfg.backbone["init"]["pred_proj"]["std"] = 1.0
    assert isinstance(cfg.backbone["trunk"]["dilation_ts"], tuple)


# --------------------------------------------------------------------------- layers


def test_backbone_layer_untouched(runs, rows, tmp_path):
    frozen = strict_yaml_load(REPO / "configs" / "backbones" / "b2.yaml")["backbone"]
    fields = run_fields(runs["p1-forda-b2-jepa-s0-shape"], rows)
    resolved = resolve_dict(fields)
    assert resolved["backbone"] == frozen
    assert to_dict(from_dict(resolved))["backbone"] == frozen
    for key in ("backbone", "dataset", "arm"):  # each belongs to its own layer file only
        with pytest.raises(ConfigError, match=key):
            resolve_dict({**fields, key: {"name": "x"}})
    # a config file whose backbone block was edited is refused on read
    edited = _set(resolved, "backbone.pred_depth", 2)
    path = tmp_path / "edited.yaml"
    path.write_text(dump_yaml(to_dict(from_dict(edited))), encoding="utf-8")
    with pytest.raises(ConfigError, match="backbone"):
        read_run_config(path)
    retyped = _set(resolved, "backbone.init.pred_proj.a", -2)  # int where the recipe has -2.0
    path.write_text(dump_yaml(to_dict(from_dict(retyped))), encoding="utf-8")
    with pytest.raises(ConfigError, match="backbone"):
        read_run_config(path)


def test_load_layers():
    layers = load_layers("forda", "b1", "jepa")
    assert [sorted(layer) for layer in layers[1:]] == [["dataset"], ["backbone"], ["arm"]]
    assert {"trainer", "precision", "validation", "checkpoint", "data"} <= set(layers[0])
    with pytest.raises(ConfigError, match="nosuch"):
        load_layers("nosuch", "b1", "jepa")
    with pytest.raises(ConfigError):
        load_layers("forda", "b4", "jepa")
    with pytest.raises(ConfigError):
        load_layers("../forda", "b1", "jepa")


def test_load_layers_rejects_foreign_keys(tmp_path):
    root = tmp_path / "configs"
    for sub in ("datasets", "backbones", "arms"):
        (root / sub).mkdir(parents=True)
    for name in ("base.yaml", "datasets/forda.yaml", "backbones/b1.yaml", "arms/jepa.yaml"):
        (root / name).write_bytes((REPO / "configs" / name).read_bytes())
    load_layers("forda", "b1", "jepa", root)
    ds = root / "datasets" / "forda.yaml"
    ds.write_text(ds.read_text(encoding="utf-8") + "trainer: {batch: 128}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="trainer"):
        load_layers("forda", "b1", "jepa", root)


# --------------------------------------------------------------------------- emitter and CLI


def test_dump_yaml_floats_round_trip(valid):
    d = _set(valid, "lr", 3e-4)
    text = dump_yaml(to_dict(from_dict(d)))
    assert "lr: 0.0003\n" in text
    assert "eps: 1.0e-08\n" in text  # PyYAML only reads "1.0e-08" (with the dot) as a float
    assert "pred_init_gain: 1.0\n" in text
    assert from_dict(yaml.safe_load(text)) == from_dict(d)


def _committed() -> list[Path]:
    paths = sorted(RUNS.glob("p1-*.yaml"))
    assert len(paths) >= 51
    return paths


def test_print_roundtrip():
    paths = _committed()
    for p in paths:
        assert dump_yaml(to_dict(read_run_config(p))).encode() == p.read_bytes(), p.name
    for p in paths:
        r = subprocess.run(
            [sys.executable, "-I", "-m", "jepa_mu.runner.resolve", "--print", str(p)],
            capture_output=True,
            check=False,
            timeout=60,
        )
        assert r.returncode == 0, r.stderr.decode()
        assert r.stdout == p.read_bytes(), p.name


def test_print_refuses_a_bad_config(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("lr: 3e-4\n", encoding="utf-8")
    r = subprocess.run(
        [sys.executable, "-I", "-m", "jepa_mu.runner.resolve", "--print", str(bad)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert r.returncode == 1
    assert r.stdout == ""
    assert "missing" in r.stderr or "lr" in r.stderr


def test_read_run_config_ignores_cwd(tmp_path, monkeypatch):
    p = _committed()[0]
    monkeypatch.chdir(tmp_path)  # a run child's cwd is its run directory
    assert read_run_config(p).run.run_id == p.stem
    assert read_run_config(p.relative_to(REPO)).run.run_id == p.stem


def test_config_hash():
    p = _committed()[0]
    assert config_hash(p) == sha256_file(p)[:12]
    assert len(config_hash(p)) == 12


# --------------------------------------------------------------------------- P1 bytes (X0.4)


def test_amendment_absent_and_p1_round_trip():
    # R1: run.amendment is absent when None, so every committed P1 config is byte-identical
    for p in _committed():
        doc = strict_yaml_load(p)
        assert "amendment" not in doc["run"], p.name
        cfg = from_dict(doc)
        assert cfg.run.amendment is None
        assert "amendment" not in to_dict(cfg)["run"]
        assert dump_yaml(to_dict(cfg)).encode() == p.read_bytes(), p.name


def test_p1_kinds_unchanged(runs, rows, valid):
    # P1 kinds keep a float lr (the widened type must not admit a null) and never take hfix
    with pytest.raises(ConfigError, match="lr"):
        from_dict(_set(valid, "lr", None))
    with pytest.raises(ConfigError, match="hfix"):
        from_dict(_set(valid, "horizon.hfix", True))
    timing = resolve_dict(run_fields(runs["p1-forda-b1-jepa-s0"], rows))
    with pytest.raises(ConfigError, match="hfix"):
        from_dict(_set(timing, "horizon.hfix", True))
    for edit in (  # amendment: an int >= 1 when present; null is spelled by leaving it out
        lambda d: _set(d, "run.amendment", None),
        lambda d: _set(d, "run.amendment", 0),
        lambda d: _set(d, "run.amendment", True),
        lambda d: _set(d, "run.amendment", "1"),
    ):
        with pytest.raises(ConfigError, match="amendment"):
            from_dict(edit(valid))


def test_mb_id_micro_batch(runs, rows):
    # C G-14: an mb id trains at its own micro-batch; a p1 id without one at 256
    timing = resolve_dict(run_fields(runs["p1-forda-b1-jepa-s0"], rows))
    assert from_dict(timing).trainer.micro_batch == 256
    with pytest.raises(ConfigError, match="micro_batch"):
        from_dict(_set(timing, "trainer.micro_batch", 128))
    mb = _set(_set(timing, "run.run_id", "p1-forda-b1-jepa-s0-mb128"), "trainer.micro_batch", 128)
    cfg = from_dict(mb)
    assert (cfg.run.kind, cfg.run.cell_int) == ("timing", 1035)  # inherits kind and seed key
    for wrong in (256, 64):
        with pytest.raises(ConfigError, match="micro_batch"):
            from_dict(_set(mb, "trainer.micro_batch", wrong))
    shape = resolve_dict(run_fields(runs["p1-forda-b2-sup-s0-shape"], rows))
    mb64 = _set(
        _set(shape, "run.run_id", "p1-forda-b2-sup-s0-shape-mb64"), "trainer.micro_batch", 64
    )
    assert from_dict(mb64).run.kind == "shape"


# --------------------------------------------------------------------------- grid configs


@pytest.fixture(scope="module")
def no_cells(tmp_path_factory) -> Path:
    """A ``cells.csv`` path that does not exist: the pre-G3 positions, whatever the repo holds."""
    return tmp_path_factory.mktemp("nocells") / "cells.csv"


def _grid(
    run_id: str,
    kind: str,
    *,
    schedule: int,
    max_epochs: int,
    plateau: bool,
    hfix: bool,
    lr: float | None,
    cap: float | None = None,
    amendment: int | None = 1,
    max_steps: int | None = None,
    cells_csv: Path,
    root: Path = CONFIGS,
) -> dict:
    """A grid run's resolved frozen layer, as the G3 generator writes it (D G-21: amendment 1)."""
    rid = parse_run_id(run_id)
    run = {
        "run_id": run_id,
        "phase": rid.phase,
        "kind": kind,
        "dataset": rid.dataset,
        "pool_slug": rid.dataset,
        "mu_cell": rid.cell_id,
        "backbone": rid.backbone,
        "arm": rid.arm,
        "seed": rid.seed,
        "suffix": rid.suffix,
        "cell_int": seed_cell_int(rid, cells_csv=cells_csv),
        "pred_init_gain": 1.0,
    }
    if amendment is not None:
        run["amendment"] = amendment
    horizon = {
        "schedule_epochs": schedule,
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "plateau_stop": plateau,
        "hfix": hfix,
    }
    fields = {"run": run, "lr": lr, "compute_cap_gpu_s": cap, "horizon": horizon}
    return resolve_dict(fields, root)


def _kw(schedule: int, max_epochs: int, plateau: bool, hfix: bool, lr: float | None) -> dict:
    return {
        "schedule": schedule,
        "max_epochs": max_epochs,
        "plateau": plateau,
        "hfix": hfix,
        "lr": lr,
    }


# One valid frozen layer per rule: forda (E = 300) and the cifar100 anchor (E = 200).
EXEMPLARS = {
    "P final": ("p2-forda-b1-jepa-s0", "final", _kw(300, 300, True, True, None)),
    "S final": ("p2-forda-b1-sup-s0", "final", _kw(300, 900, True, False, None)),
    "P sweep": ("p2-forda-b1-jepa-s0-lrB", "sweep", _kw(300, 75, False, False, 1e-3)),
    "S sweep": ("p2-forda-b1-sup-s0-lrA", "sweep", _kw(300, 900, False, False, 3e-4)),
    "anchor": ("p6-cifar100-b1-jepa-s0", "anchor", _kw(200, 200, True, True, 1e-3)),
    "rand": ("p2-forda-b1-rand-s0", "rand", _kw(300, 0, False, False, None)),
}


@pytest.fixture(scope="module")
def build(no_cells):
    def b(rule: str, run_id: str | None = None, kind: str | None = None, **over) -> dict:
        rid, k, kw = EXEMPLARS[rule]
        return _grid(run_id or rid, kind or k, **{**kw, **over}, cells_csv=no_cells)

    return b


# (rule, the field its error names, run id override, kind override, field overrides)
REFUSED = [
    ("P final", "horizon.schedule_epochs", None, None, {"schedule": 299, "max_epochs": 299}),
    ("P final", "horizon.max_epochs", None, None, {"max_epochs": 299}),
    ("P final", "horizon.plateau_stop", None, None, {"plateau": False}),
    ("P final", "horizon.hfix", "p2-forda-b1-jepa-s1", None, {"hfix": True}),  # C §6 item 15
    ("P final", "horizon.hfix", None, None, {"hfix": False}),  # ladder item 3 at amendment 1
    ("P final", "lr", None, None, {"lr": 1e-3}),  # the finals' LR is derived
    ("P final", "run.amendment", None, None, {"amendment": None}),
    ("P final", "compute_cap_gpu_s", None, None, {"cap": 1000.0}),
    ("P final", "horizon.max_steps", None, None, {"max_steps": 100}),
    ("P final", "run.phase", "p6-forda-b1-jepa-s0", None, {}),  # P6 is anchors only
    ("S final", "run.phase", "p7-forda-b1-sup-s0", None, {}),  # P7 trains nothing
    ("S final", "run.amendment", None, None, {"amendment": None}),  # D G-21, every grid kind
    ("S final", "horizon.schedule_epochs", None, None, {"schedule": 299, "max_epochs": 897}),
    ("S final", "horizon.max_epochs", None, None, {"max_epochs": 600, "cap": 1000.0}),  # item 15
    ("S final", "horizon.plateau_stop", None, None, {"plateau": False}),
    ("S final", "horizon.hfix", None, None, {"hfix": True}),
    ("S final", "lr", None, None, {"lr": 1e-3}),
    ("S final", "compute_cap_gpu_s", None, None, {"cap": 1000.0}),  # cap_S is derived
    ("P sweep", "run.phase", "p1-forda-b1-jepa-s0-lrB", None, {}),  # P1 has no sweep
    ("P sweep", "run.phase", "p6-forda-b1-jepa-s0-lrB", None, {}),
    ("P sweep", "run.amendment", None, None, {"amendment": None}),
    ("P sweep", "horizon.schedule_epochs", None, None, {"schedule": 75}),  # full-cap schedule
    ("P sweep", "horizon.max_epochs", None, None, {"max_epochs": 300}),
    ("P sweep", "horizon.plateau_stop", None, None, {"plateau": True}),
    ("P sweep", "horizon.hfix", None, None, {"hfix": True}),
    ("P sweep", "run.seed", "p2-forda-b1-jepa-s2-lrB", None, {}),  # C §6 item 15
    ("P sweep", "lr", None, None, {"lr": 3e-4}),  # lrB with lr 3e-4: C §6 item 15
    ("P sweep", "compute_cap_gpu_s", None, None, {"cap": 250.0}),
    ("S sweep", "run.phase", "p7-forda-b1-sup-s0-lrA", None, {}),
    ("S sweep", "run.amendment", None, None, {"amendment": None}),
    ("S sweep", "horizon.schedule_epochs", None, None, {"schedule": 75, "max_epochs": 225}),
    ("S sweep", "horizon.max_epochs", None, None, {"max_epochs": 75}),
    ("S sweep", "horizon.plateau_stop", None, None, {"plateau": True}),
    ("S sweep", "horizon.hfix", None, None, {"hfix": True}),
    ("S sweep", "run.seed", "p2-forda-b1-sup-s1-lrA", None, {}),
    ("S sweep", "lr", None, None, {"lr": 1e-3}),
    ("S sweep", "compute_cap_gpu_s", None, None, {"cap": 1000.0}),  # derived: cap_S (R3)
    ("anchor", "run.phase", "p5-cifar100-b1-jepa-s0", None, {}),
    ("anchor", "run.arm", "p6-cifar100-b1-sup-s0", None, {}),
    ("anchor", "cell", "p6-forda-b1-jepa-s0", None, {"schedule": 300, "max_epochs": 300}),
    ("anchor", "horizon.schedule_epochs", None, None, {"schedule": 199, "max_epochs": 199}),
    ("anchor", "horizon.max_epochs", None, None, {"max_epochs": 150}),
    ("anchor", "horizon.plateau_stop", None, None, {"plateau": False}),
    ("anchor", "horizon.hfix", "p6-cifar100-b3-jepa-s1", None, {"hfix": True}),
    ("anchor", "horizon.hfix", None, None, {"hfix": False}),  # ladder item 3 at amendment 1
    ("anchor", "run.amendment", None, None, {"amendment": None}),
    ("anchor", "lr", None, None, {"lr": 3e-4}),
    ("anchor", "compute_cap_gpu_s", None, None, {"cap": 1000.0}),
    ("rand", "run.arm", "p2-forda-b1-jepa-s0", None, {}),  # kind rand on arm jepa
    ("rand", "run.arm", None, "final", {}),  # arm rand on kind final
    ("rand", "run.phase", "p6-cifar100-b1-rand-s0", None, {"schedule": 200}),  # no anchor R
    ("rand", "run.amendment", None, None, {"amendment": None}),
    ("rand", "lr", None, None, {"lr": 1e-3}),
    ("rand", "compute_cap_gpu_s", None, None, {"cap": 1.0}),
    ("rand", "horizon.schedule_epochs", None, None, {"schedule": 299}),
    ("rand", "horizon.max_epochs", None, None, {"max_epochs": 1}),
    ("rand", "horizon.plateau_stop", None, None, {"plateau": True}),
    ("rand", "horizon.hfix", None, None, {"hfix": True}),
]


@pytest.mark.parametrize(("rule", "field", "run_id", "kind", "over"), REFUSED)
def test_grid_check_rules(build, no_cells, rule, field, run_id, kind, over):
    # C G-11, R2, R22: each kind's rule, relative to E = dataset.epoch_cap; the error names it
    assert from_dict(build(rule), cells_csv=no_cells).run.kind == EXEMPLARS[rule][1]
    with pytest.raises(ConfigError, match=f"^{re.escape(f'{rule}: {field} ')}"):
        from_dict(build(rule, run_id, kind, **over), cells_csv=no_cells)


@pytest.mark.parametrize("rule", ["P final", "anchor"])
def test_grid_hfix_ladder_item_3(build, no_cells, rule):
    # R-T2a: hfix => seed 0 (C §6 item 15), and seed 0 without hfix needs amendment >= 2: ladder
    # item 3 drops the seed-0 continuation by amendment (C G-15; 05:1172-1174; Task 23)
    with pytest.raises(ConfigError, match=f"^{re.escape(f'{rule}: horizon.hfix ')}.*amendment"):
        from_dict(build(rule, hfix=False, amendment=1), cells_csv=no_cells)
    cfg = from_dict(build(rule, hfix=False, amendment=2), cells_csv=no_cells)
    assert (cfg.run.seed, cfg.horizon.hfix, cfg.run.amendment) == (0, False, 2)
    s1 = {"P final": "p2-forda-b1-jepa-s1", "anchor": "p6-cifar100-b1-jepa-s1"}[rule]
    for amendment in (1, 2, 3):  # a later amendment never lets a seed >= 1 carry hfix
        d = build(rule, s1, hfix=False, amendment=amendment)
        assert not from_dict(d, cells_csv=no_cells).horizon.hfix
        with pytest.raises(ConfigError, match=f"^{re.escape(f'{rule}: horizon.hfix ')}"):
            from_dict(build(rule, s1, hfix=True, amendment=amendment), cells_csv=no_cells)


def _dropped(d: dict, block=None) -> dict:
    """``d`` with ladder item 2's ``eval`` block (``{attentive: false}`` unless given)."""
    return {**copy.deepcopy(d), "eval": {"attentive": False} if block is None else block}


# sha256 over (run id, NUL, dump_yaml bytes, NUL) of every config grid_runs(synthetic_g3(swaps=
# {"sc35": "sc35b"})) gives, sorted by phase and run id: computed on the generator before the
# attentive bit existed (phase3-grid at eccb627), so the absent bit provably changes no grid byte.
GRID_L0B_DIGEST = "ea0e6a548e9d6db033c62bdbeb3a0323d89d08856faf014cee96dc1184c1e221"


def test_attentive_bit_rules(build, no_cells, valid):
    # RD-C6 (ladder item 2): eval.attentive is absent on every config, which reads as true (R1);
    # it is stated, as false, only on an Arm P seed-0 final (the one run with attentive rows,
    # results_io._PROBED) and only from amendment 2 on, the gate of R-T2a's hfix.
    cfg = from_dict(build("P final"), cells_csv=no_cells)
    assert (cfg.eval, cfg.attentive) == (None, True) and "eval" not in to_dict(cfg)
    dropped = from_dict(_dropped(build("P final", amendment=2)), cells_csv=no_cells)
    assert (dropped.attentive, dropped.horizon.hfix, dropped.run.amendment) == (False, True, 2)
    text = dump_yaml(to_dict(dropped))
    assert "eval:\n  attentive: false\n" in text
    assert from_dict(yaml.safe_load(text), cells_csv=no_cells) == dropped
    # with ladder item 3 too (both seed-0 extras dropped, at amendment >= 2)
    both = from_dict(_dropped(build("P final", hfix=False, amendment=3)), cells_csv=no_cells)
    assert (both.attentive, both.horizon.hfix) == (False, False)
    # the resolver refuses false at amendment < 2
    with pytest.raises(
        ConfigError, match=r"^P final: eval\.attentive .*amendment 1.*ladder item 2"
    ):
        from_dict(_dropped(build("P final", amendment=1)), cells_csv=no_cells)
    # ... and the bit on every run but a P seed-0 final, at any amendment
    for rule, run_id in (
        ("P final", "p2-forda-b1-jepa-s1"),
        ("P final", "p2-forda-b1-jepa-s2"),
        ("S final", None),
        ("P sweep", None),
        ("S sweep", None),
        ("anchor", None),
        ("anchor", "p6-cifar100-b1-jepa-s1"),
        ("rand", None),
    ):
        hfix = {"hfix": False} if run_id is not None else {}
        d = _dropped(build(rule, run_id, amendment=2, **hfix))
        with pytest.raises(ConfigError, match=f"^{re.escape(rule)}: eval\\.attentive .*seed-0"):
            from_dict(d, cells_csv=no_cells)
    with pytest.raises(ConfigError, match=r"eval\.attentive .*grid-only"):
        from_dict(_dropped(valid))  # a P1 kind
    # one spelling (R1): true is the block's absence; a null block, an unknown key, a non-bool
    # and an empty block are refused as from_dict refuses any malformed block
    p0 = build("P final", amendment=2)
    for block, why in (
        ({"attentive": True}, r"P final: eval\.attentive is true; leave the eval block out"),
        (None, r"eval: null; leave the key out"),
        ({"attentive": False, "probe": "x"}, r"eval: unknown key"),
        ({"attentive": 0}, r"eval\.attentive: 0 .* is not a bool"),
        ({}, r"eval: missing key"),
    ):
        d = {**copy.deepcopy(p0), "eval": block}
        with pytest.raises(ConfigError, match=why):
            from_dict(d, cells_csv=no_cells)
    # absent gives true, and no committed P1 config nor any generated grid config changes a byte
    for p in _committed():
        doc = strict_yaml_load(p)
        assert "eval" not in doc, p.name
        c = from_dict(doc)
        assert c.attentive is True and dump_yaml(to_dict(c)).encode() == p.read_bytes(), p.name
    from fixtures.grid_g3 import synthetic_g3

    from jepa_mu.runner.grid import grid_runs

    runs = grid_runs(synthetic_g3(swaps={"sc35": "sc35b"}))
    h = hashlib.sha256()
    for phase in sorted(runs):
        for rid in sorted(runs[phase]):
            assert "eval" not in runs[phase][rid], rid
            h.update(rid.encode() + b"\0" + dump_yaml(runs[phase][rid]).encode() + b"\0")
    assert sum(map(len, runs.values())) == 366 and h.hexdigest() == GRID_L0B_DIGEST


def test_grid_check_rules_scale_with_epoch_cap(tmp_path, build, no_cells):
    # R22: a scratch TS layer with E = 16 (the rehearsal's) passes with P sweep max 4, S max 48
    root = tmp_path / "configs"
    for name in ("backbones", "arms"):
        shutil.copytree(REPO / "configs" / name, root / name)
    shutil.copy(REPO / "configs" / "base.yaml", root / "base.yaml")
    (root / "datasets").mkdir()
    forda = (REPO / "configs" / "datasets" / "forda.yaml").read_text(encoding="utf-8")
    assert forda.count("epoch_cap: 300\n") == 1
    (root / "datasets" / "forda.yaml").write_text(
        forda.replace("epoch_cap: 300\n", "epoch_cap: 16\n"), encoding="utf-8"
    )
    horizons = {
        "P final": (16, 16),
        "S final": (16, 48),
        "P sweep": (16, 4),
        "S sweep": (16, 48),
        "rand": (16, 0),
    }
    for rule, (schedule, max_epochs) in horizons.items():
        d = build(rule, schedule=schedule, max_epochs=max_epochs, root=root)
        assert d["dataset"]["epoch_cap"] == 16
        from_dict(d, cells_csv=no_cells)
    with pytest.raises(ConfigError, match="^P sweep: horizon.max_epochs "):
        from_dict(build("P sweep", schedule=16, max_epochs=75, root=root), cells_csv=no_cells)
    with pytest.raises(ConfigError, match="^P final: horizon.schedule_epochs "):
        from_dict(build("P final", schedule=300, max_epochs=300, root=root), cells_csv=no_cells)


def test_grid_check_rules_tabular(build, no_cells):
    # Tabular E is null: schedule >= 50, the time-cap floor (tabular_time_cap never gives less)
    ok = {
        "P final": ("p2-adult-b1-jepa-s0", 163, 163),
        "S final": ("p2-adult-b1-sup-s0", 163, 489),
        "P sweep": ("p2-adult-b1-jepa-s0-lrB", 163, 41),  # D T-3
        "S sweep": ("p2-adult-b1-sup-s0-lrA", 163, 489),
        "rand": ("p2-adult-b1-rand-s0", 163, 0),
    }
    for rule, (run_id, schedule, max_epochs) in ok.items():
        d = build(rule, run_id, schedule=schedule, max_epochs=max_epochs)
        assert d["dataset"]["epoch_cap"] is None
        from_dict(d, cells_csv=no_cells)
    from_dict(
        build("P final", "p2-adult-b1-jepa-s0", schedule=50, max_epochs=50), cells_csv=no_cells
    )
    with pytest.raises(ConfigError, match="^P final: horizon.schedule_epochs "):
        from_dict(
            build("P final", "p2-adult-b1-jepa-s0", schedule=49, max_epochs=49), cells_csv=no_cells
        )
    with pytest.raises(ConfigError, match="^P final: horizon.max_epochs "):
        from_dict(
            build("P final", "p2-adult-b1-jepa-s0", schedule=163, max_epochs=120),
            cells_csv=no_cells,
        )


def test_rand_config_validates(build, no_cells, tmp_path):
    # R2: Arm R is a kind-rand config on the new arm layer; it trains 0 epochs and derives nothing
    assert strict_yaml_load(REPO / "configs" / "arms" / "rand.yaml") == {
        "arm": {"name": "rand", "mediators": False}
    }
    cfg = from_dict(build("rand"), cells_csv=no_cells)
    assert (cfg.run.kind, cfg.arm.name, cfg.arm.mediators) == ("rand", "rand", False)
    assert (cfg.lr, cfg.compute_cap_gpu_s, cfg.horizon.max_epochs) == (None, None, 0)
    assert required_derived(cfg) == frozenset()
    p = tmp_path / "p2-forda-b1-rand-s0.yaml"
    p.write_text(dump_yaml(to_dict(cfg)), encoding="utf-8")
    assert read_run_config(p, cells_csv=no_cells) == cfg
    for k in (1, 2):
        from_dict(build("rand", f"p5-forda-b1-rand-s{k}"), cells_csv=no_cells)


def test_grid_amendment_round_trips(build, no_cells):
    cfg = from_dict(build("P final"), cells_csv=no_cells)
    assert cfg.run.amendment == 1
    text = dump_yaml(to_dict(cfg))
    assert "\n  amendment: 1\n" in text
    assert from_dict(yaml.safe_load(text), cells_csv=no_cells) == cfg


def test_required_derived_per_kind(build, no_cells, runs, rows, spe):
    # R20 (D G-11): by kind and arm, never by "a field is null"
    want = {
        "P final": {"lr"},
        "S final": {"lr", "compute_cap_gpu_s"},
        "P sweep": set(),
        "S sweep": {"compute_cap_gpu_s"},
        "anchor": set(),
        "rand": set(),
    }
    for rule, keys in want.items():
        cfg = from_dict(build(rule), cells_csv=no_cells)
        assert required_derived(cfg) == frozenset(keys), rule
        assert required_derived(cfg) <= set(DERIVED_KEYS)
    p_final = from_dict(build("P final"), cells_csv=no_cells)
    assert p_final.compute_cap_gpu_s is None  # null by design, and still not derived
    assert "compute_cap_gpu_s" not in required_derived(p_final)
    caps = {"adult": 57, "helena": 60, "jannis": 52}
    p1 = [read_run_config(p) for p in _committed()]
    p1 += [from_dict(resolve_dict(run_fields(r, rows))) for r in p1b_runs(caps, spe)]
    assert {c.run.kind for c in p1} == {"timing", "smoke", "shape", "s_pilot"}
    assert all(required_derived(c) == frozenset() for c in p1)
    assert SWEEP_LRS == {"lrA": 3e-4, "lrB": 1e-3, "lrC": 3e-3}
    assert list(SWEEP_LRS.values()) == sorted(SWEEP_LRS.values())  # C G-9: ascending


def _write(path: Path, d: dict) -> Path:
    path.write_text(dump_yaml(d), encoding="utf-8")
    return path


def test_merge_derived(build, no_cells, tmp_path):
    p_final = build("P final")
    frozen = _write(tmp_path / "p2-forda-b1-jepa-s0.yaml", p_final)
    assert read_run_config(frozen, cells_csv=no_cells).lr is None  # no derived file: lr null
    derived = tmp_path / "p2-forda-b1-jepa-s0.json"
    derived.write_text(canonical_json({"lr": 1e-3}), encoding="utf-8")
    cfg = read_run_config(frozen, derived=derived, cells_csv=no_cells)
    assert cfg.lr == 1e-3 and type(cfg.lr) is float
    assert to_dict(cfg) == {**to_dict(from_dict(p_final, cells_csv=no_cells)), "lr": 1e-3}
    merged = merge_derived(p_final, {"lr": 1e-3}, required=frozenset({"lr"}))
    assert merged["lr"] == 1e-3 and p_final["lr"] is None  # a new dict; the input is untouched
    # the S final takes both; canonical_json writes 1200.0 as 1200, which types as a float
    s_frozen = _write(tmp_path / "p2-forda-b1-sup-s0.yaml", build("S final"))
    s_derived = tmp_path / "p2-forda-b1-sup-s0.json"
    s_derived.write_text(
        canonical_json({"compute_cap_gpu_s": 1200.0, "lr": 1e-3}), encoding="utf-8"
    )
    s_cfg = read_run_config(s_frozen, derived=s_derived, cells_csv=no_cells)
    assert (s_cfg.lr, s_cfg.compute_cap_gpu_s) == (1e-3, 1200.0)
    assert type(s_cfg.compute_cap_gpu_s) is float
    refused = [
        (p_final, {"lr": 1e-3, "compute_cap_gpu_s": 5.0}, {"lr"}),  # a key outside `required`
        (p_final, {}, {"lr"}),  # a required key missing
        (build("S final"), {"lr": 1e-3}, {"lr", "compute_cap_gpu_s"}),
        (build("P final", lr=1e-3), {"lr": 1e-3}, {"lr"}),  # the target is not frozen-null
        (p_final, {"lr": "1e-3"}, {"lr"}),
        (p_final, {"lr": float("nan")}, {"lr"}),
        (p_final, {"lr": 0.0}, {"lr"}),
        (p_final, {"lr": -1e-3}, {"lr"}),
        (p_final, {"lr": True}, {"lr"}),
        (p_final, {"heartbeat_s": 1.0}, {"heartbeat_s"}),  # only DERIVED_KEYS are derived
    ]
    for cfg_dict, values, required in refused:
        with pytest.raises(ConfigError):
            merge_derived(cfg_dict, values, required=frozenset(required))
    # on read: a derived file for a kind that takes none, a malformed file, a missing file
    sweep = _write(tmp_path / "p2-forda-b1-jepa-s0-lrB.yaml", build("P sweep"))
    with pytest.raises(ConfigError):
        read_run_config(sweep, derived=derived, cells_csv=no_cells)
    for text in ('{"lr": 0.001, "lr": 0.002}', '{"lr": NaN}', "[0.001]", "{"):
        bad = tmp_path / "bad.json"
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError):
            read_run_config(frozen, derived=bad, cells_csv=no_cells)
    with pytest.raises(ConfigError, match="no derived file"):
        read_run_config(frozen, derived=tmp_path / "absent.json", cells_csv=no_cells)


def test_derived_path():
    assert (
        derived_path("p2-forda-b1-jepa-s0")
        == REPO / "configs" / "derived" / "p2-forda-b1-jepa-s0.json"
    )
    assert derived_path("p2-forda-b1-sup-s0", Path("/x")) == Path(
        "/x/configs/derived/p2-forda-b1-sup-s0.json"
    )
    for bad in ("../p2-forda-b1-jepa-s0", "p2-forda-b1-jepa-s0.json", ""):
        with pytest.raises(ConfigError):
            derived_path(bad)


def test_identity_hash_p1_unchanged(build, tmp_path):
    for p in _committed():
        assert identity_hash(p) == config_hash(p)  # P1 identity is the frozen bytes, as before
    frozen = _write(tmp_path / "p2-forda-b1-jepa-s0.yaml", build("P final"))
    derived = tmp_path / "derived.json"
    derived.write_text(canonical_json({"lr": 1e-3}), encoding="utf-8")
    h = identity_hash(frozen, derived)
    want = hashlib.sha256(frozen.read_bytes() + b"\0" + derived.read_bytes()).hexdigest()[:12]
    assert h == want == identity_hash(frozen, derived) and len(h) == 12
    assert h != config_hash(frozen)
    derived.write_text(canonical_json({"lr": 3e-3}), encoding="utf-8")
    assert identity_hash(frozen, derived) != h


def test_cells_csv_reaches_check(no_cells, tmp_path, monkeypatch):
    # C3: from_dict hands cells_csv to _check, so a swapped-in cell validates with G3's file
    swapped = [c.replace("sc35__", "sc35b__") for c in GRID_CELLS_PRE_G3]
    cells_csv = write_cells(tmp_path / "g3" / "cells.csv", swapped)
    d = _grid(
        "p4-sc35b-b1-jepa-s0", "final", schedule=80, max_epochs=80, plateau=True, hfix=True,
        lr=None, cells_csv=cells_csv,
    )  # fmt: skip
    assert d["run"]["cell_int"] == 23
    assert from_dict(d, cells_csv=cells_csv).run.cell_int == 23
    p = _write(tmp_path / "p4-sc35b-b1-jepa-s0.yaml", d)
    assert read_run_config(p, cells_csv=cells_csv).run.cell_int == 23
    with pytest.raises(ConfigError, match="run.cell_int"):
        from_dict(d, cells_csv=no_cells)
    # The default (None) is plan.CELLS_CSV, read by seed_cell_int at call time. Point it at a
    # scratch path, absent then present, so this holds whatever results/cells.csv the repo has.
    for f in (from_dict, read_run_config, seed_cell_int):
        assert inspect.signature(f).parameters["cells_csv"].default is None
    default = tmp_path / "repo" / "results" / "cells.csv"
    monkeypatch.setattr(plan, "CELLS_CSV", default)
    for typed in (lambda: from_dict(d), lambda: read_run_config(p)):
        with pytest.raises(ConfigError, match="run.cell_int"):  # absent: the pre-G3 fallback
            typed()
    write_cells(default, swapped)  # present: G3 has run
    assert from_dict(d).run.cell_int == read_run_config(p).run.cell_int == 23
