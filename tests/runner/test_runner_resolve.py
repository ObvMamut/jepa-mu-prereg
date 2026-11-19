"""Config layers and the typed resolver (05 §3, 06 §3; digest 05 §1.4).

The resolver deep-merges ``base <- datasets/X <- backbones/Y <- arms/Z <- run fields`` into one
flat dict, checks it against frozen dataclasses (unknown, missing or mistyped keys are errors at
resolve time, not at hour 3 of a run) and emits it through one YAML emitter, so that
``--print`` reproduces a generated file byte for byte.
"""

import copy
import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from jepa_mu.models.recipes import strict_yaml_load
from jepa_mu.runner.p1 import P1_SLOTS, p1a_runs, p1b_runs, run_fields, steps_per_epoch
from jepa_mu.runner.plan import prediction_rows
from jepa_mu.runner.resolve import (
    ConfigError,
    RunConfig,
    config_hash,
    deep_merge,
    dump_yaml,
    from_dict,
    load_layers,
    read_run_config,
    resolve_dict,
    to_dict,
)
from jepa_mu.utils.hashing import sha256_file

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
