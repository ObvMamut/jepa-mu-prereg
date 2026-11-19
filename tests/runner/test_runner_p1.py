"""The P1 run set, its generated configs and queue (05 §1.5-§1.6; rulings R3, R4, R12, R16).

P1 = the smoke pair, 8 timing runs, the 40-run shape pass (+ the R16 cifar100 b3 shape run),
then, once the tabular time-caps exist, 8 Arm S plateau pilots. The configs are generated,
committed and hash-pinned in ``configs/runs/MANIFEST-p1.sha256``; these tests pin what is in
them and that the committed files are exactly what the generator writes today.
"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from jepa_mu.runner import p1
from jepa_mu.runner.p1 import (
    P1_SLOTS,
    P_CAPS,
    SHAPE_COMBOS,
    p1a_runs,
    p1b_runs,
    p_cap,
    run_fields,
    steps_per_epoch,
    write_p1a,
    write_p1b,
)
from jepa_mu.runner.plan import RUN_ID_RE, prediction_rows
from jepa_mu.runner.resolve import from_dict, read_run_config, resolve_dict

REPO = Path(__file__).resolve().parents[2]
CONFIGS = REPO / "configs"
RUNS = CONFIGS / "runs"
SMOKE_PAIR = REPO / "prereg" / "mu-v1" / "smoke_pair.json"
SPE = {
    "forda": 12,
    "elecdev": 31,
    "pendigits": 26,
    "sc35": 331,
    "audiomnist": 78,
    "adult": 137,
    "helena": 183,
    "jannis": 235,
    "cifar100": 175,
}
TAB_CAPS = {"adult": 57, "helena": 60, "jannis": 52}


@pytest.fixture(scope="module")
def pair() -> dict:
    return json.loads(SMOKE_PAIR.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def p1a(pair):
    return p1a_runs(pair, SPE)


@pytest.fixture(scope="module")
def committed():
    """Every committed p1a config, read through the strict reader."""
    ids = [str(r.run_id) for r in p1a_runs(json.loads(SMOKE_PAIR.read_text("utf-8")), SPE)]
    return {i: read_run_config(RUNS / f"{i}.yaml") for i in ids}


def test_constants():
    assert P1_SLOTS == (
        "forda",
        "elecdev",
        "pendigits",
        "sc35",
        "audiomnist",
        "adult",
        "helena",
        "jannis",
    )
    assert SHAPE_COMBOS == (
        ("b1", "sup"),
        ("b2", "jepa"),
        ("b2", "sup"),
        ("b3", "jepa"),
        ("b3", "sup"),
    )
    assert P_CAPS == {"ts": 300, "audiomnist": 100, "sc35": 80, "anchor": 200}


def test_steps_per_epoch():
    assert {s: steps_per_epoch(s) for s in SPE} == SPE
    assert steps_per_epoch("forda", batch=128) == 3241 // 128


def test_p_cap():
    assert [
        p_cap(s, d)
        for s, d in [
            ("forda", "ts"),
            ("audiomnist", "audio"),
            ("sc35", "audio"),
            ("sc11", "audio"),
            ("cifar100", "anchor"),
            ("adult", "tab"),
        ]
    ] == [300, 100, 80, 80, 200, None]
    with pytest.raises(ValueError):
        p_cap("newaudio", "audio")


# --------------------------------------------------------------------------- the run list


def test_p1a_run_list(p1a):
    ids = [str(r.run_id) for r in p1a]
    assert len(ids) == 51 and len(set(ids)) == 51
    assert all(RUN_ID_RE.fullmatch(i) for i in ids)
    assert ids[:2] == ["p1-cifar100-b1-jepa-s0-mulo", "p1-cifar100-b1-jepa-s0-muhi"]
    assert ids[2:10] == [f"p1-{s}-b1-jepa-s0" for s in P1_SLOTS]
    assert ids[10:50] == [f"p1-{s}-{b}-{a}-s0-shape" for s in P1_SLOTS for b, a in SHAPE_COMBOS]
    assert ids[50] == "p1-cifar100-b3-jepa-s0-shape"  # R16
    assert not any(i.endswith("-b1-jepa-s0-shape") for i in ids)  # (b1, jepa) = the timing run
    assert [r.kind for r in p1a] == ["smoke"] * 2 + ["timing"] * 8 + ["shape"] * 41
    assert all(r.run_id.seed == 0 and r.run_id.phase == "p1" for r in p1a)


def test_p1a_horizons_and_categories(p1a):
    by = {str(r.run_id): r for r in p1a}
    t = by["p1-forda-b1-jepa-s0"]
    assert dict(t.horizon) == {
        "schedule_epochs": 30,
        "max_epochs": 30,
        "max_steps": None,
        "plateau_stop": False,
        "hfix": False,
    }
    assert t.force_epochs == (10, 20) and t.budget_category == "row1/timing"
    assert t.max_resumes == 1  # A12: a crash that recurs on one re-run = infeasible slot
    s = by["p1-cifar100-b1-jepa-s0-mulo"]
    assert dict(s.horizon) == {
        "schedule_epochs": 75,
        "max_epochs": 75,
        "max_steps": None,
        "plateau_stop": False,
        "hfix": False,
    }
    assert s.force_epochs == () and s.budget_category == "row2/smoke-pair"
    assert s.max_resumes == 3
    for r in p1a:
        if r.kind == "shape":
            assert r.budget_category == "row1/shape" and r.max_resumes == 1
            assert r.horizon["schedule_epochs"] == r.horizon["max_epochs"] == 1
            assert r.horizon["plateau_stop"] is False and r.horizon["hfix"] is False


def test_shape_horizon(p1a):
    by = {str(r.run_id): r for r in p1a}
    assert by["p1-sc35-b2-jepa-s0-shape"].horizon["max_steps"] == 200
    assert by["p1-jannis-b3-sup-s0-shape"].horizon["max_steps"] == 200
    assert by["p1-forda-b1-sup-s0-shape"].horizon["max_steps"] == 12
    assert by["p1-cifar100-b3-jepa-s0-shape"].horizon["max_steps"] == 175
    with pytest.raises(ValueError, match="jannis"):
        p1a_runs(
            json.loads(SMOKE_PAIR.read_text("utf-8")),
            {k: v for k, v in SPE.items() if k != "jannis"},
        )


def test_smoke_gains_from_file(committed):
    lo, hi = committed["p1-cifar100-b1-jepa-s0-mulo"], committed["p1-cifar100-b1-jepa-s0-muhi"]
    assert (lo.run.pred_init_gain, lo.run.mu_cell) == (10.0, "cifar100pis0020__b1")
    assert (hi.run.pred_init_gain, hi.run.mu_cell) == (5.0, "cifar100pis0010__b1")
    for c in (lo, hi):
        assert (c.run.pool_slug, c.run.dataset, c.run.cell_int) == ("cifar100", "cifar100", 1009)
        assert c.run.kind == "smoke" and c.horizon.max_epochs == 75
    others = [c for i, c in committed.items() if c.run.kind != "smoke"]
    assert len(others) == 49
    assert all(c.run.pred_init_gain == 1.0 for c in others)


def test_smoke_order_never_by_gain(pair):
    # -mulo / -muhi name the |U| setting class, not the gain order: swapping the gains in the
    # file must swap them in the runs, never reorder the runs.
    swapped = {**pair, "pair": {**pair["pair"], "mulo_gain": 5, "muhi_gain": 10}}
    lo, hi = p1a_runs(swapped, SPE)[:2]
    assert (str(lo.run_id), lo.pred_init_gain) == ("p1-cifar100-b1-jepa-s0-mulo", 5.0)
    assert (str(hi.run_id), hi.pred_init_gain) == ("p1-cifar100-b1-jepa-s0-muhi", 10.0)
    for bad in ({"mulo": "cifar100pis0020"}, {**pair["pair"], "mulo_gain": True}):
        with pytest.raises(ValueError):
            p1a_runs({**pair, "pair": bad}, SPE)


def test_p1_lr(committed):
    assert all(c.lr == 1e-3 for c in committed.values())
    assert all(c.compute_cap_gpu_s is None for c in committed.values())


def test_committed_identity(committed):
    rows = prediction_rows()
    for i, c in committed.items():
        assert c.run.run_id == i
        assert c.dataset.slug == c.run.dataset and c.backbone["name"] == c.run.backbone
        if c.run.kind != "smoke":
            assert c.run.cell_int == 1000 + rows.index(f"{c.run.dataset}__{c.run.backbone}")
            assert (c.run.mu_cell, c.run.pool_slug) == (
                f"{c.run.dataset}__{c.run.backbone}",
                c.run.dataset,
            )
    assert committed["p1-cifar100-b3-jepa-s0-shape"].run.cell_int == 1011
    assert committed["p1-forda-b1-jepa-s0"].checkpoint.force_epochs == (10, 20)
    assert committed["p1-forda-b1-sup-s0-shape"].arm.mediators is False
    assert committed["p1-forda-b2-jepa-s0-shape"].arm.mediators is True


# --------------------------------------------------------------------------- p1b


def test_p1b_requires_tab_caps():
    with pytest.raises(ValueError, match="helena"):
        p1b_runs({"adult": 57, "jannis": 52}, SPE)
    with pytest.raises(ValueError, match="forda"):
        p1b_runs({**TAB_CAPS, "forda": 10}, SPE)  # a planned P cap is not overridable
    with pytest.raises(ValueError):
        p1b_runs({**TAB_CAPS, "adult": 0}, SPE)
    with pytest.raises(ValueError):
        p1b_runs({**TAB_CAPS, "adult": 57.0}, SPE)
    runs = p1b_runs(TAB_CAPS, SPE)
    assert [str(r.run_id) for r in runs] == [f"p1-{s}-b1-sup-s0" for s in P1_SLOTS]
    by = {r.run_id.dataset: r for r in runs}
    want = {
        "forda": 300,
        "elecdev": 300,
        "pendigits": 300,
        "sc35": 80,
        "audiomnist": 100,
        "adult": 57,
        "helena": 60,
        "jannis": 52,
    }
    for slot, cap in want.items():
        r = by[slot]
        assert dict(r.horizon) == {
            "schedule_epochs": cap,
            "max_epochs": cap,
            "max_steps": None,
            "plateau_stop": True,
            "hfix": False,
        }
        assert (r.kind, r.budget_category, r.max_resumes) == ("s_pilot", "row1/s-pilot", 3)
    rows = prediction_rows()
    cfg = from_dict(resolve_dict(run_fields(by["adult"], rows)))
    assert cfg.horizon.schedule_epochs == cfg.horizon.max_epochs == 57
    assert cfg.arm.name == "sup" and cfg.run.kind == "s_pilot" and cfg.lr == 1e-3


# --------------------------------------------------------------------------- dataset layers


def test_dataset_yaml_n_classes():
    from jepa_mu.models.recipes import strict_yaml_load

    manifests = sorted((REPO / "data" / "manifests").glob("*.json"))
    assert len(manifests) == 20
    assert sorted(p.stem for p in (CONFIGS / "datasets").glob("*.yaml")) == [
        p.stem for p in manifests
    ]
    for m in manifests:
        man = json.loads(m.read_text(encoding="utf-8"))
        ds = strict_yaml_load(CONFIGS / "datasets" / f"{m.stem}.yaml")["dataset"]
        assert ds["slug"] == m.stem
        assert ds["n_classes"] == len(set(man["label_map"].values())), m.stem
        assert ds["n_classes"] == man["published_counts"]["classes"], m.stem


_DOMAINS = """
import importlib, json
from jepa_mu.data import registry
for name in registry.ENTRY_MODULES:
    importlib.import_module(name)
print(json.dumps({s: e.domain for s, e in registry.REGISTRY.items()}))
"""


def test_dataset_yaml_domain_and_cap():
    from jepa_mu.models.recipes import strict_yaml_load

    # a clean interpreter: other tests swap the registry out in this process
    r = subprocess.run(
        [sys.executable, "-I", "-c", _DOMAINS],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr
    domains = json.loads(r.stdout)
    for path in sorted((CONFIGS / "datasets").glob("*.yaml")):
        ds = strict_yaml_load(path)["dataset"]
        assert ds["domain"] == domains[path.stem], path.stem
        assert ds["epoch_cap"] == p_cap(path.stem, domains[path.stem]), path.stem
    assert domains["cifar100"] == "anchor"


# --------------------------------------------------------------------------- generator


def test_committed_configs_current(tmp_path):
    out = tmp_path / "configs"
    g = write_p1a(out)
    assert len(g.configs) == 51 and len(g.written) == 52 and g.unchanged == ()  # + the queue
    assert g.manifest_entries == 51
    regenerated = sorted((out / "runs").glob("p1-*.yaml"))
    for p in regenerated:
        assert p.read_bytes() == (RUNS / p.name).read_bytes(), p.name
    assert (out / "queues" / "p1a.csv").read_bytes() == (
        CONFIGS / "queues" / "p1a.csv"
    ).read_bytes()
    manifest = (out / "runs" / "MANIFEST-p1.sha256").read_bytes()
    committed = (RUNS / "MANIFEST-p1.sha256").read_bytes()
    if {p.name for p in RUNS.glob("p1-*.yaml")} == {p.name for p in regenerated}:
        assert manifest == committed
    else:  # p1b configs committed later: the p1a lines must still be there, unchanged
        assert set(manifest.splitlines()) <= set(committed.splitlines())
    assert len(manifest.splitlines()) == 51
    assert all(
        line.endswith(b".yaml") and b"  configs/runs/p1-" in line for line in manifest.splitlines()
    )


def test_committed_manifest_matches_files():
    from jepa_mu.utils.hashing import sha256_file

    lines = (RUNS / "MANIFEST-p1.sha256").read_text(encoding="utf-8").splitlines()
    listed = {}
    for line in lines:
        digest, rel = line.split("  ", 1)
        listed[rel] = digest
    on_disk = {f"configs/runs/{p.name}": sha256_file(p) for p in RUNS.glob("p1-*.yaml")}
    assert listed == on_disk


def test_queue_p1a(p1a):
    with (CONFIGS / "queues" / "p1a.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        header = reader.fieldnames
    assert header == ["order", "run_id", "kind", "depends_on", "max_resumes", "budget_category"]
    assert rows[0] == {
        "order": "0",
        "run_id": "p1-rebench",
        "kind": "bench",
        "depends_on": "",
        "max_resumes": "0",
        "budget_category": "row3/rebench",
    }
    # R16: the eval-timing pass right after the smoke pair, on both smoke runs' weights.
    assert rows[3] == {
        "order": "3",
        "run_id": "p1-evaltiming",
        "kind": "bench",
        "depends_on": "p1-cifar100-b1-jepa-s0-mulo;p1-cifar100-b1-jepa-s0-muhi",
        "max_resumes": "1",
        "budget_category": "row1/eval",
    }
    assert [r["order"] for r in rows] == [str(i) for i in range(53)]
    trains = rows[1:3] + rows[4:]
    assert [r["run_id"] for r in trains] == [str(r.run_id) for r in p1a]
    for row, run in zip(trains, p1a, strict=True):
        assert row["kind"] == "train" and row["depends_on"] == ""
        assert (row["max_resumes"], row["budget_category"]) == (
            str(run.max_resumes),
            run.budget_category,
        )


def test_eval_timing_row(pair, p1a):
    smoke = tuple(str(r.run_id) for r in p1a if r.kind == "smoke")
    assert p1.SMOKE_RUN_IDS == smoke == tuple(str(r.run_id) for r in p1._smoke_runs(pair))
    assert p1.EVAL_TIMING_ROW == ("p1-evaltiming", "bench", ";".join(smoke), 1, "row1/eval")
    # Only a queue that holds the smoke pair gets the row (p1b has none).
    pilots = p1b_runs(TAB_CAPS, SPE)
    assert "p1-evaltiming" not in p1.queue_csv(pilots, rebench=False)


def test_gen_refuses_overwrite(tmp_path):
    out = tmp_path / "configs"
    write_p1a(out)
    target = out / "runs" / "p1-forda-b1-jepa-s0.yaml"
    victim = out / "runs" / "p1-elecdev-b1-jepa-s0.yaml"
    original = target.read_bytes()
    target.write_bytes(original.replace(b"lr: 0.001", b"lr: 0.002"))
    victim.unlink()
    with pytest.raises(FileExistsError, match="p1-forda-b1-jepa-s0"):
        write_p1a(out)
    assert not victim.exists()  # all-or-nothing: nothing was written before the refusal
    target.write_bytes(original)
    before = {p.name: p.read_bytes() for p in (out / "runs").iterdir()}
    g = write_p1a(out)  # identical files are a no-op; the missing one is written
    assert g.written == (victim,) and len(g.unchanged) == 51  # 50 configs + the queue
    assert victim.exists()
    after = {p.name: p.read_bytes() for p in (out / "runs").iterdir()}
    assert {k: v for k, v in after.items() if k in before and "MANIFEST" not in k} == {
        k: v for k, v in before.items() if "MANIFEST" not in k
    }
    queue = out / "queues" / "p1a.csv"
    queue.write_text("order\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="p1a.csv"):
        write_p1a(out)


def test_gen_refuses_stale_configs(tmp_path):
    out = tmp_path / "configs"
    write_p1a(out)
    shutil.copy(out / "runs" / "p1-forda-b1-jepa-s0.yaml", out / "runs" / "p1-forda-b9.yaml")
    with pytest.raises(ValueError, match="p1-forda-b9"):
        write_p1a(out)


def _manifest(out: Path) -> bytes:
    return (out / "runs" / "MANIFEST-p1.sha256").read_bytes()


def test_gen_p1b_then_manifest_covers_both(tmp_path):
    out = tmp_path / "configs"
    write_p1a(out)
    p1a_lines = set(_manifest(out).splitlines())
    g = write_p1b(TAB_CAPS, out)
    assert len(g.configs) == 8 and len(g.written) == 9 and g.manifest_entries == 59
    both = _manifest(out)
    assert len(both.splitlines()) == 59
    assert p1a_lines <= set(both.splitlines())  # adding p1b leaves every p1a digest as it was
    with (out / "queues" / "p1b.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["run_id"] for r in rows] == [f"p1-{s}-b1-sup-s0" for s in P1_SLOTS]
    assert [r["order"] for r in rows] == [str(i) for i in range(8)]
    assert read_run_config(out / "runs" / "p1-adult-b1-sup-s0.yaml").horizon.max_epochs == 57
    g = write_p1a(out)  # regenerating p1a keeps the p1b pins: the manifest is unchanged
    assert g.written == () and len(g.unchanged) == 52
    assert _manifest(out) == both


def _edit_lr(path: Path) -> None:
    text = path.read_bytes()
    assert b"lr: 0.001\n" in text
    path.write_bytes(text.replace(b"lr: 0.001\n", b"lr: 0.002\n"))


def _snapshot(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in sorted(out.rglob("*")) if p.is_file()}


def test_gen_p1b_refuses_an_edited_p1a_config(tmp_path):
    out = tmp_path / "configs"
    write_p1a(out)
    _edit_lr(out / "runs" / "p1-forda-b1-jepa-s0.yaml")
    before = _snapshot(out)
    with pytest.raises(ValueError, match="p1-forda-b1-jepa-s0.*no longer matches"):
        write_p1b(TAB_CAPS, out)
    assert _snapshot(out) == before  # nothing written: no p1b config, no queue, same manifest


def test_gen_p1a_refuses_an_edited_p1b_config(tmp_path):
    out = tmp_path / "configs"
    write_p1a(out)
    write_p1b(TAB_CAPS, out)
    _edit_lr(out / "runs" / "p1-adult-b1-sup-s0.yaml")
    victim = out / "runs" / "p1-elecdev-b1-jepa-s0.yaml"
    victim.unlink()  # a p1a file the refused call would otherwise have written
    before = _snapshot(out)
    with pytest.raises(ValueError, match="p1-adult-b1-sup-s0.*no longer matches"):
        write_p1a(out)
    assert _snapshot(out) == before  # the edit was not pinned and nothing was written


def test_gen_refuses_unpinned_or_missing_other_phase(tmp_path):
    out = tmp_path / "configs"
    write_p1a(out)
    write_p1b(TAB_CAPS, out)
    pilot = out / "runs" / "p1-adult-b1-sup-s0.yaml"
    pinned = pilot.read_bytes()
    pilot.unlink()
    with pytest.raises(ValueError, match="pins configs/runs/p1-adult-b1-sup-s0.yaml.*missing"):
        write_p1a(out)
    pilot.write_bytes(pinned)
    lines = _manifest(out).splitlines(keepends=True)
    kept = [line for line in lines if not line.endswith(b"/p1-adult-b1-sup-s0.yaml\n")]
    assert len(kept) == 58
    (out / "runs" / "MANIFEST-p1.sha256").write_bytes(b"".join(kept))
    with pytest.raises(ValueError, match="p1-adult-b1-sup-s0.yaml is not pinned"):
        write_p1a(out)
    write_p1b(TAB_CAPS, out)  # re-running its own phase re-pins it from the generator
    assert len(_manifest(out).splitlines()) == 59
    write_p1a(out)


def test_gen_configs_cli(tmp_path):
    tool = REPO / "tools" / "gen_configs.py"
    r = subprocess.run(
        [sys.executable, "-I", str(tool), "--phase", "p1b"],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert r.returncode == 2 and "--tab-caps" in r.stderr
    caps = tmp_path / "tab_caps.json"
    caps.write_text(json.dumps(TAB_CAPS), encoding="utf-8")
    out = tmp_path / "configs"
    runs = (
        (["--phase", "p1a"], "p1a: 52 files written, 0 unchanged (51 run configs + 1 queue)"),
        (["--phase", "p1b", "--tab-caps", str(caps)], "p1b: 9 files written, 0 unchanged"),
        (["--phase", "p1a"], "p1a: 0 files written, 52 unchanged"),
    )
    for argv, said in runs:
        r = subprocess.run(
            [sys.executable, "-I", str(tool), *argv, "--out", str(out)],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
        assert r.stdout.startswith(said), r.stdout
    assert "MANIFEST-p1.sha256 rewritten with 59 entries" in r.stdout
    assert len(list((out / "runs").glob("p1-*.yaml"))) == 59
    assert p1.read_tab_caps(caps) == TAB_CAPS
