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


# --------------------------------------------------------------------------- genset refactor (Task 16)

GOLDEN = REPO / "tests" / "fixtures" / "p1b_golden"
TAB_CAPS_FILE = REPO / "tests" / "fixtures" / "p1b_tab_caps.json"
GEN = REPO / "tools" / "gen_configs.py"
BASE = "p1-forda-b1-jepa-s0"


def _tree(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def _gen(*argv: str):
    return subprocess.run(
        [sys.executable, "-I", str(GEN), *argv],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


def _queue(out: Path, phase: str) -> list[dict[str, str]]:
    with (out / "queues" / f"{phase}.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _train_ids(phase: str) -> list[str]:
    """The train rows' run ids of the committed ``configs/queues/{phase}.csv``, in queue order."""
    return [r["run_id"] for r in _queue(CONFIGS, phase) if r["kind"] == "train"]


def _pins(manifest: bytes, run_ids: list[str]) -> bytes:
    """The lines of ``manifest`` that pin ``configs/runs/{id}.yaml`` for ``run_ids``, in order."""
    want = {f"configs/runs/{i}.yaml".encode() for i in run_ids}
    lines = manifest.splitlines(keepends=True)
    return b"".join(ln for ln in lines if ln.rstrip(b"\n").split(b"  ", 1)[1] in want)


def _committed(run_ids: list[str]) -> dict[str, bytes]:
    return {f"{i}.yaml": (RUNS / f"{i}.yaml").read_bytes() for i in run_ids}


def test_write_p1a_byte_identical_after_genset(tmp_path):
    """Review Focus 4 / D T-22: the genset refactor changes no P1 byte.

    p1a regenerates its 51 committed configs (the committed p1a queue's train rows), the queue
    and their lines of the manifest. p1b, from the fixture tab-caps file, equals the golden
    recorded from the pre-refactor generator, alone and after p1a. The committed p1b (8dc10f3,
    from P1's ``results/p1/tab_caps.json``) is regenerated too: its 8 configs, its queue, and the
    manifest's p1a and p1b lines. MANIFEST-p1 holds both sets (and any P1 set appended later),
    so each comparison takes that set's lines, not the whole file or a glob of every ``p1-*``.
    """
    manifest = (RUNS / "MANIFEST-p1.sha256").read_bytes()
    p1a_ids, p1b_ids = _train_ids("p1a"), _train_ids("p1b")
    assert len(set(p1a_ids)) == len(p1a_ids) == 51
    a = tmp_path / "a" / "configs"
    write_p1a(a)
    assert {p.name: p.read_bytes() for p in (a / "runs").glob("p1-*.yaml")} == _committed(p1a_ids)
    assert (a / "queues" / "p1a.csv").read_bytes() == (CONFIGS / "queues" / "p1a.csv").read_bytes()
    assert _manifest(a) == _pins(manifest, p1a_ids)

    assert p1b_ids == [f"p1-{s}-b1-sup-s0" for s in P1_SLOTS]  # the 8 S pilots, p1b's own rows
    real = tmp_path / "real" / "configs"
    write_p1a(real)
    write_p1b(p1.read_tab_caps(REPO / "results" / "p1" / "tab_caps.json"), real)
    regenerated = {p.name: p.read_bytes() for p in (real / "runs").glob("p1-*.yaml")}
    assert regenerated == _committed(p1a_ids) | _committed(p1b_ids)
    assert (real / "queues" / "p1b.csv").read_bytes() == (
        CONFIGS / "queues" / "p1b.csv"
    ).read_bytes()
    assert _manifest(real) == _pins(manifest, p1a_ids + p1b_ids)

    caps = p1.read_tab_caps(TAB_CAPS_FILE)
    alone = tmp_path / "b" / "configs"
    write_p1b(caps, alone)
    golden = _tree(GOLDEN)
    after_p1a = golden.pop("MANIFEST-p1.after-p1a.sha256")
    assert _tree(alone) == golden  # the 8 configs, the queue and the manifest: nothing else
    write_p1b(caps, a)  # after p1a: the same configs and queue, and the manifest of both
    assert _manifest(a) == after_p1a
    for rel, data in golden.items():
        if not rel.endswith("MANIFEST-p1.sha256"):
            assert (a / rel).read_bytes() == data, rel


# ---- p1mb: the micro-batch retry (X6, C G-14)


def _p1a_dir(tmp_path: Path) -> Path:
    out = tmp_path / "configs"
    write_p1a(out)
    return out


def test_p1mb_retry(tmp_path):
    from jepa_mu.runner.resolve import to_dict

    out = _p1a_dir(tmp_path)
    before = _manifest(out).splitlines(keepends=True)
    r = _gen("--phase", "p1mb", "--retry", f"{BASE}:128", "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert (out / f"runs/{BASE}-mb128.yaml").exists()
    base = read_run_config(out / "runs" / f"{BASE}.yaml")
    mb = read_run_config(out / "runs" / f"{BASE}-mb128.yaml")  # the resolver's -mb check passes
    assert (base.trainer.micro_batch, mb.trainer.micro_batch) == (256, 128)
    assert mb.run.run_id == f"{BASE}-mb128"
    assert (mb.run.cell_int, mb.run.seed, mb.run.kind) == (
        base.run.cell_int,
        base.run.seed,
        base.run.kind,
    )
    assert mb.horizon == base.horizon and mb.checkpoint == base.checkpoint
    left, right = to_dict(base), to_dict(mb)
    for d, rid, n in ((left, BASE, 256), (right, f"{BASE}-mb128", 128)):
        assert d["run"].pop("run_id") == rid and d["trainer"].pop("micro_batch") == n
    assert left == right  # nothing else differs
    assert _queue(out, "p1mb") == [
        {
            "order": "0",
            "run_id": f"{BASE}-mb128",
            "kind": "train",
            "depends_on": "",
            "max_resumes": "1",  # the base timing row's (A12)
            "budget_category": "row1/timing",
        }
    ]
    after = _manifest(out).splitlines(keepends=True)
    assert len(after) == 52 and set(before) <= set(after)  # every existing line byte-equal
    (new,) = [ln for ln in after if ln not in before]
    assert new.endswith(f"configs/runs/{BASE}-mb128.yaml\n".encode())
    assert after == sorted(after, key=lambda ln: ln.split(b"  ", 1)[1])
    assert json.loads((out / "p1-mb-retries.json").read_text("utf-8")) == {BASE: [128]}
    # a later retry appends; the first one's row, config and manifest line stay as they were
    first = (out / "queues" / "p1mb.csv").read_bytes()
    p1.write_p1mb({"p1-sc35-b2-sup-s0-shape": 64}, out_root=out)
    assert [(r["order"], r["run_id"], r["budget_category"]) for r in _queue(out, "p1mb")] == [
        ("0", f"{BASE}-mb128", "row1/timing"),
        ("1", "p1-sc35-b2-sup-s0-shape-mb64", "row1/shape"),
    ]
    assert (out / "queues" / "p1mb.csv").read_bytes().startswith(first)
    assert set(after) <= set(_manifest(out).splitlines(keepends=True))
    # regenerating p1a keeps the retries' pins and changes nothing
    snap = _tree(out)
    assert write_p1a(out).written == ()
    assert _tree(out) == snap


def test_p1mb_refusals(tmp_path):
    out = _p1a_dir(tmp_path)
    p1.write_p1mb({BASE: 128}, out_root=out)
    snap = _tree(out)
    cases = {
        "a p2 id": "p2-forda-b1-jepa-s0:128",
        "N = 256": f"{BASE}:256",
        "an unknown id": "p1-forda-b1-jepa-s3:128",  # in the grammar, in no queue
        "a repeated retry": f"{BASE}:128",
        "an mb id": f"{BASE}-mb128:64",
        "N = 96": f"{BASE}:96",
        "not an id": "forda:128",
        "no N": BASE,
    }
    for what, arg in cases.items():
        r = _gen("--phase", "p1mb", "--retry", arg, "--out", str(out))
        assert r.returncode == 2, (what, r.stdout, r.stderr)
        assert _tree(out) == snap, what  # a refusal writes nothing
    # it falls back and never climbs: 64 after 128, never 128 after 64
    assert _gen("--phase", "p1mb", "--retry", f"{BASE}:64", "--out", str(out)).returncode == 0
    snap = _tree(out)
    with pytest.raises(p1.UsageRefusal, match="already retried"):
        p1.write_p1mb({BASE: 128}, out_root=out)
    other = "p1-pendigits-b1-jepa-s0"
    p1.write_p1mb({other: 64}, out_root=out)
    snap = _tree(out)
    with pytest.raises(p1.UsageRefusal, match="never up"):
        p1.write_p1mb({other: 128}, out_root=out)
    assert _tree(out) == snap
    assert json.loads((out / "p1-mb-retries.json").read_text("utf-8")) == {
        BASE: [128, 64],
        other: [64],
    }
    # --retry is p1mb's and required there; --alternate is p1c's
    assert _gen("--phase", "p1mb", "--out", str(out)).returncode == 2
    assert _gen("--phase", "p1a", "--retry", f"{BASE}:128").returncode == 2


def test_p1mb_refuses_a_smoke_run(tmp_path):
    out = _p1a_dir(tmp_path)
    snap = _tree(out)
    for mulo in ("p1-cifar100-b1-jepa-s0-mulo", "p1-cifar100-b1-jepa-s0-muhi"):
        with pytest.raises(p1.UsageRefusal, match="smoke"):
            p1.write_p1mb({mulo: 128}, out_root=out)
        assert _gen("--phase", "p1mb", "--retry", f"{mulo}:128", "--out", str(out)).returncode == 2
    assert _tree(out) == snap


def test_p1mb_tried_set_is_the_queue_not_the_json(tmp_path):
    """M2: the retry list is rendered from p1mb.csv, so a lost or stale JSON cannot mislead."""
    out = _p1a_dir(tmp_path)
    p1.write_p1mb({BASE: 128}, out_root=out)
    listing = out / "p1-mb-retries.json"
    good = listing.read_bytes()
    listing.write_text("{}\n", encoding="utf-8")  # a crash between the two writes, or an edit
    with pytest.raises(p1.UsageRefusal, match="already retried"):
        p1.write_p1mb({BASE: 128}, out_root=out)  # the queue says so, not the JSON
    p1.write_p1mb({BASE: 64}, out_root=out)  # and the next retry renders the whole list again
    assert json.loads(listing.read_text("utf-8")) == {BASE: [128, 64]}
    listing.unlink()
    p1.write_p1mb({"p1-sc35-b2-sup-s0-shape": 64}, out_root=out)
    assert json.loads(listing.read_text("utf-8")) == {
        BASE: [128, 64],
        "p1-sc35-b2-sup-s0-shape": [64],
    }
    assert good != listing.read_bytes()


def test_p1mb_refuses_an_unpinned_or_edited_base(tmp_path):
    out = _p1a_dir(tmp_path)
    _edit_lr(out / "runs" / f"{BASE}.yaml")
    snap = _tree(out)
    with pytest.raises(p1.UsageRefusal, match="not a pinned P1 run"):
        p1.write_p1mb({BASE: 128}, out_root=out)
    assert _tree(out) == snap
    empty = tmp_path / "empty" / "configs"  # no p1a here: no queue knows the id
    with pytest.raises(p1.UsageRefusal, match="not a pinned P1 run"):
        p1.write_p1mb({"p1-forda-b1-jepa-s0": 128}, out_root=empty)
    assert not empty.exists()


# ---- p1c: an alternate's P1 treatment (RD-D7, D G-7 and G-7b)


def test_rd_d7_alternate_treatment(tmp_path):
    """RD-D7: the full P1 treatment per alternate, in two steps like p1a and p1b."""
    out = _p1a_dir(tmp_path)
    before = _manifest(out).splitlines(keepends=True)
    written = p1.write_p1c(["higgs"], out_root=out)  # step 1: timing + the 5 shape combos
    assert len(written) == 7 and written[-1] == out / "queues" / "p1c.csv"
    rows = _queue(out, "p1c")
    assert [r["run_id"] for r in rows] == ["p1-higgs-b1-jepa-s0"] + [
        f"p1-higgs-{b}-{a}-s0-shape" for b, a in SHAPE_COMBOS
    ]
    assert [r["order"] for r in rows] == [str(i) for i in range(6)]
    assert {r["budget_category"] for r in rows} == {"row1/alt-timing"}
    assert {(r["kind"], r["depends_on"], r["max_resumes"]) for r in rows} == {("train", "", "1")}
    timing = read_run_config(out / "runs" / "p1-higgs-b1-jepa-s0.yaml")
    assert (timing.run.kind, timing.horizon.max_epochs) == ("timing", 30)
    assert timing.checkpoint.force_epochs == (10, 20) and timing.horizon.plateau_stop is False
    assert timing.run.cell_int == 1000 + prediction_rows().index("higgs__b1")  # D G-7b
    shape = read_run_config(out / "runs" / "p1-higgs-b3-sup-s0-shape.yaml")
    assert shape.run.cell_int == 1000 + prediction_rows().index("higgs__b3")
    assert (shape.run.kind, shape.horizon.max_steps) == (
        "shape",
        min(200, steps_per_epoch("higgs")),
    )
    assert not (out / "runs" / "p1-higgs-b1-sup-s0.yaml").exists()  # the pilot is step 2
    mid = _manifest(out).splitlines(keepends=True)
    assert len(mid) == 51 + 6 and set(before) <= set(mid)

    # step 2, once the time-cap exists: the S pilot, appended to the same queue
    first = (out / "queues" / "p1c.csv").read_bytes()
    with pytest.raises(ValueError, match="higgs"):
        p1.write_p1c(["higgs"], out_root=out, tab_caps={})
    p1.write_p1c(["higgs"], out_root=out, tab_caps={"higgs": 55})
    rows = _queue(out, "p1c")
    assert len(rows) == 7 and (out / "queues" / "p1c.csv").read_bytes().startswith(first)
    assert rows[6] == {
        "order": "6",
        "run_id": "p1-higgs-b1-sup-s0",
        "kind": "train",
        "depends_on": "",
        "max_resumes": "3",
        "budget_category": "row1/alt-timing",
    }
    pilot = read_run_config(out / "runs" / "p1-higgs-b1-sup-s0.yaml")
    assert (pilot.run.kind, pilot.horizon.max_epochs, pilot.horizon.plateau_stop) == (
        "s_pilot",
        55,
        True,
    )
    after = _manifest(out).splitlines(keepends=True)
    assert len(after) == 58 and set(mid) <= set(after) and set(before) <= set(after)

    # a repeated call is a no-op; regenerating p1a changes nothing; p1b joins the same manifest
    snap = _tree(out)
    assert p1.write_p1c(["higgs"], out_root=out) == []
    assert p1.write_p1c(["higgs"], out_root=out, tab_caps={"higgs": 55}) == []
    assert write_p1a(out).written == ()
    assert _tree(out) == snap
    write_p1b(TAB_CAPS, out)
    assert len(_manifest(out).splitlines()) == 66
    # an edited alternate config is not pinned by regenerating another phase
    _edit_lr(out / "runs" / "p1-higgs-b1-jepa-s0.yaml")
    with pytest.raises(ValueError, match="p1-higgs-b1-jepa-s0.*no longer matches"):
        write_p1a(out)


def test_p1c_refuses_what_is_not_an_alternate(tmp_path):
    out = _p1a_dir(tmp_path)
    snap = _tree(out)
    for bad in (["forda"], ["higgs", "higgs"], [], ["cifar100"], ["nosuchdata"]):
        with pytest.raises(p1.UsageRefusal):
            p1.write_p1c(bad, out_root=out)
    assert _tree(out) == snap
    # the pilot of a non-tabular alternate takes its planned P cap, so it needs no time-cap
    p1.write_p1c(["wafer"], out_root=out, tab_caps={})
    wafer = read_run_config(out / "runs" / "p1-wafer-b1-sup-s0.yaml")
    assert wafer.horizon.max_epochs == 300 and wafer.run.kind == "s_pilot"
    with pytest.raises(ValueError, match="already"):
        p1.write_p1c(["wafer"], out_root=out, tab_caps={"wafer": 5})


def test_p1c_cli(tmp_path):
    out = _p1a_dir(tmp_path)
    r = _gen("--phase", "p1c", "--alternate", "higgs", "--out", str(out))
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("p1c: 7 files written"), r.stdout
    assert "MANIFEST-p1.sha256 now has 57 entries" in r.stdout
    caps = tmp_path / "caps.json"
    caps.write_text('{"higgs": 55}', encoding="utf-8")
    r = _gen("--phase", "p1c", "--alternate", "higgs", "--tab-caps", str(caps), "--out", str(out))
    assert r.returncode == 0 and r.stdout.startswith("p1c: 2 files written"), r.stdout
    assert _gen("--phase", "p1c", "--out", str(out)).returncode == 2  # no --alternate
    assert _gen("--phase", "p1c", "--alternate", "forda", "--out", str(out)).returncode == 2
    assert _gen("--phase", "p1a", "--alternate", "higgs").returncode == 2
