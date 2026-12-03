"""The phase smoke: ``runner.smoke``, ``tools/smoke.py`` and the run entrypoint's smoke mode (plan
Task 15b; digest 06 §2.2; rulings R1, R12, R15, R17).

The smoke is the first GPU contact after the user's review: every P1 model shape goes through
the real entrypoint (``python -I -m jepa_mu.runner.run ... --smoke-steps N``) and the real
preflight, with one kill/resume cycle per shape. Here it runs on the CPU only. The fast tests pin
the shape list, the ``--smoke-steps`` guards in ``runner.run``, the queue's inability to emit the
flag, the refusals before any launch, the preflight-only run that comes before anything is
created, the per-shape verdict (VRAM on a CUDA-typed summary included), the ledger charge of the
CUDA path, the wait for a killed child's process group to empty before child 2 starts (real
``sh`` processes), the probe child (a crash in one shape is that shape's error), the partial
result of an aborted smoke (a real ``sh`` child, Ctrl-C), the GPU resume-determinism step of a
CUDA smoke wired through fakes (nothing is executed), and, in a subprocess, that the smoke
process never imports torch. The slow test runs two shapes end to end on fake data past the
preflight through the test-only skip. Nothing here touches the GPU: CUDA is hidden
(tests/conftest.py), every real child gets ``--device cpu``, and ``"cuda"`` is only ever a
string handed to fakes.
"""

import importlib.util
import itertools
import json
import math
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_mu.data import registry
from jepa_mu.runner import budget, run, sdpa_check, smoke
from jepa_mu.runner import queue as q
from jepa_mu.runner.p1 import P1_SLOTS
from jepa_mu.runner.plan import PHASES, parse_run_id
from jepa_mu.runner.resolve import read_run_config, to_dict
from jepa_mu.runner.run import (
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    TEST_SKIP_ENV,
    TEST_SKIP_VALUE,
    Trained,
    read_status,
)
from jepa_mu.train.loop import RunOutcome
from jepa_mu.utils.log import CsvLog, event

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "configs" / "runs"
P1A = REPO / "configs" / "queues" / "p1a.csv"
MULO = "p1-cifar100-b1-jepa-s0-mulo"
TIMING = "p1-forda-b1-jepa-s0"
GIB = 2**30


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_REAL_SDPA_CHILD = smoke.run_sdpa_child


@pytest.fixture(autouse=True)
def _no_cuda_sdpa_child(monkeypatch):
    """A CUDA smoke runs the SDPA bitwise check as a real child whose environment shows the GPU
    (``runner.queue.child_env``). Every test that drives a CUDA smoke must pass a fake
    ``sdpa_runner``; this guard turns a forgotten one into a failure instead of a GPU run. A real
    CPU child still runs (the plumbing test below)."""

    def guarded(argv, env, log):
        assert "cuda" not in list(argv), f"a real SDPA child on CUDA from a test: {argv}"
        return _REAL_SDPA_CHILD(argv, env, log)

    monkeypatch.setattr(smoke, "run_sdpa_child", guarded)


@pytest.fixture
def child_env(monkeypatch):
    """main() sets these process variables; register them so they are restored afterwards."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv(q.QUEUE_COMMIT_ENV, raising=False)
    monkeypatch.delenv(TEST_SKIP_ENV, raising=False)


def _passes(ctx) -> list[str]:
    return []


def _must_not_run(*args, **kwargs):
    raise AssertionError("must not be called")


def _trainer(seen: dict | None = None):
    """A ``train_fn`` that records the config it was handed and returns a finished outcome."""

    def train(cfg, run_dir, **kw):
        if seen is not None:
            seen["cfg"] = cfg
        out = RunOutcome(stopped_by="max_steps", epochs_trained=1, steps=cfg.horizon.max_steps or 1,
                         best_epoch=1, gpu_s=1.0, peak_vram_bytes=None,
                         primary_path=run_dir / "primary.pt", resumed=False)  # fmt: skip
        return Trained(outcome=out, spe=3)

    return train


def _argv(run_id: str, runs: Path, *extra: str) -> list[str]:
    return [run_id, "--runs-root", str(runs), "--device", "cpu", *extra]


# --------------------------------------------------------------------------- the shape list


def test_smoke_shapes_p1():
    """50 shapes from the committed p1a.csv in first-appearance order; every P1 slot's b1 sup
    (the p1b S-pilot shape) is already among them as its ``-shape`` row; base runs prefer the
    ``-shape`` run, else the shape's first train row."""
    shapes = smoke.smoke_shapes("p1")
    assert len(shapes) == 50 and len(set(shapes)) == 50
    assert shapes[:3] == [("cifar100", "b1", "jepa"), ("forda", "b1", "jepa"),
                          ("elecdev", "b1", "jepa")]  # fmt: skip
    assert shapes[-1] == ("cifar100", "b3", "jepa")  # the R16 anchor shape, last row of p1a
    assert all((slot, "b1", "sup") in shapes for slot in P1_SLOTS)
    assert {bb for _, bb, _ in shapes} == {"b1", "b2", "b3"}
    base = {t.shape: t.row.run_id for t in smoke.smoke_targets("p1")}
    assert list(base) == shapes
    assert base[("cifar100", "b1", "jepa")] == MULO  # no -shape run: the first train row
    assert base[("forda", "b1", "jepa")] == TIMING
    assert base[("forda", "b2", "sup")] == "p1-forda-b2-sup-s0-shape"
    assert base[("cifar100", "b3", "jepa")] == "p1-cifar100-b3-jepa-s0-shape"
    assert all(t.row.kind == "train" for t in smoke.smoke_targets("p1"))


def test_smoke_shapes_adds_a_missing_s_pilot_shape():
    """A P1 slot whose b1 sup shape the queue lacks still gets it (appended after the queue's
    shapes), based on its p1b S-pilot run id."""
    rows = [r for r in q.read_queue(P1A) if r.run_id != "p1-adult-b1-sup-s0-shape"]
    targets = smoke._targets_from_rows("p1", rows)
    assert [t.shape for t in targets][-1] == ("adult", "b1", "sup")
    assert targets[-1].row.run_id == "p1-adult-b1-sup-s0"
    assert len(targets) == 50


def test_arm_r_rows_are_no_smoke_shape():
    """R-T24e (plan:1369): an Arm R row trains nothing, so it is no shape: it is skipped by its
    run id, before its config is read (none exists for this one), and changes no other target."""
    rows = q.read_queue(P1A)
    rand = q.QueueRow(order=len(rows), run_id="p2-forda-b1-rand-s0", kind="train",
                      depends_on=(), max_resumes=3, budget_category="row13/eval")  # fmt: skip
    assert smoke._targets_from_rows("p2", [rand]) == []
    with_r = smoke._targets_from_rows("p1", [*rows, rand])
    assert [(t.shape, t.row) for t in with_r] == [
        (t.shape, t.row) for t in smoke._targets_from_rows("p1", rows)
    ]


def test_smoke_shapes_unknown_phase(tmp_path):
    """A phase without a queue file raises; it never yields an empty shape list. The phase must
    be one no generator can have written a queue for since (G3 wrote p2a-p7a): in the
    repository, one outside the run-id grammar; under a scratch root with no queues, p7."""
    assert "p8" not in PHASES
    with pytest.raises(FileNotFoundError, match="no queue file for phase 'p8'"):
        smoke.smoke_shapes("p8")
    with pytest.raises(FileNotFoundError, match="no queue file for phase 'p7'"):
        smoke.smoke_shapes("p7", root=tmp_path)


def test_smoke_grid_targets_18(tmp_path):
    """D T-16 (D G-18): the P2 queue G3 generates (``runner.grid.write_grid``, here into a scratch
    root) has 18 shapes, the 3 TS datasets x 3 backbones x Arms P and S, and no Arm R shape. Each
    is based on its first train row, the ``lrA`` sweep point: the queue trains the sweeps first."""
    from fixtures.grid_g3 import synthetic_g3
    from fixtures.grid_root import make_root

    from jepa_mu.runner.grid import write_grid

    root = make_root(tmp_path / "root")
    write_grid(synthetic_g3(), out_root=root / "configs", results_root=root / "results")
    targets = smoke.smoke_targets("p2", root=root)
    shapes = [t.shape for t in targets]
    assert len(shapes) == 18 == len(set(shapes))
    assert set(shapes) == {(ds, bb, arm) for ds in ("elecdev", "forda", "pendigits")
                           for bb in ("b1", "b2", "b3") for arm in ("jepa", "sup")}  # fmt: skip
    assert [t.row.run_id for t in targets] == [f"p2-{d}-{b}-{a}-s0-lrA" for d, b, a in shapes]
    assert smoke.smoke_shapes("p2", root=root) == shapes
    rows = q.read_queue(root / "configs" / "queues" / "p2a.csv")
    train = [r for r in rows if r.kind == "train"]
    assert any(parse_run_id(r.run_id).arm == "rand" for r in train)  # skipped, not absent


def test_smoke_base_rows_take_no_derived_lr(tmp_path):
    """R-T21b: a smoke reads the frozen layer only, so a base row may take at most the derived
    ``compute_cap_gpu_s`` (an S sweep point: its cap is optional). A base row whose kind takes a
    derived ``lr`` (a final: null in its frozen layer) is refused when the targets are listed,
    before anything trains."""
    from fixtures.grid_root import grid_config, make_root

    from jepa_mu.runner.resolve import required_derived

    root = make_root(tmp_path / "root")
    sweep, final = "p2-forda-b1-sup-s0-lrA", "p2-forda-b1-jepa-s0"
    for rid in (sweep, final):
        grid_config(root, rid)
    queue = root / "configs" / "queues" / "p2a.csv"
    queue.parent.mkdir(parents=True)

    def cfg(rid: str):
        return read_run_config(root / "configs" / "runs" / f"{rid}.yaml", root=root / "configs",
                               cells_csv=root / "results" / "cells.csv")  # fmt: skip

    def write(*rids: str) -> None:
        lines = [",".join(q.QUEUE_COLUMNS)]
        lines += [f"{i},{rid},train,,3,reserve/tuning" for i, rid in enumerate(rids)]
        queue.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write(sweep)
    [target] = smoke.smoke_targets("p2", root=root)
    assert target.row.run_id == sweep
    assert required_derived(cfg(sweep)) == {"compute_cap_gpu_s"}
    write(sweep, final)
    assert "lr" in required_derived(cfg(final))
    with pytest.raises(smoke.SmokeRefused, match=f"base run {final} takes the derived"):
        smoke.smoke_targets("p2", root=root)


def test_smoke_base_rows_skip_hfix(tmp_path):
    """C G-6: ``horizon.hfix`` (seed 0's final, continued past its plateau to the cap) refuses a
    ``max_steps`` horizon, and the smoke's step cut (``run.smoke_config``) is one. A phase with no
    sweep rows (P6, the anchor) lists seed 0 first, so its shapes take their first row without
    ``hfix`` (the P6 smoke of 2026-12-02 at e9f3519 crashed on s0 in both shapes). A shape whose
    every row has ``hfix`` keeps its first row: the shape list also prices the projection's smoke
    term (``analysis.g3.remaining_smoke_h``), so every shape is still listed."""
    from fixtures.grid_root import grid_config, make_root

    root = make_root(tmp_path / "root")
    s0, s1, s2 = (f"p6-cifar100-b1-jepa-s{s}" for s in range(3))
    for rid in (s0, s1, s2):
        grid_config(root, rid)
    queue = root / "configs" / "queues" / "p6a.csv"
    queue.parent.mkdir(parents=True)

    def write(*rids: str) -> None:
        lines = [",".join(q.QUEUE_COLUMNS)]
        lines += [f"{i},{rid},train,,3,row12/anchor" for i, rid in enumerate(rids)]
        queue.write_text("\n".join(lines) + "\n", encoding="utf-8")

    write(s0, s1, s2)
    [target] = smoke.smoke_targets("p6", root=root)
    assert target.row.run_id == s1 and not target.sweep
    write(s0)
    [target] = smoke.smoke_targets("p6", root=root)
    assert target.row.run_id == s0
    assert smoke.smoke_shapes("p6", root=root) == [("cifar100", "b1", "jepa")]


def test_smoke_p6_targets_avoid_hfix():
    """The repository's P6 queue: both anchor shapes are based on seed 1, a row the smoke's
    ``max_steps`` cut can train, and P2-P5 keep their ``lrA`` sweep base runs."""
    p6 = smoke.smoke_targets("p6")
    assert [t.row.run_id for t in p6] == ["p6-cifar100-b1-jepa-s1", "p6-cifar100-b3-jepa-s1"]
    assert not any(read_run_config(RUNS / f"{t.row.run_id}.yaml").horizon.hfix for t in p6)
    for phase in ("p2", "p3", "p4", "p5"):
        assert all(parse_run_id(t.row.run_id).suffix == "lrA" for t in smoke.smoke_targets(phase))


def test_smoke_p1_reads_p1c(tmp_path):
    """D G-7b: a swapped-in alternate's P1 treatment (``runner.p1.write_p1c``: ``p1c.csv``) adds
    its shapes after p1a's; without the file the list is p1a's alone. ``run_smoke`` still refuses
    a shape its phase does not train (the repository has no ``p1c.csv``, so higgs is unknown)."""
    from fixtures.grid_root import make_root

    from jepa_mu.runner.p1 import SHAPE_COMBOS, write_p1a, write_p1c

    root = make_root(tmp_path / "root")
    write_p1a(root / "configs")
    base = smoke.smoke_targets("p1", root=root)
    assert [t.shape for t in base] == smoke.smoke_shapes("p1")  # the committed p1a's 50
    write_p1c(["higgs"], out_root=root / "configs")  # step 1: the timing run + 5 shape runs
    targets = smoke.smoke_targets("p1", root=root)
    assert targets[: len(base)] == base
    added = {t.shape: t.row.run_id for t in targets[len(base) :]}
    assert added == {
        ("higgs", "b1", "jepa"): "p1-higgs-b1-jepa-s0",
        **{("higgs", b, a): f"p1-higgs-{b}-{a}-s0-shape" for b, a in SHAPE_COMBOS},
    }
    with pytest.raises(smoke.SmokeRefused, match="is not a p1 shape"):
        smoke._plan("p1", [("higgs", "b1", "jepa")])


# --------------------------------------------------------------------------- run.py smoke mode


def test_smoke_steps_needs_a_runs_smoke_root(tmp_path, child_env, monkeypatch):
    """Usage exit 2 before any file is written: outside ``runs/smoke``, out of 1..200, and
    ``<repo>/runs`` itself even when the repository happens to live under a ``runs/smoke``."""
    for runs in (tmp_path / "runs", tmp_path / "smoke" / "runs", tmp_path / "runs" / "smok"):
        with pytest.raises(SystemExit) as e:
            run.main(_argv(MULO, runs, "--smoke-steps", "5"), preflight_fn=_must_not_run,
                     train_fn=_must_not_run)  # fmt: skip
        assert e.value.code == EXIT_USAGE
    for bad in ("0", "201", "five"):
        with pytest.raises(SystemExit) as e:
            run.main(_argv(MULO, tmp_path / "runs" / "smoke" / "x", "--smoke-steps", bad),
                     preflight_fn=_must_not_run, train_fn=_must_not_run)  # fmt: skip
        assert e.value.code == EXIT_USAGE
    from jepa_mu.runner import resolve

    fake_repo = tmp_path / "runs" / "smoke" / "repo"  # <repo>/runs contains runs/smoke ...
    monkeypatch.setattr(resolve, "REPO_ROOT", fake_repo)
    with pytest.raises(SystemExit) as e:  # ... but is the real runs root: refused
        run.main([MULO, "--device", "cpu", "--smoke-steps", "5"], preflight_fn=_must_not_run,
                 train_fn=_must_not_run)  # fmt: skip
    assert e.value.code == EXIT_USAGE
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").rglob(MULO))


def test_smoke_path_is_the_resolved_run_directory(tmp_path, child_env):
    """The check judges the run directory itself, resolved (symlinks followed): inside
    ``<repo>/runs`` only ``<repo>/runs/smoke/...`` qualifies, so a ``runs/smoke`` nested in a real
    run's directory does not; outside it, a ``runs/smoke`` component is needed (pure path checks
    on the repository: nothing is created under its ``runs/``)."""
    ok = run.smoke_path_ok
    assert ok(REPO / "runs" / "smoke" / "p1-abc" / TIMING, REPO)
    assert ok(tmp_path / "runs" / "smoke" / "p1-abc" / TIMING, REPO)
    assert not ok(REPO / "runs", REPO) and not ok(REPO / "runs" / TIMING, REPO)
    assert not ok(REPO / "runs" / TIMING / "runs" / "smoke" / "x", REPO)
    assert not ok(REPO / "runs" / "smokehouse" / "x", REPO)
    assert not ok(tmp_path / "runs" / "smok" / TIMING, REPO)
    root = tmp_path / "runs" / "smoke" / "p1-test"
    root.mkdir(parents=True)
    elsewhere = tmp_path / "real" / TIMING
    elsewhere.mkdir(parents=True)
    (root / TIMING).symlink_to(elsewhere)  # the root qualifies, the run directory lands outside
    assert ok(root, REPO) and not ok(root / TIMING, REPO)
    for extra in ((), ("--preflight-only",)):
        with pytest.raises(SystemExit) as e:
            run.main(_argv(TIMING, root, "--smoke-steps", "5", *extra),
                     preflight_fn=_must_not_run, train_fn=_must_not_run)  # fmt: skip
        assert e.value.code == EXIT_USAGE
    assert list(elsewhere.iterdir()) == []
    into_repo = "p1-adult-b3-sup-s0-shape"  # a dangling link to where the queue keeps real runs
    (root / into_repo).symlink_to(REPO / "runs" / into_repo)
    assert not ok(root / into_repo, REPO)
    with pytest.raises(SystemExit) as e:
        run.main(_argv(into_repo, root, "--smoke-steps", "5"), preflight_fn=_must_not_run,
                 train_fn=_must_not_run)  # fmt: skip
    assert e.value.code == EXIT_USAGE
    (root / MULO).symlink_to(tmp_path / "runs" / "smoke" / "other" / MULO)  # smoke to smoke: fine
    assert ok(root / MULO, REPO)


def test_smoke_steps_override_in_memory_and_recorded(tmp_path, child_env):
    """The run dir's config.yaml stays the committed bytes; the trainer gets max_steps N and
    force_epochs (1,), everything else unchanged; meta.json records smoke_steps."""
    runs = tmp_path / "runs" / "smoke" / "p1-test"
    seen: dict = {}
    rc = run.main(_argv(TIMING, runs, "--smoke-steps", "7"), preflight_fn=_passes,
                  train_fn=_trainer(seen))  # fmt: skip
    assert rc == 0
    run_dir = runs / TIMING
    assert (run_dir / "config.yaml").read_bytes() == (RUNS / f"{TIMING}.yaml").read_bytes()
    committed = read_run_config(RUNS / f"{TIMING}.yaml")
    cfg = seen["cfg"]
    assert cfg.horizon.max_steps == 7 and cfg.checkpoint.force_epochs == (1,)
    want = to_dict(committed)
    want["horizon"]["max_steps"], want["checkpoint"]["force_epochs"] = 7, [1]
    assert to_dict(cfg) == want
    assert run.smoke_config(committed, 7) == cfg
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["smoke_steps"] == 7
    # A normal run's meta.json carries no smoke key.
    plain = tmp_path / "runs" / "plain"
    assert run.main(_argv(TIMING, plain), preflight_fn=_passes, train_fn=_trainer()) == 0
    assert "smoke_steps" not in json.loads((plain / TIMING / "meta.json").read_text())


def test_smoke_steps_restart_must_match(tmp_path, child_env, monkeypatch):
    # In-process "restarts": this process would still hold the first start's run lock (the
    # kernel drops it only at exit), so the lock is stubbed; the CPU end-to-end test restarts
    # real processes.
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)
    runs = tmp_path / "runs" / "smoke" / "p1-test"
    assert run.main(_argv(TIMING, runs, "--smoke-steps", "7"), preflight_fn=_passes,
                    train_fn=_trainer()) == 0  # fmt: skip
    for extra in (("--smoke-steps", "8"), ()):
        rc = run.main(_argv(TIMING, runs, *extra), preflight_fn=_passes, train_fn=_must_not_run)
        st = read_status(runs / TIMING)
        assert rc == EXIT_USAGE and st["exit_code"] == EXIT_USAGE
        assert "--smoke-steps" in st["exit_cause"], st["exit_cause"]
    starts = json.loads((runs / TIMING / "meta.json").read_text())["starts"]
    assert len(starts) == 1  # a refused restart adds no start record
    assert run.main(_argv(TIMING, runs, "--smoke-steps", "7"), preflight_fn=_passes,
                    train_fn=_trainer()) == 0  # fmt: skip
    # The reverse: a run started without the flag never gets it later.
    other = tmp_path / "runs" / "smoke" / "p1-plain"
    assert run.main(_argv(TIMING, other), preflight_fn=_passes, train_fn=_trainer()) == 0
    rc = run.main(_argv(TIMING, other, "--smoke-steps", "7"), preflight_fn=_passes,
                  train_fn=_must_not_run)  # fmt: skip
    assert rc == EXIT_USAGE


def test_queue_never_emits_smoke_steps():
    """The flag is the smoke tool's alone: no queue row, with any operational flags, gets it."""
    assert "--smoke-steps" not in q.OPERATIONAL_FLAGS and "--smoke-steps" not in q.TRAIN_FLAGS
    values = {
        "device": (None, "cpu", "cuda"),
        "data_root": (None, Path("/d")),
        "runs_root": (None, Path("/r/runs/smoke/x")),
        "budget_path": (None, Path("/b.csv")),
    }
    for row in q.read_queue(P1A):
        for combo in itertools.product(*values.values()):
            argv = q.child_command(row, **dict(zip(values, combo, strict=True)))
            assert "--smoke-steps" not in argv, (row.run_id, argv)


# --------------------------------------------------------------------------- meta.json guard


def test_unreadable_meta_is_a_rundev_refusal(tmp_path, child_env, capsys, monkeypatch):
    """Carried from 14b: a corrupt or partial meta.json is a refusal (exit 3), never a crash."""
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)  # in-process restarts
    runs = tmp_path / "runs"
    run_dir = runs / MULO
    run_dir.mkdir(parents=True)
    whole = json.dumps({"starts": [{"device": "cpu", "preflight": "passed"}]})
    bad = {
        "truncated": whole[: len(whole) // 2],
        "empty": "",
        "no starts": json.dumps({"run_id": MULO}),
        "start lacks preflight": json.dumps({"starts": [{"device": "cpu"}]}),
        "not an object": "[]",
    }
    for text in bad.values():
        (run_dir / "meta.json").write_text(text, encoding="utf-8")
        (line,) = run.run_dir_checks(run_dir, MULO, REPO, "cpu")
        assert line.startswith("PREFLIGHT-FAIL RUNDEV meta.json unreadable: "), line
        with pytest.raises(run.MetaUnreadable):
            run.read_meta(run_dir)
    (run_dir / "meta.json").write_text(bad["truncated"], encoding="utf-8")
    capsys.readouterr()
    rc = run.main(_argv(MULO, runs, "--preflight-only"), preflight_fn=_passes)
    (line,) = capsys.readouterr().out.splitlines()
    assert rc == EXIT_PREFLIGHT and line.startswith("PREFLIGHT-FAIL RUNDEV meta.json unreadable")
    rc = run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_must_not_run)
    st = read_status(run_dir)
    assert rc == EXIT_PREFLIGHT and st["exit_code"] == EXIT_PREFLIGHT
    assert st["exit_cause"].startswith("PREFLIGHT-FAIL RUNDEV meta.json unreadable")
    assert (run_dir / "meta.json").read_text() == bad["truncated"]  # left for a human
    # The test-only skip skips run_dir_checks; write_meta's read refuses the same way.
    (run_dir / "status.json").unlink()
    capsys.readouterr()
    monkeypatch.setenv(TEST_SKIP_ENV, TEST_SKIP_VALUE)
    rc = run.main(_argv(MULO, runs), preflight_fn=_must_not_run, train_fn=_must_not_run)
    st = read_status(run_dir)
    assert rc == EXIT_PREFLIGHT, st
    assert st["exit_cause"].startswith("PREFLIGHT-FAIL RUNDEV meta.json unreadable")
    assert capsys.readouterr().out.startswith("PREFLIGHT-FAIL RUNDEV meta.json unreadable")
    assert (run_dir / "meta.json").read_text() == bad["truncated"]


# --------------------------------------------------------------------------- run.py: finish, preflight-only


def test_finish_reads_meta_through_read_meta(tmp_path, child_env):
    """Step 8 reads meta.json through ``read_meta``: one broken while the run trained is a
    ``MetaUnreadable`` crash (recorded, exit 1; the restart's RUNDEV then refuses), never a bare
    JSON error, and its bytes are left for a human."""
    runs = tmp_path / "runs"

    def corrupting(cfg, run_dir, **kw):
        (run_dir / "meta.json").write_text("{", encoding="utf-8")
        return _trainer()(cfg, run_dir, **kw)

    with pytest.raises(run.MetaUnreadable):
        run.main(_argv(TIMING, runs), preflight_fn=_passes, train_fn=corrupting)
    st = read_status(runs / TIMING)
    assert st["exit_code"] == run.EXIT_CRASH and "MetaUnreadable" in st["exit_cause"], st
    assert (runs / TIMING / "meta.json").read_text() == "{"


def test_preflight_only_makes_the_start_decision_and_writes_nothing(
    tmp_path, child_env, capfd, monkeypatch
):
    """``--preflight-only`` decides as a start would (``child_preflight``): the preflight's lines,
    or the test-only skip where a start would honour it (a warning on stderr), or the TESTSKIP
    refusal where it would not. It writes nothing, not even the runs root."""
    root = tmp_path / "runs" / "smoke" / "p1-test"
    argv = _argv(TIMING, root, "--smoke-steps", "4", "--preflight-only")
    assert run.main(argv, preflight_fn=_passes, train_fn=_must_not_run) == 0

    def fails(ctx):
        return ["PREFLIGHT-FAIL PF11 no baseline (test)"]

    assert run.main(argv, preflight_fn=fails, train_fn=_must_not_run) == EXIT_PREFLIGHT
    assert capfd.readouterr().out.splitlines() == ["PREFLIGHT-FAIL PF11 no baseline (test)"]
    monkeypatch.setenv(TEST_SKIP_ENV, TEST_SKIP_VALUE)
    assert run.main(argv, preflight_fn=_must_not_run, train_fn=_must_not_run) == 0
    got = capfd.readouterr()
    assert got.out == "" and "preflight skipped" in got.err
    cuda = [TIMING, "--runs-root", str(root), "--device", "cuda", "--smoke-steps", "4",
            "--preflight-only"]  # fmt: skip
    assert run.main(cuda, preflight_fn=_must_not_run, train_fn=_must_not_run) == EXIT_PREFLIGHT
    assert capfd.readouterr().out.startswith("PREFLIGHT-FAIL TESTSKIP")  # the skip is CPU-only
    assert not (tmp_path / "runs").exists()


# --------------------------------------------------------------------------- run_smoke pieces


def _preflight_ok(calls: list | None = None):
    """A ``PreflightRunner`` that passes (nothing is executed)."""

    def runner(argv, env):
        if calls is not None:
            calls.append((list(argv), dict(env)))
        return 0, ""

    return runner


def test_run_smoke_refuses_before_any_launch(tmp_path, monkeypatch):
    """An existing run directory (an earlier smoke at this commit; a dangling symlink counts), an
    existing probe directory, an unknown shape, no shape, a steps value out of range, a device
    that is not one of the smoke's strings, or a runs root outside ``runs/smoke``: refused before
    the preflight, nothing launched."""
    monkeypatch.setattr(smoke, "launch_child", _must_not_run)
    monkeypatch.setattr(smoke, "run_preflight_child", _must_not_run)
    root = tmp_path / "runs" / "smoke" / "p1-test"
    (root / TIMING).mkdir(parents=True)
    kw = {"device": "cpu", "runs_root": root, "out": tmp_path / "out.json"}
    with pytest.raises(smoke.SmokeRefused, match="already exists"):
        smoke.run_smoke("p1", shapes=[("forda", "b1", "jepa")], **kw)
    (root / "p1-adult-b3-sup-s0-shape").symlink_to(tmp_path / "gone")
    with pytest.raises(smoke.SmokeRefused, match="already exists"):
        smoke.run_smoke("p1", shapes=[("adult", "b3", "sup")], **kw)
    (root / smoke.PROBE_DIR).mkdir()
    with pytest.raises(smoke.SmokeRefused, match="probe already exists"):
        smoke.run_smoke("p1", shapes=[("cifar100", "b1", "jepa")], **kw)
    with pytest.raises(smoke.SmokeRefused, match="not a p1 shape"):
        smoke.run_smoke("p1", shapes=[("forda", "b9", "jepa")], **kw)
    with pytest.raises(smoke.SmokeRefused, match="no shapes"):
        smoke.run_smoke("p1", shapes=[], **kw)
    with pytest.raises(smoke.SmokeRefused, match="steps"):
        smoke.run_smoke("p1", shapes=[("adult", "b3", "sup")], steps=0, **kw)
    with pytest.raises(smoke.SmokeRefused, match="device"):
        smoke.run_smoke("p1", shapes=[("adult", "b3", "sup")], device=torch.device("cpu"),
                        runs_root=root, out=tmp_path / "out.json")  # fmt: skip
    with pytest.raises(smoke.SmokeRefused, match="runs/smoke"):
        smoke.run_smoke("p1", shapes=[("adult", "b3", "sup")], device="cpu",
                        runs_root=tmp_path / "runs", out=tmp_path / "out.json")  # fmt: skip
    assert not (tmp_path / "out.json").exists()


def test_run_smoke_preflights_first_and_creates_nothing_on_refusal(tmp_path, monkeypatch, capsys):
    """Before anything is created: ``runner.run <first base run> ... --preflight-only`` with the
    shape children's argv and environment. A refusal prints its lines and raises
    ``SmokePreflightRefused`` (the tool exits 3), leaving no runs root and no result, so a smoke
    run again after the fix starts clean."""
    monkeypatch.setattr(smoke, "launch_child", _must_not_run)
    calls: list = []
    lines = ["PREFLIGHT-FAIL PF11 no baseline: results/env_baseline.json is not committed"]

    def refusing(argv, env):
        calls.append((list(argv), dict(env)))
        return EXIT_PREFLIGHT, "".join(ln + "\n" for ln in lines)

    monkeypatch.setattr(smoke, "run_preflight_child", refusing)
    root, out = tmp_path / "runs" / "smoke" / "p1-test", tmp_path / "out.json"
    extra = {"OMP_NUM_THREADS": "4"}
    shapes = [("forda", "b1", "jepa"), ("adult", "b3", "sup")]
    with pytest.raises(smoke.SmokePreflightRefused) as e:
        smoke.run_smoke("p1", device="cpu", steps=4, runs_root=root, shapes=shapes,
                        child_env_extra=extra, out=out)  # fmt: skip
    assert e.value.code == EXIT_PREFLIGHT and e.value.lines == lines
    assert isinstance(e.value, smoke.SmokeRefused)
    assert lines[0] in capsys.readouterr().out.splitlines()
    assert not (tmp_path / "runs").exists() and not out.exists()
    ((argv, env),) = calls
    want = q.child_command(_target(TIMING).row, device="cpu", data_root=None, runs_root=root)
    assert argv == [*want, "--smoke-steps", "4", "--preflight-only"]
    assert env == {**q.child_env(q.git_head(REPO), device="cpu"), **extra}
    tool = _load("tool_smoke_pf", REPO / "tools" / "smoke.py")
    seen: dict = {}
    real_run_smoke = smoke.run_smoke

    def seamed(phase, *, device, steps):
        seen.update(device=device, steps=steps)
        return real_run_smoke(phase, device=device, steps=steps, runs_root=root, shapes=shapes,
                              out=out)  # fmt: skip

    monkeypatch.setattr(smoke, "run_smoke", seamed)
    assert tool.main(["--phase", "p1", "--device", "cpu", "--steps", "4"]) == 3
    assert seen == {"device": "cpu", "steps": 4}  # a string: the tool imports no torch
    assert "refused by the preflight" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists() and not out.exists()


def test_preflight_crash_is_not_a_refusal(tmp_path, monkeypatch, capsys):
    """Only the entrypoint's own refusal exit (3) is a refusal, with the baseline advice. Any other
    exit (a crash, rc 1) is ``SmokePreflightCrashed``: its output printed, the tool exiting 4,
    nothing created, and no "record the baseline" advice anywhere."""
    monkeypatch.setattr(smoke, "launch_child", _must_not_run)
    lines = ["Traceback (most recent call last):", "RuntimeError: boom"]

    def crashing(argv, env):
        return 1, "".join(ln + "\n" for ln in lines)

    monkeypatch.setattr(smoke, "run_preflight_child", crashing)
    root, out = tmp_path / "runs" / "smoke" / "p1-test", tmp_path / "out.json"
    shapes = [("forda", "b1", "jepa")]
    with pytest.raises(smoke.SmokePreflightCrashed) as e:
        smoke.run_smoke("p1", device="cpu", steps=4, runs_root=root, shapes=shapes, out=out)
    assert not isinstance(e.value, smoke.SmokeRefused)  # nor a SmokePreflightRefused
    assert e.value.code == 1 and e.value.lines == lines
    assert "baseline" not in str(e.value) and "refused" not in str(e.value)
    assert lines[1] in capsys.readouterr().out.splitlines()
    assert not (tmp_path / "runs").exists() and not out.exists()
    tool = _load("tool_smoke_pf_crash", REPO / "tools" / "smoke.py")
    real_run_smoke = smoke.run_smoke
    monkeypatch.setattr(
        smoke, "run_smoke",
        lambda phase, *, device, steps: real_run_smoke(phase, device=device, steps=steps,
                                                       runs_root=root, shapes=shapes, out=out),
    )  # fmt: skip
    assert tool.main(["--phase", "p1", "--device", "cpu", "--steps", "4"]) == 4
    err = capsys.readouterr().err
    assert "crashed" in err and "baseline" not in err
    assert not (tmp_path / "runs").exists() and not out.exists()


def test_preflight_timeout_is_a_crash(tmp_path, monkeypatch, capsys):
    """A preflight child that outlives its timeout is killed (rc -9) and reported as a crash."""
    monkeypatch.setattr(smoke, "PREFLIGHT_TIMEOUT_S", 0.5)
    monkeypatch.setattr(smoke._Smoke, "argv", lambda self, row: ["sh", "-c", "echo hung; sleep 60"])
    sm = smoke._Smoke("p1", "cpu", 4, tmp_path, None, {"PATH": os.environ["PATH"]}, "0" * 40)
    with pytest.raises(smoke.SmokePreflightCrashed) as e:
        sm.preflight(_target(TIMING))
    assert e.value.code == -signal.SIGKILL and "hung" in e.value.lines
    assert "baseline" not in str(e.value)
    assert "hung" in capsys.readouterr().out


def _trained_dir(tmp_path: Path, *, peak, device: str, loss="0.5", stopped_by="max_steps",
                 rows=None):  # fmt: skip
    """A finished-looking smoke child's run directory (what child 2 leaves behind). ``rows``:
    ``(train_loss, val_metric)`` per epoch, in place of the one row ``(loss, "0.25")``."""
    d = tmp_path / TIMING
    d.mkdir(parents=True)
    run.write_status(d, run_id=TIMING, state="done", exit_code=0)
    log = CsvLog(d / "train_log.csv", ("epoch", "step", "train_loss", "val_metric"))
    for e, (tl, vm) in enumerate(rows or [(loss, "0.25")], start=1):
        log.append({"epoch": e, "step": 4 * e, "train_loss": tl, "val_metric": vm})
    event(d, "resume", "trainer", loaded_from="last", epoch=1, step=1, gpu_s=0.5)
    summary = {"stopped_by": stopped_by, "peak_vram_bytes": peak, "device": device}
    (d / "train_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return d


def test_trained_checks(tmp_path):
    from jepa_mu.analysis.p1 import VRAM_LIMIT_GIB

    assert smoke.VRAM_ENVELOPE_GIB == VRAM_LIMIT_GIB  # restated (analysis.p1 imports torch)
    ok, errors = smoke.trained_checks(_trained_dir(tmp_path / "a", peak=None, device="cpu"),
                                      "cpu")  # fmt: skip
    assert errors == [] and ok == {"finite": True, "resumed": True, "peak_vram_bytes": None}
    d = _trained_dir(tmp_path / "b", peak=int(3.5 * GIB), device="cuda")
    fields, errors = smoke.trained_checks(d, "cuda")
    assert fields["peak_vram_bytes"] == int(3.5 * GIB)
    assert len(errors) == 1 and "peak VRAM" in errors[0]
    assert smoke.trained_checks(_trained_dir(tmp_path / "c", peak=GIB, device="cuda"),
                                "cuda")[1] == []  # fmt: skip
    fields, errors = smoke.trained_checks(_trained_dir(tmp_path / "d", peak=None, device="cpu",
                                                       loss=""), "cpu")  # fmt: skip
    assert fields["finite"] is False and errors
    fields, errors = smoke.trained_checks(
        _trained_dir(tmp_path / "e", peak=None, device="cpu", stopped_by="diverged"), "cpu"
    )
    assert fields["finite"] is False and any("diverged" in e for e in errors)
    d = _trained_dir(tmp_path / "f", peak=None, device="cpu")
    (d / "events.jsonl").unlink()  # child 2 started fresh: no resume
    fields, errors = smoke.trained_checks(d, "cpu")
    assert fields["resumed"] is False and any("resume" in e for e in errors)


def test_trained_checks_sweep_validates_only_at_its_stop(tmp_path):
    """C G-8 (02:557): a sweep decides its stop before validating and validates only at the
    stopping epoch, so every earlier row logs an empty ``val_metric`` by design, never a
    divergence. The 2026-11-20 P2 smoke failed all 18 shapes on exactly those blanks. A sweep
    passes with blanks before a finite last row; anything else about its log still fails."""
    swept = [("0.9", ""), ("0.8", ""), ("0.7", "0.6")]

    def check(name, rows, *, sweep):
        return smoke.trained_checks(_trained_dir(tmp_path / name, peak=None, device="cpu",
                                                 rows=rows), "cpu", sweep=sweep)  # fmt: skip

    fields, errors = check("ok", swept, sweep=True)
    assert errors == [] and fields["finite"] is True
    for name, rows, sweep in (
        ("not-a-sweep", swept, False),  # every other run validates every epoch
        ("stop-blank", [("0.9", ""), ("0.8", "")], True),  # the stop must validate
        ("stop-nan", [("0.9", ""), ("0.8", "nan")], True),
        ("mid-validated", [("0.9", "0.7"), ("0.8", "0.6")], True),  # off-design: fails loudly
        ("loss-blank", [("", ""), ("0.8", "0.6")], True),  # train_loss: every row, every kind
    ):
        fields, errors = check(name, rows, sweep=sweep)
        assert fields["finite"] is False and any("train_log.csv" in e for e in errors), name


def test_targets_know_their_sweep_base_runs():
    """The flag comes from the base run's frozen config: every P2 base run is a sweep point (no
    shape row in the grid), and no P1 base run is a sweep."""
    p2 = smoke.smoke_targets("p2")
    assert len(p2) == 18 and all(t.sweep for t in p2)
    assert all(parse_run_id(t.row.run_id).suffix == "lrA" for t in p2)
    assert not any(t.sweep for t in smoke.smoke_targets("p1"))


FLASH = (
    "Flash Attention defaults to a non-deterministic algorithm. To explicitly enable determinism "
    "call torch.use_deterministic_algorithms(True, warn_only=False). (Triggered internally at "
    "/__w/pytorch/pytorch/aten/src/ATen/native/transformers/cuda/attention_backward.cu:157.)"
)  # verbatim, results/determinism/2026-11-21-sdpa-cuda/cuda_result.json
NO_DET_KERNEL = "adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation"
CLEAN = {"count": 0, "messages": [], "attention_kernel": 0, "other": 0}


def _det_event(run_dir: Path, message: str, kind: str | None) -> None:
    """One ``determinism_warning`` event as ``train.loop`` writes it (``kind`` None: an event
    written before the loop classified them)."""
    extra = {} if kind is None else {"warning_kind": kind}
    event(run_dir, "determinism_warning", "trainer", message=message, filename="f.py", lineno=7,
          **extra)  # fmt: skip


def test_shape_determinism_classifies_the_events_of_both_children(tmp_path):
    """Children 1 and 2 append to one ``events.jsonl``; each writes a distinct message once. The
    record counts them by class: an attention-kernel message is not an error here (whether it is
    one depends on the phase's SDPA bitwise check, after the shapes), every other message is,
    with the first such message. An event without a class counts as other."""
    from jepa_mu.train.loop import DETERMINISM_WARNING_KINDS

    assert smoke.ATTENTION_KERNEL in DETERMINISM_WARNING_KINDS  # restated: train.loop imports torch
    d = _trained_dir(tmp_path / "a", peak=None, device="cpu")
    for _ in range(2):  # child 1 and child 2 each log it
        _det_event(d, FLASH, "attention_kernel")
    record, errors = smoke.shape_determinism(d)
    assert record == {"count": 2, "messages": [FLASH], "attention_kernel": 2, "other": 0}
    assert errors == []
    _det_event(d, NO_DET_KERNEL, "generic")
    _det_event(d, "an op from an older trainer", None)
    record, errors = smoke.shape_determinism(d)
    assert record == {"count": 4, "messages": [FLASH, NO_DET_KERNEL, "an op from an older trainer"],
                      "attention_kernel": 2, "other": 2}  # fmt: skip
    assert errors == [f"determinism warnings: 2 other ({NO_DET_KERNEL})"]
    clean = _trained_dir(tmp_path / "b", peak=None, device="cpu")
    assert smoke.shape_determinism(clean) == (CLEAN, [])
    (clean / "events.jsonl").unlink()
    assert smoke.shape_determinism(clean) == (CLEAN, [])


@pytest.mark.parametrize("n_warnings", [2, 0])
def test_a_determinism_warning_fails_the_shape_and_is_recorded(tmp_path, monkeypatch, n_warnings):
    """Through ``_Smoke.train`` (the children faked: child 2 leaves a finished run directory, the
    checks are real): two warning events give ``determinism_warnings`` {count 2, messages} in the
    shape's record and an error, the shape still going on to its probe; none give count 0 and no
    error."""
    done = _trained_dir(tmp_path / "done", peak=None, device="cpu")
    (done / "primary.pt").write_bytes(b"x")
    for _ in range(n_warnings):
        event(done, "determinism_warning", "trainer", message="op X", filename="f", lineno=1)

    def fake_attempt(argv, env, run_dir, *, kill_at_checkpoint):
        if not kill_at_checkpoint:
            shutil.copytree(done, run_dir, dirs_exist_ok=True)
        return smoke._Attempt(rc=0, wall_s=0.1, start_utc="t", killed=kill_at_checkpoint,
                              timed_out=False, status={}, pgid=1, group_gone=True)  # fmt: skip

    monkeypatch.setattr(smoke, "run_attempt", fake_attempt)
    res = smoke._ShapeResult(_target(TIMING), tmp_path / "shape" / TIMING)
    sm = smoke._Smoke("p1", "cpu", 4, tmp_path, None, {}, "0" * 40)
    assert sm.train(res) is True
    rec = res.record()
    assert rec["determinism_warnings"] == {
        "count": n_warnings, "messages": ["op X"] if n_warnings else [], "attention_kernel": 0,
        "other": n_warnings,
    }  # fmt: skip
    assert res.trained  # a determinism warning fails the shape but its features are still measured
    assert rec["errors"] == (["determinism warnings: 2 other (op X)"] if n_warnings else [])


def test_charge_attempt_cuda_path(tmp_path):
    """On CUDA each child attempt is one ledger row under ``{phase}-smoke``; the CPU path never
    calls this. Exercised here so the GPU run cannot be its first use."""
    ledger = tmp_path / "budget.csv"
    for child, outcome in ((1, "interrupted"), (2, "done")):
        smoke.charge_attempt(ledger, phase="p1", commit="c" * 40, run_id=TIMING, child=child,
                             wall_s=12.5, cuda_gpu_s=3.0, start_utc="2026-11-19T00:00:00Z",
                             outcome=outcome)  # fmt: skip
    rows = budget._ledger(ledger).read()
    assert [(r["run_id"], r["attempt"], r["category"], r["outcome"]) for r in rows] == [
        ("p1-smoke", "1", "reserve/phase-smoke", "interrupted"),
        ("p1-smoke", "2", "reserve/phase-smoke", "done"),
    ]
    assert rows[0]["note"] == f"{TIMING} child 1" and math.isclose(budget.spent_h(ledger),
                                                                    25.0 / 3600)  # fmt: skip


# --------------------------------------------------------------------------- the killed group


def _sh(script: str) -> list[str]:
    return ["sh", "-c", script]


def test_run_attempt_waits_until_the_killed_group_is_gone(tmp_path):
    """Child 1's whole group (grandchildren included) is SIGKILLed at its checkpoint, and the call
    returns only once no member is alive: child 2 never meets a dying process (on CUDA, a dying
    context that PF10 would see)."""
    run_dir = tmp_path / TIMING
    (run_dir / "ckpt").mkdir(parents=True)
    script = f"sleep 300 & sleep 300 & touch {run_dir / 'ckpt' / 'last.pt'}; wait"
    a = smoke.run_attempt(_sh(script), {"PATH": os.environ["PATH"]}, run_dir,
                          kill_at_checkpoint=True)  # fmt: skip
    assert (a.killed, a.rc, a.group_gone) == (True, -signal.SIGKILL, True)
    assert not q.group_alive(a.pgid)


def _target(run_id: str) -> smoke.SmokeTarget:
    return next(t for t in smoke.smoke_targets("p1") if t.row.run_id == run_id)


def test_child_2_launches_only_after_child_1s_group_is_gone(tmp_path, monkeypatch):
    launched: list[subprocess.Popen] = []
    real_empty_group = q.empty_group

    def fake_launch(argv, env, run_dir):
        if launched and launched[-1].args[-1].endswith("wait"):  # child 2 of a shape
            assert not q.group_alive(launched[-1].pid), "child 2 launched beside child 1's group"
            script = "exit 0"
        else:  # child 1: a grandchild in its group, then the checkpoint file
            (run_dir / "ckpt").mkdir()
            script = f"sleep 300 & touch {run_dir / 'ckpt' / 'last.pt'}; wait"
        launched.append(subprocess.Popen(_sh(script), start_new_session=True))
        return launched[-1]

    monkeypatch.setattr(smoke, "launch_child", fake_launch)
    runner = smoke._Smoke("p1", "cpu", 4, tmp_path / "runs" / "smoke" / "a", None, {}, "c" * 40)
    res = smoke._ShapeResult(_target(TIMING), tmp_path / "runs" / "smoke" / "a" / TIMING)
    try:
        assert runner.train(res) is True
        assert len(launched) == 2 and res.exit_codes == [-signal.SIGKILL, 0]
        assert res.killed_mid_run is True
        assert not any("process group" in e for e in res.errors)  # (no status: other errors)
        # A group that keeps a live member past the grace: the shape fails, child 2 never starts,
        # and the smoke goes on (not a refusal).
        monkeypatch.setattr(q, "empty_group", lambda pgid, *, grace_s: False)
        res = smoke._ShapeResult(_target(TIMING), tmp_path / "runs" / "smoke" / "b" / TIMING)
        assert runner.train(res) is True
        assert len(launched) == 3 and res.exit_codes == [-signal.SIGKILL] and not res.trained
        want = (
            f"still had a live member {smoke.GROUP_GRACE_S:g} s after SIGKILL; child 2 not launched"
        )
        assert any(want in e for e in res.errors), res.errors
    finally:
        for p in launched:
            real_empty_group(p.pid, grace_s=5.0)


# --------------------------------------------------------------------------- GPU determinism


def _arg(argv, flag: str) -> Path:
    return Path(next(a for a in argv if a.startswith(flag + "=")).split("=", 1)[1])


def _fake_pytest(
    rc: int, *, tests=1, skipped=0, failures=0, warnings=(2, 1), attention=0, junit=True, calls=None
):
    """A fake ``DeterminismRunner``: per entry of ``warnings`` one run directory under pytest's
    basetemp with that many generic ``determinism_warning`` events (plus ``attention``
    attention-kernel events in the first, and an unrelated event), a JUnit report with the given
    counts, and exit ``rc``. Nothing is executed."""

    def runner(argv, env, log):
        if calls is not None:
            calls.append((list(argv), dict(env), log))
        for i, n in enumerate(warnings):
            d = _arg(argv, "--basetemp") / "test_resume_equivalence_two_p0" / f"run{i}.res"
            d.mkdir(parents=True)
            for k in range(n):
                _det_event(d, f"op{k} does not have a deterministic implementation", "generic")
            for _ in range(attention if i == 0 else 0):
                _det_event(d, FLASH, "attention_kernel")
            event(d, "stop", "trainer", stopped_by="epoch_cap", epoch=4, step=16)
        if junit:
            _arg(argv, "--junitxml").write_text(
                f'<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite name="pytest" '
                f'errors="0" failures="{failures}" skipped="{skipped}" tests="{tests}"/></testsuites>',
                encoding="utf-8",
            )
        log.write_text("fake pytest\n", encoding="utf-8")
        return rc

    return runner


def test_determinism_gpu_record_and_charge(tmp_path):
    """The wiring of the GPU resume-determinism step, with a fake runner (never CUDA): the
    command and environment, the warning count and its classes (recorded only: this test's
    verdict is the bitwise resume itself), the pass rule (a skip or a missing report is not a
    pass) and one ledger row per run."""
    assert (REPO / smoke.DETERMINISM_TEST).is_file()
    calls: list = []
    ledger = tmp_path / "budget.csv"
    kw = {"phase": "p1", "commit": "c" * 40, "budget_path": ledger}
    root = tmp_path / "runs" / "smoke" / "p1-ok"
    rec = smoke.determinism_gpu(root, runner=_fake_pytest(0, calls=calls, attention=1), **kw)
    assert (rec["passed"], rec["determinism_warnings"], rec["exit_code"], rec["errors"]) == (
        True, 4, 0, [],
    )  # fmt: skip
    assert rec["determinism_warning_kinds"] == {"attention_kernel": 1, "other": 3}
    ((argv, env, log),) = calls
    assert argv[:13] == ["uv", "run", "--frozen", "--offline", "--no-sync", "python", "-I", "-m",
                         "pytest", "-m", "gpu", "-q", "tests/train/test_train_resume.py"]  # fmt: skip
    assert _arg(argv, "--basetemp") == root / "determinism-gpu" / "basetemp"
    assert env["JEPA_MU_ALLOW_CUDA_TESTS"] == "1" and "CUDA_VISIBLE_DEVICES" not in env
    assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8" and set(env) >= {"HOME", "PATH"}
    assert log == root / "determinism-gpu" / "pytest.log" and rec["log"] == str(log)
    bad = {
        "failed": _fake_pytest(1, failures=1, warnings=(4,)),
        "skipped": _fake_pytest(0, skipped=1),  # no CUDA in the child: pytest exits 0
        "no report": _fake_pytest(0, junit=False, warnings=()),
        "none collected": _fake_pytest(5, tests=0, warnings=()),
    }
    for name, runner in bad.items():
        rec = smoke.determinism_gpu(tmp_path / "runs" / "smoke" / name, runner=runner, **kw)
        assert rec["passed"] is False and rec["errors"], name
    assert rec["determinism_warnings"] == 0
    rows = budget._ledger(ledger).read()
    assert [(r["run_id"], r["attempt"], r["category"], r["outcome"]) for r in rows] == [
        ("p1-smoke", str(i), "reserve/phase-smoke", "done" if i == 1 else "failed")
        for i in range(1, 6)
    ]
    assert rows[0]["note"].startswith("determinism_gpu: pytest -m gpu")


def test_run_determinism_child_mechanics(tmp_path):
    """The default runner, on a harmless command (never its real pytest argv, which would see
    the GPU): exit code returned, output appended to the log, its group gone afterwards."""
    log = tmp_path / "pytest.log"
    log.write_text("earlier\n", encoding="utf-8")
    pid_file = tmp_path / "pgid"
    script = f"echo $$ > {pid_file}; sleep 300 & echo from-child; exit 3"  # leaves a sleep behind
    assert smoke.run_determinism_child(_sh(script), {"PATH": os.environ["PATH"]}, log) == 3
    assert log.read_text(encoding="utf-8") == "earlier\nfrom-child\n"
    assert not q.group_alive(int(pid_file.read_text()))  # its own session: pgid = the shell's pid


# --------------------------------------------------------------------------- the SDPA bitwise check


# The profiled op names of a CUDA shape (cuda_result.json, 2026-11-21; ``flash_attn_backward``
# is only the log table's abbreviation, review M9), three passes each
FLASH_OPS = {"_flash_attention_backward": 3, "_scaled_dot_product_flash_attention_backward": 3,
             "ScaledDotProductFlashAttentionBackward0": 3}  # fmt: skip


def _sdpa_rec(sid: str, *, ok=True, iso_ok=True, status="ran", real=True) -> dict:
    """One shape record as ``runner.sdpa_check`` writes it (the fields the smoke keeps)."""
    dataset, bb, arm = sid.split("__")[:3]
    rec = {"id": sid, "dataset": dataset, "pool_slug": dataset, "backbone": bb, "arm": arm,
           "status": status, "warnings": []}  # fmt: skip
    if status == "ran":
        iso = {"group": "encoder", "q_shape": [256, 3, 64, 64], "dtype": "torch.bfloat16",
               "backend_choice": "FLASH_ATTENTION", "repeats": 10,
               "distinct_hashes": 1 if iso_ok else 2, "bitwise_ok": iso_ok}  # fmt: skip
        rec.update(bitwise_ok=ok, distinct_hashes=1 if ok else 3, repeats=10, batch=256,
                   batch_is_real=real, isolated_sdpa_ok=iso_ok, isolated_sdpa=[iso],
                   sdpa_ops_profiled=FLASH_OPS,
                   peak_vram_mib=512.0, differences=[], sdpa_calls=[])  # fmt: skip
    elif status == "error":
        rec["error"] = "Traceback (most recent call last):\n  ...\nRuntimeError: boom\n"
    return rec


# A measurement's environment and notes as ``runner.sdpa_check`` records them (abridged)
FAKE_SDPA_ENV = {"python": "3.12.8", "torch": "2.15.0+cu132", "torch_cuda": "13.2",
                 "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU", "deterministic_warn_only": True,
                 "sdp_enabled": {"flash": True, "mem_efficient": True, "math": True,
                                 "cudnn": True, "fp16_bf16_reduction_math": False},
                 "git_head": "d" * 40, "jepa_mu_file": "/x/src/jepa_mu/__init__.py"}  # fmt: skip
FAKE_SDPA_NOTES = [
    "warnings: C++ TORCH_WARN_ONCE fires once per process, so later shapes can show none",
    "device cpu checks the plumbing only: torch's CPU SDPA is a different kernel.",
]
SDPA_ENV_KEPT = ("torch", "torch_cuda", "gpu", "deterministic_warn_only", "sdp_enabled",
                 "git_head")  # fmt: skip


def _fake_sdpa(rc=None, *, shapes, fatal=None, write=True, calls=None, doc_extra=None):
    """A fake ``SdpaRunner``: the module's result document at ``--out`` (its summary and exit code
    computed by ``runner.sdpa_check`` itself, unless ``rc`` overrides the exit), or none
    (``write=False``). The document records the conditions the argv asked for (device, phase,
    repeats, no batch override), the environment and the notes, as the module does;
    ``doc_extra`` overrides any of its keys. Nothing is executed."""

    def runner(argv, env, log):
        if calls is not None:
            calls.append((list(argv), dict(env), log))
        doc = {"device": argv[argv.index("--device") + 1],
               "phases": [argv[argv.index("--phase") + 1]],
               "repeats": int(argv[argv.index("--repeats") + 1]), "batch_override": None,
               "environment": FAKE_SDPA_ENV, "notes": FAKE_SDPA_NOTES,
               "shapes": shapes}  # fmt: skip
        if fatal is not None:
            doc["fatal_error"], code = fatal, sdpa_check.EXIT_ERROR
        else:
            doc["summary"] = sdpa_check.summarize(shapes)
            code = sdpa_check.exit_code_of(doc["summary"])
        code = code if rc is None else rc
        doc["exit_code"] = code
        doc.update(doc_extra or {})
        if write:
            Path(argv[argv.index("--out") + 1]).write_text(json.dumps(doc), encoding="utf-8")
        log.write_text("fake sdpa_check\n", encoding="utf-8")
        return code

    return runner


def test_sdpa_bitwise_record_and_charge(tmp_path):
    """The SDPA step's wiring, with fake runners (never CUDA): the child's command (``python -I -B
    -m jepa_mu.runner.sdpa_check``, the phase, 10 repeats, its result under the runs root) and
    environment, the record ``{passed, shapes, not_ok, wall_s, errors}`` with the evidence fields
    per shape and the measurement's environment and notes (review M13: the committed smoke
    record must show which build, GPU and flags gave the pass, and why per-shape warnings thin
    out), the pass rule (a shape that differs in either test, an errored shape, a check that
    could not run, no result, a non-zero exit), one ledger row per CUDA run and none on the CPU."""
    ledger = tmp_path / "budget.csv"
    env = q.child_env("c" * 40, device="cuda")
    kw = {"phase": "p4", "commit": "c" * 40, "budget_path": ledger, "env": env}
    calls: list = []
    good = [_sdpa_rec("sc35__b1__jepa"), _sdpa_rec("sc35__b2__sup", status="skipped")]
    root = tmp_path / "runs" / "smoke" / "ok"
    rec = smoke.sdpa_bitwise(root, device="cuda", runner=_fake_sdpa(shapes=good, calls=calls), **kw)
    assert (rec["passed"], rec["not_ok"], rec["errors"], rec["exit_code"]) == (True, [], [], 0)
    assert {"passed", "shapes", "not_ok", "wall_s", "errors"} <= set(rec) and rec["wall_s"] >= 0
    assert [(s["id"], s["status"]) for s in rec["shapes"]] == [("sc35__b1__jepa", "ran"),
                                                               ("sc35__b2__sup", "skipped")]  # fmt: skip
    first = rec["shapes"][0]
    assert first["bitwise_ok"] is True and first["isolated_sdpa_ok"] is True
    assert first["distinct_hashes"] == 1
    assert first["sdpa_ops_profiled"] == FLASH_OPS
    assert first["isolated_sdpa"][0]["bitwise_ok"] is True and first["warnings"] == []
    assert rec["environment"] == {k: FAKE_SDPA_ENV[k] for k in SDPA_ENV_KEPT}
    assert rec["notes"] == FAKE_SDPA_NOTES
    ((argv, got_env, log),) = calls
    out = root / "sdpa-bitwise" / "result.json"
    assert argv == ["uv", "run", "--frozen", "--offline", "--no-sync", "python", "-I", "-B", "-m",
                    "jepa_mu.runner.sdpa_check", "--device", "cuda", "--phase", "p4",
                    "--repeats", "10", "--out", str(out)]  # fmt: skip
    assert got_env == env and log == root / "sdpa-bitwise" / "sdpa_check.log"
    assert (rec["result"], rec["log"]) == (str(out), str(log))
    bad = {
        "differs": (_fake_sdpa(shapes=[_sdpa_rec("sc35__b1__jepa", ok=False)]), ["sc35__b1__jepa"]),
        "iso-differs": (_fake_sdpa(shapes=[_sdpa_rec("sc35__b1__jepa", iso_ok=False)]),
                        ["sc35__b1__jepa"]),
        "errored": (_fake_sdpa(shapes=[*good, _sdpa_rec("sc35__b3__jepa", status="error")]), []),
        "fatal": (_fake_sdpa(shapes=[], fatal="Traceback ...\nRuntimeError: no CUDA\n"), []),
        "no-result": (_fake_sdpa(2, shapes=good, write=False), []),
        "exit-only": (_fake_sdpa(1, shapes=good), []),
    }  # fmt: skip
    for name, (runner, not_ok) in bad.items():
        rec = smoke.sdpa_bitwise(tmp_path / "runs" / "smoke" / name, device="cuda", runner=runner,
                                 **kw)  # fmt: skip
        assert rec["passed"] is False and rec["errors"] and rec["not_ok"] == not_ok, name
        if name == "errored":
            assert any("sc35__b3__jepa" in e and "RuntimeError: boom" in e for e in rec["errors"])
        if name == "fatal":
            assert any("RuntimeError: no CUDA" in e for e in rec["errors"])
        if name == "no-result":
            assert (rec["environment"], rec["notes"]) == (None, [])
    rows = budget._ledger(ledger).read()
    assert [(r["run_id"], r["category"], r["outcome"], r["cuda_gpu_s"]) for r in rows] == [
        ("p4-smoke", "reserve/phase-smoke", "done" if i == 0 else "failed", "0.0") for i in range(7)
    ]
    assert rows[0]["note"].startswith("sdpa_bitwise: ")
    cpu_ledger = tmp_path / "cpu-budget.csv"
    rec = smoke.sdpa_bitwise(tmp_path / "runs" / "smoke" / "cpu", device="cpu",
                             runner=_fake_sdpa(shapes=good, calls=calls),
                             **{**kw, "budget_path": cpu_ledger})  # fmt: skip
    assert rec["passed"] is True and calls[-1][0][11] == "cpu" and not cpu_ledger.exists()


def test_sdpa_bitwise_checks_the_measurement_conditions_on_cuda(tmp_path):
    """Review M2: on CUDA a pass rests on the conditions the check recorded, not on the argv the
    smoke handed it: measured on CUDA, for this phase alone, with at least
    ``sdpa_check.DEFAULT_REPEATS`` repeats, no batch override, and every shape that ran at its
    config's real batch. Each unmet condition is an error, so a later edit to ``sdpa_command``
    or a debugging ``--batch`` cannot clear attention-kernel messages on a reduced run. On the
    CPU the rule is unchanged: the plumbing test narrows the run on purpose."""
    kw = {"phase": "p4", "commit": "c" * 40, "budget_path": tmp_path / "budget.csv",
          "env": q.child_env("c" * 40, device="cuda")}  # fmt: skip
    good = [_sdpa_rec("sc35__b1__jepa"), _sdpa_rec("sc35__b2__sup", status="skipped")]
    unmet = {
        "device": ({"device": "cpu"}, good, "measured on device 'cpu', not 'cuda'"),
        "phases": ({"phases": ["p4", "p5"]}, good, "measured phases ['p4', 'p5'], not ['p4']"),
        "repeats": ({"repeats": 2}, good, "2 repeats, fewer than 10"),
        "no-repeats": ({"repeats": None}, good, "None repeats, fewer than 10"),
        "batch": ({"batch_override": 4}, good, "batch override 4"),
        "batch_is_real": ({}, [_sdpa_rec("sc35__b1__jepa", real=False)],
                          "not at the configs' real batch: sc35__b1__jepa"),
    }  # fmt: skip
    for name, (extra, shapes, words) in unmet.items():
        root = tmp_path / "runs" / "smoke" / name
        rec = smoke.sdpa_bitwise(root, device="cuda",
                                 runner=_fake_sdpa(shapes=shapes, doc_extra=extra), **kw)  # fmt: skip
        assert rec["passed"] is False and rec["not_ok"] == [], name
        assert [e for e in rec["errors"] if words in e] == rec["errors"] != [], (name, rec)
        if name != "device":  # the CPU's own document says cpu
            cpu = smoke.sdpa_bitwise(tmp_path / "runs" / "smoke" / f"{name}-cpu", device="cpu",
                                     runner=_fake_sdpa(shapes=shapes, doc_extra=extra), **kw)  # fmt: skip
            assert (cpu["passed"], cpu["errors"]) == (True, []), name
    ok = smoke.sdpa_bitwise(tmp_path / "runs" / "smoke" / "ok", device="cuda",
                            runner=_fake_sdpa(shapes=good), **kw)  # fmt: skip
    assert (ok["passed"], ok["errors"]) == (True, [])


def test_sdpa_bitwise_records_a_malformed_result(tmp_path):
    """Review M4: a result document whose ``shapes`` is not a list of records (truncated,
    hand-edited, a future format) is recorded as the check's error, with no shapes, instead of
    crashing the smoke process into its abort path."""
    kw = {"phase": "p4", "commit": "c" * 40, "budget_path": tmp_path / "budget.csv",
          "env": q.child_env("c" * 40, device="cuda")}  # fmt: skip
    malformed = {"a-dict": {"sc35__b1__jepa": _sdpa_rec("sc35__b1__jepa")}, "a-null": [None],
                 "a-string": "sc35__b1__jepa"}  # fmt: skip
    for name, bad in malformed.items():
        root = tmp_path / "runs" / "smoke" / name
        rec = smoke.sdpa_bitwise(root, device="cuda",
                                 runner=_fake_sdpa(shapes=[], doc_extra={"shapes": bad}), **kw)  # fmt: skip
        out = root / "sdpa-bitwise" / "result.json"
        assert rec["passed"] is False and rec["shapes"] == [] and rec["not_ok"] == [], name
        assert rec["errors"] == [f"malformed result at {out}: shapes is not a list of records"]


def test_sdpa_child_runs_the_real_module_on_the_cpu(tmp_path):
    """The default runner and the real module, through the smoke's own command, narrowed to one
    shape at batch 2 by options appended after it (argparse keeps the last ``--repeats``): the
    child parses the smoke's argv, writes the document the smoke reads, and exits 0. On the CPU,
    so this checks the plumbing only (06 §7.2); the CUDA child differs only in ``--device``."""
    commit = q.git_head(REPO)
    env = {**q.child_env(commit, device="cpu"), "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}

    shapes, _ = sdpa_check.enumerate_shapes(phases=("p6",))
    sid = next(s["id"] for s in shapes
               if (s["pool_slug"], s["backbone"], s["arm"]) == ("cifar100", "b1", "jepa"))  # fmt: skip

    def narrowed(argv, env, log):
        extra = ["--only", sid, "--batch", "2", "--repeats", "2"]
        return smoke.run_sdpa_child([*argv, *extra], env, log)

    root = tmp_path / "runs" / "smoke" / "p6-cpu"
    rec = smoke.sdpa_bitwise(root, phase="p6", device="cpu", commit=commit,
                             budget_path=tmp_path / "budget.csv", env=env, runner=narrowed)  # fmt: skip
    assert rec["passed"] is True, (rec, Path(rec["log"]).read_text(encoding="utf-8"))
    (s,) = rec["shapes"]
    assert (s["id"], s["status"], s["bitwise_ok"], s["isolated_sdpa_ok"], s["batch"]) == (
        sid, "ran", True, True, 2,
    )  # fmt: skip
    assert any(k.endswith("flash_attention_for_cpu_backward") for k in s["sdpa_ops_profiled"])
    assert "SUMMARY: 1 shapes run, 1 bitwise_ok" in Path(rec["log"]).read_text(encoding="utf-8")
    assert not (tmp_path / "budget.csv").exists()


def _fake_attempts(monkeypatch, tmp_path: Path, events_of: dict) -> None:
    """``run_attempt`` faked: child 2 leaves a finished CUDA-typed run directory holding the given
    ``(message, warning_kind)`` determinism events of its run id; the checks that read it are
    real. Nothing is executed."""

    def fake_attempt(argv, env, run_dir, *, kill_at_checkpoint):
        if not kill_at_checkpoint:
            done = _trained_dir(tmp_path / "done" / f"{run_dir.parent.name}-{run_dir.name}",
                                peak=GIB, device="cuda")  # fmt: skip
            (done / "primary.pt").write_bytes(b"x")
            for msg, kind in events_of.get(run_dir.name, []):
                _det_event(done, msg, kind)
            shutil.copytree(done, run_dir, dirs_exist_ok=True)
        return smoke._Attempt(rc=0, wall_s=0.1, start_utc="2026-11-22T00:00:00.000Z",
                              killed=kill_at_checkpoint, timed_out=False, status={}, pgid=1,
                              group_gone=True)  # fmt: skip

    monkeypatch.setattr(smoke, "run_attempt", fake_attempt)


def test_attention_kernel_warnings_need_the_phase_sdpa_check(tmp_path, monkeypatch, capsys):
    """06 §7.2 as amended by Task X100, through ``run_smoke`` (every child a fake, so ``"cuda"``
    stays a string): a shape whose only determinism messages are the attention kernel's has no
    error when the phase's SDPA bitwise check passed for it, and an error when that check found
    it not reproducible or has no record of it; a shape with any other determinism message fails
    either way. A shape whose only SDPA record is ``skipped`` or ``error`` is not cleared
    (review M8). An abort after the shapes still judges their attention-kernel messages, as
    unexamined. The result carries ``sdpa_bitwise``; on the CPU there is no check, so an
    attention-kernel message would fail the shape."""
    monkeypatch.setattr(smoke, "BUDGET", tmp_path / "budget.csv")
    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke, "run_probe_child", _fake_probe_child())
    p_shape, s_shape = ("sc35", "b1", "jepa"), ("sc35", "b1", "sup")
    base = {t.shape: t.row.run_id for t in smoke.smoke_targets("p4")}
    _fake_attempts(monkeypatch, tmp_path, {
        base[p_shape]: [(FLASH, "attention_kernel")] * 2,  # children 1 and 2 each log it
        base[s_shape]: [(FLASH, "attention_kernel"), (NO_DET_KERNEL, "generic")],
    })  # fmt: skip
    p_ok, s_ok = _sdpa_rec("sc35__b1__jepa"), _sdpa_rec("sc35__b1__sup")

    def smoke_with(name, sdpa_shapes, shapes=(p_shape, s_shape), device="cuda"):
        sdpa = _fake_sdpa(shapes=sdpa_shapes) if device == "cuda" else _must_not_run
        det = _fake_pytest(0) if device == "cuda" else _must_not_run
        return smoke.run_smoke("p4", device=device, shapes=list(shapes),
                               runs_root=tmp_path / "runs" / "smoke" / name,
                               out=tmp_path / f"{name}.json", determinism_runner=det,
                               sdpa_runner=sdpa)  # fmt: skip

    ok = smoke_with("ok", [p_ok, s_ok])
    said = capsys.readouterr().out
    assert f"{base[p_shape]} trained " in said  # the shape's summary line shows the classes
    assert "determinism_warnings=2 (attention_kernel 2, other 0)" in said
    assert "determinism_warnings=2 (attention_kernel 1, other 1)" in said
    assert "sdpa_bitwise passed=True" in said
    p, s = ok["shapes"]
    assert p["determinism_warnings"] == {"count": 2, "messages": [FLASH], "attention_kernel": 2,
                                         "other": 0}  # fmt: skip
    assert p["errors"] == []  # the attention kernel's message only, and the check passed for it
    s_det = s["determinism_warnings"]
    assert (s_det["attention_kernel"], s_det["other"]) == (1, 1)
    assert s["errors"] == [f"determinism warnings: 1 other ({NO_DET_KERNEL})"]  # always an error
    sdpa = ok["sdpa_bitwise"]
    assert {"passed", "shapes", "not_ok", "wall_s", "errors"} <= set(sdpa)
    assert sdpa["passed"] is True
    assert ok["pass"] is False  # the Arm S shape's generic message
    assert json.loads((tmp_path / "ok.json").read_text(encoding="utf-8")) == ok
    assert smoke_with("p-only", [p_ok, s_ok], shapes=[p_shape])["pass"] is True

    bad = smoke_with("bad", [_sdpa_rec("sc35__b1__jepa", ok=False), s_ok])
    (err,) = bad["shapes"][0]["errors"]
    assert err.startswith("determinism warnings: 2 attention_kernel") and "sc35__b1__jepa" in err
    assert bad["sdpa_bitwise"]["not_ok"] == ["sc35__b1__jepa"] and bad["pass"] is False
    (err,) = smoke_with("missing", [s_ok])["shapes"][0]["errors"]  # no record of the P shape
    assert "no record of this shape" in err
    for status in ("skipped", "error"):  # a record of the shape, but no measured pass: its
        # status alone must refuse it, even when its other fields claim a bitwise pass
        rec = {**_sdpa_rec("sc35__b1__jepa"), **_sdpa_rec("sc35__b1__jepa", status=status)}
        assert (rec["status"], rec["bitwise_ok"], rec["isolated_sdpa_ok"]) == (status, True, True)
        res = smoke_with(f"p-{status}", [rec], shapes=[p_shape])
        (err,) = res["shapes"][0]["errors"]
        assert err == ("determinism warnings: 2 attention_kernel, and the SDPA bitwise check did "
                       "not pass for sc35__b1__jepa"), status  # fmt: skip
        assert res["sdpa_bitwise"]["passed"] is (status == "skipped") and res["pass"] is False

    def lost(argv, env, log):  # the check's child is lost: the smoke aborts after the shapes
        raise RuntimeError("sdpa child lost")

    with pytest.raises(RuntimeError, match="sdpa child lost"):
        smoke.run_smoke("p4", device="cuda", shapes=[p_shape],
                        runs_root=tmp_path / "runs" / "smoke" / "abort",
                        out=tmp_path / "abort.json", determinism_runner=_fake_pytest(0),
                        sdpa_runner=lost)  # fmt: skip
    aborted = json.loads((tmp_path / "abort.json").read_text(encoding="utf-8"))
    why = "not run: the smoke was aborted (RuntimeError: sdpa child lost)"
    assert aborted["aborted"] == "RuntimeError: sdpa child lost" and aborted["pass"] is False
    assert aborted["sdpa_bitwise"]["errors"] == [why]
    head = "determinism warnings: 2 attention_kernel, and the SDPA bitwise check"
    assert aborted["shapes"][0]["errors"] == [f"{head} has no record of this shape ({why})"]
    cpu = smoke_with("cpu", [], shapes=[p_shape], device="cpu")
    assert cpu["sdpa_bitwise"] is None and cpu["pass"] is False
    (err,) = cpu["shapes"][0]["errors"]
    assert "CUDA only" in err
    assert not torch.cuda.is_initialized()


P1_REFUSAL = "P1 is complete (G3 passed); its pilot shapes are not in the SDPA-measured grid set"


def test_a_p1_attention_kernel_message_is_never_cleared_without_a_measured_record(
    tmp_path, monkeypatch, capsys
):
    """06 §7.2: the SDPA bitwise check measures the grid's shapes (P2-P6) only, so nothing could
    clear an attention-kernel message of a P1 pilot shape. A CUDA smoke of P1 is therefore
    refused up front, in the library and by the tool (exit 2), before any child or file; the CPU
    P1 rehearsal still runs, and there the message stays an error. No record without a measured,
    reproducible run of that very shape clears it: no check (the CPU), a check that did not run,
    a record with no shapes whatever it claims (a "not applicable" one included), another
    shape's record, or a skipped or errored record of the shape."""
    monkeypatch.setattr(smoke, "launch_child", _must_not_run)
    monkeypatch.setattr(smoke, "run_preflight_child", _must_not_run)
    root, out = tmp_path / "runs" / "smoke" / "p1-cuda", tmp_path / "p1-cuda.json"
    with pytest.raises(smoke.SmokeRefused) as e:
        smoke.run_smoke("p1", device="cuda", shapes=[("forda", "b1", "jepa")], runs_root=root,
                        out=out, determinism_runner=_must_not_run,
                        sdpa_runner=_must_not_run)  # fmt: skip
    assert P1_REFUSAL in str(e.value) and "--device cpu" in str(e.value)
    assert not root.exists() and not out.exists()
    tool = _load("tool_smoke_p1", REPO / "tools" / "smoke.py")
    assert tool.main(["--phase", "p1", "--device", "cuda", "--i-confirm-gpu"]) == 2
    assert P1_REFUSAL in capsys.readouterr().err

    record = {"count": 2, "messages": [FLASH], "attention_kernel": 2, "other": 0}
    shape = ("forda", "b1", "jepa")
    unmeasured = {
        "no check (the CPU)": None,
        "not run": smoke._sdpa_not_run("the smoke stopped at x (a refusal)"),
        "not applicable": {"passed": True, "not_applicable": "p1 has no grid shapes",
                           "shapes": [], "not_ok": [], "errors": []},
        "another shape's": {"passed": True, "shapes": [_sdpa_rec("sc35__b1__jepa")],
                            "not_ok": [], "errors": []},
        "skipped": {"passed": True, "shapes": [_sdpa_rec("forda__b1__jepa", status="skipped")],
                    "not_ok": [], "errors": []},
        "errored": {"passed": False, "shapes": [_sdpa_rec("forda__b1__jepa", status="error")],
                    "not_ok": [], "errors": ["forda__b1__jepa: RuntimeError: boom"]},
    }  # fmt: skip
    for name, sdpa in unmeasured.items():
        err = smoke.attention_kernel_error(record, shape, sdpa)
        assert err is not None and err.startswith("determinism warnings: 2 attention_kernel"), name

    monkeypatch.setattr(smoke, "BUDGET", tmp_path / "budget.csv")
    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke, "run_probe_child", _fake_probe_child())
    _fake_attempts(monkeypatch, tmp_path, {TIMING: [(FLASH, "attention_kernel")]})
    cpu = smoke.run_smoke("p1", device="cpu", shapes=[shape],
                          runs_root=tmp_path / "runs" / "smoke" / "p1-cpu",
                          out=tmp_path / "p1-cpu.json", determinism_runner=_must_not_run,
                          sdpa_runner=_must_not_run)  # fmt: skip
    (s,) = cpu["shapes"]
    assert s["determinism_warnings"]["attention_kernel"] == 1
    (err,) = s["errors"]
    assert err.startswith("determinism warnings: 1 attention_kernel") and "CUDA only" in err
    assert cpu["sdpa_bitwise"] is None and cpu["pass"] is False
    assert not torch.cuda.is_initialized()


def _fake_trained(self, res) -> bool:
    """A ``_Smoke.train`` stand-in: a clean shape, ready for the probe step (nothing runs)."""
    res.run_dir.mkdir(parents=True)
    res.exit_codes += [-signal.SIGKILL, 0]
    res.finite = res.resumed = res.killed_mid_run = True
    res.train_wall_s, res.trained = 1.0, True
    return True


def _probe_args(argv) -> tuple[dict[str, str], list[str]]:
    """The probe child's options and run directories, from its argv."""
    tail, opts, dirs = list(argv[argv.index("probe") + 1 :]), {}, []
    while tail:
        a = tail.pop(0)
        if a.startswith("--"):
            opts[a] = tail.pop(0)
        else:
            dirs.append(a)
    return opts, dirs


def _fake_probe_child(calls: list | None = None):
    """A ``ProbeRunner`` writing a clean result for every run directory (nothing is executed)."""

    def runner(argv, env):
        if calls is not None:
            calls.append((list(argv), dict(env)))
        opts, dirs = _probe_args(argv)
        result = {d: {"finite": True, "probe_s": 0.5, "eval_load_s": None, "error": None}
                  for d in dirs}  # fmt: skip
        Path(opts["--out"]).write_text(json.dumps(result), encoding="utf-8")
        return 0

    return runner


def test_run_smoke_cuda_path_requires_the_determinism_test(tmp_path, monkeypatch):
    """``run_smoke`` on CUDA runs the determinism step and then the SDPA bitwise check after the
    shapes and the probe child, records both and passes only if both passed; on the CPU it
    records null for both and runs neither. A grid phase (P4), because only a grid phase has
    shapes for the SDPA check (P1: the not-applicable test above). The preflight, the shapes,
    the probe child and both steps' children are fakes, so ``"cuda"`` stays a string."""
    monkeypatch.setattr(smoke, "BUDGET", tmp_path / "budget.csv")  # never the repository's ledger
    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke._Smoke, "train", _fake_trained)
    probes: list = []
    monkeypatch.setattr(smoke, "run_probe_child", _fake_probe_child(probes))
    smoke_root, shape = tmp_path / "runs" / "smoke", [("sc35", "b1", "jepa")]
    base = {t.shape: t.row.run_id for t in smoke.smoke_targets("p4")}[shape[0]]
    sdpa_ok, sdpa_bad = [_sdpa_rec("sc35__b1__jepa")], [_sdpa_rec("sc35__b1__jepa", ok=False)]
    cases = (
        ("ok", _fake_pytest(0), sdpa_ok, True),
        ("bad", _fake_pytest(1), sdpa_ok, False),
        ("sdpa-bad", _fake_pytest(0), sdpa_bad, False),
    )
    for name, runner, sdpa_shapes, want in cases:
        out = tmp_path / f"{name}.json"
        result = smoke.run_smoke("p4", device="cuda", shapes=shape, runs_root=smoke_root / name,
                                 out=out, determinism_runner=runner,
                                 sdpa_runner=_fake_sdpa(shapes=sdpa_shapes))  # fmt: skip
        assert result["pass"] is want, name
        assert result["determinism_gpu"]["passed"] is (name != "bad")
        assert result["sdpa_bitwise"]["passed"] is (name != "sdpa-bad")
        assert result["determinism_gpu"]["determinism_warnings"] == 3
        assert result["aborted"] is None and result["shapes"][0]["probe_s"] == 0.5
        assert json.loads(out.read_text()) == result
    rows = budget._ledger(tmp_path / "budget.csv").read()
    assert [(r["note"].split(":")[0], r["outcome"], r["cuda_gpu_s"]) for r in rows] == [
        ("probe child", "done", "0.0"),
        ("determinism_gpu", "done", "0.0"),
        ("sdpa_bitwise", "done", "0.0"),
        ("probe child", "done", "0.0"),
        ("determinism_gpu", "failed", "0.0"),
        ("sdpa_bitwise", "done", "0.0"),
        ("probe child", "done", "0.0"),
        ("determinism_gpu", "done", "0.0"),
        ("sdpa_bitwise", "failed", "0.0"),
    ]  # the shapes' rows come from the real train(), faked here
    argv, env = probes[0]
    assert argv[:9] == ["uv", "run", "--frozen", "--offline", "--no-sync", "python", "-I", "-m",
                        "jepa_mu.runner.smoke"]  # fmt: skip
    assert _probe_args(argv) == (
        {"--device": "cuda", "--out": str(smoke_root / "ok" / "probe" / "result.json")},
        [str(smoke_root / "ok" / base)],
    )
    assert env == q.child_env(q.git_head(REPO), device="cuda")  # the children's environment
    for name in ("determinism-gpu", "sdpa-bitwise"):  # an earlier smoke's
        (smoke_root / f"again-{name}" / name).mkdir(parents=True)
        with pytest.raises(smoke.SmokeRefused, match=f"{name} already exists"):
            smoke.run_smoke("p4", device="cuda", shapes=shape,
                            runs_root=smoke_root / f"again-{name}", out=tmp_path / "x.json",
                            determinism_runner=_must_not_run, sdpa_runner=_must_not_run)  # fmt: skip
    result = smoke.run_smoke("p4", device="cpu", shapes=shape, runs_root=smoke_root / "c",
                             out=tmp_path / "cpu.json", determinism_runner=_must_not_run,
                             sdpa_runner=_must_not_run)  # fmt: skip
    assert result["determinism_gpu"] is None and result["sdpa_bitwise"] is None
    assert result["pass"] is True

    def refused(self, res):  # child 1 refuses (a refusal the preflight-only run cannot see)
        res.exit_codes.append(EXIT_PREFLIGHT)
        res.errors.append("child 1 refused (exit 3): PREFLIGHT-FAIL PF10 GPU busy")
        return False

    monkeypatch.setattr(smoke._Smoke, "train", refused)
    monkeypatch.setattr(smoke, "run_probe_child", _must_not_run)  # nothing trained: no child
    result = smoke.run_smoke("p4", device="cuda", shapes=shape,
                             runs_root=smoke_root / "r", out=tmp_path / "r.json",
                             determinism_runner=_must_not_run, sdpa_runner=_must_not_run)  # fmt: skip
    det, sdpa = result["determinism_gpu"], result["sdpa_bitwise"]
    assert result["pass"] is False and det["passed"] is False and det["wall_s"] is None
    assert det["errors"] == [f"not run: the smoke stopped at {base} (a refusal)"]
    assert (sdpa["passed"], sdpa["wall_s"], sdpa["shapes"]) == (False, None, [])
    assert sdpa["errors"] == [f"not run: the smoke stopped at {base} (a refusal)"]
    assert not torch.cuda.is_initialized()


# --------------------------------------------------------------------------- the probe child


def _shape_dirs(root: Path, *run_ids: str) -> list[Path]:
    """Run directories holding only their committed config (all the probe child reads first)."""
    dirs = []
    for run_id in run_ids:
        d = root / run_id
        d.mkdir(parents=True)
        (d / "config.yaml").write_bytes((RUNS / f"{run_id}.yaml").read_bytes())
        dirs.append(d)
    return dirs


def test_probe_child_records_a_crash_and_probes_the_others(tmp_path, monkeypatch, capsys):
    """In the probe child, a shape whose probe raises gets ``probe crashed: <type>: <msg>`` and its
    traceback on stderr; the other shapes are still probed, the result is written, exit 0. Data
    and probes are stand-ins (no torch work happens here)."""
    from jepa_mu.train import data as train_data
    from jepa_mu.utils import seeding

    bad, good = _shape_dirs(tmp_path / "runs" / "smoke" / "x", TIMING, "p1-adult-b3-sup-s0-shape")
    loads: list = []
    monkeypatch.setattr(train_data, "load_train_data", lambda *a: loads.append(a) or object())
    monkeypatch.setattr(seeding, "apply_process_flags", lambda: None)  # process-wide flags

    def probe(run_dir, data, *, device):
        if run_dir == bad:
            raise RuntimeError("boom\nsecond line")
        return {"finite": True, "probe_s": 0.25}

    monkeypatch.setattr(smoke, "probe_shape", probe)
    out = tmp_path / "result.json"
    assert smoke.main(["probe", "--device", "cpu", "--out", str(out), "--data-root",
                       str(tmp_path / "data"), str(bad), str(good)]) == 0  # fmt: skip
    assert json.loads(out.read_text()) == {
        str(bad): {"finite": None, "probe_s": None, "eval_load_s": None,
                   "error": "probe crashed: RuntimeError: boom second line"},
        str(good): {"finite": True, "probe_s": 0.25, "eval_load_s": None, "error": None},
    }  # fmt: skip
    err = capsys.readouterr().err
    assert "Traceback" in err and "RuntimeError: boom" in err
    assert sorted(a[:2] for a in loads) == [("adult", "adult"), ("forda", "forda")]
    assert smoke.main(["train"]) == EXIT_USAGE  # the module's only entry is the probe child


def test_run_smoke_keeps_the_other_shapes_when_one_probe_crashes(tmp_path, monkeypatch):
    """Through ``run_smoke``: the probe child (run in-process here through its real entry, with
    a probe that raises for the first shape) leaves the crash in that shape's errors; the result
    is written, ``pass`` false, the other shape clean with its probe time."""
    from jepa_mu.train import data as train_data
    from jepa_mu.utils import seeding

    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke._Smoke, "train", _fake_trained)
    monkeypatch.setattr(train_data, "load_train_data", lambda *a: object())
    monkeypatch.setattr(seeding, "apply_process_flags", lambda: None)

    def probe(run_dir, data, *, device):
        if run_dir.name == TIMING:
            raise ValueError("features are NaN")
        return {"finite": True, "probe_s": 0.75}

    monkeypatch.setattr(smoke, "probe_shape", probe)

    def in_process(argv, env):
        for d in _probe_args(argv)[1]:  # what the fake train left out: the config copies
            (Path(d) / "config.yaml").write_bytes((RUNS / f"{Path(d).name}.yaml").read_bytes())
        return smoke.main(argv[argv.index("probe") :])

    monkeypatch.setattr(smoke, "run_probe_child", in_process)
    out = tmp_path / "out.json"
    result = smoke.run_smoke("p1", device="cpu", shapes=[("forda", "b1", "jepa"),
                             ("adult", "b3", "sup")], runs_root=tmp_path / "runs" / "smoke" / "x",
                             out=out)  # fmt: skip
    assert json.loads(out.read_text()) == result and result["pass"] is False
    first, second = result["shapes"]
    assert first["errors"] == ["probe crashed: ValueError: features are NaN"]
    assert first["probe_s"] is None
    assert second["errors"] == [] and second["probe_s"] == 0.75 and second["finite"] is True


def test_run_smoke_fails_every_shape_when_the_probe_child_leaves_no_result(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke._Smoke, "train", _fake_trained)
    monkeypatch.setattr(smoke, "run_probe_child", lambda argv, env: 1)  # died before writing
    result = smoke.run_smoke("p1", device="cpu", shapes=[("forda", "b1", "jepa"),
                             ("adult", "b3", "sup")], runs_root=tmp_path / "runs" / "smoke" / "x",
                             out=tmp_path / "out.json")  # fmt: skip
    assert result["pass"] is False
    assert all(r["errors"][0].startswith("probe: no result (probe child exit 1")
               for r in result["shapes"])  # fmt: skip


@pytest.mark.parametrize("run_id", [TIMING, "p1-forda-b1-sup-s0-shape"])
def test_probe_shape_one_linear_fit(tmp_path, monkeypatch, tf32_off, run_id):
    """Step 4 is "feature cache + 1 probe fit" (06:737, A §1 item 19) on the evaluation code the
    grid runs for the arm, on 256 train rows. Arm P: ONE ``encode_tokens`` pass, ONE epoch of the
    attentive head on those tokens (on the run's device), ONE pass of ``audit_views`` over the
    medprobe rows. Arm S (Minor 1): no attentive probe and no audit, which the grid never runs
    for it, and the 256 rows pooled by ``encode_pooled``. Both: ONE linear fit (``fit``, one LR,
    on the CPU) on the 256 pooled rows, scored on the pooled val split. The recipe is narrowed
    (b1, d_fam 16), the data is fake."""
    from jepa_mu.eval import features, linear_probe, retrieval_audit
    from jepa_mu.eval.attentive import attentive_head
    from jepa_mu.eval.protocol import PROBE_EPOCHS, PROBE_LRS
    from jepa_mu.models import recipes
    from jepa_mu.models.encoders import build_encoder
    from jepa_mu.train.checkpoint import write_weights
    from jepa_mu.train.data import load_train_data

    tiny = _load("_smoke_jepa_tests", REPO / "tests" / "train" / "test_train_jepa.py")._tiny_recipe
    monkeypatch.setattr(recipes, "load_recipe", tiny)
    fakes = _load("_train_data_fakes", REPO / "tests" / "train" / "test_train_data.py")
    data_root = tmp_path / "data"
    fakes._fake(data_root, "forda", (1, 500), np.float32, 2,
                sizes={"train": 300, "val": 40, "test": 20})  # fmt: skip
    data = load_train_data("forda", "forda", data_root)
    [run_dir] = _shape_dirs(tmp_path / "runs" / "smoke" / "x", run_id)
    torch.manual_seed(0)
    write_weights(
        run_dir / "primary.pt", {"encoder": build_encoder(tiny("b1"), data.spec).state_dict()}
    )
    calls: dict[str, list] = {"tokens": [], "pooled": [], "heads": [], "fit": [], "audit": []}
    real = (features.encode_tokens, linear_probe.fit_heads, linear_probe.fit,
            retrieval_audit.audit_views, features.encode_pooled)  # fmt: skip

    def encode_tokens(encoder, values, **kw):
        calls["tokens"].append(tuple(values.shape))
        return real[0](encoder, values, **kw)

    def encode_pooled(encoder, values, **kw):
        calls["pooled"].append(values.shape[0])
        return real[4](encoder, values, **kw)

    def fit_heads(make_head, x, y, n_classes, lrs, rngs, **kw):
        calls["heads"].append((make_head, x.shape, tuple(lrs), kw.get("epochs"), kw.get("device")))
        return real[1](make_head, x, y, n_classes, lrs, rngs, **kw)

    def fit(z, y, n_classes, lr, rngs, **kw):
        calls["fit"].append((z.shape, lr))
        return real[2](z, y, n_classes, lr, rngs, **kw)

    def audit_views(encoder, values, idx, mask_spec, **kw):
        calls["audit"].append(len(idx))
        return real[3](encoder, values, idx, mask_spec, **kw)

    monkeypatch.setattr(features, "encode_tokens", encode_tokens)
    monkeypatch.setattr(features, "encode_pooled", encode_pooled)
    monkeypatch.setattr(linear_probe, "fit_heads", fit_heads)
    monkeypatch.setattr(linear_probe, "fit", fit)
    monkeypatch.setattr(retrieval_audit, "audit_views", audit_views)
    got = smoke.probe_shape(run_dir, data, device=torch.device("cpu"))
    assert got["finite"] is True and got["probe_s"] > 0
    n_tokens, n_val = data.spec.n_tokens, len(data.val.values)
    assert calls["fit"] == [((256, 16), PROBE_LRS[1])]  # the one linear fit
    heads = {h[0]: h[1:] for h in calls["heads"]}
    assert heads[linear_probe.linear_head] == ((256, 16), (PROBE_LRS[1],), PROBE_EPOCHS, None)
    if run_id == TIMING:  # Arm P
        assert calls["tokens"] == [(256, *data.train.values.shape[1:])]
        assert calls["pooled"] == [n_val]
        assert len(calls["heads"]) == 2 and set(heads) == {attentive_head, linear_probe.linear_head}
        att = ((256, n_tokens, 16), (PROBE_LRS[1],), 1, torch.device("cpu"))
        assert heads[attentive_head] == att
        assert calls["audit"] == [len(data.medprobe_idx)]
    else:  # Arm S
        assert calls["tokens"] == [] and calls["audit"] == []
        assert calls["pooled"] == [256, n_val]
        assert set(heads) == {linear_probe.linear_head} and len(calls["heads"]) == 1


def test_probe_child_measures_the_eval_load(tmp_path, monkeypatch):
    """The hang window (decision 7, R-T21a): the stage's evaluation load is one silent call (it
    beats only before and after), so for a shape whose runs have that stage (a grid kind) the
    probe child times it through ``eval.stage.time_eval_split_load``, the real hook, once per
    ``(pool_slug, dataset)``; only the stage module's loader is replaced. A P1 shape never reads
    it (R15: no test split) and records null."""
    from fixtures.grid_root import grid_config, make_root

    from jepa_mu.eval import stage
    from jepa_mu.runner import plan
    from jepa_mu.train import data as train_data
    from jepa_mu.utils import seeding

    monkeypatch.setattr(plan, "CELLS_CSV", tmp_path / "no-cells.csv")  # pre-G3 positions, as here
    grid = "p2-forda-b1-jepa-s0-lrA"
    src = grid_config(make_root(tmp_path / "root"), grid)
    base = tmp_path / "runs" / "smoke" / "x"
    [p1_dir] = _shape_dirs(base, "p1-adult-b3-sup-s0-shape")
    grid_dir = base / grid
    grid_dir.mkdir()
    (grid_dir / "config.yaml").write_bytes(src.read_bytes())
    evals: list = []
    monkeypatch.setattr(train_data, "load_train_data", lambda *a: object())
    monkeypatch.setattr(stage, "load_eval_split",
                        lambda cfg, data_root: evals.append(cfg.run.run_id) or object())  # fmt: skip
    monkeypatch.setattr(seeding, "apply_process_flags", lambda: None)
    monkeypatch.setattr(smoke, "probe_shape",
                        lambda run_dir, data, *, device: {"finite": True, "probe_s": 0.25})  # fmt: skip
    out = tmp_path / "result.json"
    assert smoke.main(["probe", "--device", "cpu", "--out", str(out), "--data-root",
                       str(tmp_path / "data"), str(p1_dir), str(grid_dir)]) == 0  # fmt: skip
    got = json.loads(out.read_text())
    assert got[str(p1_dir)] == {"finite": True, "probe_s": 0.25, "eval_load_s": None,
                                "error": None}  # fmt: skip
    load_s = got[str(grid_dir)]["eval_load_s"]
    assert isinstance(load_s, float) and load_s >= 0 and got[str(grid_dir)]["error"] is None
    assert evals == [grid]


def test_eval_load_over_the_hang_window_fails_the_shape(tmp_path, monkeypatch):
    """Decision 7, R-T21c: an eval load above 0.8 x (the queue's ``HANG_S`` - the run's
    ``heartbeat_s``), 192 s of 300 at the base layer's 60 s (the status may already be one
    heartbeat old when the load starts), fails its shape with that cause, since the queue would
    kill the real run as hung mid-stage; the seconds are in the shape's record either way. 200 s
    is inside the old 240 s window and outside this one."""
    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke._Smoke, "train", _fake_trained)
    loads = {TIMING: 200.0, "p1-adult-b3-sup-s0-shape": 10.0}

    def probe_child(argv, env):
        opts, dirs = _probe_args(argv)
        result = {d: {"finite": True, "probe_s": 0.5, "eval_load_s": loads[Path(d).name],
                      "error": None} for d in dirs}  # fmt: skip
        Path(opts["--out"]).write_text(json.dumps(result), encoding="utf-8")
        return 0

    monkeypatch.setattr(smoke, "run_probe_child", probe_child)
    result = smoke.run_smoke("p1", device="cpu", shapes=[("forda", "b1", "jepa"),
                             ("adult", "b3", "sup")], runs_root=tmp_path / "runs" / "smoke" / "x",
                             out=tmp_path / "out.json")  # fmt: skip
    heartbeat_s = read_run_config(RUNS / f"{TIMING}.yaml").heartbeat_s
    assert heartbeat_s == 60.0
    assert smoke.eval_load_limit_s(heartbeat_s) == 0.8 * (q.HANG_S - heartbeat_s) == 192.0
    slow, fast = result["shapes"]
    assert result["pass"] is False
    assert (slow["eval_load_s"], fast["eval_load_s"]) == (200.0, 10.0)
    [cause] = slow["errors"]
    assert cause.startswith("eval load 200.0 s > 192 s") and "hang" in cause, cause
    assert "heartbeat_s 60 s" in cause, cause
    assert fast["errors"] == []


# --------------------------------------------------------------------------- an aborted smoke


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_ctrl_c_mid_child_kills_its_group_and_writes_the_partial_result(
    tmp_path, monkeypatch, device
):
    """``KeyboardInterrupt`` while child 1 of the first shape runs (a real ``sh`` child with a
    grandchild in its group): the group is killed and gone, the partial result is written
    (``aborted``, ``pass`` false, the first shape ``aborted``, the second ``not run``), and the
    interrupt propagates. On CUDA the cut-short attempt is still one ledger row and the
    determinism test and the SDPA check are recorded as not run. The CPU variant smokes P1, the
    CUDA one P4 (a CUDA smoke of P1 is refused up front). ``"cuda"`` reaches only fakes."""
    monkeypatch.setattr(smoke, "BUDGET", tmp_path / "budget.csv")
    monkeypatch.setattr(smoke, "run_preflight_child", _preflight_ok())
    monkeypatch.setattr(smoke, "run_probe_child", _must_not_run)
    pid_file = tmp_path / "pgid"

    def fake_launch(argv, env, run_dir):
        script = f"echo $$ > {pid_file}.tmp; mv {pid_file}.tmp {pid_file}; sleep 300 & wait"
        return subprocess.Popen(_sh(script), start_new_session=True)

    monkeypatch.setattr(smoke, "launch_child", fake_launch)
    real_time = smoke.time

    class Interrupting:  # the poll's sleep is where Ctrl-C lands, once the child is up
        monotonic = staticmethod(real_time.monotonic)

        @staticmethod
        def sleep(s):
            while not pid_file.exists():
                real_time.sleep(0.01)
            raise KeyboardInterrupt

    monkeypatch.setattr(smoke, "time", Interrupting)
    out = tmp_path / "out.json"
    if device == "cpu":
        phase, shapes = "p1", [("forda", "b1", "jepa"), ("adult", "b3", "sup")]
    else:
        phase, shapes = "p4", [("sc35", "b1", "jepa"), ("sc35", "b1", "sup")]
    first_run = {t.shape: t.row.run_id for t in smoke.smoke_targets(phase)}[shapes[0]]
    with pytest.raises(KeyboardInterrupt):
        smoke.run_smoke(phase, device=device, steps=4, shapes=shapes,
                        runs_root=tmp_path / "runs" / "smoke" / "x",
                        out=out, determinism_runner=_must_not_run,
                        sdpa_runner=_must_not_run)  # fmt: skip
    pgid = int(pid_file.read_text())
    try:
        assert not q.group_alive(pgid), "the interrupted child's group outlived the smoke"
    finally:
        q.empty_group(pgid, grace_s=5.0)
    result = json.loads(out.read_text())
    assert result["pass"] is False and result["aborted"] == "KeyboardInterrupt"
    first, second = result["shapes"]
    assert first["errors"] == ["aborted: KeyboardInterrupt"]
    assert second["errors"] == ["not run: the smoke was aborted (KeyboardInterrupt)"]
    ledger = tmp_path / "budget.csv"
    if device == "cuda":
        for step in ("determinism_gpu", "sdpa_bitwise"):
            assert result[step]["errors"] == ["not run: the smoke was aborted (KeyboardInterrupt)"]
        rows = budget._ledger(ledger).read()
        assert [(r["note"], r["outcome"]) for r in rows] == [
            (f"{first_run} child 1", "interrupted")
        ]  # fmt: skip
    else:
        assert result["determinism_gpu"] is None and result["sdpa_bitwise"] is None
        assert not ledger.exists()


# --------------------------------------------------------------------------- no torch in the smoke

FOOTPRINT = """
import importlib.util, json, sys
from pathlib import Path

from jepa_mu.runner import smoke

tmp = Path(sys.argv[1])
torch_mods = lambda: sorted(m for m in sys.modules if m.split(".")[0] == "torch")
spec = importlib.util.spec_from_file_location("tool_smoke", "tools/smoke.py")
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
at_import = torch_mods()

def trained(self, res):
    res.run_dir.mkdir(parents=True)
    res.exit_codes += [-9, 0]
    res.finite = res.resumed = res.killed_mid_run = True
    res.train_wall_s, res.trained = 1.0, True
    return True

def probe_child(argv, env):
    tail, dirs = list(argv[argv.index("probe") + 1:]), []
    opts = {}
    while tail:
        a = tail.pop(0)
        if a.startswith("--"):
            opts[a] = tail.pop(0)
        else:
            dirs.append(a)
    rec = {d: {"finite": True, "probe_s": 0.5, "eval_load_s": None, "error": None} for d in dirs}
    Path(opts["--out"]).write_text(json.dumps(rec))
    return 0

def pytest_child(argv, env, log):
    junit = Path(next(a for a in argv if a.startswith("--junitxml=")).split("=", 1)[1])
    junit.write_text('<testsuites><testsuite errors="0" failures="0" skipped="0" tests="1"/>'
                     '</testsuites>')
    log.write_text("fake\\n")
    return 0

def sdpa_child(argv, env, log):  # never the real one: on CUDA it would use the GPU
    rec = {"id": "sc35__b1__jepa", "pool_slug": "sc35", "backbone": "b1", "arm": "jepa",
           "status": "ran", "bitwise_ok": True, "distinct_hashes": 1, "isolated_sdpa_ok": True,
           "batch_is_real": True, "warnings": []}
    arg = lambda name: argv[argv.index(name) + 1]
    doc = {"device": arg("--device"), "phases": [arg("--phase")], "repeats": int(arg("--repeats")),
           "batch_override": None, "shapes": [rec], "summary": {"errors": []}, "exit_code": 0}
    Path(argv[argv.index("--out") + 1]).write_text(json.dumps(doc))
    log.write_text("fake\\n")
    return 0

smoke.BUDGET = tmp / "budget.csv"
smoke.run_preflight_child = lambda argv, env: (0, "")
smoke._Smoke.train = trained
smoke.run_probe_child = probe_child
real = smoke.run_smoke

def seamed(phase, *, device, steps):
    return real(phase, device=device, steps=steps, runs_root=tmp / "runs" / "smoke" / "fp",
                shapes=[("sc35", "b1", "jepa"), ("sc35", "b1", "sup")],
                out=tmp / "out.json", determinism_runner=pytest_child, sdpa_runner=sdpa_child)

smoke.run_smoke = seamed
rc = tool.main(["--phase", "p4", "--device", "cuda", "--i-confirm-gpu"])
print(json.dumps({"rc": rc, "at_import": at_import, "at_end": torch_mods(),
                  "pass": json.loads((tmp / "out.json").read_text())["pass"]}))
"""


def test_the_smoke_process_never_imports_torch(tmp_path):
    """The reviewer's footprint check: a fresh ``python -I`` imports ``tools/smoke.py`` and
    ``runner.smoke``, and drives a whole CUDA smoke of a grid phase through the tool (preflight,
    shapes, probe child, determinism test and SDPA check faked) to a pass. Not one ``torch`` module is loaded, so this
    process can hold no CUDA context while its children preflight (PF10)."""
    r = subprocess.run([sys.executable, "-I", "-c", FOOTPRINT, str(tmp_path)], cwd=REPO,
                       capture_output=True, text=True, timeout=120, check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    got = json.loads(r.stdout.splitlines()[-1])
    assert got == {"rc": 0, "at_import": [], "at_end": [], "pass": True}, r.stdout


def test_gpu_marker_selects_exactly_the_cuda_resume_variant():
    """``pytest -m gpu`` (the smoke's selection) collects the resume test's cuda variant and
    nothing else of the file; without the opt-in it would skip, which the smoke counts as failed."""
    r = subprocess.run(
        [sys.executable, "-I", "-m", "pytest", "-m", "gpu", "--collect-only", "-q",
         "-p", "no:cacheprovider", str(smoke.DETERMINISM_TEST)],
        cwd=REPO, capture_output=True, text=True, timeout=120, check=False,
    )  # fmt: skip
    nodes = [ln for ln in r.stdout.splitlines() if "::" in ln]
    assert r.returncode == 0 and nodes == [
        "tests/train/test_train_resume.py::test_resume_equivalence_two_processes[cuda]"
    ], r.stdout + r.stderr


# --------------------------------------------------------------------------- the tool


def test_tool_refuses_cuda_without_confirm(monkeypatch, capsys):
    tool = _load("tool_smoke", REPO / "tools" / "smoke.py")
    monkeypatch.setattr(smoke, "run_smoke", _must_not_run)
    with pytest.raises(SystemExit) as e:
        tool.main(["--phase", "p1", "--device", "cuda"])
    assert e.value.code == 2 and "--i-confirm-gpu" in capsys.readouterr().err
    with pytest.raises(SystemExit) as e:
        tool.main(["--phase", "p1"])  # cuda is the default device
    assert e.value.code == 2
    assert "PF11" in tool.parser().format_help()  # says why a CPU smoke refuses today
    assert not torch.cuda.is_initialized()


def test_tool_phases_are_every_phase_that_trains(monkeypatch):
    """The tool takes every phase whose committed queue has train rows (P1 and the grid's P2-P6,
    each needing its smoke before it starts, 06:739-740), and refuses P7: it trains nothing (one
    bench row, the re-evaluation), so it has no shape to smoke."""
    tool = _load("tool_smoke", REPO / "tools" / "smoke.py")
    seen = []
    monkeypatch.setattr(smoke, "run_smoke", lambda phase, **kw: seen.append(phase) or {
        "shapes": [], "determinism_gpu": None, "commit": "0" * 40, "pass": True})  # fmt: skip
    trains = [
        p for p in ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
        if any(r.kind == "train" for r in q.read_queue(REPO / "configs" / "queues" / f"{p}a.csv"))
    ]  # fmt: skip
    assert trains == ["p1", "p2", "p3", "p4", "p5", "p6"]
    for phase in trains:
        assert tool.main(["--phase", phase, "--device", "cpu"]) == 0
    assert seen == trains
    for phase in ("p7", "p8"):
        with pytest.raises(SystemExit) as e:
            tool.main(["--phase", phase, "--device", "cpu"])
        assert e.value.code == 2
    assert seen == trains


def test_tool_prints_the_determinism_classes_and_the_sdpa_check(monkeypatch, capsys):
    """The tool's report shows each shape's determinism messages by class, the GPU resume test's
    classes and the SDPA bitwise check's verdict (06 §7.2, Task X100), and still prints a result
    from before the check existed (no ``sdpa_bitwise`` key)."""
    tool = _load("tool_smoke_det", REPO / "tools" / "smoke.py")
    shape = {"pool_slug": "sc35", "backbone": "b1", "arm": "jepa", "base_run_id": "p4-x",
             "train_wall_s": 1.0, "probe_s": 0.5, "peak_vram_bytes": GIB, "errors": [],
             "determinism_warnings": {"count": 2, "messages": [FLASH], "attention_kernel": 2,
                                      "other": 0}}  # fmt: skip
    det = {"passed": True, "wall_s": 3.0, "determinism_warnings": 4,
           "determinism_warning_kinds": {"attention_kernel": 1, "other": 3}, "errors": []}  # fmt: skip
    sdpa = {"passed": False, "wall_s": 7.0, "not_ok": ["sc35__b1__jepa"], "errors": [],
            "shapes": [_sdpa_rec("sc35__b1__jepa", ok=False), _sdpa_rec("sc35__b2__sup",
                                                                         status="skipped")]}  # fmt: skip
    result = {"shapes": [shape], "determinism_gpu": det, "sdpa_bitwise": sdpa,
              "commit": "0" * 40, "pass": False}  # fmt: skip
    monkeypatch.setattr(smoke, "run_smoke", lambda phase, **kw: result)
    assert tool.main(["--phase", "p4", "--device", "cuda", "--i-confirm-gpu"]) == 1
    out = capsys.readouterr().out
    assert "determinism_warnings=2 (attention_kernel 2, other 0)" in out
    assert "4 determinism warnings (attention_kernel 1, other 3)" in out
    assert "SDPA bitwise check (runner.sdpa_check): 7.0 s, 1 of 2 shapes ran" in out
    assert "FAIL: not bitwise reproducible: sc35__b1__jepa" in out
    del result["sdpa_bitwise"]
    result["determinism_gpu"] = None
    assert tool.main(["--phase", "p4", "--device", "cpu"]) == 1
    assert "SDPA bitwise check" not in capsys.readouterr().out


# --------------------------------------------------------------------------- end to end


def _fake_data(data_root: Path) -> None:
    """Fake forda and adult processed splits (the training tests' writers, loaded by path), each
    with a garbage test.npz: any read of the test split fails (R15)."""
    fakes = _load("_train_data_fakes", REPO / "tests" / "train" / "test_train_data.py")
    fakes._fake(data_root, "forda", (1, 500), np.float32, 2, sizes=fakes.SIZES)
    fakes._fake_adult(data_root)
    for slug in ("forda", "adult"):
        test_npz = registry.processed_dir(slug, fakes.PV, data_root) / "test.npz"
        test_npz.write_bytes(b"not an npz: the test split is never read (R15)")


@pytest.mark.slow
def test_smoke_cpu(tmp_path):
    """Two shapes through the real child commands on fake data, past the preflight through the
    test-only skip (a tmp runs root is outside ``<repo>/runs``): the preflight-only run, one
    kill/resume cycle each (``uv run ... -m jepa_mu.runner.run``), then the medprobe features and
    one probe fit in one probe child (``uv run ... -m jepa_mu.runner.smoke probe``). forda b1
    jepa (a timing config, spe 1: the forced epoch-1 checkpoint lands mid-run) and adult b3 sup
    (a 1-epoch shape config: the kill lands on the stop)."""
    data_root = tmp_path / "data"
    _fake_data(data_root)
    root = tmp_path / "runs" / "smoke" / "p1-test"
    out = tmp_path / "results" / "smoke" / "p1.json"
    shapes = [("forda", "b1", "jepa"), ("adult", "b3", "sup")]
    # Every child, the probe child included: tiny ops oversubscribe on all cores.
    extra = {TEST_SKIP_ENV: TEST_SKIP_VALUE, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    result = smoke.run_smoke("p1", device="cpu", steps=4, runs_root=root, data_root=data_root,
                             shapes=shapes, child_env_extra=extra, out=out)  # fmt: skip
    errors = {r["base_run_id"]: r["errors"] for r in result["shapes"]}
    assert result["pass"] is True, errors
    assert json.loads(out.read_text()) == result  # returns what it wrote
    assert (result["device"], result["steps"], len(result["commit"])) == ("cpu", 4, 40)
    assert result["determinism_gpu"] is None and result["aborted"] is None
    assert result["sdpa_bitwise"] is None  # CUDA only; the CPU plumbing is tested on its own
    probed = json.loads((root / "probe" / "result.json").read_text())
    assert sorted(probed) == sorted(str(root / r["base_run_id"]) for r in result["shapes"])
    assert [(r["pool_slug"], r["backbone"], r["arm"]) for r in result["shapes"]] == shapes
    for r in result["shapes"]:
        assert r["resumed"] is True and r["finite"] is True, r
        assert isinstance(r["killed_mid_run"], bool) and r["peak_vram_bytes"] is None
        assert r["train_wall_s"] > 0 and r["probe_s"] > 0 and r["exit_codes"][1] == 0
        run_dir = root / r["base_run_id"]
        assert read_status(run_dir)["state"] == "done"
        meta = json.loads((run_dir / "meta.json").read_text())
        assert meta["smoke_steps"] == 4 and [s["fresh"] for s in meta["starts"]] == [True, False]
        cfg = read_run_config(run_dir / "config.yaml")  # the committed bytes, never the override
        assert (run_dir / "config.yaml").read_bytes() == (
            RUNS / f"{r['base_run_id']}.yaml"
        ).read_bytes()  # fmt: skip
        summary = json.loads((run_dir / "train_summary.json").read_text())
        assert summary["steps"] == min(4, (cfg.horizon.max_epochs or 99) * summary["spe"])
    assert [r["base_run_id"] for r in result["shapes"]] == [TIMING, "p1-adult-b3-sup-s0-shape"]
    assert not torch.cuda.is_initialized()
    assert not any(p.name == "budget.csv" for p in tmp_path.rglob("*"))  # CPU charges nothing
    assert os.environ.get(TEST_SKIP_ENV) is None  # the skip went to the children only
