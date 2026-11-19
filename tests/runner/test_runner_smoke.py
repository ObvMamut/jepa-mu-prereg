"""The phase smoke: ``runner.smoke``, ``tools/smoke.py`` and the run entrypoint's smoke mode (plan
Task 15b; digest 06 §2.2; rulings R1, R12, R15, R17).

The smoke is the first GPU contact after the user's review: every P1 model shape goes through
the real entrypoint (``python -I -m jepa_mu.runner.run ... --smoke-steps N``) and the real
preflight, with one kill/resume cycle per shape. Here it runs on the CPU only. The fast tests pin
the shape list, the ``--smoke-steps`` guards in ``runner.run``, the queue's inability to emit the
flag, the refusals before any launch, the per-shape verdict (VRAM on a CUDA-typed summary
included), the ledger charge of the CUDA path, the wait for a killed child's process group to
empty before child 2 starts (real ``sh`` processes), and the GPU resume-determinism step of a
CUDA smoke, wired through a fake runner (nothing is executed). The slow test runs two shapes end
to end on fake data past the preflight through the test-only skip. Nothing here touches the
GPU: CUDA is hidden (tests/conftest.py), every child gets ``--device cpu``, and
``torch.device("cuda")`` is only ever a value, which initializes nothing.
"""

import importlib.util
import itertools
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_mu.data import registry
from jepa_mu.runner import budget, run, smoke
from jepa_mu.runner import queue as q
from jepa_mu.runner.p1 import P1_SLOTS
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


def test_smoke_shapes_unknown_phase():
    with pytest.raises(FileNotFoundError):
        smoke.smoke_shapes("p7")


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
    assert run.smoke_root_ok(tmp_path / "runs" / "smoke" / "p1-abc", REPO)
    assert not run.smoke_root_ok(REPO / "runs", REPO)
    assert run.smoke_root_ok(REPO / "runs" / "smoke" / "p1-abc", REPO)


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


# --------------------------------------------------------------------------- run_smoke pieces


def test_run_smoke_refuses_before_any_launch(tmp_path, monkeypatch):
    """An existing run directory (an earlier smoke at this commit), an unknown shape, a steps
    value out of range or a runs root outside ``runs/smoke``: refused, nothing launched."""
    monkeypatch.setattr(smoke, "launch_child", _must_not_run)
    cpu = torch.device("cpu")
    root = tmp_path / "runs" / "smoke" / "p1-test"
    (root / TIMING).mkdir(parents=True)
    kw = {"device": cpu, "runs_root": root, "out": tmp_path / "out.json"}
    with pytest.raises(smoke.SmokeRefused, match="already exists"):
        smoke.run_smoke("p1", shapes=[("forda", "b1", "jepa")], **kw)
    with pytest.raises(smoke.SmokeRefused, match="not a p1 shape"):
        smoke.run_smoke("p1", shapes=[("forda", "b9", "jepa")], **kw)
    with pytest.raises(smoke.SmokeRefused, match="steps"):
        smoke.run_smoke("p1", shapes=[("adult", "b3", "sup")], steps=0, **kw)
    with pytest.raises(smoke.SmokeRefused, match="runs/smoke"):
        smoke.run_smoke("p1", shapes=[("adult", "b3", "sup")], device=cpu,
                        runs_root=tmp_path / "runs", out=tmp_path / "out.json")  # fmt: skip
    assert not (tmp_path / "out.json").exists()


def _trained_dir(tmp_path: Path, *, peak, device: str, loss="0.5", stopped_by="max_steps"):
    """A finished-looking smoke child's run directory (what child 2 leaves behind)."""
    d = tmp_path / TIMING
    d.mkdir(parents=True)
    run.write_status(d, run_id=TIMING, state="done", exit_code=0)
    log = CsvLog(d / "train_log.csv", ("epoch", "step", "train_loss", "val_metric"))
    log.append({"epoch": 1, "step": 4, "train_loss": loss, "val_metric": "0.25"})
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
    cpu = torch.device("cpu")
    runner = smoke._Smoke("p1", cpu, 4, tmp_path / "runs" / "smoke" / "a", None, {}, "c" * 40)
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
    rc: int, *, tests=1, skipped=0, failures=0, warnings=(2, 1), junit=True, calls=None
):
    """A fake ``DeterminismRunner``: per entry of ``warnings`` one run directory under pytest's
    basetemp with that many ``determinism_warning`` events (plus an unrelated event), a JUnit
    report with the given counts, and exit ``rc``. Nothing is executed."""

    def runner(argv, env, log):
        if calls is not None:
            calls.append((list(argv), dict(env), log))
        for i, n in enumerate(warnings):
            d = _arg(argv, "--basetemp") / "test_resume_equivalence_two_p0" / f"run{i}.res"
            d.mkdir(parents=True)
            for k in range(n):
                event(d, "determinism_warning", "trainer", message=f"op{k} does not have a "
                      "deterministic implementation", filename="x.py", lineno=1)  # fmt: skip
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
    command and environment, the warning count, the pass rule (a skip or a missing report is not
    a pass) and one ledger row per run."""
    assert (REPO / smoke.DETERMINISM_TEST).is_file()
    calls: list = []
    ledger = tmp_path / "budget.csv"
    kw = {"phase": "p1", "commit": "c" * 40, "budget_path": ledger}
    root = tmp_path / "runs" / "smoke" / "p1-ok"
    rec = smoke.determinism_gpu(root, runner=_fake_pytest(0, calls=calls), **kw)
    assert (rec["passed"], rec["determinism_warnings"], rec["exit_code"], rec["errors"]) == (
        True, 3, 0, [],
    )  # fmt: skip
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


def test_run_smoke_cuda_path_requires_the_determinism_test(tmp_path, monkeypatch):
    """``run_smoke`` on CUDA runs the determinism step after the shapes and probes, records it
    and passes only if it passed; on the CPU it records null and never runs it. Driven with no
    shapes and a fake runner: ``torch.device("cuda")`` stays a value, nothing initializes CUDA."""
    monkeypatch.setattr(smoke, "BUDGET", tmp_path / "budget.csv")  # never the repository's ledger
    cuda, smoke_root = torch.device("cuda"), tmp_path / "runs" / "smoke"
    for name, runner, want in (("ok", _fake_pytest(0), True), ("bad", _fake_pytest(1), False)):
        out = tmp_path / f"{name}.json"
        result = smoke.run_smoke("p1", device=cuda, shapes=[], runs_root=smoke_root / name, out=out,
                                 determinism_runner=runner)  # fmt: skip
        assert result["determinism_gpu"]["passed"] is want and result["pass"] is want
        assert result["determinism_gpu"]["determinism_warnings"] == 3
        assert json.loads(out.read_text()) == result
    assert [r["outcome"] for r in budget._ledger(tmp_path / "budget.csv").read()] == [
        "done",
        "failed",
    ]
    with pytest.raises(smoke.SmokeRefused, match="determinism-gpu already exists"):
        smoke.run_smoke("p1", device=cuda, shapes=[], runs_root=smoke_root / "ok",
                        out=tmp_path / "x.json", determinism_runner=_must_not_run)  # fmt: skip
    result = smoke.run_smoke("p1", device=torch.device("cpu"), shapes=[], runs_root=smoke_root / "c",
                             out=tmp_path / "cpu.json", determinism_runner=_must_not_run)  # fmt: skip
    assert result["determinism_gpu"] is None and result["pass"] is True

    def refused(self, res):  # child 1 refuses (PF11 before the baseline): the smoke stops
        res.exit_codes.append(EXIT_PREFLIGHT)
        res.errors.append("child 1 refused (exit 3): PREFLIGHT-FAIL PF11 no env baseline")
        return False

    monkeypatch.setattr(smoke._Smoke, "train", refused)
    result = smoke.run_smoke("p1", device=cuda, shapes=[("forda", "b1", "jepa")],
                             runs_root=smoke_root / "r", out=tmp_path / "r.json",
                             determinism_runner=_must_not_run)  # fmt: skip
    det = result["determinism_gpu"]
    assert result["pass"] is False and det["passed"] is False and det["wall_s"] is None
    assert det["errors"] == [f"not run: the smoke stopped at {TIMING} (a refusal)"]
    assert not torch.cuda.is_initialized()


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
def test_smoke_cpu(tmp_path, tf32_off, monkeypatch):
    """Two shapes through the real child command (``uv run ... -m jepa_mu.runner.run``) on fake
    data, past the preflight through the test-only skip (a tmp runs root is outside
    ``<repo>/runs``): one kill/resume cycle each, then the medprobe features and one probe fit
    in this process. forda b1 jepa (a timing config, spe 1: the forced epoch-1 checkpoint lands
    mid-run) and adult b3 sup (a 1-epoch shape config: the kill lands on the stop)."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    data_root = tmp_path / "data"
    _fake_data(data_root)
    root = tmp_path / "runs" / "smoke" / "p1-test"
    out = tmp_path / "results" / "smoke" / "p1.json"
    shapes = [("forda", "b1", "jepa"), ("adult", "b3", "sup")]
    extra = {TEST_SKIP_ENV: TEST_SKIP_VALUE, "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    threads = torch.get_num_threads()
    torch.set_num_threads(4)  # the in-process probe step; tiny ops oversubscribe on all cores
    try:
        result = smoke.run_smoke("p1", device=torch.device("cpu"), steps=4, runs_root=root,
                                 data_root=data_root, shapes=shapes, child_env_extra=extra,
                                 out=out)  # fmt: skip
    finally:
        torch.set_num_threads(threads)
    errors = {r["base_run_id"]: r["errors"] for r in result["shapes"]}
    assert result["pass"] is True, errors
    assert json.loads(out.read_text()) == result  # returns what it wrote
    assert (result["device"], result["steps"], len(result["commit"])) == ("cpu", 4, 40)
    assert result["determinism_gpu"] is None  # the CPU variant is make check's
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
