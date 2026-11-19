"""``python -I -m jepa_mu.runner.run``: the training child's entry point (plan Task 14b; digest 06
§1.5-§1.6; rulings R17, R18, R19).

Two kinds of test. In-process ones call ``run.main`` with its two test seams: ``preflight_fn``
(the real ``runner.preflight`` with ``nvidia-smi`` faked, or a stub) and ``train_fn`` (a fake
trainer that beats once, then returns an outcome or raises), so every exit path is checked in
milliseconds. The slow end-to-end test runs the real module as a subprocess on a fake dataset,
past the preflight through the test-only skip variable, which is what a CPU rehearsal does.
Nothing here touches the GPU or runs ``nvidia-smi``: CUDA is hidden (tests/conftest.py), every
child gets ``--device cpu``, and the one CUDA-typed path (sidecar, meta, thermal) is driven with
fakes and a bare ``torch.device("cuda")``, which initializes nothing.
"""

import csv
import dataclasses
import importlib.util
import json
import os
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_mu.data.registry import IntegrityError
from jepa_mu.runner import preflight as pf
from jepa_mu.runner import queue as q
from jepa_mu.runner import run
from jepa_mu.runner.resolve import config_hash, dump_yaml, read_run_config, to_dict
from jepa_mu.runner.run import (
    EXIT_CKPT,
    EXIT_IDENTITY,
    EXIT_OOM,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    TEST_SKIP_ENV,
    TEST_SKIP_VALUE,
    Trained,
    acquire_run_lock,
    current_boot_id,
    read_status,
    write_status,
)
from jepa_mu.train.checkpoint import CheckpointCorrupt, IdentityMismatch
from jepa_mu.train.loop import RunOutcome
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import CsvLog, JsonlLog, event

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "configs" / "runs"
MULO, MUHI = "p1-cifar100-b1-jepa-s0-mulo", "p1-cifar100-b1-jepa-s0-muhi"
TIMING = "p1-pendigits-b1-jepa-s0"  # the cheapest timing config (8 tokens) for the CPU run
SUP_SHAPE = "p1-pendigits-b1-sup-s0-shape"  # the cheapest Arm S config: 1 epoch, <= 26 steps
SUP_FIELDS = ("plateau_epoch", "share_of_ceiling", "cap_residual_s")  # sup_summary_fields
COMMIT = "0123456789abcdef0123456789abcdef01234567"
PF_BEFORE_POWER = ("PF01", "PF02", "PF03", "PF04", "PF04b", "PF05", "PF06", "PF07", "PF08")


def _git_head() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True,
                       text=True, check=True)  # fmt: skip
    return r.stdout.strip()


def _no_smi(argv, **kwargs):
    """``nvidia-smi`` as an idle GPU answers ``--query-compute-apps``: nothing (PF10 passes)."""
    return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")


def _real_preflight_without_smi(ctx: pf.PreflightContext) -> list[str]:
    return pf.preflight(dataclasses.replace(ctx, nvidia_smi=_no_smi))


def _passes(ctx: pf.PreflightContext) -> list[str]:
    return []


def _must_not_run(*args, **kwargs):
    raise AssertionError("must not be called")


@pytest.fixture
def child_env(monkeypatch):
    """main() sets these process variables; register them so they are restored afterwards."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv(q.QUEUE_COMMIT_ENV, raising=False)
    monkeypatch.delenv(TEST_SKIP_ENV, raising=False)


def _argv(run_id: str, runs: Path, *extra: str) -> list[str]:
    return [run_id, "--runs-root", str(runs), "--device", "cpu", *extra]


def _outcome(run_dir: Path, **over) -> RunOutcome:
    kw = {
        "stopped_by": "diverged",
        "epochs_trained": 1,
        "steps": 3,
        "best_epoch": None,
        "gpu_s": 2.0,
        "peak_vram_bytes": None,
        "primary_path": run_dir / "primary.pt",
        "resumed": False,
    }
    return RunOutcome(**{**kw, **over})


def _trainer(*, result=None, exc: BaseException | None = None, seen: dict | None = None):
    """A ``train_fn``: records what it saw, beats once (cuda_gpu_s 1.5), then returns or raises."""

    def train(cfg, run_dir, **kw):
        if seen is not None:
            seen.update(
                kw,
                cfg=cfg,
                status=read_status(run_dir),
                has_meta=(run_dir / "meta.json").is_file(),
                has_config=(run_dir / "config.yaml").is_file(),
                env={k: os.environ.get(k) for k in ("CUBLAS_WORKSPACE_CONFIG", "CUDA_VISIBLE_DEVICES")},
            )  # fmt: skip
        kw["beat"]({"epoch": 1, "step": 3, "cuda_gpu_s": 1.5})
        if exc is not None:
            raise exc
        return Trained(outcome=result or _outcome(run_dir), spe=3)

    return train


# --------------------------------------------------------------------------- preflight


def test_run_preflight_only(tmp_path, capsys, child_env):
    """The real preflight in the real repo (nvidia-smi faked). ``--preflight-only`` prints
    exactly the lines the preflight returned and exits 3 iff there is one. Nothing of PF01-PF08
    on a clean tree (PF01 while the tree is dirty); PF11 reports "no baseline" while
    ``results/env_baseline.json`` is not committed; PF09/PF10 and a baseline's verdict depend on
    the machine and are not asserted. It writes nothing, not even the run dir."""
    runs, returned = tmp_path / "runs", []

    def recorded(ctx):
        returned.extend(_real_preflight_without_smi(ctx))
        return list(returned)

    rc = run.main([MULO, "--preflight-only", "--runs-root", str(runs)],
                  preflight_fn=recorded, train_fn=_must_not_run)  # fmt: skip
    lines = capsys.readouterr().out.splitlines()
    assert lines == returned and rc == (EXIT_PREFLIGHT if returned else 0)
    assert all(ln.startswith("PREFLIGHT-FAIL ") for ln in lines), lines
    ids = [ln.split()[1] for ln in lines]
    ctx = run.preflight_context(MULO, REPO)
    dirty = bool(pf.CHECKS["PF01"](ctx))  # the development tree; empty once committed
    assert ("PF01" in ids) == dirty, lines
    assert not set(ids) & set(PF_BEFORE_POWER[1:]), lines
    no_baseline = any(ln.startswith("PREFLIGHT-FAIL PF11 no baseline") for ln in lines)
    assert no_baseline == (not (REPO / pf.BASELINE_REL).exists()), lines
    assert not runs.exists()


def test_preflight_context_commit(monkeypatch):
    ctx = run.preflight_context(MULO, REPO, environ={q.QUEUE_COMMIT_ENV: COMMIT})
    assert ctx.expected_commit == COMMIT  # the queue's start commit, for its PF02
    assert ctx.run_id == MULO and ctx.repo_root == REPO
    assert ctx.config_manifest == Path("configs/runs/MANIFEST-p1.sha256")  # R19
    assert run.preflight_context(MULO, REPO, environ={}).expected_commit == _git_head()


def test_preflight_refusal_records_exit_under_the_queue(tmp_path, capsys, child_env):
    runs = tmp_path / "runs"
    run_dir = runs / MULO
    run_dir.mkdir(parents=True)
    write_status(run_dir, run_id=MULO, state="preflight", attempts=1)  # the queue's launch write
    line = "PREFLIGHT-FAIL PF09 not on AC power: Mains supply AC online=0"
    rc = run.main(_argv(MULO, runs), preflight_fn=lambda ctx: [line], train_fn=_must_not_run)
    assert rc == EXIT_PREFLIGHT
    assert capsys.readouterr().out.splitlines() == [line]
    st = read_status(run_dir)
    # The child adds its exit record and leaves the state to the queue (finish() blocks it).
    assert (st["state"], st["attempts"]) == ("preflight", 1)
    assert (st["exit_code"], st["exit_cause"]) == (EXIT_PREFLIGHT, line)
    assert q.recorded_rc(st) == EXIT_PREFLIGHT
    assert not (run_dir / "config.yaml").exists() and not (run_dir / "meta.json").exists()
    (ev,) = JsonlLog(run_dir / "events.jsonl").rows()
    assert (ev["kind"], ev["source"], ev["lines"]) == ("preflight_fail", "runner", [line])


def test_preflight_refusal_by_hand_is_never_an_orphan(tmp_path, child_env):
    runs = tmp_path / "runs"
    line = "PREFLIGHT-FAIL PF11 no baseline: run tools/env_baseline.py"
    rc = run.main(_argv(MULO, runs), preflight_fn=lambda ctx: [line], train_fn=_must_not_run)
    run_dir = runs / MULO
    st = read_status(run_dir)
    assert rc == EXIT_PREFLIGHT
    assert (st["state"], st["run_id"], st["blocked_reason"]) == ("blocked", MULO, line)
    assert st["exit_code"] == EXIT_PREFLIGHT
    # This test process still holds the run lock (the "child" is alive); once it is gone, a
    # queue re-preflights the row instead of halting on an orphan directory.
    action = q.reconcile(run_dir, pid_alive=lambda pid, start: False, now_mono=time.monotonic(),
                         lock_held=lambda d: False)  # fmt: skip
    assert action == q.PREFLIGHT


def test_run_lock_refusal_writes_nothing(tmp_path, capsys, child_env):
    runs = tmp_path / "runs"
    run_dir = runs / MULO
    run_dir.mkdir(parents=True)
    fd = acquire_run_lock(run_dir)  # another live trainer
    try:
        rc = run.main(_argv(MULO, runs), preflight_fn=_must_not_run, train_fn=_must_not_run)
    finally:
        os.close(fd)
    assert rc == EXIT_PREFLIGHT
    (line,) = capsys.readouterr().out.splitlines()
    assert line.startswith("PREFLIGHT-FAIL RUNLOCK ") and str(os.getpid()) in line
    assert sorted(p.name for p in run_dir.iterdir()) == [".run.lock"]  # no status.json


def test_runcfg_refuses_a_copy_that_differs(tmp_path, capsys, child_env):
    runs = tmp_path / "runs"
    run_dir = runs / MULO
    run_dir.mkdir(parents=True)
    assert run.run_dir_checks(run_dir, MULO, REPO, "cpu") == []  # no copy yet
    committed = (RUNS / f"{MULO}.yaml").read_bytes()
    (run_dir / "config.yaml").write_bytes(committed)
    assert run.run_dir_checks(run_dir, MULO, REPO, "cpu") == []  # an identical copy
    (run_dir / "config.yaml").write_bytes(committed.replace(b"max_epochs: 75", b"max_epochs: 74"))
    rc = run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_must_not_run)
    (line,) = capsys.readouterr().out.splitlines()
    assert rc == EXIT_PREFLIGHT and line.startswith("PREFLIGHT-FAIL RUNCFG ")
    assert read_status(run_dir)["exit_cause"] == line


def test_test_skip_is_cpu_only_and_never_reaches_a_queue_child(tmp_path, capsys, child_env,
                                                               monkeypatch):  # fmt: skip
    env = {TEST_SKIP_ENV: TEST_SKIP_VALUE}
    d = tmp_path / "elsewhere" / MULO  # outside REPO/runs
    assert run.child_preflight(MULO, d, REPO, "cpu", _must_not_run, env) == (
        [], run.PREFLIGHT_SKIPPED
    )  # fmt: skip
    refusals = [("cuda", TEST_SKIP_VALUE, d), ("cpu", "1", d), ("cpu", TEST_SKIP_VALUE,
                REPO / "runs" / MULO)]  # fmt: skip
    for device, value, run_dir in refusals:
        lines, how = run.child_preflight(MULO, run_dir, REPO, device, _must_not_run,
                                         {TEST_SKIP_ENV: value})  # fmt: skip
        assert how == run.TESTSKIP_REFUSED and len(lines) == 1, lines
        assert lines[0].startswith("PREFLIGHT-FAIL TESTSKIP "), lines
    # main: the skip on a CUDA run is a refusal before anything else happens (no torch, no GPU),
    # and it writes nothing beyond the lock.
    monkeypatch.setenv(TEST_SKIP_ENV, TEST_SKIP_VALUE)
    runs = tmp_path / "runs"
    rc = run.main([MULO, "--runs-root", str(runs), "--device", "cuda"],
                  preflight_fn=_must_not_run, train_fn=_must_not_run)  # fmt: skip
    (line,) = capsys.readouterr().out.splitlines()
    assert rc == EXIT_PREFLIGHT and line.startswith("PREFLIGHT-FAIL TESTSKIP ")
    assert sorted(p.name for p in (runs / MULO).iterdir()) == [".run.lock"]
    # The queue starts children with a whitelisted environment that never carries it.
    child = q.child_env(COMMIT, device="cpu", environ={"HOME": "/h", "PATH": "/p", **env})
    assert TEST_SKIP_ENV not in child


def test_test_skip_is_refused_in_the_repository_runs_dir(tmp_path, capsys, child_env,
                                                         monkeypatch):  # fmt: skip
    """``<repo>/runs`` is where the queue keeps real runs: a skipped CPU run there would sit
    beside them. A stand-in repository root keeps this test out of the real ``runs/``."""
    from jepa_mu.runner import resolve

    monkeypatch.setattr(resolve, "REPO_ROOT", tmp_path)  # main resolves the default runs root
    monkeypatch.setenv(TEST_SKIP_ENV, TEST_SKIP_VALUE)
    rc = run.main([MULO, "--device", "cpu"], preflight_fn=_must_not_run, train_fn=_must_not_run)
    (line,) = capsys.readouterr().out.splitlines()
    assert rc == EXIT_PREFLIGHT and line.startswith("PREFLIGHT-FAIL TESTSKIP ")
    assert str(tmp_path / "runs") in line
    assert sorted(p.name for p in (tmp_path / "runs" / MULO).iterdir()) == [".run.lock"]


def _meta_with_starts(run_dir: Path, *starts: tuple[str, str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"device": device, "preflight": how} for device, how in starts]
    (run_dir / "meta.json").write_text(json.dumps({"starts": rows}), encoding="utf-8")


def test_rundev_one_device_per_run(tmp_path):
    d = tmp_path / MULO
    assert run.run_dir_checks(d, MULO, REPO, "cuda") == []  # no meta.json yet
    _meta_with_starts(d, ("cuda", "passed"), ("cuda", "passed"))
    assert run.run_dir_checks(d, MULO, REPO, "cuda") == []
    (line,) = run.run_dir_checks(d, MULO, REPO, "cpu")
    assert line.startswith("PREFLIGHT-FAIL RUNDEV ") and "started on cuda" in line
    _meta_with_starts(d, ("cpu", run.PREFLIGHT_SKIPPED))
    assert run.run_dir_checks(d, MULO, REPO, "cpu") == []  # a CPU test run may restart
    lines = run.run_dir_checks(d, MULO, REPO, "cuda")  # but never become a GPU run
    assert [ln.split()[1] for ln in lines] == ["RUNDEV", "RUNDEV"], lines
    assert "started on cpu" in lines[0] and "preflight was skipped" in lines[1]
    _meta_with_starts(d, ("cpu", "passed"))
    (line,) = run.run_dir_checks(d, MULO, REPO, "cuda")  # a preflighted CPU run: device only
    assert "started on cpu" in line


def test_rundev_refusal_in_main(tmp_path, capsys, child_env):
    runs = tmp_path / "runs"
    _meta_with_starts(runs / MULO, ("cuda", "passed"))
    rc = run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_must_not_run)
    (line,) = capsys.readouterr().out.splitlines()
    assert rc == EXIT_PREFLIGHT and line.startswith("PREFLIGHT-FAIL RUNDEV ")
    st = read_status(runs / MULO)
    assert (st["state"], st["exit_code"], st["exit_cause"]) == ("blocked", EXIT_PREFLIGHT, line)


def test_bad_run_id_is_a_usage_error(tmp_path, child_env):
    with pytest.raises(SystemExit) as e:
        run.main(["p1-forda-b9-jepa-s0", "--runs-root", str(tmp_path / "runs")])
    assert e.value.code == EXIT_USAGE
    assert not (tmp_path / "runs").exists()


# --------------------------------------------------------------------------- training and exits


def test_order_and_files_then_done(tmp_path, child_env):
    """Diverged is a normal finish (exit 0). Before training: the lock, the CUBLAS / CPU
    environment, status ``running`` with the child's identity, the config copy and meta.json."""
    runs = tmp_path / "runs"
    run_dir = runs / MULO
    seen: dict = {}
    rc = run.main(_argv(MULO, runs, "--data-root", "fake-data"), preflight_fn=_passes,
                  train_fn=_trainer(seen=seen))  # fmt: skip
    assert rc == 0
    assert seen["env"] == {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "CUDA_VISIBLE_DEVICES": ""}
    st0 = seen["status"]
    assert (st0["state"], st0["run_id"], st0["pid"]) == ("running", MULO, os.getpid())
    assert st0["boot_id"] == current_boot_id() and isinstance(st0["pid_starttime"], int)
    assert isinstance(st0["susp_offset_start"], float)
    assert seen["has_meta"] and seen["has_config"] and seen["fresh"] is True
    assert seen["config_path"] == run_dir / "config.yaml"
    assert seen["data_root"] == REPO / "fake-data"  # relative to the repo root, not the cwd
    assert seen["device"] == torch.device("cpu") and seen["code_commit"] == _git_head()
    assert seen["cfg"].run.run_id == MULO
    assert (run_dir / "config.yaml").read_bytes() == (RUNS / f"{MULO}.yaml").read_bytes()

    st = read_status(run_dir)
    assert (st["state"], st["exit_code"]) == ("done", 0)
    assert st["exit_cause"] == "finished: stopped_by=diverged"
    assert st["cuda_gpu_s"] == 2.0  # a fresh attempt: the outcome's own seconds
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert {f.name for f in dataclasses.fields(RunOutcome)} <= set(summary)
    assert (summary["stopped_by"], summary["spe"], summary["primary_path"]) == (
        "diverged", 3, "primary.pt"
    )  # fmt: skip
    assert (summary["run_id"], summary["kind"], summary["device"]) == (MULO, "smoke", "cpu")
    assert summary["thermal"] is None
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["end_utc"] == summary["end_utc"]


def test_meta_fields(tmp_path, child_env):
    runs = tmp_path / "runs"
    run_dir = runs / MULO
    assert run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_trainer()) == 0
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["run_id"] == MULO and meta["code_commit"] == _git_head()
    assert meta["config_hash"] == config_hash(run_dir / "config.yaml")
    assert (meta["gpu"], meta["driver"], meta["device"]) == (None, None, "cpu")  # never smi on CPU
    assert meta["env_fields"]["gpu_name"] is None and len(meta["env_fingerprint"]) == 12
    assert meta["tag"].startswith("prereg-v1")
    assert meta["manifest_sha256"] == sha256_file(REPO / meta["manifest"])
    assert meta["boot_id"] == current_boot_id() and meta["kernel"] and meta["start_utc"]
    assert (meta["preflight"], meta["fresh"], meta["pid"]) == ("passed", True, os.getpid())
    assert [s["start_utc"] for s in meta["starts"]] == [meta["start_utc"]]


def test_meta_on_cuda_reads_the_gpu_through_the_injected_query(tmp_path):
    (tmp_path / "config.yaml").write_bytes((RUNS / f"{MULO}.yaml").read_bytes())
    gpu = {"name": "NVIDIA GeForce RTX 3050 Laptop GPU", "driver_version": "580.95.05"}
    calls = []

    def nvidia(fields):
        calls.append(tuple(fields))
        return gpu

    kw = {
        "run_id": MULO,
        "config_path": tmp_path / "config.yaml",
        "device": torch.device("cuda"),
        "code_commit": COMMIT,
        "preflight_how": "passed",
        "repo_root": REPO,
        "nvidia": nvidia,
    }
    m1 = run.write_meta(tmp_path, fresh=True, **kw)
    m2 = run.write_meta(tmp_path, fresh=False, **kw)
    assert calls == [("name", "driver_version")] * 2
    assert (m2["gpu"], m2["driver"], m2["env_fields"]["driver"]) == (
        gpu["name"], gpu["driver_version"], gpu["driver_version"]
    )  # fmt: skip
    assert [s["fresh"] for s in m2["starts"]] == [True, False]  # one record per process start
    assert m2["starts"][0] == {k: m1[k] for k in m2["starts"][0]}
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize(
    ("exc", "code", "cause"),
    [
        (IdentityMismatch("config_hash differs"), EXIT_IDENTITY, "identity: config_hash"),
        (CheckpointCorrupt("last.pt and prev.pt unreadable"), EXIT_CKPT, "ckpt_corrupt: last.pt"),
        (torch.OutOfMemoryError("CUDA out of memory"), EXIT_OOM, "oom: CUDA out of memory"),
        # Ruling M3: corrupt processed data is a refusal (exit 3), not a crash to retry.
        (IntegrityError("val.npz sha256 differs"), EXIT_PREFLIGHT, "data_integrity: val.npz"),
    ],
)
def test_exit_codes_r17(tmp_path, child_env, exc, code, cause):
    runs = tmp_path / "runs"
    rc = run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_trainer(exc=exc))
    st = read_status(runs / MULO)
    assert rc == code
    assert st["exit_code"] == code and st["exit_cause"].startswith(cause), st["exit_cause"]
    assert st["state"] == "running"  # what the exit means is the queue's decision
    assert st["cuda_gpu_s"] == 1.5  # the attempt's last beat, recorded with the exit
    assert not (runs / MULO / "train_summary.json").exists()
    kinds = [e["kind"] for e in JsonlLog(runs / MULO / "events.jsonl").rows()]
    assert ("oom" in kinds) == (code == EXIT_OOM)
    cause, counted = q.classify_exit(q.recorded_rc(st), susp_delta_s=0.0, boot_changed=False)
    assert (cause in q.BLOCKING_CAUSES) == (code != EXIT_OOM)  # 3/4/6 block; an OOM resumes
    assert not counted or code == EXIT_OOM


def test_crash_is_recorded_then_propagates(tmp_path, child_env):
    runs = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="boom"):
        run.main(_argv(MULO, runs), preflight_fn=_passes,
                 train_fn=_trainer(exc=RuntimeError("boom\n  at step 7")))  # fmt: skip
    st = read_status(runs / MULO)
    assert (st["exit_code"], st["exit_cause"]) == (1, "crash: RuntimeError: boom at step 7")
    assert st["cuda_gpu_s"] == 1.5
    assert q.classify_exit(q.recorded_rc(st), susp_delta_s=0.0, boot_changed=False) == (
        "crash", True
    )  # fmt: skip


def test_interrupt_exits_130(tmp_path, child_env):
    runs = tmp_path / "runs"
    rc = run.main(_argv(MULO, runs), preflight_fn=_passes,
                  train_fn=_trainer(exc=KeyboardInterrupt()))  # fmt: skip
    assert rc == 130
    assert read_status(runs / MULO)["exit_code"] == 130


@pytest.mark.parametrize(
    ("copy", "cause"),
    [
        (lambda: (RUNS / f"{MUHI}.yaml").read_bytes(), f"is run {MUHI}, not {MULO}"),
        (lambda: b"run: [not, a, config]\n", "usage: config:"),
    ],
)
def test_unreadable_or_foreign_config_is_a_usage_refusal(tmp_path, child_env, monkeypatch, copy,
                                                         cause):  # fmt: skip
    monkeypatch.setenv(TEST_SKIP_ENV, TEST_SKIP_VALUE)  # past RUNCFG, to reach the config reader
    runs = tmp_path / "runs"
    (runs / MULO).mkdir(parents=True)
    (runs / MULO / "config.yaml").write_bytes(copy())
    rc = run.main(_argv(MULO, runs), preflight_fn=_must_not_run, train_fn=_must_not_run)
    st = read_status(runs / MULO)
    assert rc == EXIT_USAGE and st["exit_code"] == EXIT_USAGE
    assert cause in st["exit_cause"]


def test_attempt_gpu_s(tmp_path):
    out = _outcome(tmp_path, gpu_s=25.0)
    assert run.attempt_gpu_s(tmp_path, out) == 25.0  # fresh: all of it is this attempt's
    resumed = dataclasses.replace(out, resumed=True)
    assert run.attempt_gpu_s(tmp_path, resumed) is None  # unknown: keep the last beat
    event(tmp_path, "resume", "trainer", gpu_s=4.0)
    event(tmp_path, "resume", "trainer", gpu_s=10.0)  # this process's: the newest one
    event(tmp_path, "note", "trainer", gpu_s=99.0)
    assert run.attempt_gpu_s(tmp_path, resumed) == 15.0


def test_attempt_gpu_s_of_a_replay_is_exactly_zero(tmp_path):
    """events.jsonl keeps floats to 12 significant digits (``canonical_json``), so a replayed
    stop, which trains nothing, must compare like with like: 0.0, not a 1e-12 residue (found as
    an intermittent failure of the CPU end-to-end test, ``2.58992827185e-12 == 0.0``)."""
    gpu_s = 3.5899282718512345  # does not survive %.12g
    assert float(f"{gpu_s:.12g}") != gpu_s
    event(tmp_path, "resume", "trainer", gpu_s=gpu_s)
    replay = _outcome(tmp_path, gpu_s=gpu_s, resumed=True)
    assert run.attempt_gpu_s(tmp_path, replay) == 0.0


def test_gpu_sidecar_only_on_cuda(tmp_path):
    with run.gpu_sidecar(tmp_path, MULO, torch.device("cpu"), repo_root=tmp_path,
                         popen=_must_not_run) as proc:  # fmt: skip
        assert proc is None
    calls = []

    class Proc:
        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            return 0

    def popen(argv, **kw):
        calls.append((argv, kw))
        return Proc()

    cuda = torch.device("cuda")
    with (
        pytest.raises(RuntimeError, match="trainer died"),
        run.gpu_sidecar(tmp_path, MULO, cuda, repo_root=tmp_path, popen=popen),
    ):
        raise RuntimeError("trainer died")
    (argv, kw), *rest = calls
    assert argv == [sys.executable, "-I", "-m", "jepa_mu.monitor.gpu_log", "--run-dir",
                    str(tmp_path), "--run-id", MULO, "--all-log",
                    str(tmp_path / "results" / "gpu_log_all.csv")]  # fmt: skip
    assert "start_new_session" not in kw  # same process group: the queue's killpg takes it
    assert rest == ["terminate", ("wait", run.SIDECAR_STOP_S)]  # stopped however training ends
    assert not torch.cuda.is_initialized()


def test_finish_on_cuda_requests_a_cooldown(tmp_path):
    """The thermal summary of a CUDA run (no CUDA touched: the sidecar's CSV is written by hand)
    goes into train_summary.json, and 10 min of hardware slowdown asks the queue to cool down."""
    from jepa_mu.monitor.gpu_log import GPU_COLUMNS

    write_status(tmp_path, run_id=MULO, state="running")
    # What write_meta leaves at the first start (finish reads it through read_meta).
    meta = {"run_id": MULO, "starts": [{"device": "cuda", "preflight": "passed"}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    log = CsvLog(tmp_path / "gpu_log.csv", GPU_COLUMNS)
    for i in range(62):  # 61 x 10 s = 610 s of busy, hw-throttled samples
        row = dict.fromkeys(GPU_COLUMNS, "")
        row.update(timestamp_utc=f"2026-11-19T00:{i // 6:02d}:{i % 6 * 10:02d}Z",
                   utilization_gpu=99, clocks_sm_mhz=1200, sw_thermal_slowdown=0,
                   hw_thermal_slowdown=1, ac_online=1)  # fmt: skip
        log.append(row)
    child = run._Child(Namespace(run_id=MULO), tmp_path, preflight_fn=_passes, train_fn=_trainer())
    cfg = read_run_config(RUNS / f"{MULO}.yaml")
    code, _, fields = child.finish(cfg, torch.device("cuda"), Trained(_outcome(tmp_path), 3))
    assert (code, fields["state"], fields["cooldown_requested"]) == (0, "done", True)
    summary = json.loads((tmp_path / "train_summary.json").read_text())
    assert summary["thermal"]["cooldown_requested"] is True and summary["device"] == "cuda"
    assert "cooldown_requested" in [e["kind"] for e in JsonlLog(tmp_path / "events.jsonl").rows()]
    assert read_status(tmp_path)["state"] == "evaluating"  # done comes with the exit record


CANONICAL = """
import runpy, sys
import jepa_mu.runner.run as canonical
calls = []
canonical.main = lambda *a, **k: calls.append(1) or 7
try:
    runpy.run_module("jepa_mu.runner.run", run_name="__main__")
except SystemExit as e:
    sys.exit(0 if (e.code, calls) == (7, [1]) else 1)
sys.exit(1)
"""


def test_module_runs_its_canonical_copy():
    """``python -m`` runs the file as ``__main__``; it must call the importable module's main,
    or the queue's and the trainer's imports would see a second set of classes."""
    r = subprocess.run([sys.executable, "-I", "-c", CANONICAL], capture_output=True, timeout=60,
                       check=False)  # fmt: skip
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------------- end to end


def _fake_processed(data_root: Path, slug: str, sample_shape: tuple, classes: int, sizes: dict):
    """The training tests' fake processed dataset (tests/train/test_train_data.py ``_fake``),
    loaded by path: the test directories are not packages."""
    spec = importlib.util.spec_from_file_location(
        "_train_data_fakes", REPO / "tests" / "train" / "test_train_data.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._fake(data_root, slug, sample_shape, np.float32, classes, sizes=sizes)


def _cpu_child(run_id: str, runs: Path, data_root: Path) -> subprocess.CompletedProcess:
    env = {
        "HOME": os.environ.get("HOME", str(Path.home())),
        "PATH": os.environ.get("PATH", os.defpath),
        "TZ": "UTC",
        "CUDA_VISIBLE_DEVICES": "",  # what child_env gives a --device cpu child
        TEST_SKIP_ENV: TEST_SKIP_VALUE,
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }  # no CUBLAS_WORKSPACE_CONFIG: the child must set it itself
    cmd = [sys.executable, "-I", "-m", "jepa_mu.runner.run", run_id, "--device", "cpu",
           "--data-root", str(data_root), "--runs-root", str(runs)]  # fmt: skip
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=600,
                          check=False)  # fmt: skip


@pytest.mark.slow
def test_run_cpu_end_to_end(tmp_path):
    """A committed timing config shrunk to 2 epochs (forced checkpoint at 1, stop at 2) on a fake
    pendigits split (300 rows: 1 step per epoch), then a second start of the finished run, which
    resumes from its stopping checkpoint and replays only the stop."""
    data_root, runs = tmp_path / "data", tmp_path / "runs"
    _fake_processed(data_root, "pendigits", (2, 8), 10, {"train": 300, "val": 40, "test": 20})
    run_dir = runs / TIMING
    run_dir.mkdir(parents=True)
    d = to_dict(read_run_config(RUNS / f"{TIMING}.yaml"))
    d["horizon"].update(max_epochs=2)  # the 30-epoch schedule stays: only the horizon shrinks
    d["checkpoint"].update(force_epochs=[1])
    shrunk = dump_yaml(d).encode()
    (run_dir / "config.yaml").write_bytes(shrunk)  # the skip lets this copy stand (no RUNCFG)

    r = _cpu_child(TIMING, runs, data_root)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "WARNING preflight skipped" in r.stderr
    for name in (
        "config.yaml",
        "meta.json",
        "train_summary.json",
        "train_log.csv",
        "ckpt/best.pt",
        "ckpt/last.pt",
        "primary.pt",
        "init.pt",
        "step0_mu.json",
    ):
        assert (run_dir / name).is_file(), name  # fmt: skip
    assert (run_dir / "config.yaml").read_bytes() == shrunk  # never overwritten
    st = read_status(run_dir)
    assert (st["state"], st["exit_code"], st["exit_cause"]) == (
        "done", 0, "finished: stopped_by=epoch_cap"
    )  # fmt: skip
    assert (st["epoch"], st["ckpt_step"], st["run_id"]) == (2, 2, TIMING)
    assert st["cuda_gpu_s"] > 0 and st["boot_id"] == current_boot_id()
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert (summary["stopped_by"], summary["epochs_trained"], summary["steps"]) == (
        "epoch_cap",
        2,
        2,
    )
    assert (summary["spe"], summary["kind"], summary["resumed"]) == (1, "timing", False)
    assert summary["peak_vram_bytes"] is None and summary["primary_path"] == "primary.pt"
    # Arm S's fields only on an Arm S run; plateau_epoch is a RunOutcome field too (plan R8)
    assert set(SUP_FIELDS) & set(summary) == {"plateau_epoch"} and summary["plateau_epoch"] is None
    with (run_dir / "train_log.csv").open(newline="", encoding="utf-8") as f:
        assert [row["epoch"] for row in csv.DictReader(f)] == ["1", "2"]
    meta = json.loads((run_dir / "meta.json").read_text())
    assert (meta["preflight"], meta["fresh"], meta["device"]) == ("skipped-test-only", True, "cpu")
    assert meta["config_hash"] == config_hash(run_dir / "config.yaml")
    assert meta["code_commit"] == _git_head() and meta["gpu"] is None
    kinds = [(e["kind"], e.get("epoch")) for e in JsonlLog(run_dir / "events.jsonl").rows()]
    assert ("checkpoint", 1) in kinds and ("checkpoint", 2) in kinds and ("stop", 2) in kinds

    r2 = _cpu_child(TIMING, runs, data_root)  # e.g. a queue that lost the first exit status
    assert r2.returncode == 0, r2.stdout + r2.stderr
    summary2 = json.loads((run_dir / "train_summary.json").read_text())
    assert (summary2["resumed"], summary2["steps"], summary2["gpu_s"]) == (
        True, 2, summary["gpu_s"]
    )  # fmt: skip
    assert read_status(run_dir)["cuda_gpu_s"] == 0.0  # the replay trained nothing
    meta2 = json.loads((run_dir / "meta.json").read_text())
    assert [s["fresh"] for s in meta2["starts"]] == [True, False]


@pytest.mark.slow
def test_run_cpu_end_to_end_sup(tmp_path):
    """An Arm S run through the same entry point: ``arm.name: sup`` dispatches to ``SupArm``, and
    ``train_summary.json`` carries ``sup_summary_fields``. The committed shape config is used as
    it is (1 epoch), so the child makes the run directory's config copy itself."""
    from jepa_mu.train.supervised import sup_summary_fields

    data_root, runs = tmp_path / "data", tmp_path / "runs"
    _fake_processed(data_root, "pendigits", (2, 8), 10, {"train": 300, "val": 40, "test": 20})
    r = _cpu_child(SUP_SHAPE, runs, data_root)
    assert r.returncode == 0, r.stdout + r.stderr
    run_dir = runs / SUP_SHAPE
    for name in ("config.yaml", "meta.json", "train_summary.json", "train_log.csv", "primary.pt"):
        assert (run_dir / name).is_file(), name
    assert (run_dir / "config.yaml").read_bytes() == (RUNS / f"{SUP_SHAPE}.yaml").read_bytes()
    assert not (run_dir / "step0_mu.json").exists()  # an Arm P file
    summary = json.loads((run_dir / "train_summary.json").read_text())
    cfg = read_run_config(run_dir / "config.yaml")
    outcome = RunOutcome(**{f.name: summary[f.name] for f in dataclasses.fields(RunOutcome)})
    assert {k: summary[k] for k in SUP_FIELDS} == sup_summary_fields(outcome, cfg)
    assert (summary["plateau_epoch"], summary["share_of_ceiling"]) == (None, 1.0)
    assert (summary["kind"], summary["spe"], summary["epochs_trained"]) == ("shape", 1, 1)
    st = read_status(run_dir)
    assert (st["state"], st["exit_code"]) == ("done", 0)
    assert st["exit_cause"] == f"finished: stopped_by={summary['stopped_by']}"
    meta = json.loads((run_dir / "meta.json").read_text())
    assert meta["config_hash"] == config_hash(run_dir / "config.yaml")
