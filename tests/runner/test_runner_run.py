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

import contextlib
import csv
import dataclasses
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import typing
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fixtures.cells import write_cells
from fixtures.grid_root import grid_config, make_root

from jepa_mu.data.registry import IntegrityError
from jepa_mu.eval import stage
from jepa_mu.eval.cache import read_meta as read_cache_meta
from jepa_mu.models.encoders import build_encoder
from jepa_mu.runner import preflight as pf
from jepa_mu.runner import queue as q
from jepa_mu.runner import run
from jepa_mu.runner.plan import GRID_CELLS_PRE_G3
from jepa_mu.runner.resolve import (
    SWEEP_LRS,
    RunMeta,
    config_hash,
    dump_yaml,
    identity_hash,
    read_run_config,
    to_dict,
)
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
from jepa_mu.train.checkpoint import CheckpointCorrupt, IdentityMismatch, write_weights
from jepa_mu.train.data import tokenizer_spec
from jepa_mu.train.loop import RunOutcome
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import CsvLog, JsonlLog, event
from jepa_mu.utils.seeding import CUBLAS_WORKSPACE_CONFIG, Arm, init_seed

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
    write_status(tmp_path, run_id=MULO, state="running")
    # What write_meta leaves at the first start (finish reads it through read_meta).
    meta = {"run_id": MULO, "starts": [{"device": "cuda", "preflight": "passed"}]}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    _hot_gpu_log(tmp_path)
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


# --------------------------------------------------------------------------- Phase 3: the grid child
# Grid configs live in a scratch --root (fixtures.grid_root, R21), never in the repository.

P_SEED0, P_FINAL = "p2-forda-b1-jepa-s0", "p2-forda-b1-jepa-s1"
S_FINAL, P_SWEEP, S_SWEEP = (
    "p2-forda-b1-sup-s1",
    "p2-forda-b1-jepa-s0-lrA",
    "p2-forda-b1-sup-s0-lrA",
)
ANCHOR, RAND = "p6-cifar100-b1-jepa-s1", "p2-forda-b1-rand-s0"
GRID_SIZES = {"train": 300, "val": 40, "test": 20}  # 1 step per epoch
GRID_KIND_SET = {"sweep", "final", "anchor", "rand"}
# train_summary.json as Phase 2 wrote it: RunOutcome's eight Phase-2 fields and the child's own
# keys; Task 12 added four RunOutcome fields, and that is the only change a P1 summary may see.
PHASE2_SUMMARY = {"stopped_by", "epochs_trained", "steps", "best_epoch", "gpu_s",
                  "peak_vram_bytes", "primary_path", "resumed", "run_id", "kind", "spe", "device",
                  "end_utc", "thermal"}  # fmt: skip
TASK12_FIELDS = {"plateau_epoch", "primary_stopped_by", "primary_gpu_s", "hfix_path"}


def _test_module(name: str, rel: str):
    """A sibling test module loaded by path (the test directories are not packages)."""
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tiny_recipe = _test_module("_run_jepa_tests", "tests/train/test_train_jepa.py")._tiny_recipe


@pytest.fixture
def process_flags(monkeypatch):
    """Arm R's child applies the process flags and seeds the global RNG; put both back."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    b = torch.backends
    flags = (b.cudnn.benchmark, torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled(),
             b.cuda.matmul.fp32_precision, b.cudnn.fp32_precision)  # fmt: skip
    rng = torch.get_rng_state()
    yield
    bench, det, warn_only, mm_prec, cudnn_prec = flags
    b.cudnn.benchmark = bench
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    b.cuda.matmul.fp32_precision, b.cudnn.fp32_precision = mm_prec, cudnn_prec
    torch.set_rng_state(rng)


def _derived_file(root: Path, run_id: str, values: dict) -> Path:
    """``root/configs/derived/{run_id}.json`` as ``runner.sweep`` writes it (``canonical_json``)."""
    path = root / "configs" / "derived" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(values), encoding="utf-8")
    return path


def _grid_root(tmp_path: Path, *run_ids: str, derived: dict | None = None) -> Path:
    root = make_root(tmp_path / "root")
    for rid in run_ids:
        grid_config(root, rid)
    for rid, values in (derived or {}).items():
        _derived_file(root, rid, values)
    return root


def _forda(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    _fake_processed(data_root, "forda", (1, 500), 2, GRID_SIZES)
    return data_root


def _grid_argv(run_id: str, runs: Path, root: Path, data_root: Path | str = "fake-data",
               *extra: str) -> list[str]:  # fmt: skip
    return _argv(run_id, runs, "--root", str(root), "--data-root", str(data_root), *extra)


def _fake_stage(monkeypatch) -> list[dict]:
    """``eval.stage.gpu_stage`` replaced: it records what the child handed it, the run's state and
    summary at that moment, and writes ``eval/gpu_stage.json`` with its own ``wall_s`` (7 s)."""
    calls: list[dict] = []

    def gpu_stage(run_dir, cfg, *, device, beat, data_root):
        beat({})
        calls.append({"run_id": cfg.run.run_id, "device": device, "data_root": data_root,
                      "state": read_status(run_dir)["state"],
                      "summary": json.loads((run_dir / "train_summary.json").read_text())})  # fmt: skip
        doc = {"run_id": cfg.run.run_id, "checkpoints": {}, "attentive": None, "wall_s": 7.0}
        (run_dir / "eval").mkdir(exist_ok=True)
        (run_dir / "eval" / "gpu_stage.json").write_text(json.dumps(doc), encoding="utf-8")
        return doc

    monkeypatch.setattr(stage, "gpu_stage", gpu_stage)
    return calls


def _p_final_outcome(run_dir: Path, **over) -> RunOutcome:
    """A P final's outcome as Task 12's loop returns it (paths absolute, in the run directory)."""
    kw = {"stopped_by": "plateau", "gpu_s": 42.0, "primary_stopped_by": "plateau",
          "plateau_epoch": 1, "primary_gpu_s": 42.0}  # fmt: skip
    return _outcome(run_dir, **{**kw, **over})


def test_gpu_stage_runs_for_the_grid_kinds_only():
    """X1 and the ruling on "P1 kinds and smoke runs skip the stage": the stage runs for exactly
    the four grid kinds, and for none of them under ``--smoke-steps``. The set is pinned against
    the config schema's whole kind vocabulary."""
    kinds = set(typing.get_args(typing.get_type_hints(RunMeta)["kind"]))
    assert kinds == GRID_KIND_SET | {"timing", "smoke", "shape", "s_pilot"}

    def cfg(kind):
        return SimpleNamespace(run=SimpleNamespace(kind=kind))

    assert {k for k in kinds if run.runs_gpu_stage(cfg(k), None)} == GRID_KIND_SET
    assert not any(run.runs_gpu_stage(cfg(k), 5) for k in kinds)


def test_p1_finish_unchanged(tmp_path, child_env, monkeypatch):
    """A P1 run (the committed smoke-kind config) runs no stage and writes no ``eval/``; its
    summary has Phase 2's keys plus Task 12's four RunOutcome fields, nothing else; a restart
    rewrites it as in Phase 2."""
    monkeypatch.setattr(stage, "gpu_stage", _must_not_run)
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)  # in-process restart
    runs = tmp_path / "runs"
    assert run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_trainer()) == 0
    run_dir = runs / MULO
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert set(summary) == PHASE2_SUMMARY | TASK12_FIELDS
    assert summary["hfix_path"] is None and not (run_dir / "eval").exists()
    assert not (run_dir / "derived.json").exists()
    assert read_status(run_dir)["state"] == "done"
    resumed = _trainer(result=_outcome(run_dir, resumed=True))
    assert run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=resumed) == 0
    assert json.loads((run_dir / "train_summary.json").read_text())["resumed"] is True


def test_derived_copied_and_identity(tmp_path, child_env, monkeypatch, process_flags, tf32_off):
    """C1 (R20, C G-11): a P final, an S sweep point (outside the smoke mode: its cap) and an S
    final copy their derived file beside ``config.yaml`` at the first start and train on the
    merged values (the S sweep's lr stays its frozen grid point); their identity (``meta.json``'s
    ``config_hash``) is the frozen + derived hash. A P sweep, an anchor and an Arm R run take
    none: nothing is copied and they start. A derived file that changed after the start is an
    identity refusal (exit 4) and the copy is kept; a missing one is a usage refusal (exit 2)."""
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)  # in-process restarts
    monkeypatch.setattr(stage, "load_recipe", tiny_recipe)  # Arm R's encoder, narrowed
    values = {
        P_FINAL: {"lr": 1e-3},
        S_SWEEP: {"compute_cap_gpu_s": 90.0},
        S_FINAL: {"compute_cap_gpu_s": 120.0, "lr": 3e-4},
    }
    missing = "p2-forda-b1-jepa-s2"
    rids = (P_FINAL, S_SWEEP, S_FINAL, P_SWEEP, ANCHOR, RAND, missing)
    root = _grid_root(tmp_path, *rids, derived=values)
    data_root, runs = _forda(tmp_path), tmp_path / "runs"
    calls = _fake_stage(monkeypatch)
    for rid, want in values.items():
        seen: dict = {}
        rc = run.main(_grid_argv(rid, runs, root, data_root), preflight_fn=_passes,
                      train_fn=_trainer(seen=seen))  # fmt: skip
        run_dir = runs / rid
        assert rc == 0, read_status(run_dir)
        copy = run_dir / "derived.json"
        assert copy.read_bytes() == (root / "configs" / "derived" / f"{rid}.json").read_bytes()
        assert seen["derived"] == copy and seen["config_path"] == run_dir / "config.yaml"
        assert (seen["cfg"].lr, seen["cfg"].compute_cap_gpu_s) == (
            want.get("lr", SWEEP_LRS["lrA"]), want.get("compute_cap_gpu_s")
        )  # fmt: skip
        frozen = run_dir / "config.yaml"
        meta = json.loads((run_dir / "meta.json").read_text())
        assert meta["config_hash"] == identity_hash(frozen, copy) != config_hash(frozen)
    for rid in (P_SWEEP, ANCHOR, RAND):
        seen = {}
        trainer = _must_not_run if rid == RAND else _trainer(seen=seen)  # Arm R trains nothing
        rc = run.main(_grid_argv(rid, runs, root, data_root), preflight_fn=_passes,
                      train_fn=trainer)  # fmt: skip
        run_dir = runs / rid
        assert rc == 0, read_status(run_dir)
        assert not (run_dir / "derived.json").exists()
        assert seen.get("derived") is None
        frozen = run_dir / "config.yaml"
        assert json.loads((run_dir / "meta.json").read_text())["config_hash"] == config_hash(frozen)
    assert [c["run_id"] for c in calls] == [P_FINAL, S_SWEEP, S_FINAL, P_SWEEP, ANCHOR, RAND]

    before = (runs / P_FINAL / "derived.json").read_bytes()
    _derived_file(root, P_FINAL, {"lr": 3e-3})  # the derived layer changed after the start
    rc = run.main(_grid_argv(P_FINAL, runs, root, data_root), preflight_fn=_passes,
                  train_fn=_must_not_run)  # fmt: skip
    st = read_status(runs / P_FINAL)
    assert rc == EXIT_IDENTITY == st["exit_code"]
    assert st["exit_cause"].startswith("identity:") and "derived" in st["exit_cause"]
    assert (runs / P_FINAL / "derived.json").read_bytes() == before  # the run's record is kept
    assert q.classify_exit(q.recorded_rc(st), susp_delta_s=0.0, boot_changed=False)[0] in (
        q.BLOCKING_CAUSES
    )  # fmt: skip

    rc = run.main(_grid_argv(missing, runs, root, data_root), preflight_fn=_passes,
                  train_fn=_must_not_run)  # fmt: skip
    st = read_status(runs / missing)
    assert rc == EXIT_USAGE == st["exit_code"]
    assert "no derived file" in st["exit_cause"], st["exit_cause"]
    assert not (runs / missing / "derived.json").exists()


def test_train_arm_identity_hashes_the_derived_layer(tmp_path, monkeypatch):
    """The checkpoint identity ``train_arm`` hands the loop is ``identity_hash(config, derived)``
    (C G-11: a resume under another derived value is refused by the identity check), and the
    throughput reference reaches ``run_training``. The arm, the data and the loop are stand-ins."""
    from jepa_mu.train import data as train_data
    from jepa_mu.train import jepa as train_jepa
    from jepa_mu.train import loop

    root = _grid_root(tmp_path, P_FINAL, derived={P_FINAL: {"lr": 1e-3}})
    frozen = root / "configs" / "runs" / f"{P_FINAL}.yaml"
    derived = root / "configs" / "derived" / f"{P_FINAL}.json"
    cfg = read_run_config(frozen, root=root / "configs", derived=derived,
                          cells_csv=root / "results" / "cells.csv")  # fmt: skip
    seen: dict = {}

    class Arm:
        val_masks_sha256 = "v" * 64

        def __init__(self, cfg, data, *, device, fresh):
            seen["arm_lr"] = cfg.lr

    def run_training(cfg, run_dir, arm, data, *, device, identity, beat, throughput_ref=None):
        seen.update(identity=identity, throughput_ref=throughput_ref)
        return _outcome(run_dir)

    monkeypatch.setattr(train_data, "load_train_data", lambda *a: SimpleNamespace(spe=1))
    monkeypatch.setattr(train_jepa, "JepaArm", Arm)
    monkeypatch.setattr(loop, "run_training", run_training)
    for d, want in ((derived, identity_hash(frozen, derived)), (None, config_hash(frozen))):
        run.train_arm(cfg, tmp_path, config_path=frozen, derived=d, data_root=tmp_path,
                      device=torch.device("cpu"), beat=lambda f: None, code_commit=COMMIT,
                      fresh=True, throughput_ref=123.0)  # fmt: skip
        assert seen["identity"].config_hash == want and seen["throughput_ref"] == 123.0
    assert identity_hash(frozen, derived) != config_hash(frozen) and seen["arm_lr"] == 1e-3


def test_cuda_gpu_s_is_trainer_clock(tmp_path, child_env, monkeypatch):
    """I1 (R5): ``cuda_gpu_s`` is the trainer's: the GPU stage adds nothing to it, and the stage's
    own wall time is ``eval/gpu_stage.json``'s ``wall_s``. Through ``main`` on the CPU, and
    through ``finish`` on a CUDA-typed device (nothing initializes CUDA). The stage runs after
    the summary, in state ``evaluating``, and ``done`` comes with the exit record."""
    calls = _fake_stage(monkeypatch)  # its record says wall_s 7.0
    root = _grid_root(tmp_path, P_FINAL, derived={P_FINAL: {"lr": 1e-3}})
    runs = tmp_path / "runs"
    run_dir = runs / P_FINAL
    rc = run.main(_grid_argv(P_FINAL, runs, root), preflight_fn=_passes,
                  train_fn=_trainer(result=_p_final_outcome(run_dir)))  # fmt: skip
    st = read_status(run_dir)
    assert rc == 0 and (st["state"], st["cuda_gpu_s"]) == ("done", 42.0)
    assert json.loads((run_dir / "eval" / "gpu_stage.json").read_text())["wall_s"] == 7.0
    [call] = calls
    assert call["state"] == "evaluating" and call["summary"]["gpu_s"] == 42.0
    assert call["data_root"] == REPO / "fake-data" and call["device"] == torch.device("cpu")

    cuda_dir = tmp_path / "cuda" / P_FINAL
    cuda_dir.mkdir(parents=True)
    write_status(cuda_dir, run_id=P_FINAL, state="running")
    meta = {"run_id": P_FINAL, "starts": [{"device": "cuda", "preflight": "passed"}]}
    (cuda_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    child = run._Child(Namespace(run_id=P_FINAL), cuda_dir, preflight_fn=_passes,
                       train_fn=_must_not_run)  # fmt: skip
    child.beats, child.data_root = run._Beats(lambda f: None), tmp_path / "data"
    cfg = read_run_config(run_dir / "config.yaml", root=root / "configs",
                          derived=run_dir / "derived.json")  # fmt: skip
    code, _, fields = child.finish(
        cfg, torch.device("cuda"), Trained(_p_final_outcome(cuda_dir), 3)
    )
    assert (code, fields["state"], fields["cuda_gpu_s"]) == (0, "done", 42.0)
    assert calls[-1]["device"] == torch.device("cuda") and calls[-1]["state"] == "evaluating"
    summary = json.loads((cuda_dir / "train_summary.json").read_text())
    assert summary["device"] == "cuda" and summary["thermal"]["n_samples"] == 0
    assert not torch.cuda.is_initialized()


def test_hfix_path_relative(tmp_path, child_env, monkeypatch):
    """C G-7: a seed 0's ``hfix_path`` is written relative, ``"hfix.pt"``, by the same rule as
    ``primary_path`` (so ``results_io.hfix_diverged`` accepts it), before the stage reads it."""
    calls = _fake_stage(monkeypatch)
    root = _grid_root(tmp_path, P_SEED0, derived={P_SEED0: {"lr": 1e-3}})
    runs = tmp_path / "runs"
    run_dir = runs / P_SEED0
    out = _p_final_outcome(run_dir, stopped_by="epoch_cap", hfix_path=run_dir / "hfix.pt")
    assert run.main(_grid_argv(P_SEED0, runs, root), preflight_fn=_passes,
                    train_fn=_trainer(result=out)) == 0  # fmt: skip
    summary = json.loads((run_dir / "train_summary.json").read_text())
    assert (summary["primary_path"], summary["hfix_path"]) == ("primary.pt", "hfix.pt")
    assert calls[0]["summary"]["hfix_path"] == "hfix.pt"
    from jepa_mu.analysis.results_io import hfix_diverged

    cfg = read_run_config(run_dir / "config.yaml", root=root / "configs",
                          derived=run_dir / "derived.json")  # fmt: skip
    assert hfix_diverged(cfg, summary) is False


def test_root_flag(tmp_path, child_env, monkeypatch):
    """R21: with ``--root scratch`` the config, its derived file and ``cells.csv`` come from
    scratch (a swapped-in cell, ``sc35b``, that only scratch's ``cells.csv`` places), the
    throughput table is scratch's and so is the sidecar's ``results/``; nothing under the
    repository's ``configs/`` or ``results/`` changes. Without ``--root`` every one of those paths
    is the repository's (a P1 run, as in Phase 2)."""
    from jepa_mu.runner import throughput

    def tree(path: Path) -> dict[str, bytes]:
        return {str(p): p.read_bytes() for p in sorted(path.rglob("*")) if p.is_file()}

    repo_before = {**tree(REPO / "configs"), **tree(REPO / "results")}
    _fake_stage(monkeypatch)
    tables, sidecars = [], []
    real_ref_for = throughput.ref_for

    def ref_for(cfg, *, device_type, table):
        tables.append(table)
        return real_ref_for(cfg, device_type=device_type, table=table)

    @contextlib.contextmanager
    def sidecar(run_dir, run_id, device, *, repo_root):
        sidecars.append(repo_root)
        yield None

    monkeypatch.setattr(throughput, "ref_for", ref_for)
    monkeypatch.setattr(run, "gpu_sidecar", sidecar)
    rid = "p4-sc35b-b1-jepa-s1"  # a G3 swap: in scratch's cells.csv, not in the pre-G3 list
    root = make_root(tmp_path / "root")
    write_cells(root / "results" / "cells.csv",
                [c.replace("sc35__", "sc35b__") for c in GRID_CELLS_PRE_G3])  # fmt: skip
    grid_config(root, rid)
    _derived_file(root, rid, {"lr": 1e-3})
    runs, seen = tmp_path / "runs", {}
    assert run.main(_grid_argv(rid, runs, root), preflight_fn=_passes,
                    train_fn=_trainer(seen=seen)) == 0  # fmt: skip
    assert seen["cfg"].run.cell_int == 23 and seen["cfg"].lr == 1e-3
    assert (runs / rid / "config.yaml").read_bytes() == (
        root / "configs" / "runs" / f"{rid}.yaml"
    ).read_bytes()  # fmt: skip
    assert tables == [root / "results" / "throughput_ref.csv"] and sidecars == [root]
    rel = tmp_path / "rel-runs"  # a relative --root resolves against the repository root
    rc = run.main(_grid_argv(rid, rel, os.path.relpath(root, REPO)), preflight_fn=_passes,
                  train_fn=_trainer())  # fmt: skip
    assert rc == 0 and sidecars[-1].resolve() == root.resolve()

    assert run.main(_argv(MULO, runs), preflight_fn=_passes, train_fn=_trainer()) == 0
    assert tables[-1] == REPO / "results" / "throughput_ref.csv" and sidecars[-1] == REPO
    assert {**tree(REPO / "configs"), **tree(REPO / "results")} == repo_before


def test_smoke_run_reads_the_frozen_layer_only(tmp_path, child_env, monkeypatch):
    """A phase smoke runs before the derived files of its phase exist (an S sweep point's cap
    comes after the P finals): a ``--smoke-steps`` run of an S sweep point starts without one,
    reads no derived file, copies none and runs no GPU stage (its probe child checks features)."""
    monkeypatch.setattr(stage, "gpu_stage", _must_not_run)
    root = _grid_root(tmp_path, S_SWEEP)
    runs, seen = tmp_path / "runs" / "smoke" / "p2-test", {}
    rc = run.main(_grid_argv(S_SWEEP, runs, root, "fake-data", "--smoke-steps", "5"),
                  preflight_fn=_passes, train_fn=_trainer(seen=seen))  # fmt: skip
    assert rc == 0, read_status(runs / S_SWEEP)
    assert seen["derived"] is None and seen["cfg"].compute_cap_gpu_s is None
    assert seen["cfg"].horizon.max_steps == 5
    assert not (runs / S_SWEEP / "derived.json").exists()
    assert not (runs / S_SWEEP / "eval").exists()


def _rand_state(cfg, data_root: Path) -> dict:
    """X2's rule: ``torch.manual_seed(init_seed(cell, Arm.RAND, k))``, then the encoder."""
    torch.manual_seed(init_seed(cfg.run.cell_int, Arm.RAND, cfg.run.seed))
    return build_encoder(
        tiny_recipe("b1"), tokenizer_spec("forda", "forda", data_root)
    ).state_dict()


def _notes(run_dir: Path) -> list[dict]:
    return [e for e in JsonlLog(run_dir / "events.jsonl").rows() if e["kind"] == "note"
            and e.get("what") == "rand_init_equal"]  # fmt: skip


def test_rand_child_eval_only(tmp_path, child_env, monkeypatch, process_flags, tf32_off):
    """X2: an Arm R child trains nothing (the trainer is never called), writes ``primary.pt`` by
    the ``init_seed`` rule (bitwise the file that rule gives), a summary of 0 epochs and 0 GPU
    seconds with Task 12's four fields None, then runs the real GPU stage (on the CPU; the
    recipe narrowed). The equality note appears only when P's ``init.pt`` exists (seed 0 here).
    A restart of the finished run keeps the summary's and the weights' bytes."""
    monkeypatch.setattr(stage, "load_recipe", tiny_recipe)
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)  # in-process restart
    rids = (RAND, "p2-forda-b1-rand-s1")
    root = _grid_root(tmp_path, *rids)
    data_root, runs = _forda(tmp_path), tmp_path / "runs"
    configs = {rid: read_run_config(root / "configs" / "runs" / f"{rid}.yaml") for rid in rids}
    want = {}
    for rid, cfg in configs.items():
        want[rid] = write_weights(tmp_path / f"{rid}.pt", {"encoder": _rand_state(cfg, data_root)})
    twin = runs / P_SEED0  # P's step-0 encoder for seed 0 is Arm R's (A T17)
    twin.mkdir(parents=True)
    write_weights(twin / "init.pt", {"encoder": _rand_state(configs[RAND], data_root)})
    for rid in rids:
        rc = run.main(_grid_argv(rid, runs, root, data_root), preflight_fn=_passes,
                      train_fn=_must_not_run)  # fmt: skip
        run_dir = runs / rid
        st = read_status(run_dir)
        assert rc == 0, st
        assert (st["state"], st["exit_code"], st["cuda_gpu_s"]) == ("done", 0, 0.0)
        assert sha256_file(run_dir / "primary.pt") == want[rid]
        summary = json.loads((run_dir / "train_summary.json").read_text())
        assert set(summary) == PHASE2_SUMMARY | TASK12_FIELDS
        assert {k: summary[k] for k in ("stopped_by", "epochs_trained", "steps", "gpu_s")} == {
            "stopped_by": None, "epochs_trained": 0, "steps": 0, "gpu_s": 0.0
        }  # fmt: skip
        assert all(summary[k] is None for k in TASK12_FIELDS)
        assert (summary["primary_path"], summary["kind"], summary["thermal"]) == (
            "primary.pt", "rand", None
        )  # fmt: skip
        assert (summary["spe"], summary["resumed"]) == (GRID_SIZES["train"] // 256, False)
        assert read_cache_meta(run_dir, "primary")["weights_sha256"] == want[rid]
        record = json.loads((run_dir / "eval" / "gpu_stage.json").read_text())
        assert set(record["checkpoints"]) == {"primary"} and record["wall_s"] > 0
    [note] = _notes(runs / RAND)
    assert note["equal"] is True and note["jepa_run"] == P_SEED0
    assert _notes(runs / rids[1]) == []

    kept = {p: p.read_bytes() for p in (runs / RAND / "train_summary.json",
                                        runs / RAND / "primary.pt")}  # fmt: skip
    assert run.main(_grid_argv(RAND, runs, root, data_root), preflight_fn=_passes,
                    train_fn=_must_not_run) == 0  # fmt: skip
    assert {p: p.read_bytes() for p in kept} == kept
    assert len(_notes(runs / RAND)) == 1  # not rebuilt
    assert read_status(runs / RAND)["state"] == "done"


def test_child_gpu_stage_honours_a_dropped_attentive_probe(
    tmp_path, child_env, monkeypatch, process_flags, tf32_off
):
    """RD-C6 on the real child path, ``run.main`` -> ``finish`` -> ``eval.stage.gpu_stage``: a P
    seed-0 final that ladder item 2 re-emitted (``eval.attentive: false``, amendment 2) is typed
    with its bit from ``config.yaml`` through the derived merge, and the real GPU stage (on the
    CPU; the recipe narrowed) extracts both checkpoints and the audit but fits no attentive probe
    and extracts no tokens: its record's ``attentive`` is None."""
    monkeypatch.setattr(stage, "load_recipe", tiny_recipe)

    def no_attentive(*a, **kw):
        raise AssertionError("ladder item 2 dropped the attentive probe")

    monkeypatch.setattr(stage, "_fit_attentive", no_attentive)
    monkeypatch.setattr(stage, "encode_tokens", no_attentive)
    root = make_root(tmp_path / "root")
    grid_config(root, P_SEED0, amendment=2, attentive=False)
    _derived_file(root, P_SEED0, {"lr": 1e-3})
    data_root, runs = _forda(tmp_path), tmp_path / "runs"
    spec = tokenizer_spec("forda", "forda", data_root)
    seen = {}

    def train(cfg, run_dir, **kw):
        seen["cfg"] = cfg
        for name, seed in (("primary.pt", 1), ("hfix.pt", 2)):
            torch.manual_seed(seed)
            enc = build_encoder(tiny_recipe("b1"), spec)
            write_weights(run_dir / name, {"encoder": enc.state_dict()})
        kw["beat"]({"epoch": 1, "step": 3, "cuda_gpu_s": 1.5})
        out = _p_final_outcome(run_dir, stopped_by="epoch_cap", hfix_path=run_dir / "hfix.pt")
        return Trained(outcome=out, spe=3)

    rc = run.main(_grid_argv(P_SEED0, runs, root, data_root), preflight_fn=_passes, train_fn=train)
    run_dir = runs / P_SEED0
    st = read_status(run_dir)
    assert rc == 0 and st["state"] == "done", st
    cfg = seen["cfg"]
    assert (cfg.attentive, cfg.run.amendment, cfg.lr) == (False, 2, 1e-3)
    record = json.loads((run_dir / "eval" / "gpu_stage.json").read_text())
    assert record["attentive"] is None and set(record["checkpoints"]) == {"primary", "hfix"}
    assert all(record["checkpoints"][c]["extracted"] for c in ("primary", "hfix"))
    assert record["checkpoints"]["primary"]["audit_written"] is True


def test_gpu_stage_exits(tmp_path, child_env, monkeypatch):
    """The stage's failures after the summary: an OOM is 5 (an ``oom`` event, the queue resumes
    it), a data integrity failure and an evaluation refusal (G-A5's ``DeterminismFailure``) are
    3, refusals that block. ``cuda_gpu_s`` is still the trainer's, never the last beat's."""
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)
    root = _grid_root(tmp_path, P_FINAL, derived={P_FINAL: {"lr": 1e-3}})
    cases = (
        (torch.OutOfMemoryError("CUDA out of memory"), EXIT_OOM, "oom: CUDA out of memory"),
        (IntegrityError("test.npz sha256 differs"), EXIT_PREFLIGHT, "data_integrity: test.npz"),
        (stage.DeterminismFailure("train.npy differs"), EXIT_PREFLIGHT, "eval_refused:"),
        (stage.StageRefused("no summary"), EXIT_PREFLIGHT, "eval_refused:"),
    )
    for i, (exc, code, cause) in enumerate(cases):
        runs = tmp_path / f"runs{i}"

        def failing(run_dir, cfg, *, device, beat, data_root, exc=exc):
            raise exc

        monkeypatch.setattr(stage, "gpu_stage", failing)
        rc = run.main(_grid_argv(P_FINAL, runs, root), preflight_fn=_passes,
                      train_fn=_trainer(result=_p_final_outcome(runs / P_FINAL)))  # fmt: skip
        st = read_status(runs / P_FINAL)
        assert rc == code == st["exit_code"] and st["exit_cause"].startswith(cause), st
        assert (st["state"], st["cuda_gpu_s"]) == ("evaluating", 42.0)
        assert (runs / P_FINAL / "train_summary.json").is_file()
        kinds = [e["kind"] for e in JsonlLog(runs / P_FINAL / "events.jsonl").rows()]
        assert ("oom" in kinds) == (code == EXIT_OOM)


def _pf07b(lines) -> list[str]:
    return [ln for ln in lines if ln.startswith("PREFLIGHT-FAIL PF07b ")]


def test_smoke_start_is_exempt_from_pf07b(tmp_path, child_env, capsys):
    """R-T21b: a phase smoke reads the frozen layer only, so the real preflight's PF07b is
    vacuous for a ``--smoke-steps`` start: an S sweep point, whose derived file (its cap) cannot
    exist before the P finals, gets no PF07b line through ``main``'s ``--preflight-only`` branch
    or through the child, and gets one without the flag.

    The real ``preflight`` runs every check (nvidia-smi and the verify runner faked) on a scratch
    root that has the config and no derived file, never on the repository, whose
    ``configs/derived`` the study fills as it runs (the P2 results commit holds this run's file).
    ``main`` hands the preflight the code tree (``--root`` moves only the child's own reads), so
    ``real`` points the context at the scratch root. That root is no git checkout and has no
    config manifest, so other checks refuse both starts (PF07 among them): the exit code is 3
    either way, and only PF07b's lines tell the two apart. Called on its own on that root, PF07b
    reports the missing derived file, and nothing under ``smoke``."""
    fakes = _test_module("_run_pf_fakes", "tests/runner/test_runner_preflight.py")
    root = _grid_root(tmp_path, S_SWEEP)  # its config, no derived file

    def real(ctx):
        fake = {"nvidia_smi": fakes.FakeSmi(), "verify_runner": fakes.FakeVerify(0)}
        return pf.preflight(dataclasses.replace(ctx, repo_root=root, **fake))

    for i, (flag, want) in enumerate(((["--smoke-steps", "5"], 0), ([], 1))):
        runs = tmp_path / "runs" / "smoke" / f"p2-{i}"
        argv = [S_SWEEP, "--runs-root", str(runs), "--device", "cpu", "--root", str(root), *flag]
        assert run.main([*argv, "--preflight-only"], preflight_fn=real) == EXIT_PREFLIGHT
        out = capsys.readouterr().out.splitlines()
        assert any(ln.startswith("PREFLIGHT-FAIL PF07 ") for ln in out), out  # the scratch root
        assert len(_pf07b(out)) == want, out
        assert run.main(argv, preflight_fn=real, train_fn=_must_not_run) == EXIT_PREFLIGHT
        assert len(_pf07b(capsys.readouterr().out.splitlines())) == want
        st = read_status(runs / S_SWEEP)
        assert st["exit_code"] == EXIT_PREFLIGHT
        assert len(_pf07b(st["exit_cause"].split(" | "))) == want, st["exit_cause"]
    ctx = pf.PreflightContext(repo_root=root, run_id=S_SWEEP, expected_commit=None,
                              config_manifest=Path("configs/runs/MANIFEST-p2.sha256"))  # fmt: skip
    (detail,) = pf.CHECKS["PF07b"](ctx)
    assert "missing" in detail and "compute_cap_gpu_s" in detail, detail
    assert pf.CHECKS["PF07b"](dataclasses.replace(ctx, smoke=True)) == []
    assert run.preflight_context(S_SWEEP, REPO, {q.QUEUE_COMMIT_ENV: COMMIT}).smoke is False


def test_root_is_refused_with_cuda(tmp_path, child_env, capsys):
    """Minor 4 (R21, R22): ``--root`` is the CPU rehearsal's; with ``--device cuda`` it is a usage
    error from the command line (exit 2), with or without ``--preflight-only``, before anything
    is written or checked."""
    root = _grid_root(tmp_path, P_FINAL, derived={P_FINAL: {"lr": 1e-3}})
    runs = tmp_path / "runs"
    for extra in ([], ["--preflight-only"]):
        argv = [P_FINAL, "--runs-root", str(runs), "--device", "cuda", "--root", str(root), *extra]
        with pytest.raises(SystemExit) as e:
            run.main(argv, preflight_fn=_must_not_run, train_fn=_must_not_run)
        assert e.value.code == EXIT_USAGE
        assert "--root" in capsys.readouterr().err
    assert not runs.exists()


def _hot_gpu_log(run_dir: Path) -> None:
    """61 x 10 s = 610 s of busy, hardware-throttled ``gpu_log.csv`` samples (> 10 min)."""
    from jepa_mu.monitor.gpu_log import GPU_COLUMNS

    log = CsvLog(run_dir / "gpu_log.csv", GPU_COLUMNS)
    for i in range(62):
        row = dict.fromkeys(GPU_COLUMNS, "")
        row.update(timestamp_utc=f"2026-11-19T00:{i // 6:02d}:{i % 6 * 10:02d}Z",
                   utilization_gpu=99, clocks_sm_mhz=1200, sw_thermal_slowdown=0,
                   hw_thermal_slowdown=1, ac_online=1)  # fmt: skip
        log.append(row)


def test_cooldown_reads_the_gpu_log_after_the_stage(tmp_path, monkeypatch):
    """Minor 6: a cool training window, then a GPU stage that runs hot (the sidecar's log gains
    610 s of hardware slowdown while it runs): the cooldown is requested, because it reads the
    log after the stage; the summary keeps the training window's thermal block (no samples).
    Arm R too, whose summary has no thermal block at all (R-T17b). No CUDA is touched."""

    def hot_stage(run_dir, cfg, *, device, beat, data_root):
        _hot_gpu_log(run_dir)
        return {}

    monkeypatch.setattr(stage, "gpu_stage", hot_stage)
    root = _grid_root(tmp_path, P_FINAL, RAND, derived={P_FINAL: {"lr": 1e-3}})
    for rid in (P_FINAL, RAND):
        run_dir = tmp_path / "runs" / rid
        run_dir.mkdir(parents=True)
        write_status(run_dir, run_id=rid, state="running")
        meta = {"run_id": rid, "starts": [{"device": "cuda", "preflight": "passed"}]}
        (run_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        derived = root / "configs" / "derived" / f"{rid}.json"
        cfg = read_run_config(root / "configs" / "runs" / f"{rid}.yaml", root=root / "configs",
                              derived=derived if derived.exists() else None)  # fmt: skip
        child = run._Child(Namespace(run_id=rid), run_dir, preflight_fn=_passes,
                           train_fn=_must_not_run)  # fmt: skip
        child.beats, child.data_root = run._Beats(lambda f: None), tmp_path / "data"
        out = _p_final_outcome(run_dir) if rid == P_FINAL else _outcome(run_dir, stopped_by=None)
        code, _, fields = child.finish(cfg, torch.device("cuda"), Trained(out, 1))
        assert (code, fields["state"], fields.get("cooldown_requested")) == (0, "done", True), rid
        thermal = json.loads((run_dir / "train_summary.json").read_text())["thermal"]
        if rid == RAND:
            assert thermal is None
        else:
            assert (thermal["n_samples"], thermal["cooldown_requested"]) == (0, False)
        events = [e["kind"] for e in JsonlLog(run_dir / "events.jsonl").rows()]
        assert "cooldown_requested" in events
    assert not torch.cuda.is_initialized()


def test_rand_note_once_across_a_crash(tmp_path, child_env, monkeypatch, process_flags, tf32_off):
    """Minor 8: Arm R's child crashes after ``primary.pt`` is written and before its summary; the
    restart keeps the weights (no rebuild) and so emits no second ``rand_init_equal`` note."""
    monkeypatch.setattr(stage, "load_recipe", tiny_recipe)
    monkeypatch.setattr(run, "acquire_run_lock", lambda run_dir, **kw: -1)  # in-process restart
    root = _grid_root(tmp_path, RAND)
    data_root, runs = _forda(tmp_path), tmp_path / "runs"
    cfg = read_run_config(root / "configs" / "runs" / f"{RAND}.yaml")
    (runs / P_SEED0).mkdir(parents=True)
    write_weights(runs / P_SEED0 / "init.pt", {"encoder": _rand_state(cfg, data_root)})
    build = stage.build_rand_primary

    def crash_after_the_weights(*a, **kw):
        build(*a, **kw)
        raise RuntimeError("crash after the weights")

    monkeypatch.setattr(stage, "build_rand_primary", crash_after_the_weights)
    with pytest.raises(RuntimeError, match="crash after the weights"):
        run.main(_grid_argv(RAND, runs, root, data_root), preflight_fn=_passes,
                 train_fn=_must_not_run)  # fmt: skip
    run_dir = runs / RAND
    assert read_status(run_dir)["exit_code"] == 1 and not (run_dir / "train_summary.json").exists()
    sha = sha256_file(run_dir / "primary.pt")
    assert len(_notes(run_dir)) == 1
    monkeypatch.setattr(stage, "build_rand_primary", _must_not_run)  # the restart builds nothing
    assert run.main(_grid_argv(RAND, runs, root, data_root), preflight_fn=_passes,
                    train_fn=_must_not_run) == 0  # fmt: skip
    assert sha256_file(run_dir / "primary.pt") == sha and len(_notes(run_dir)) == 1
    assert read_status(run_dir)["state"] == "done"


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


# The crash points of the GPU stage, injected into a real child: this script patches the stage
# for one mode, then runs ``python -m jepa_mu.runner.run`` itself (``runpy``), with the run's
# own argv. ``die`` writes the marker, then SIGKILLs the process: the test waits on its exit.
CRASH_AT = """
import hashlib, json, os, runpy, signal, sys
from pathlib import Path

mode, marker = sys.argv[1], Path(sys.argv[2])
sys.argv = ["jepa_mu.runner.run", *sys.argv[3:]]

from jepa_mu.eval import cache, stage


def die(why):
    marker.write_text(why, encoding="utf-8")
    os.kill(os.getpid(), signal.SIGKILL)


def kill_in_cache_write(checkpoint, name=None):
    write = cache.atomic_write_bytes

    def atomic_write_bytes(path, data):
        p = Path(path)
        if p.parent.name.startswith(f".{checkpoint}.tmp-") and name in (None, p.name):
            die(f"{checkpoint} {p.name}")
        return write(path, data)

    cache.atomic_write_bytes = atomic_write_bytes


def on_attentive(hook):
    protocol = stage.run_protocol

    def run_protocol(*args, **kw):
        if kw.get("make_head") is stage.attentive_head:
            hook(kw)
        return protocol(*args, **kw)

    stage.run_protocol = run_protocol


if mode == "a":  # the primary cache's arrays are written, its meta.json is not
    kill_in_cache_write("primary", "meta.json")
elif mode == "b":  # the third epoch of the first attentive fit
    def third_epoch(kw):
        beat, n = kw["on_epoch"], [0]

        def on_epoch():
            beat()
            n[0] += 1
            if n[0] == 3:
                die("attentive epoch 3")

        kw["on_epoch"] = on_epoch

    on_attentive(third_epoch)
elif mode == "c":  # log G-A5's compare, then die in the hfix cache write (after primary's flush)
    check, log = stage._check_reproduced, marker.with_name("ga5.jsonl")

    def _check_reproduced(reference, arrays, where):
        got = {k: hashlib.sha256(stage._npy_bytes(a)).hexdigest() for k, a in arrays.items()}
        check(reference, arrays, where)  # DeterminismFailure on a difference
        ref = None if reference is None else reference["array_sha256"]
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"where": where, "reference": ref, "got": got}) + "\\n")

    stage._check_reproduced = _check_reproduced
    kill_in_cache_write("hfix")
elif mode == "d":  # to the end; an attentive refit would be a failed reuse
    on_attentive(lambda kw: die("attentive refit"))
runpy.run_module("jepa_mu.runner.run", run_name="__main__")
"""
CRASH_CAP = 4  # the scratch pendigits epoch cap (R22's scratch datasets layer): 4 training steps
CRASH_TIMEOUT_S = 900  # the whole test, as the resume tests' guard


def _cpu_env() -> dict[str, str]:
    return {
        "HOME": os.environ.get("HOME", str(Path.home())),
        "PATH": os.environ.get("PATH", os.defpath),
        "TZ": "UTC",
        "CUDA_VISIBLE_DEVICES": "",
        TEST_SKIP_ENV: TEST_SKIP_VALUE,
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
    }


@pytest.mark.slow
def test_gpu_stage_crash_resume_bitwise(tmp_path):
    """Review Focus 1 (X1, G-A5, R5): a P seed-0 final (hfix, attentive) on fake pendigits,
    through the real child on the CPU past the preflight by the test-only skip, its GPU stage
    SIGKILLed three times and restarted each time:

    (a) after the primary cache's arrays and before its ``meta.json``;
    (b) during the attentive fits: its extraction reproduces (a)'s arrays bit for bit with no
        reference to compare against;
    (c) in the hfix extraction, after the primary's ``gpu_stage.json`` flush: it re-extracts the
        tokens for the attentive probe, and G-A5 compares the pooled bytes with ``meta.json``'s
        explicitly (logged by the crash script, after ``_check_reproduced`` passed; the hfix
        extraction that follows has no reference yet);
    (d) to the end: the primary is skipped (no extraction, no audit, no attentive refit: the
        script would kill a refit), the attentive record is (c)'s, ``wall_s`` accumulates.

    Every restart replays the same stop and keeps the summary's bytes, ``primary.pt`` and
    ``hfix.pt``; the three killed attempts never reached ``done``, the last one did."""
    from jepa_mu.eval.cache import SPLITS

    t0 = time.monotonic()
    rid = "p2-pendigits-b1-jepa-s0"
    root = make_root(tmp_path / "root")
    layer = root / "configs" / "datasets" / "pendigits.yaml"
    text = layer.read_text(encoding="utf-8")
    assert "epoch_cap: 300\n" in text
    layer.write_text(text.replace("epoch_cap: 300\n", f"epoch_cap: {CRASH_CAP}\n"),
                     encoding="utf-8")  # fmt: skip
    grid_config(root, rid)
    _derived_file(root, rid, {"lr": 1e-3})
    data_root, runs = tmp_path / "data", tmp_path / "runs"
    _fake_processed(data_root, "pendigits", (2, 8), 10, GRID_SIZES)
    run_dir = runs / rid
    features, stage_json = run_dir / "features", run_dir / "eval" / "gpu_stage.json"
    args = [rid, "--device", "cpu", "--data-root", str(data_root), "--runs-root", str(runs),
            "--root", str(root)]  # fmt: skip

    def child(mode: str) -> subprocess.CompletedProcess:
        left = CRASH_TIMEOUT_S - (time.monotonic() - t0)
        assert left > 0, "crash-resume test timed out"
        cmd = [sys.executable, "-I", "-c", CRASH_AT, mode, str(tmp_path / f"killed-{mode}"), *args]
        return subprocess.run(cmd, cwd=REPO, env=_cpu_env(), capture_output=True, text=True,
                              timeout=left, check=False)  # fmt: skip

    def killed(mode: str, why: str) -> None:
        r = child(mode)
        assert r.returncode == -signal.SIGKILL, r.stdout + r.stderr
        marker = tmp_path / f"killed-{mode}"
        assert marker.is_file() and marker.read_text().startswith(why), "killed elsewhere"
        st = read_status(run_dir)
        assert st["state"] == "evaluating" and st.get("exit_code") is None  # no done, no record

    def kept() -> None:  # what no restart may touch
        assert (run_dir / "train_summary.json").read_bytes() == summary_bytes
        assert sha256_file(run_dir / "primary.pt") == primary_sha
        assert sha256_file(run_dir / "hfix.pt") == hfix_sha

    killed("a", "primary meta.json")
    summary_bytes = (run_dir / "train_summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    primary_sha, hfix_sha = sha256_file(run_dir / "primary.pt"), sha256_file(run_dir / "hfix.pt")
    assert summary["hfix_path"] == "hfix.pt"
    [torn] = features.glob(".primary.tmp-*")
    arrays = {p.stem: sha256_file(p) for p in torn.glob("*.npy")}
    assert set(arrays) == {f"{s}{y}" for s in SPLITS for y in ("", "_y")}
    assert not (features / "primary" / "meta.json").exists()

    killed("b", "attentive epoch 3")
    kept()
    assert not list(features.glob(".primary.tmp-*"))  # the torn directory was swept
    meta_bytes = (features / "primary" / "meta.json").read_bytes()
    assert json.loads(meta_bytes)["array_sha256"] == arrays  # afresh (no reference): (a)'s bytes
    assert (features / "primary" / "audit.npz").is_file()

    killed("c", "hfix")
    kept()
    lines = [json.loads(ln) for ln in (tmp_path / "ga5.jsonl").read_text().splitlines()]
    ga5 = {ln["where"]: ln for ln in lines}
    assert [ln["where"] for ln in lines] == [f"{rid} primary", f"{rid} hfix"]
    # the primary's token re-extraction for the attentive probe, against meta.json: equal
    assert ga5[f"{rid} primary"]["reference"] == ga5[f"{rid} primary"]["got"] == arrays
    assert ga5[f"{rid} hfix"]["reference"] is None  # hfix's first extraction: nothing to compare
    assert (features / "primary" / "meta.json").read_bytes() == meta_bytes  # complete: kept
    flushed = json.loads(stage_json.read_text())  # the primary's flush, before the hfix work
    assert set(flushed["checkpoints"]) == {"primary"} and flushed["attentive"] is not None
    assert flushed["checkpoints"]["primary"]["extracted"] is False
    assert not (features / "hfix" / "meta.json").exists()

    primary_files = {p.name: p.stat().st_mtime_ns for p in (features / "primary").iterdir()}
    r = child("d")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (tmp_path / "killed-d").exists()  # no attentive refit
    st = read_status(run_dir)
    assert (st["state"], st["exit_code"], st["exit_cause"]) == (
        "done", 0, f"finished: stopped_by={summary['stopped_by']}"
    )  # fmt: skip
    assert st["cuda_gpu_s"] == 0.0  # a replay trained nothing; the stage is not on this clock
    kept()
    assert {p.name: p.stat().st_mtime_ns for p in (features / "primary").iterdir()} == (
        primary_files
    )  # the cache skip: not one primary file rewritten
    for name, sha in arrays.items():
        got = hashlib.sha256((features / "primary" / f"{name}.npy").read_bytes()).hexdigest()
        assert got == sha, name
    record = json.loads(stage_json.read_text())
    assert record["checkpoints"]["primary"] == {**flushed["checkpoints"]["primary"]}
    assert record["checkpoints"]["primary"]["audit_written"] is False
    assert record["attentive"] == flushed["attentive"]  # reused, not refit
    assert record["checkpoints"]["hfix"]["extracted"] is True
    assert (features / "hfix" / "meta.json").is_file()
    assert record["wall_s"] > flushed["wall_s"] > 0  # accumulated across the attempts
    starts = json.loads((run_dir / "meta.json").read_text())["starts"]
    assert [s["fresh"] for s in starts] == [True, False, False, False]
    stops = [(e["stopped_by"], e["epoch"], e["step"], e["replayed"])
             for e in JsonlLog(run_dir / "events.jsonl").rows() if e["kind"] == "stop"]  # fmt: skip
    stop = (summary["stopped_by"], summary["epochs_trained"], summary["steps"])
    assert stops == [(*stop, False), *[(*stop, True)] * 3]  # the same stop, replayed
