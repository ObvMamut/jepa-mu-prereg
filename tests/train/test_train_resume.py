"""Resume equivalence across processes (plan Task 9, Review Focus 1; digest 02 D13, D21, D25).

A run is SIGKILLed right after its epoch-2 checkpoint lands, then resumed in a *new* ``python -I``
process. It must end bitwise identical to an uninterrupted run of the same config: every weight
tensor (``init.pt``, ``primary.pt``, ``ckpt/best.pt``, and the weights, best weights and AdamW
state inside ``ckpt/last.pt``), the non-timing ``train_log.csv`` columns, and the mediator
numerics. Two processes, not one, because ``python -I`` gives each a fresh str-hash seed: any
dependence on set or dict-of-str iteration order would show up here and nowhere else.

The runs use the real frozen b1 and b2 recipes on a fake forda split (n_train 1,024 -> spe 4,
4 epochs, ``force_epochs (2,)``). b1 runs with no loader workers, b2 with 2 persistent workers,
so the epoch-boundary capture of the data-order generator is exercised on the path where
``iter(loader)`` prefetches the next permutation. On the CPU the four first-wave children run at
once; each gets the same fixed thread count, so CPU kernels reduce in the same order in every
process. On CUDA the processes run strictly one after another, per case the reference run to
completion, then the run that is killed, then its resume: one CUDA trainer at a time, because four
contexts and their models at once would contend for the 4 GB GPU, and a real run never shares the
GPU either (its preflight, PF10, refuses a busy one; these ``train.jepa`` children have none).

One test, two devices (digest 06 D13: "CPU variant in make check + GPU variant in the P1 smoke;
both exclude timing columns"). The ``cpu`` variant runs in ``make check``. The ``cuda`` variant is
the same code with ``--device cuda`` and the GPU left visible to the children. It carries the
``gpu`` marker, so the default ``-m 'not network and not gpu'`` deselects it, and it skips unless
``JEPA_MU_ALLOW_CUDA_TESTS=1`` and CUDA is available. Only ``tools/smoke.py --device cuda`` runs
it, as ``pytest -m gpu`` (``runner.smoke``), after the user's checkpoint. The availability check
reads the environment first, so a default run never queries CUDA.

The seed-0 continuation (plan Review Focus 2, digest C G-6) has its own two-process test on the
tiny Arm P of ``test_train_jepa`` (spe 4, cap 50, the digest's scripted validation, a meter faked
at 30 GPU-s per epoch so the summary is exact). One run is SIGKILLed as it writes the forced
``["plateau"]`` checkpoint, after row 13 is on disk: the resume replays from epoch 10 and must
re-decide at 13. Another is SIGKILLed during epoch 30, after the decision: the resume from epoch 25
must keep it (stopper frozen, the ``final`` record kept). Both must end bitwise as an uninterrupted
run, ``hfix.pt`` included.
"""

import ast
import contextlib
import dataclasses
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from test_train_data import _fake

from jepa_mu.runner.resolve import dump_yaml, read_run_config, to_dict
from jepa_mu.train.loop import TIMING_COLUMNS, TRAIN_LOG_COLUMNS
from jepa_mu.utils.log import CsvLog, JsonlLog

REPO = Path(__file__).resolve().parents[2]
SIZES = {"train": 1024, "val": 64, "test": 20}
EPOCHS = 4
CASES = (("p1-forda-b1-jepa-s0", 0), ("p1-forda-b2-jepa-s0-shape", 2))  # (config, workers)
THREADS = "4"
TIMEOUT_S = 900
ALLOW_CUDA_ENV = "JEPA_MU_ALLOW_CUDA_TESTS"  # tests/conftest.py
# The checkpoint counters that measure the machine, not the run: TIMING_COLUMNS' twin. The run-wide
# peak VRAM depends on each process's allocator history (a resumed process also loads a
# checkpoint), so on CUDA it differs from an uninterrupted run's by design. It is 0 on the CPU.
MACHINE_COUNTERS = ("peak_vram_bytes",)
CUDA_OK = os.environ.get(ALLOW_CUDA_ENV) == "1" and torch.cuda.is_available()
DEVICES = (
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.gpu,
            pytest.mark.skipif(not CUDA_OK, reason=f"needs {ALLOW_CUDA_ENV}=1 and a CUDA device"),
        ],
    ),
)


def _config(tmp: Path, run_id: str, workers: int) -> Path:
    d = to_dict(read_run_config(REPO / "configs" / "runs" / f"{run_id}.yaml"))
    d["horizon"].update(max_epochs=EPOCHS, max_steps=None, schedule_epochs=30, plateau_stop=False)
    d["checkpoint"].update(min_interval_s=1.0e9, force_epochs=[2])
    d["data"].update(num_workers=workers, persistent_workers=workers > 0, pin_memory=False)
    path = tmp / f"{run_id}.yaml"
    path.write_text(dump_yaml(d), encoding="utf-8")
    return path


def _launch(
    config: Path, run_dir: Path, data_root: Path, log: Path, device: str
) -> subprocess.Popen:
    env = {
        **os.environ,
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": THREADS,
        "MKL_NUM_THREADS": THREADS,
    }
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""  # hide the GPU before the child imports torch
    # train.jepa's debugging CLI has no --i-confirm-gpu (R1 gates runner.run and the tools).
    cmd = [
        sys.executable, "-I", "-m", "jepa_mu.train.jepa", "--config", str(config),
        "--run-dir", str(run_dir), "--data-root", str(data_root), "--device", device,
    ]  # fmt: skip
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT)


def _checkpoint_seen(run_dir: Path, epoch: int) -> bool:
    path = run_dir / "events.jsonl"
    if not path.exists():
        return False
    return any(r["kind"] == "checkpoint" and r["epoch"] == epoch for r in JsonlLog(path).rows())


def _weights(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _assert_machine_counters(a: dict, b: dict, device: str, where: str) -> None:
    """Both checkpoints carry every machine counter as an int: 0 on the CPU, positive on CUDA."""
    for k in MACHINE_COUNTERS:
        va, vb = a[k], b[k]
        assert type(va) is int and type(vb) is int, (where, k, va, vb)
        if device == "cpu":
            assert va == vb == 0, (where, k, va, vb)
        else:
            assert va > 0 and vb > 0, (where, k, va, vb)


@contextlib.contextmanager
def kept_on_failure(*run_dirs: Path):
    """Review M6 (j): a failed bitwise comparison names the run directories, so the next CPU
    last-bit divergence can be inspected. pytest leaves a failed test's ``tmp_path`` in place
    (its default retention keeps the last 3 sessions' basetemps): copy them out before 3 more
    pytest sessions rotate them. The assertion itself is re-raised unchanged."""
    try:
        yield
    except AssertionError:
        dirs = " ".join(str(d) for d in run_dirs)
        print(f"\nrun directories kept for inspection (copy before pytest rotates them): {dirs}")
        raise


def _assert_tree_equal(a, b, where: str) -> None:
    """Bitwise equality of nested dicts/lists of tensors and plain values."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor) and a.dtype == b.dtype, where
        assert torch.equal(a, b), where
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype, where
        assert np.array_equal(a, b), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            _assert_tree_equal(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list | tuple):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _assert_tree_equal(x, y, f"{where}[{i}]")
    else:
        assert a == b, where


def _concurrent(runs: dict, data_root: Path, tmp: Path, device: str, t0: float) -> None:
    """The CPU schedule: every reference run and every run to be killed at once; each killed run
    is SIGKILLed once its epoch-2 checkpoint is logged, and its resume starts when it is gone."""
    for run_id, r in runs.items():
        r["p_ref"] = _launch(r["cfg"], r["ref"], data_root, tmp / f"{run_id}.ref.log", device)
        r["p_kill"] = _launch(r["cfg"], r["res"], data_root, tmp / f"{run_id}.kill.log", device)
    while True:
        for r in runs.values():
            if r["p_resume"] is None and r["p_kill"].poll() is None:
                if _checkpoint_seen(r["res"], 2):
                    r["p_kill"].send_signal(signal.SIGKILL)
                    r["p_kill"].wait()
            elif r["p_resume"] is None:
                r["p_resume"] = _launch(
                    r["cfg"], r["res"], data_root, tmp / f"{r['res'].name}.log", device
                )
        procs = [p for r in runs.values() for p in (r["p_ref"], r["p_kill"], r["p_resume"])]
        if all(p is not None and p.poll() is not None for p in procs):
            break
        assert time.monotonic() - t0 < TIMEOUT_S, "resume test timed out"
        time.sleep(0.02)


def _sequential(runs: dict, data_root: Path, tmp: Path, device: str, t0: float) -> None:
    """The CUDA schedule (module docstring): one trainer process at a time. Per case: the
    reference run to completion; the run to be killed, SIGKILLed once its epoch-2 checkpoint is
    logged (or left to exit first, which the kill assertion then reports) and reaped; then its
    resume, to completion."""

    def poll_until(done) -> None:
        while not done():
            assert time.monotonic() - t0 < TIMEOUT_S, "resume test timed out"
            time.sleep(0.02)

    for run_id, r in runs.items():
        r["p_ref"] = _launch(r["cfg"], r["ref"], data_root, tmp / f"{run_id}.ref.log", device)
        poll_until(lambda r=r: r["p_ref"].poll() is not None)
        r["p_kill"] = _launch(r["cfg"], r["res"], data_root, tmp / f"{run_id}.kill.log", device)
        poll_until(lambda r=r: r["p_kill"].poll() is not None or _checkpoint_seen(r["res"], 2))
        if r["p_kill"].poll() is None:
            r["p_kill"].send_signal(signal.SIGKILL)
        r["p_kill"].wait()
        r["p_resume"] = _launch(r["cfg"], r["res"], data_root, tmp / f"{r['res'].name}.log", device)
        poll_until(lambda r=r: r["p_resume"].poll() is not None)


def test_cuda_schedule_runs_one_trainer_at_a_time(tmp_path, monkeypatch):
    """The cuda variant's schedule, driven with stand-in processes (nothing is launched): per case
    the reference run, the run that is killed, then its resume, and no launch while another
    trainer is still alive."""
    procs, order = [], []

    class Proc:  # alive for three polls, then exit 0; a signal ends it at once
        def __init__(self) -> None:
            self.polls, self.returncode = 0, None

        def poll(self):
            if self.returncode is None:
                self.polls += 1
                self.returncode = 0 if self.polls > 3 else None
            return self.returncode

        def send_signal(self, sig) -> None:
            self.returncode = -sig

        def wait(self):
            while self.poll() is None:
                pass
            return self.returncode

    def launch(config, run_dir, data_root, log, device):
        assert device == "cuda" and all(p.returncode is not None for p in procs), order
        order.append(log.name)
        procs.append(Proc())
        return procs[-1]

    monkeypatch.setitem(globals(), "_launch", launch)
    monkeypatch.setitem(globals(), "_checkpoint_seen", lambda run_dir, epoch: True)
    runs = {run_id: {"cfg": tmp_path / f"{run_id}.yaml", "ref": tmp_path / f"{run_id}.ref",
                     "res": tmp_path / f"{run_id}.res", "p_ref": None, "p_kill": None,
                     "p_resume": None} for run_id, _ in CASES}  # fmt: skip
    _sequential(runs, tmp_path, tmp_path, "cuda", time.monotonic())
    assert order == [f"{run_id}.{k}.log" for run_id, _ in CASES for k in ("ref", "kill", "res")]
    assert [p.returncode for p in procs] == [0, -signal.SIGKILL, 0] * len(CASES)


@pytest.mark.slow
@pytest.mark.parametrize("device", DEVICES)
def test_resume_equivalence_two_processes(tmp_path, device):
    t0 = time.monotonic()
    data_root = tmp_path / "data"
    _fake(data_root, "forda", (1, 500), np.float32, 2, sizes=SIZES)
    runs = {}
    for run_id, workers in CASES:
        cfg = _config(tmp_path, run_id, workers)
        ref, res = tmp_path / f"{run_id}.ref", tmp_path / f"{run_id}.res"
        runs[run_id] = {"cfg": cfg, "ref": ref, "res": res,
                        "p_ref": None, "p_kill": None, "p_resume": None}  # fmt: skip
    drive = _concurrent if device == "cpu" else _sequential
    try:
        drive(runs, data_root, tmp_path, device, t0)
    finally:
        for r in runs.values():
            for key in ("p_ref", "p_kill", "p_resume"):
                if r[key] is not None and r[key].poll() is None:
                    r[key].kill()
                    r[key].wait()

    keep = [c for c in TRAIN_LOG_COLUMNS if c not in TIMING_COLUMNS]
    fields = ("step", "roles", "sv", "sv_c", "rankme", "rankme_c")
    with kept_on_failure(tmp_path):  # review M6: a failure names the run dirs
        for run_id, r in runs.items():
            logs = {p.name: p.read_text(errors="replace")[-3000:] for p in tmp_path.glob("*.log")}
            assert r["p_ref"].returncode == 0, logs
            assert r["p_kill"].returncode == -signal.SIGKILL, (run_id, "the kill came too late")
            assert r["p_resume"].returncode == 0, logs
            ref, res = r["ref"], r["res"]

            stops = [e for e in JsonlLog(res / "events.jsonl").rows() if e["kind"] == "stop"]
            resumes = [e for e in JsonlLog(res / "events.jsonl").rows() if e["kind"] == "resume"]
            assert len(stops) == 1 and len(resumes) == 1, run_id
            assert (resumes[0]["loaded_from"], resumes[0]["epoch"], resumes[0]["step"]) == (
                "last", 2, 8,
            )  # fmt: skip

            for name in ("init.pt", "primary.pt", "ckpt/best.pt"):
                _assert_tree_equal(_weights(ref / name), _weights(res / name), f"{run_id}:{name}")
            # last.pt is the stopping checkpoint (epoch 4); prev.pt the forced one (epoch 2),
            # which the resumed run's own last.pt rotated over (the killed process wrote it).
            # prev.pt first (review M6): a divergence there was already in the killed process.
            for ckpt in ("prev.pt", "last.pt"):
                a = torch.load(ref / "ckpt" / ckpt, map_location="cpu", weights_only=False)
                b = torch.load(res / "ckpt" / ckpt, map_location="cpu", weights_only=False)
                keys = ("weights", "best_weights", "optimizer", "counters", "stopper", "flags",
                        "rng")  # fmt: skip
                # rng: torch CPU, numpy legacy, python, both generators, the arm's
                for key in keys:
                    # counters: minus the machine counters, as the log drops TIMING_COLUMNS
                    if key == "counters":
                        _assert_machine_counters(a[key], b[key], device, f"{run_id}:{ckpt}")
                        a_key = {k: v for k, v in a[key].items() if k not in MACHINE_COUNTERS}
                        b_key = {k: v for k, v in b[key].items() if k not in MACHINE_COUNTERS}
                        _assert_tree_equal(a_key, b_key, f"{run_id}:{ckpt}[{key}]")
                        continue
                    _assert_tree_equal(a[key], b[key], f"{run_id}:{ckpt}[{key}]")
                assert a["snapshot_cursor"] == b["snapshot_cursor"] and a["sv_c0"] == b["sv_c0"]
                assert a["primary"] == b["primary"]
            assert set(a["rng"]) >= {"torch_cpu", "numpy_legacy", "python", "gens", "arm"}

            rows_ref = CsvLog(ref / "train_log.csv", TRAIN_LOG_COLUMNS).rows()
            rows_res = CsvLog(res / "train_log.csv", TRAIN_LOG_COLUMNS).rows()
            assert [row["epoch"] for row in rows_res] == [str(e) for e in range(1, EPOCHS + 1)]
            assert [[row[c] for c in keep] for row in rows_ref] == [
                [row[c] for c in keep] for row in rows_res
            ], run_id
            gpu = [float(row["gpu_s_cum"]) for row in rows_res]
            assert gpu == sorted(gpu) and resumes[0]["gpu_s"] <= gpu[2], "GPU-s went backwards"
            b = torch.load(res / "ckpt" / "last.pt", map_location="cpu", weights_only=False)
            assert b["gpu_s"] >= gpu[-1]

            med_ref = [[m[f] for f in fields] for m in JsonlLog(ref / "mediators.jsonl").rows()]
            med_res = [[m[f] for f in fields] for m in JsonlLog(res / "mediators.jsonl").rows()]
            assert med_ref == med_res, run_id
            outcome = json.loads(
                (tmp_path / f"{res.name}.log").read_text().strip().splitlines()[-1]
            )
            assert outcome["resumed"] is True and outcome["stopped_by"] == "epoch_cap"
    print(f"\nresume test ({device}) wall time: {time.monotonic() - t0:.1f} s")


# --------------------------------------------------------------------------- the continuation

TESTS = Path(__file__).resolve().parent
HFIX_FORCE = (10, 25)  # forced checkpoints: the resume points before and after e_p = 13
HFIX_GPU_S = 30.0  # the faked meter's GPU-s per epoch (as C §6 item 9)
_CHILD = (
    "import sys; sys.path[:0] = [sys.argv[1]]; import test_train_resume as t; "
    "t.hfix_child(*sys.argv[2:])"
)


class _FixedMeter:
    """A ``GpuSecondsMeter`` stand-in: every epoch costs exactly ``HFIX_GPU_S``."""

    def __init__(self, device):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def epoch_total(self):
        return HFIX_GPU_S


def _sigkill_self() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def hfix_child(run_dir: str, kill: str) -> None:
    """One ``python -I`` child of the continuation test: ``test_train_jepa``'s tiny Arm P on its
    in-memory data, the digest's validation script (C §6 item 7) and ``_FixedMeter``. ``kill``:
    ``plateau`` SIGKILLs the process as it saves the forced ``["plateau"]`` checkpoint (row 13 is
    on disk, the checkpoint is not); ``30`` SIGKILLs it during epoch 30; ``none`` runs to the end
    and prints the outcome's repr, paths as file names."""
    import test_train_jepa as h

    from jepa_mu.train import jepa as tj
    from jepa_mu.train import loop as tl

    tj.load_recipe = h._tiny_recipe
    tl.GpuSecondsMeter = _FixedMeter
    if kill == "plateau":
        save = tl.save_checkpoint

        def save_or_die(run_dir, payload):
            if payload["primary"]["plateau_fired"] and payload["primary"]["stop_epoch"] is None:
                _sigkill_self()
            return save(run_dir, payload)

        tl.save_checkpoint = save_or_die
    cfg, data, run_dir = h.hfix_cfg(force_epochs=HFIX_FORCE), h.tiny_data(), Path(run_dir)
    arm = tj.JepaArm(cfg, data, device=h.CPU, fresh=not tl.has_checkpoint(run_dir))
    h.by_epoch(h.hfix_val)(arm)
    if kill == "30":
        step = arm.train_step

        def step_or_die(values, y, k):
            if k == 29 * h.SPE + 1:
                _sigkill_self()
            return step(values, y, k)

        arm.train_step = step_or_die
    out = tl.run_training(cfg, run_dir, arm, data, device=h.CPU, identity=h.ident(cfg, arm),
                          beat=lambda fields: None)  # fmt: skip
    d = {k: v.name if isinstance(v, Path) else v for k, v in dataclasses.asdict(out).items()}
    print(repr(d), flush=True)


def _hfix_launch(run_dir: Path, kill: str, log: Path) -> subprocess.Popen:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "OMP_NUM_THREADS": THREADS,
        "MKL_NUM_THREADS": THREADS,
    }
    cmd = [sys.executable, "-I", "-c", _CHILD, str(TESTS), str(run_dir), kill]
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT)


@pytest.mark.slow
def test_hfix_resume_equivalence_two_processes(tmp_path):
    """Review Focus 2 (C G-6): the continuation decision survives a kill on either side of it.
    A is SIGKILLed between row 13 and its forced ``["plateau"]`` checkpoint: it resumes from
    epoch 10, drops rows 11-13 and the decision's ``final`` record, and decides again at 13. B
    is SIGKILLed in epoch 30: it resumes from epoch 25 with the decision kept. Each ends
    bitwise equal to an uninterrupted run: primary.pt (e*), hfix.pt (the cap), the checkpoints,
    the train_log (GPU-s included: the meter is faked), the mediator numerics and the summary."""
    t0 = time.monotonic()
    ref, a, b = tmp_path / "ref", tmp_path / "a", tmp_path / "b"
    first = {
        "ref": _hfix_launch(ref, "none", tmp_path / "ref.log"),
        "a": _hfix_launch(a, "plateau", tmp_path / "a.kill.log"),
        "b": _hfix_launch(b, "30", tmp_path / "b.kill.log"),
    }
    resumed: dict[str, subprocess.Popen] = {}
    try:
        while True:
            for name, run_dir in (("a", a), ("b", b)):
                if name not in resumed and first[name].poll() is not None:
                    resumed[name] = _hfix_launch(run_dir, "none", tmp_path / f"{name}.res.log")
            procs = [*first.values(), *resumed.values()]
            if len(resumed) == 2 and all(p.poll() is not None for p in procs):
                break
            assert time.monotonic() - t0 < TIMEOUT_S, "hfix resume test timed out"
            time.sleep(0.05)
    finally:
        for p in (*first.values(), *resumed.values()):
            if p.poll() is None:
                p.kill()
                p.wait()
    logs = {p.name: p.read_text(errors="replace")[-3000:] for p in tmp_path.glob("*.log")}
    assert first["ref"].returncode == 0, logs
    assert first["a"].returncode == first["b"].returncode == -signal.SIGKILL, logs
    assert resumed["a"].returncode == resumed["b"].returncode == 0, logs

    def outcome(log: str) -> dict:
        return ast.literal_eval((tmp_path / log).read_text().strip().splitlines()[-1])

    want = outcome("ref.log")
    assert want["resumed"] is False
    assert (want["stopped_by"], want["primary_stopped_by"], want["plateau_epoch"]) == (
        "epoch_cap", "plateau", 13,
    )  # fmt: skip
    assert (want["primary_gpu_s"], want["gpu_s"], want["hfix_path"]) == (390.0, 1500.0, "hfix.pt")
    # Where each resume started, and what it dropped: A had row 13 and the decision's final
    # record (step 52) on disk but not its checkpoint; B keeps the decision.
    starts = {
        "a": ("last", 10, 40, [11, 12, 13], [52]),
        "b": ("last", 25, 100, [26, 27, 28, 29], []),
    }
    keep = [c for c in TRAIN_LOG_COLUMNS if c not in TIMING_COLUMNS or c.startswith("gpu_s_")]
    fields = ("step", "roles", "sv", "sv_c", "rankme", "rankme_c")
    with kept_on_failure(tmp_path):  # review M6: a failure names the run dirs
        for name, res in (("a", a), ("b", b)):
            evs = JsonlLog(res / "events.jsonl").rows()
            (resume,) = [e for e in evs if e["kind"] == "resume"]
            start = (resume["loaded_from"], resume["epoch"], resume["step"],
                     resume["dropped_train_log_epochs"], resume["dropped_mediator_steps"])  # fmt: skip
            assert start == starts[name], name
            cks = [(e["epoch"], e["reasons"]) for e in evs if e["kind"] == "checkpoint"]
            assert cks == [(10, ["force"]), (13, ["plateau"]), (25, ["force"]), (50, ["stop"])]
            for f in ("init.pt", "primary.pt", "hfix.pt", "ckpt/best.pt"):
                _assert_tree_equal(_weights(ref / f), _weights(res / f), f"{name}:{f}")
            for ckpt in ("prev.pt", "last.pt"):  # the forced one at 25 (first, M6), the stop
                x = torch.load(ref / "ckpt" / ckpt, map_location="cpu", weights_only=False)
                y = torch.load(res / "ckpt" / ckpt, map_location="cpu", weights_only=False)
                for key in ("weights", "best_weights", "optimizer", "counters", "stopper", "flags",
                            "rng"):  # fmt: skip
                    _assert_tree_equal(x[key], y[key], f"{name}:{ckpt}[{key}]")
                assert (x["primary"], x["snapshot_cursor"], x["gpu_s"]) == (
                    y["primary"], y["snapshot_cursor"], y["gpu_s"],
                )  # fmt: skip
            rows_ref = CsvLog(ref / "train_log.csv", TRAIN_LOG_COLUMNS).rows()
            rows_res = CsvLog(res / "train_log.csv", TRAIN_LOG_COLUMNS).rows()
            assert [[r[c] for c in keep] for r in rows_ref] == [
                [r[c] for c in keep] for r in rows_res
            ]
            med_ref = [[m[f] for f in fields] for m in JsonlLog(ref / "mediators.jsonl").rows()]
            med_res = [[m[f] for f in fields] for m in JsonlLog(res / "mediators.jsonl").rows()]
            assert med_ref == med_res, name
            got = outcome(f"{name}.res.log")
            assert got.pop("resumed") is True
            assert repr(got) == repr({k: v for k, v in want.items() if k != "resumed"}), name
    print(f"\nhfix resume test wall time: {time.monotonic() - t0:.1f} s")
