"""The supervising queue and the ``status.json`` contract (plan Task 14a; digest 06 §1.6-§1.7, D07,
D08, D10, D20; rulings R17, R18).

Every child here is a fake: a tiny python script (``FAKE_CHILD``) run with ``sys.executable`` that
writes ``status.json`` through the real ``runner.run`` helpers, then exits with a chosen code,
stops beating, ignores SIGTERM or sleeps, as its per-attempt plan says. Nothing trains, nothing
touches the GPU, and no real queue, inhibitor or preflight is started. Waits that would last
minutes in production (backoff, cooldown, re-preflight) go through an injected ``sleep`` that only
records the delay, and supervision uses short ``hang_s`` / ``poll_s`` values.

Phase 3 (plan Task 22) adds the evaluation actions. The CPU stage is a fake too (``FAKE_STAGE``),
launched in the queue's own process group, never in a session of its own. Like ``eval.stage cpu``
it takes the run lock, and it stages real ``results.csv`` rows (``results_io.stage_rows``, built by
the results_io tests' own row builders). Grid configs live in a scratch ``--root``
(``fixtures.grid_root``). A test that SIGKILLs a queue runs it in a subprocess (``DRIVER``) and
waits on files the fakes write, never on ``pgrep``; every such wait is bounded by ``TIMEOUT_S``.
"""

import dataclasses
import fcntl
import importlib.util
import itertools
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fixtures.grid_g3 import synthetic_g3
from fixtures.grid_root import grid_config, make_root

from jepa_mu.analysis import results_io as rio
from jepa_mu.eval.protocol import CPU_PROBE_THREADS
from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner import budget
from jepa_mu.runner import queue as q
from jepa_mu.runner import throughput as tp
from jepa_mu.runner.grid import grid_runs, queue_rows, write_grid
from jepa_mu.runner.run import (
    BEAT_FIELDS,
    CHILD_STATES,
    EXIT_CKPT,
    EXIT_IDENTITY,
    EXIT_OK,
    EXIT_OOM,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    RUN_LOCK_FILE,
    STATUS_FIELDS,
    RunLocked,
    StatusError,
    acquire_run_lock,
    beat_writer,
    current_boot_id,
    pid_alive,
    pid_starttime,
    read_status,
    run_lock_held,
    run_lock_holder,
    suspend_offset,
    write_status,
)
from jepa_mu.utils.store import LockedCsv

REPO = Path(__file__).resolve().parents[2]
P1A = REPO / "configs" / "queues" / "p1a.csv"
COMMIT = "c" * 40
A, B, C = "p1-forda-b1-jepa-s0", "p1-elecdev-b1-jepa-s0", "p1-adult-b1-jepa-s0"

# One fake child for every test. argv: <run_dir> <plan.json>. The plan is a list of behaviours,
# one per launch (the last one repeats); the launch number is counted in <run_dir>/fake_launches.
FAKE_CHILD = r"""
import time
T0 = time.monotonic()  # CLOCK_MONOTONIC is system-wide: comparable with the queue's own clock
import json, os, signal, subprocess, sys
from pathlib import Path
from jepa_mu.runner.run import acquire_run_lock, beat_writer, child_identity, write_status

run_dir, plan_path = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads(plan_path.read_text())
counter = run_dir / "fake_launches"
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
b = plan[min(n, len(plan) - 1)]
for rel, text in b.get("files", {}).items():  # what a real child leaves: summary, log, cache
    (run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
    (run_dir / rel).write_text(text, encoding="utf-8")
if b.get("lock"):
    LOCK_FD = acquire_run_lock(run_dir)  # as 14b's main() does first; held until exit
if b.get("ignore_term"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(b.get("delay_start", 0))
if not b.get("silent"):
    write_status(run_dir, state="running", **child_identity())
    beat = beat_writer(run_dir, 0.0)
    beat({"epoch": 1, "step": 4, "img_per_s": 123.0, "cuda_gpu_s": b.get("gpu_s", 1.5)})
    if "ckpt_step" in b:
        beat({"ckpt_step": b["ckpt_step"]})
    if b.get("cooldown"):
        beat({"cooldown_requested": True})
    if b.get("stale"):
        write_status(run_dir, mono_s=time.monotonic() - 1000.0)
    if b.get("garble"):
        (run_dir / "status.json").write_text("{garbage", encoding="utf-8")
if b.get("straggler"):
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (run_dir / "grandchild.pid").write_text(str(g.pid))
if b.get("charge"):
    from jepa_mu.runner.budget import charge, next_attempt
    ledger = Path(b["charge"])
    charge(ledger, run_id=run_dir.name, attempt=next_attempt(ledger, run_dir.name),
           category="row3/rebench", wall_s=2.0, cuda_gpu_s=1.0, start_utc="s", end_utc="e",
           outcome="done", code_commit="x", note="charged by the child")
if b.get("hang"):
    g = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    (run_dir / "grandchild.pid").write_text(str(g.pid))
    time.sleep(60)
time.sleep(b.get("sleep", 0))
if b.get("rc", 0) == 0 and not b.get("silent"):
    beat({"state": "evaluating"})
    if "gpu_stage_s" in b:  # the GPU stage runs inside the child, before done (X1, R5)
        time.sleep(b.get("gpu_stage_sleep", b["gpu_stage_s"]))  # a test may stand 1 s in for 30
        (run_dir / "eval").mkdir(exist_ok=True)
        (run_dir / "eval" / "gpu_stage.json").write_text(json.dumps({"wall_s": b["gpu_stage_s"]}))
    beat({"state": "done"})
if "exit_code" in b:  # the child's own record of its exit (14b writes it just before exiting)
    write_status(run_dir, exit_code=b["exit_code"], exit_cause=b.get("exit_cause"))
if b.get("life"):
    (run_dir / "fake_life.json").write_text(json.dumps({"t0": T0, "t1": time.monotonic()}))
sys.exit(b.get("process_rc", b.get("rc", 0)))  # process_rc: how the process really ends
"""

# The CPU stage's stand-in. argv: <run_dir> <plan.json>; one behaviour per launch, counted in
# <run_dir>/fake_stage_launches. Like ``eval.stage cpu`` it holds the run lock for its life. It
# records its pid, group and environment, then stages rows, writes a sweep point record, waits for
# a file that may never come (so a test can SIGKILL the queue mid-stage), and exits. With
# ``ignore_term`` it notes a SIGTERM in ``fake_stage_term`` and runs on, so only a SIGKILL ends it;
# the handler is set before the first jepa_mu import, so a short stage timeout cannot beat it.
FAKE_STAGE = r"""
import json, os, signal, sys, time
from pathlib import Path

run_dir, plan_path = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads(plan_path.read_text())
counter = run_dir / "fake_stage_launches"
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
b = plan[min(n, len(plan) - 1)]
if b.get("ignore_term"):
    signal.signal(signal.SIGTERM, lambda *a: (run_dir / "fake_stage_term").write_text("1"))
from jepa_mu.runner.run import acquire_run_lock

LOCK_FD = acquire_run_lock(run_dir)
names = ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
info = {"pid": os.getpid(), "pgid": os.getpgrp(), "env": {k: os.environ.get(k) for k in names}}
(run_dir / "fake_stage.json.tmp").write_text(json.dumps(info))
os.replace(run_dir / "fake_stage.json.tmp", run_dir / "fake_stage.json")
if "rows" in b:
    from jepa_mu.analysis.results_io import stage_rows
    stage_rows(run_dir, json.loads(Path(b["rows"]).read_text()))
if b.get("point"):
    (run_dir / "eval").mkdir(exist_ok=True)
    (run_dir / "eval" / "sweep_point.json").write_text("{}")
while "wait_for" in b and not Path(b["wait_for"]).exists():
    time.sleep(0.02)
sys.exit(b.get("rc", 0))
"""

# A queue in a process of its own (argv: <config.json>), so a test can SIGKILL it: the fake child
# for every row, and the REAL stage launcher (default_stage_launcher: cpu_stage_env, the queue's
# own process group), only with the fake stage's argv in place of eval.stage's.
DRIVER = r"""
import json, subprocess, sys
from pathlib import Path
from jepa_mu.runner import queue as q

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tmp, runs = Path(cfg["tmp"]), Path(cfg["runs"])


def plan(name):
    path = tmp / name
    if not path.exists():
        path.write_text("[{}]", encoding="utf-8")
    return str(path)


def launch(row):
    argv = [sys.executable, "-I", cfg["child"], str(runs / row.run_id),
            plan(f"plan-{row.run_id}.json")]
    return subprocess.Popen(argv, start_new_session=True)


def stage_command(run_dir, *, results_root=None):
    return [sys.executable, "-I", cfg["stage"], str(run_dir), plan(f"stage-{run_dir.name}.json")]


q.stage_command = stage_command
sys.exit(q.run_queue(
    Path(cfg["queue"]), launch=launch, repo_root=Path(cfg["repo"]),
    budget_path=Path(cfg["budget"]), results_root=Path(cfg["root"]),
    preflight_fn=lambda row: [], head=lambda root: cfg["commit"], sleep=lambda s: None,
    hang_s=600.0, poll_s=0.02, term_grace_s=1.0, out=lambda line: print(line, flush=True),
))
"""


def _row(order, run_id, kind="train", depends_on=(), max_resumes=3, category="row1/timing"):
    return q.QueueRow(order, run_id, kind, tuple(depends_on), max_resumes, category)


class Harness:
    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.repo = tmp / "repo"
        self.repo.mkdir()
        self.runs = self.repo / "runs"
        self.budget = self.repo / "results" / "budget.csv"
        self.script = tmp / "fake_child.py"
        self.script.write_text(FAKE_CHILD, encoding="utf-8")
        self.stage_script = tmp / "fake_stage.py"
        self.stage_script.write_text(FAKE_STAGE, encoding="utf-8")
        self.plans: dict[str, list[dict]] = {}
        self.stage_plans: dict[str, list[dict]] = {}
        self.launched: list[str] = []
        self.staged: list[str] = []  # the run of each CPU-stage launch, in order
        self.procs: list[subprocess.Popen] = []
        self.stage_procs: list[subprocess.Popen] = []
        self.sleeps: list[float] = []
        self.lines: list[str] = []
        self.root: Path | None = None

    def queue_file(self, rows) -> Path:
        path = self.tmp / "queue.csv"
        lines = [",".join(q.QUEUE_COLUMNS)]
        for r in rows:
            deps = ";".join(r.depends_on)
            lines.append(
                f"{r.order},{r.run_id},{r.kind},{deps},{r.max_resumes},{r.budget_category}"
            )
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def spawn(self, run_id: str) -> subprocess.Popen:
        plan = self.tmp / f"plan-{run_id}.json"
        plan.write_text(json.dumps(self.plans.get(run_id, [{}])), encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-I", str(self.script), str(self.runs / run_id), str(plan)],
            start_new_session=True,
        )
        self.procs.append(p)
        return p

    def launch(self, row: q.QueueRow) -> subprocess.Popen:
        self.launched.append(row.run_id)
        return self.spawn(row.run_id)

    def write_plan(self, name: str, plan: list[dict]) -> Path:
        path = self.tmp / name
        path.write_text(json.dumps(plan), encoding="utf-8")
        return path

    def stage_launch(self, run_dir: Path) -> subprocess.Popen:
        """The CPU stage as the queue starts it: in the queue's own process group."""
        self.staged.append(run_dir.name)
        plan = self.write_plan(
            f"stage-{run_dir.name}.json", self.stage_plans.get(run_dir.name, [{}])
        )
        p = subprocess.Popen(
            [sys.executable, "-I", str(self.stage_script), str(run_dir), str(plan)]
        )
        self.stage_procs.append(p)
        return p

    def grid_root(self) -> Path:
        """A scratch ``--root`` (R21): config layers, ``configs/runs/``, an empty ``results/``."""
        self.root = make_root(self.tmp / "root")
        return self.root

    def results(self) -> list[dict[str, str]]:
        return rio.read_results(self.root / "results" / "results.csv")

    def rows_file(self, run_id: str, rows: list[dict[str, str]]) -> str:
        path = self.tmp / f"rows-{run_id}.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        return str(path)

    def done_run(self, run_id: str, **summary_over) -> Path:
        """A run the queue finished earlier: status ``done`` with its attempt's history entry."""
        run_dir = self.runs / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        entry = {"attempt": 1, "state": "done", "cause": "ok", "wall_s": 1.0, "outcome": "done"}
        write_status(run_dir, run_id=run_id, state="done", attempts=1, cause="ok", history=[entry])
        (run_dir / "train_summary.json").write_text(summary(**summary_over), encoding="utf-8")
        return run_dir

    def run(self, queue_csv: Path, **kw) -> int:
        kw.setdefault("hang_s", 30.0)
        kw.setdefault("poll_s", 0.02)
        kw.setdefault("term_grace_s", 1.0)
        kw.setdefault("preflight_fn", lambda row: [])
        kw.setdefault("head", lambda root: COMMIT)
        kw.setdefault("sleep", self.sleeps.append)
        kw.setdefault("out", self.lines.append)
        kw.setdefault("stage_launch", self.stage_launch)  # never the real eval.stage
        if self.root is not None:
            kw.setdefault("results_root", self.root)
        launch = kw.pop("launch", self.launch)
        return q.run_queue(
            queue_csv, launch=launch, repo_root=self.repo, budget_path=self.budget, **kw
        )

    def driver(self, queue_csv: Path) -> subprocess.Popen:
        """The queue in a process (and process group) of its own, which a test may SIGKILL."""
        for run_id, plan in self.plans.items():
            self.write_plan(f"plan-{run_id}.json", plan)
        for run_id, plan in self.stage_plans.items():
            self.write_plan(f"stage-{run_id}.json", plan)
        script = self.tmp / "driver.py"
        script.write_text(DRIVER, encoding="utf-8")
        cfg = {
            "tmp": str(self.tmp), "runs": str(self.runs), "child": str(self.script),
            "stage": str(self.stage_script), "queue": str(queue_csv), "repo": str(self.repo),
            "budget": str(self.budget), "root": str(self.root), "commit": COMMIT,
        }  # fmt: skip
        cfg_path = self.tmp / "driver.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        with (self.tmp / "driver.log").open("ab") as log:
            p = subprocess.Popen(
                [sys.executable, "-I", str(script), str(cfg_path)],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )  # fmt: skip
        self.procs.append(p)
        return p

    def driver_log(self) -> str:
        return (self.tmp / "driver.log").read_text(encoding="utf-8", errors="replace")[-4000:]

    def status(self, run_id: str) -> dict | None:
        return read_status(self.runs / run_id)

    def events(self, run_id: str) -> list[dict]:
        path = self.runs / run_id / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]

    def ledger(self) -> list[dict[str, str]]:
        return LockedCsv(self.budget, budget.BUDGET_COLUMNS, key=("run_id", "attempt")).read()

    def hold_lock(self, run_dir: Path) -> subprocess.Popen:
        """A process the queue never launched (a run started by hand) holding the run lock."""
        run_dir.mkdir(parents=True, exist_ok=True)
        code = (
            "import sys, time; from jepa_mu.runner.run import acquire_run_lock;"
            "fd = acquire_run_lock(sys.argv[1]); print('held', flush=True); time.sleep(60)"
        )
        p = subprocess.Popen(
            [sys.executable, "-I", "-c", code, str(run_dir)],
            stdout=subprocess.PIPE, text=True, start_new_session=True,
        )  # fmt: skip
        self.procs.append(p)
        assert p.stdout.readline().strip() == "held"
        return p

    def cleanup(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            p.wait()
            if p.stdout is not None:
                p.stdout.close()
        for p in self.stage_procs:  # in the test's own group: never killpg
            if p.poll() is None:
                p.kill()
            p.wait()


@pytest.fixture
def h(tmp_path):
    harness = Harness(tmp_path)
    yield harness
    harness.cleanup()


def _wait_for(pred, timeout=10.0):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _history(h: Harness, run_id: str) -> list[dict]:
    return h.status(run_id)["history"]


def summary(**over) -> str:
    """A ``train_summary.json`` with the fields the queue reads (device, spe, hfix_path)."""
    doc = {"stopped_by": "plateau", "epochs_trained": 2, "spe": 12, "device": "cpu"}
    return json.dumps({**doc, **over})


# --------------------------------------------------------------------------- queue file


def test_read_queue_parses_p1a():
    rows = q.read_queue(P1A)
    assert len(rows) == 53
    assert rows[0] == q.QueueRow(0, "p1-rebench", "bench", (), 0, "row3/rebench")
    mulo, muhi = "p1-cifar100-b1-jepa-s0-mulo", "p1-cifar100-b1-jepa-s0-muhi"
    assert rows[1] == q.QueueRow(1, mulo, "train", (), 3, "row2/smoke-pair")
    assert rows[3] == q.QueueRow(3, "p1-evaltiming", "bench", (mulo, muhi), 1, "row1/eval")
    assert [r.order for r in rows] == list(range(53))
    bench = {r.run_id for r in rows if r.kind == "bench"}
    assert bench == {"p1-rebench", "p1-evaltiming"} <= set(q.BENCH_COMMANDS)
    assert {r.budget_category for r in rows} <= budget.CATEGORIES


GOOD_HEADER = "order,run_id,kind,depends_on,max_resumes,budget_category\n"


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ("order,run_id,kind,depends_on,max_resumes\n", "header"),
        (GOOD_HEADER + f"0,{A},train,,1,row1/timing\n0,{B},train,,1,row1/timing\n", "order"),
        (GOOD_HEADER + f"1,{A},train,,1,row1/timing\n0,{B},train,,1,row1/timing\n", "order"),
        (GOOD_HEADER + f"0,{A},train,,1,row1/timing\n1,{A},train,,1,row1/timing\n", "duplicate"),
        (GOOD_HEADER + f"0,{A},sweep,,1,row1/timing\n", "kind"),
        (GOOD_HEADER + f"0,{A},train,,1,row9/nope\n", "category"),
        (GOOD_HEADER + f"0,{A},train,,-1,row1/timing\n", "max_resumes"),
        (GOOD_HEADER + "0,p1-forda-b9-jepa-s0,train,,1,row1/timing\n", "run id"),
        (GOOD_HEADER + f"0,{A},train,{B},1,row1/timing\n1,{B},train,,1,row1/timing\n", "earlier"),
        (GOOD_HEADER + f"0,{A},train,lr:forda__b1:jepa,1,row1/timing\n", "Phase 3"),
        (GOOD_HEADER + f"0,{A},train,,1\n", "cells"),
    ],
)
def test_read_queue_rejects(tmp_path, body, match):
    path = tmp_path / "q.csv"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        q.read_queue(path)


# --------------------------------------------------------------------------- order and deps


def test_next_runnable_strict_order_and_deps():
    rows = [_row(0, A), _row(1, B, depends_on=[A]), _row(2, C)]
    assert q.next_runnable(rows, {}).run_id == A
    assert q.next_runnable(rows, {A: "done"}).run_id == B
    assert q.next_runnable(rows, {A: "gc"}).run_id == B
    assert q.next_runnable(rows, {A: "blocked"}).run_id == A  # blocked: re-preflight, in order
    assert q.next_runnable(rows, {A: "done", B: "interrupted"}).run_id == B
    # a failed row blocks only its dependents, never other rows, and the order never changes
    assert q.next_runnable(rows, {A: "failed"}).run_id == C
    assert q.next_runnable(rows, {A: "failed", C: "done"}) is None
    assert q.next_runnable(rows, {A: "done", B: "done", C: "done"}) is None
    assert q.next_runnable(list(reversed(rows)), {}).run_id == A


def test_queue_strict_order_and_deps(h):
    qf = h.queue_file([_row(0, A, max_resumes=0), _row(1, B, depends_on=[A]), _row(2, C)])
    h.plans[A] = [{"rc": 1}]
    assert h.run(qf) == q.QUEUE_INCOMPLETE
    assert h.launched == [A, C]  # B depends on the failed A: never launched
    assert h.status(A)["state"] == "failed"
    assert h.status(B) is None
    assert h.status(C)["state"] == "done"


# --------------------------------------------------------------------------- exit codes (R17)


def test_exit_code_constants():
    assert (EXIT_OK, EXIT_USAGE, EXIT_PREFLIGHT, EXIT_IDENTITY, EXIT_OOM, EXIT_CKPT) == (
        0,
        2,
        3,
        4,
        5,
        6,
    )


@pytest.mark.parametrize(
    ("rc", "state", "cause", "queue_rc"),
    [
        (0, "done", "ok", q.QUEUE_OK),
        (2, "blocked", "usage", q.QUEUE_HALT),
        (3, "blocked", "preflight", q.QUEUE_HALT),
        (4, "blocked", "identity", q.QUEUE_HALT),
        (6, "blocked", "ckpt_corrupt", q.QUEUE_HALT),
    ],
)
def test_exit_codes_map(h, rc, state, cause, queue_rc):
    qf = h.queue_file([_row(0, A), _row(1, B)])
    h.plans[A] = [{"rc": rc}]
    assert h.run(qf) == queue_rc
    st = h.status(A)
    assert (st["state"], st["cause"]) == (state, cause)
    assert st["history"][0]["counted"] is False
    if state == "blocked":
        assert h.launched == [A]  # the queue stops: nothing after a refusal
        assert st["blocked_reason"]
    else:
        assert h.launched == [A, B]


def test_exit_oom_is_interrupted_and_counted(h):
    qf = h.queue_file([_row(0, A, max_resumes=1)])
    h.plans[A] = [{"rc": 5}, {"rc": 0}]
    assert h.run(qf) == q.QUEUE_OK
    first, second = _history(h, A)
    assert (first["rc"], first["cause"], first["counted"], first["state"]) == (
        5,
        "oom",
        True,
        "interrupted",
    )
    assert second["state"] == "done"


def test_exit_crash_counts_until_failed(h):
    qf = h.queue_file([_row(0, A, max_resumes=0)])
    h.plans[A] = [{"rc": 1}]
    assert h.run(qf) == q.QUEUE_INCOMPLETE
    st = h.status(A)
    assert (st["state"], st["cause"], st["counted_attempts"]) == ("failed", "crash", 1)


@pytest.mark.parametrize(
    ("rc", "kw", "want"),
    [
        (0, {}, ("ok", False)),
        (2, {}, ("usage", False)),
        (3, {}, ("preflight", False)),
        (4, {}, ("identity", False)),
        (5, {}, ("oom", True)),
        (6, {}, ("ckpt_corrupt", False)),
        (1, {}, ("crash", True)),
        (-9, {}, ("crash", True)),
        (None, {}, ("crash", True)),
        (None, {"boot_changed": True}, ("reboot", True)),
        (-15, {"hung": True}, ("hang", True)),
        (-15, {"hung": True, "susp_delta_s": 60.0}, ("suspend", False)),  # wake hung a CUDA call
        (5, {"susp_delta_s": 7200.0}, ("suspend", False)),
        (1, {"susp_delta_s": 5.0}, ("crash", True)),  # strict: > 5 s
        (1, {"susp_delta_s": 5.001}, ("suspend", False)),
        (0, {"susp_delta_s": 7200.0}, ("ok", False)),  # finished: a suspend changes nothing
        (3, {"susp_delta_s": 7200.0}, ("preflight", False)),
    ],
)
def test_classify_exit_table(rc, kw, want):
    kw = {"susp_delta_s": 0.0, "boot_changed": False, **kw}
    assert q.classify_exit(rc, **kw) == want


# --------------------------------------------------------------------------- hangs


def test_hang_kill_group(h):
    qf = h.queue_file([_row(0, A, max_resumes=0)])
    h.plans[A] = [{"hang": True}]
    t0 = time.monotonic()
    assert h.run(qf, hang_s=2.0, poll_s=0.05) == q.QUEUE_INCOMPLETE
    assert time.monotonic() - t0 < 15
    st = h.status(A)
    (entry,) = st["history"]
    assert (entry["cause"], entry["counted"], entry["rc"]) == ("hang", True, -signal.SIGTERM)
    assert st["state"] == "failed"
    grandchild = int((h.runs / A / "grandchild.pid").read_text())
    assert _wait_for(lambda: not pid_alive(grandchild, pid_starttime(grandchild) or -1))
    assert "hang_kill" in [e["kind"] for e in h.events(A)]


def test_hang_term_then_kill(h):
    qf = h.queue_file([_row(0, A, max_resumes=0)])
    h.plans[A] = [{"hang": True, "ignore_term": True}]
    assert h.run(qf, hang_s=0.5, poll_s=0.05, term_grace_s=0.3) == q.QUEUE_INCOMPLETE
    (entry,) = _history(h, A)
    assert (entry["cause"], entry["rc"]) == ("hang", -signal.SIGKILL)
    grandchild = int((h.runs / A / "grandchild.pid").read_text())
    assert _wait_for(lambda: not pid_alive(grandchild, pid_starttime(grandchild) or -1))


# --------------------------------------------------------------------------- suspend (D07)


def test_suspend_not_counted():
    assert q.classify_exit(1, susp_delta_s=7200, boot_changed=False) == ("suspend", False)


def test_suspend_attempt_not_counted_in_queue(h):
    qf = h.queue_file([_row(0, A, max_resumes=0)])
    h.plans[A] = [{"rc": 1}]
    offsets = iter([0.0, 7200.0, 7200.0, 7200.0])
    assert h.run(qf, susp_offset=lambda: next(offsets)) == q.QUEUE_INCOMPLETE
    first, second = _history(h, A)
    assert (first["cause"], first["counted"], first["state"]) == ("suspend", False, "interrupted")
    assert (second["cause"], second["counted"], second["state"]) == ("crash", True, "failed")
    assert h.launched == [A, A]  # max_resumes 0, yet the suspend cost no attempt
    assert h.sleeps == []  # no backoff after an uncounted interruption
    kinds = [e["kind"] for e in h.events(A)]
    assert kinds.count("suspend_detected") == 1


# --------------------------------------------------------------------------- attempt rule (D20)


def test_attempts_reset_on_progress(h):
    qf = h.queue_file([_row(0, A, max_resumes=1)])
    h.plans[A] = [{"rc": 1, "ckpt_step": 100}, {"rc": 1, "ckpt_step": 200}, {"rc": 1, "ckpt_step": 300}, {}]  # fmt: skip
    assert h.run(qf) == q.QUEUE_OK
    hist = _history(h, A)
    assert [e["state"] for e in hist] == ["interrupted"] * 3 + ["done"]
    assert [e["progress"] for e in hist[:3]] == [True, True, True]
    assert h.status(A)["counted_attempts"] == 0
    assert h.sleeps == [30.0, 30.0, 30.0]


def test_attempts_no_progress_fail(h):
    qf = h.queue_file([_row(0, A, max_resumes=1)])
    h.plans[A] = [{"rc": 1}]
    assert h.run(qf) == q.QUEUE_INCOMPLETE
    assert h.launched == [A, A]
    st = h.status(A)
    assert (st["state"], st["counted_attempts"]) == ("failed", 2)
    assert h.sleeps == [30.0]  # one backoff before the one resume; none after failing


def test_attempts_streak_resets_mid_way(h):
    qf = h.queue_file([_row(0, A, max_resumes=2)])
    h.plans[A] = [{"rc": 1}, {"rc": 1, "ckpt_step": 100}, {"rc": 1}, {"rc": 1}, {}]
    assert h.run(qf) == q.QUEUE_OK
    assert len(h.launched) == 5
    assert h.sleeps == [30.0, 30.0, 30.0, 60.0]  # streaks 1, 0 (progress), 1, 2
    assert h.status(A)["ckpt_step_max"] == 100


def test_backoff():
    assert [q.backoff_s(k) for k in range(1, 8)] == [30, 60, 120, 240, 480, 600, 600]
    with pytest.raises(ValueError):
        q.backoff_s(0)


# --------------------------------------------------------------------------- reconciliation (D10)

BOOT = "11111111-2222-3333-4444-555555555555"
NOW = 1000.0


def _status(state, **kw):
    base = {"run_id": A, "state": state, "pid": 4242, "pid_starttime": 7, "boot_id": BOOT}
    return {**base, **kw}


@pytest.mark.parametrize(
    ("status", "alive", "files", "want"),
    [
        (_status("running", mono_s=900.0), True, (), q.ADOPT),
        (_status("evaluating", mono_s=900.0), True, (), q.ADOPT),
        (_status("running", mono_s=700.0), True, (), q.ADOPT),  # exactly 300 s: still fine
        (_status("running", mono_s=699.0), True, (), q.HANG_KILL),
        (_status("evaluating", mono_s=100.0), True, (), q.HANG_KILL),
        (_status("running", mono_s=900.0), False, ("ckpt/last.pt",), q.RESUME),
        (_status("running", mono_s=900.0), False, ("ckpt/prev.pt",), q.RESUME),
        (_status("running", mono_s=900.0), False, ("ckpt/.tmp.pt",), q.RESTART),
        (_status("running", mono_s=900.0), False, (), q.RESTART),
        (_status("running", mono_s=900.0, boot_id="old-boot"), True, ("ckpt/last.pt",), q.RESUME),
        (_status("running", mono_s=900.0, pid=None), True, (), q.RESTART),
        (_status("evaluating", mono_s=900.0), False, ("rows.csv", "ckpt/last.pt"), q.RE_EVAL),
        (_status("evaluating", mono_s=900.0), False, ("ckpt/last.pt",), q.RESUME),
        (_status("interrupted"), False, ("ckpt/last.pt",), q.ATTEMPT_RULE),
        (_status("queued"), False, (), q.PREFLIGHT),
        (_status("preflight"), False, (), q.PREFLIGHT),
        (_status("blocked"), False, (), q.PREFLIGHT),
        (_status("done"), False, ("rows.csv",), q.COMMIT_STAGED),
        (_status("done"), False, (), q.GC),
        (_status("failed"), False, (), q.SKIP),
        (_status("gc"), False, (), q.SKIP),
    ],
)
def test_reconcile_table(tmp_path, status, alive, files, want):
    run_dir = tmp_path / A
    run_dir.mkdir()
    for rel in files:
        (run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (run_dir / rel).write_bytes(b"x")
    write_status(run_dir, **status)
    before = sorted(
        (p.relative_to(run_dir), p.read_bytes()) for p in run_dir.rglob("*") if p.is_file()
    )
    calls = []

    def fake_alive(pid, start):
        calls.append((pid, start))
        return alive

    got = q.reconcile(run_dir, pid_alive=fake_alive, now_mono=NOW, boot_id=BOOT)
    assert got == want
    after = sorted(
        (p.relative_to(run_dir), p.read_bytes()) for p in run_dir.rglob("*") if p.is_file()
    )
    assert after == before  # pure: nothing deleted, .tmp.pt included
    if status["state"] in ("running", "evaluating") and status["boot_id"] == BOOT and status["pid"]:
        assert calls == [(4242, 7)]  # PID reuse guard: the start time is always checked


def test_reconcile_no_status(tmp_path):
    def alive(pid, start):
        return True

    assert q.reconcile(tmp_path / "absent", pid_alive=alive, now_mono=NOW) == q.PREFLIGHT
    (tmp_path / A).mkdir()
    assert q.reconcile(tmp_path / A, pid_alive=alive, now_mono=NOW) == q.ORPHAN


def test_reconcile_done_rows_missing_is_re_eval(tmp_path):
    run_dir = tmp_path / A
    run_dir.mkdir()
    write_status(run_dir, **_status("done"))
    got = q.reconcile(
        run_dir, pid_alive=lambda p, s: False, now_mono=NOW, rows_state=lambda d: "missing"
    )
    assert got == q.RE_EVAL
    got = q.reconcile(
        run_dir, pid_alive=lambda p, s: False, now_mono=NOW, rows_state=lambda d: "committed"
    )
    assert got == q.GC


def test_orphan_dir_blocks_the_queue(h):
    qf = h.queue_file([_row(0, A)])
    (h.runs / A).mkdir(parents=True)
    assert h.run(qf) == q.QUEUE_HALT
    st = h.status(A)
    assert st["state"] == "blocked" and "orphan" in st["blocked_reason"]
    assert h.launched == []


def test_dead_child_at_startup_is_charged_and_resumed(h):
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    (run_dir / "ckpt").mkdir(parents=True)
    (run_dir / "ckpt" / "last.pt").write_bytes(b"x")
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    now = time.monotonic()
    write_status(
        run_dir, **_status("running", pid=dead.pid, pid_starttime=1, boot_id=current_boot_id()),
        attempts=1, launch_mono=now - 50.0, launch_utc="2026-11-19T00:00:00.000Z",
        mono_s=now - 20.0, susp_offset_start=suspend_offset(), ckpt_step=10, ckpt_step_max=10,
    )  # fmt: skip
    assert h.run(qf) == q.QUEUE_OK
    first, second = _history(h, A)
    assert (first["attempt"], first["cause"], first["counted"]) == (1, "crash", True)
    assert second["state"] == "done"
    ledger = h.ledger()
    assert [(r["attempt"], r["outcome"], r["category"]) for r in ledger] == [
        ("1", "lost", "reserve/lost"),
        ("2", "done", "row1/timing"),
    ]
    assert 29.0 < float(ledger[0]["wall_s"]) < 31.0  # last beat - launch: queue downtime not billed


def test_adopt_live_child_after_queue_restart(h):
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    run_dir.mkdir(parents=True)
    write_status(
        run_dir, run_id=A, state="preflight", attempts=1, launch_mono=time.monotonic(),
        launch_utc="2026-11-19T00:00:00.000Z", boot_id=current_boot_id(),
        susp_offset_start=suspend_offset(),
    )  # fmt: skip
    h.plans[A] = [{"sleep": 0.6}]
    h.spawn(A)  # the child a crashed queue left behind
    assert _wait_for(lambda: h.status(A)["state"] == "running")
    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == []  # adopted, never relaunched
    (entry,) = _history(h, A)
    assert (entry["attempt"], entry["state"], entry["cause"]) == (1, "done", "ok")
    assert [(r["attempt"], r["outcome"]) for r in h.ledger()] == [("1", "done")]


def test_launch_record_covers_the_preflight_window(h):
    """The child has not written status.json yet (it is in its own preflight), so only the
    queue's launch record shows it is alive: a restarted queue must adopt it, not relaunch."""
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    run_dir.mkdir(parents=True)
    mono = time.monotonic()
    write_status(
        run_dir, run_id=A, state="preflight", attempts=1, launch_mono=mono,
        launch_utc="2026-11-19T00:00:00.000Z", boot_id=current_boot_id(),
        susp_offset_start=suspend_offset(), mono_s=mono,
    )  # fmt: skip
    h.plans[A] = [{"delay_start": 0.5}]
    p = h.spawn(A)
    record = {
        "run_id": A, "attempt": 1, "pgid": p.pid, "pgid_starttime": pid_starttime(p.pid),
        "boot_id": current_boot_id(), "launch_mono": mono, "launch_utc": "2026-11-19T00:00:00.000Z",
        "susp_offset_start": suspend_offset(),
    }  # fmt: skip
    (h.runs / q.RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == []
    assert h.status(A)["state"] == "done"
    assert not (h.runs / q.RECORD_NAME).exists()


def test_hang_at_reconcile_kills_then_resumes(h):
    qf = h.queue_file([_row(0, A)])
    (h.runs / A).mkdir(parents=True)
    write_status(h.runs / A, run_id=A, state="preflight", attempts=1, launch_mono=time.monotonic())
    h.plans[A] = [{"stale": True, "sleep": 60}, {}]
    h.spawn(A)
    assert _wait_for(lambda: (h.status(A) or {}).get("mono_s", 1e18) < time.monotonic() - 900)
    assert h.run(qf, hang_s=300.0) == q.QUEUE_OK
    first, second = _history(h, A)
    assert (first["cause"], first["counted"]) == ("hang", True)
    assert second["state"] == "done"
    assert h.launched == [A]


# --------------------------------------------------------------------------- single instance


def test_single_instance(h):
    qf = h.queue_file([_row(0, A)])
    h.runs.mkdir(parents=True)
    fd = os.open(h.runs / q.LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t0 = time.monotonic()
        assert h.run(qf) == q.QUEUE_LOCKED
        assert time.monotonic() - t0 < 2.0
    finally:
        os.close(fd)
    assert h.launched == []
    assert h.run(qf) == q.QUEUE_OK  # the lock is free again


def test_second_queue_process_refused(h, tmp_path):
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"sleep": 2}]
    code = (
        "import sys; from pathlib import Path; from jepa_mu.runner import queue as q;"
        "sys.exit(q.run_queue(Path(sys.argv[1]), launch=None, repo_root=Path(sys.argv[2]),"
        " head=lambda r: 'c' * 40, preflight_fn=lambda row: []))"
    )

    t = threading.Thread(target=h.run, args=(qf,))
    t.start()
    try:
        assert _wait_for(lambda: h.launched == [A])
        r = subprocess.run(
            [sys.executable, "-I", "-c", code, str(qf), str(h.repo)],
            capture_output=True, text=True, timeout=30, check=False,
        )  # fmt: skip
        assert r.returncode == q.QUEUE_LOCKED, r.stdout + r.stderr
    finally:
        t.join(timeout=30)


# --------------------------------------------------------------------------- budget ledger


def test_budget_charged_per_attempt(h):
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"rc": 1}, {"rc": 1, "ckpt_step": 50}, {}]
    assert h.run(qf) == q.QUEUE_OK
    rows = h.ledger()
    assert [(r["run_id"], r["attempt"], r["category"], r["outcome"]) for r in rows] == [
        (A, "1", "reserve/lost", "lost"),  # no checkpoint progress: the work is lost
        (A, "2", "row1/timing", "interrupted"),
        (A, "3", "row1/timing", "done"),
    ]
    assert all(r["code_commit"] == COMMIT for r in rows)
    assert all(float(r["wall_s"]) > 0 for r in rows)
    assert all(float(r["cuda_gpu_s"]) == 1.5 for r in rows)  # the child's beat field
    assert all(r["start_utc"].endswith("Z") and r["end_utc"].endswith("Z") for r in rows)
    assert h.status(A)["attempts"] == 3


def test_budget_refusal_and_hang_are_charged(h):
    qf = h.queue_file([_row(0, A, max_resumes=0), _row(1, B)])
    h.plans[A] = [{"hang": True}]
    h.plans[B] = [{"rc": 4}]
    assert h.run(qf, hang_s=0.5, poll_s=0.05) == q.QUEUE_HALT
    got = [(r["run_id"], r["outcome"]) for r in h.ledger()]
    assert got == [(A, "failed"), (B, "lost")]


def test_budget_not_double_charged_when_the_child_charges(h):
    qf = h.queue_file([_row(0, "p1-rebench", kind="bench", max_resumes=0, category="row3/rebench")])
    h.plans["p1-rebench"] = [{"silent": True, "charge": str(h.budget)}]
    assert h.run(qf) == q.QUEUE_OK
    (row,) = h.ledger()
    assert (row["attempt"], row["note"]) == ("1", "charged by the child")
    assert h.status("p1-rebench")["state"] == "done"


# --------------------------------------------------------------------------- preflight, HEAD, cooldown


def test_preflight_transient_waits_then_launches(h):
    qf = h.queue_file([_row(0, A)])
    answers = iter([["PREFLIGHT-FAIL PF09 not on AC power: Mains supply AC online=0"]] * 2 + [[]])
    assert h.run(qf, preflight_fn=lambda row: next(answers)) == q.QUEUE_OK
    assert h.sleeps == [300.0, 300.0]
    assert h.launched == [A]
    fails = [e for e in h.events(A) if e["kind"] == "preflight_fail"]
    assert len(fails) == 1 and fails[0]["transient"] is True  # repeated lines: one event


def test_preflight_integrity_halts(h):
    qf = h.queue_file([_row(0, A)])
    lines = ["PREFLIGHT-FAIL PF01 dirty:  M src/x.py", "PREFLIGHT-FAIL PF09 not on AC power"]
    assert h.run(qf, preflight_fn=lambda row: lines) == q.QUEUE_HALT
    assert h.launched == []
    st = h.status(A)
    assert st["state"] == "blocked" and "PF01" in st["blocked_reason"]
    assert any("PF01" in ln for ln in h.lines)


def test_head_moved_halts(h):
    qf = h.queue_file([_row(0, A), _row(1, B)])
    heads = iter([COMMIT, COMMIT, "d" * 40])
    assert h.run(qf, head=lambda root: next(heads)) == q.QUEUE_HALT
    assert h.launched == [A]
    assert any("HEAD" in ln for ln in h.lines)


def test_cooldown_between_runs(h):
    qf = h.queue_file([_row(0, A), _row(1, B)])
    h.plans[A] = [{"cooldown": True}]
    assert h.run(qf) == q.QUEUE_OK
    assert h.sleeps == [900.0]
    assert [e["kind"] for e in h.events(A)].count("cooldown") == 1


def test_disk_events_mid_run(h):
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"sleep": 0.3}]
    halt = DiskState("halt", 9 * 10**9, 0, "free 9.0 GB < 10.0 GB")
    assert h.run(qf, disk_check=lambda root: halt, disk_every_s=0.0) == q.QUEUE_OK
    kinds = [e["kind"] for e in h.events(A)]
    assert kinds.count("disk_halt") == 1  # once per level change; the run still finishes
    assert h.status(A)["state"] == "done"


def test_launcher_without_new_session_is_refused(h):
    qf = h.queue_file([_row(0, A)])
    procs = []

    def bad_launch(row):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        procs.append(p)
        return p

    assert h.run(qf, launch=bad_launch) == q.QUEUE_HALT
    assert procs[0].wait(timeout=5) == -signal.SIGKILL
    assert any("start_new_session" in ln for ln in h.lines)


# --------------------------------------------------------------------------- status.json helpers


def test_status_schema(tmp_path):
    assert read_status(tmp_path) is None
    assert set(BEAT_FIELDS) <= set(STATUS_FIELDS)
    assert set(CHILD_STATES) <= set(q.STATES)
    assert q.STATES == (
        "queued", "preflight", "blocked", "running", "interrupted", "evaluating", "done", "gc",
        "failed",
    )  # fmt: skip
    with pytest.raises(ValueError, match="unknown"):
        write_status(tmp_path, state="running", epcoh=1)
    with pytest.raises(ValueError, match="state"):
        write_status(tmp_path, state="paused")
    with pytest.raises(ValueError, match="state"):
        write_status(tmp_path, epoch=1)  # a status.json always has a state
    write_status(tmp_path, run_id=A, state="queued")
    merged = write_status(tmp_path, attempts=2)
    assert {k: merged[k] for k in ("run_id", "state", "attempts")} == {
        "run_id": A, "state": "queued", "attempts": 2,
    }  # fmt: skip
    assert set(merged) == {"run_id", "state", "attempts", "mono_s", "boottime_s", "last_beat_utc"}
    with pytest.raises(ValueError, match="exit_code"):
        write_status(tmp_path, exit_code="3")
    assert {"exit_code", "exit_cause"} <= set(STATUS_FIELDS) - set(BEAT_FIELDS)
    (tmp_path / "status.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(StatusError):
        read_status(tmp_path)


def test_proc_helpers():
    me = os.getpid()
    start = pid_starttime(me)
    assert isinstance(start, int) and start > 0
    assert pid_alive(me, start)
    assert not pid_alive(me, start + 1)  # PID reuse: same pid, another process
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert pid_starttime(p.pid) is None or not pid_alive(p.pid, pid_starttime(p.pid))
    z = subprocess.Popen([sys.executable, "-c", "pass"])
    stat = Path(f"/proc/{z.pid}/stat")
    assert _wait_for(lambda: stat.read_text().rsplit(") ", 1)[1][0] == "Z")
    assert not pid_alive(z.pid, pid_starttime(z.pid))  # a zombie is dead
    z.wait()
    assert len(current_boot_id()) == 36
    assert abs(suspend_offset() - (time.clock_gettime(time.CLOCK_BOOTTIME) - time.monotonic())) < 1


def test_beat_writer(tmp_path):
    with pytest.raises(StatusError, match="write_status"):
        beat_writer(tmp_path, 0.0)({"step": 1})  # the child writes its start status first
    write_status(tmp_path, run_id=A, state="running", attempts=1)
    beat = beat_writer(tmp_path, 3600.0)
    t0, b0 = time.monotonic(), time.clock_gettime(time.CLOCK_BOOTTIME)
    beat({"epoch": 1, "step": 1})
    st = read_status(tmp_path)
    assert (st["state"], st["step"], st["attempts"]) == ("running", 1, 1)  # queue fields kept
    assert t0 <= st["mono_s"] <= time.monotonic()  # CLOCK_MONOTONIC: excludes suspend
    assert b0 <= st["boottime_s"] <= time.clock_gettime(time.CLOCK_BOOTTIME)
    assert st["last_beat_utc"].endswith("Z")

    beat({"step": 2})  # within every_s: dropped
    assert read_status(tmp_path)["step"] == 1
    beat({"ckpt_step": 10})  # a checkpoint is never held back by the rate limit
    st = read_status(tmp_path)
    assert (st["step"], st["ckpt_step"]) == (1, 10)
    beat({"cooldown_requested": True})
    assert read_status(tmp_path)["cooldown_requested"] is True

    write_status(tmp_path, state="evaluating")  # runner.run's own transition
    fast = beat_writer(tmp_path, 0.0)
    fast({"step": 3})
    assert read_status(tmp_path)["state"] == "evaluating"  # never regressed by a beat
    before = (tmp_path / "status.json").read_bytes()
    for bad, match in (
        ({"state": "running"}, "regress"),
        ({"state": "blocked"}, "child"),
        ({"attempts": 5}, "beat"),
        ({"mono_s": 1.0}, "beat"),
    ):
        with pytest.raises(ValueError, match=match):
            fast(bad)
    assert (tmp_path / "status.json").read_bytes() == before
    fast({"state": "done"})
    assert read_status(tmp_path)["state"] == "done"

    slow = beat_writer(tmp_path, 0.2)
    slow({"step": 4})
    slow({"step": 5})
    assert read_status(tmp_path)["step"] == 4
    time.sleep(0.25)
    slow({"step": 6})
    assert read_status(tmp_path)["step"] == 6
    assert not list(tmp_path.glob("*.tmp"))  # atomic writes leave nothing behind
    with pytest.raises(ValueError):
        beat_writer(tmp_path, -1.0)


def test_queue_imports_stay_light():
    code = (
        "import sys, jepa_mu.runner.queue, jepa_mu.runner.run;"
        "heavy = ('torch', 'numpy', 'jepa_mu.train.loop', 'jepa_mu.eval.stage', 'jepa_mu.eval.cache');"
        "bad = [m for m in heavy if m in sys.modules];"
        "sys.exit(1 if bad else 0)"
    )
    r = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, timeout=60, check=False
    )
    assert r.returncode == 0, r.stderr


# --------------------------------------------------------------------------- child command


def test_child_command_and_env():
    row = _row(3, A)
    assert q.child_command(row) == [
        "uv", "run", "--frozen", "--offline", "--no-sync", "python", "-I", "-m",
        "jepa_mu.runner.run", A,
    ]  # fmt: skip
    argv = q.child_command(row, device="cpu", data_root=Path("/d"), runs_root=Path("/r"))
    assert argv[-6:] == ["--device", "cpu", "--data-root", "/d", "--runs-root", "/r"]
    bench = q.child_command(_row(0, "p1-rebench", kind="bench"), budget_path=Path("/b.csv"))
    assert bench[-4:] == ["tools/thermal_rebench.py", "--i-confirm-gpu", "--budget", "/b.csv"]
    # Bench rows get the operational flags their BenchCommand declares, and only those.
    ops = {
        "device": "cpu",
        "data_root": Path("/d"),
        "runs_root": Path("/r"),
        "budget_path": Path("/b"),
    }
    rebench = q.child_command(_row(0, "p1-rebench", kind="bench"), **ops)
    assert rebench[5:] == ["python", "-I", "tools/thermal_rebench.py", "--i-confirm-gpu",
                           "--budget", "/b"]  # fmt: skip
    evaltiming = q.child_command(_row(3, "p1-evaltiming", kind="bench"), **ops)
    assert evaltiming[5:] == ["python", "-I", "tools/eval_timing.py", "--i-confirm-gpu",
                              "--device", "cpu", "--data-root", "/d", "--runs-root", "/r"]  # fmt: skip
    assert q.child_command(row, **ops)[-6:] == argv[-6:]  # a train row never gets --budget
    with pytest.raises(ValueError):
        q.child_command(_row(0, "p1-otherbench", kind="bench"))
    env = q.child_env(COMMIT, device="cpu", environ={"HOME": "/h", "PATH": "/p", "SECRET": "x"})
    assert env == {
        "HOME": "/h", "PATH": "/p", "TZ": "UTC", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        q.QUEUE_COMMIT_ENV: COMMIT, "CUDA_VISIBLE_DEVICES": "",
    }  # fmt: skip
    assert "CUDA_VISIBLE_DEVICES" not in q.child_env(COMMIT, device="cuda", environ={})


# --------------------------------------------------------------------------- tools


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"tool_{name}", REPO / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_runqueue_requires_lid_flag():
    r = subprocess.run(
        [sys.executable, "-I", str(REPO / "tools" / "runqueue.py"), "--queue", str(P1A)],
        capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert r.returncode == 2
    assert "--lid" in r.stderr


def test_runqueue_reexecs_under_inhibitor():
    tool = _load_tool("runqueue")
    execs = []

    def fake_exec(file, args, env):
        execs.append((file, args, env))

    def which(name):
        return {"elogind-inhibit": "/usr/bin/elogind-inhibit"}.get(name)

    argv = ["--queue", str(P1A), "--lid", "inhibit"]
    assert tool.main(argv, environ={"HOME": "/h"}, which=which, execvpe=fake_exec) == 0
    ((file, args, env),) = execs
    assert file == "/usr/bin/elogind-inhibit"
    assert args[:5] == [
        "/usr/bin/elogind-inhibit",
        "--what=sleep:idle:handle-lid-switch",
        "--who=jepa-mu",
        "--why=jepa-mu grid",
        "--mode=block",
    ]
    assert args[5:8] == [sys.executable, "-I", str((REPO / "tools" / "runqueue.py").resolve())]
    assert args[8:] == argv
    assert env == {"HOME": "/h", "JEPA_MU_INHIBITED": "1"}

    execs.clear()
    allow = ["--queue", str(P1A), "--lid", "allow"]
    systemd = {"systemd-inhibit": "/bin/systemd-inhibit"}.get
    assert tool.main(allow, environ={}, which=systemd, execvpe=fake_exec) == 0
    assert execs[0][1][:2] == ["/bin/systemd-inhibit", "--what=sleep:idle"]

    execs.clear()
    assert tool.main(argv, environ={}, which=lambda n: None, execvpe=fake_exec) == 1
    assert execs == []  # neither inhibitor: refuse to start


def test_runqueue_inhibited_runs_the_queue():
    tool = _load_tool("runqueue")
    calls = []

    def fake_run(queue_csv, **kw):
        calls.append((queue_csv, kw))
        return 0

    def no_exec(*a):
        raise AssertionError("must not re-exec when already inhibited")

    argv = ["--queue", str(P1A), "--lid", "allow", "--device", "cpu", "--runs-root", "/tmp/r"]
    argv += ["--budget", "/tmp/r/budget.csv"]  # a CPU queue needs a scratch ledger
    argv += ["--root", "/tmp/r/root"]  # and a scratch results/ (R21)
    env = {"JEPA_MU_INHIBITED": "1"}
    assert tool.main(argv, environ=env, which=lambda n: None, execvpe=no_exec, run=fake_run) == 0
    ((queue_csv, kw),) = calls
    assert queue_csv == P1A
    assert (kw["device"], kw["runs_root"], kw["repo_root"]) == ("cpu", Path("/tmp/r"), REPO)
    assert kw["results_root"] == Path("/tmp/r/root")


def test_runqueue_refuses_a_cpu_queue_on_the_real_ledger(tmp_path, capsys):
    """CPU seconds must never enter the GPU-hour ledger: ``--device cpu`` with the default
    ``--budget`` (or any spelling of ``<repo>/results/budget.csv``) exits 2 before the re-exec;
    a scratch ``--budget`` or a CUDA queue is not refused."""
    tool = _load_tool("runqueue")

    def no_exec(*a):
        raise AssertionError("must not re-exec a refused queue")

    def no_run(*a, **kw):
        raise AssertionError("must not run a refused queue")

    real = REPO / "results" / "budget.csv"
    base = ["--queue", str(P1A), "--lid", "allow", "--device", "cpu"]
    for extra in ([], ["--budget", "results/budget.csv"], ["--budget", str(real)],
                  ["--budget", "results/../results/budget.csv"]):  # fmt: skip
        capsys.readouterr()
        rc = tool.main([*base, *extra], environ={}, which=lambda n: "/x", execvpe=no_exec,
                       run=no_run)  # fmt: skip
        err = capsys.readouterr().err
        assert rc == 2, extra
        assert "--budget" in err and "scratch" in err and "GPU" in err
    calls = []

    def fake_run(queue_csv, **kw):
        calls.append(kw)
        return 0

    env = {"JEPA_MU_INHIBITED": "1"}
    scratch = str(tmp_path / "budget.csv")
    root = ["--root", str(tmp_path / "root")]  # a CPU queue also needs a scratch --root (R21)
    assert tool.main([*base, "--budget", scratch, *root], environ=env, run=fake_run) == 0
    cuda = ["--queue", str(P1A), "--lid", "allow", "--device", "cuda"]
    assert tool.main(cuda, environ=env, run=fake_run) == 0
    assert [kw["budget_path"] for kw in calls] == [Path(scratch), Path("results/budget.csv")]


def test_status_lines(tmp_path):
    runs = tmp_path / "runs"
    (runs / A).mkdir(parents=True)
    write_status(
        runs / A, run_id=A, state="running", attempts=2, counted_attempts=1, epoch=3,
        boot_id=BOOT, mono_s=NOW - 42.0, cause="crash",
    )  # fmt: skip
    (runs / A / "train_log.csv").write_text(
        "epoch,step,img_per_s\n1,4,100.0\n2,8,250.4\n", encoding="utf-8"
    )
    rows = [_row(0, A), _row(1, B)]
    lines = q.status_lines(rows, runs, now_mono=NOW, boot_id=BOOT)
    assert len(lines) == 3  # header + one line per row
    a = lines[1].split()
    assert a[:7] == ["0", A, "running", "2", "1", "3", "42"]  # live epoch from status.json
    assert a[7] == "250"  # img/s of the last finished epoch (train_log.csv tail)
    b = lines[2].split()
    assert b[:3] == ["1", B, "queued"]
    other_boot = q.status_lines(rows, runs, now_mono=NOW, boot_id="other")
    assert other_boot[1].split()[6] == "-"  # an age across boots means nothing


def test_status_tool(tmp_path, capsys):
    tool = _load_tool("status")
    assert tool.main(["--queue", str(P1A), "--runs-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 54  # the header and the 53 rows
    assert out[1].split()[:3] == ["0", "p1-rebench", "queued"]
    assert out[4].split()[:3] == ["3", "p1-evaltiming", "queued"]


# --------------------------------------------------------------------------- one trainer per run
# Fix round 1: no second trainer across a queue crash; child-recorded exit codes; minors.

SIG_BITS = (1 << (signal.SIGINT - 1)) | (1 << (signal.SIGTERM - 1)) | (1 << (signal.SIGHUP - 1))


def _sig_mask(pid: int, field: str) -> int:
    text = Path(f"/proc/{pid}/status").read_text(encoding="ascii")
    return int(re.search(rf"^{field}:\s*([0-9a-f]+)$", text, re.MULTILINE).group(1), 16)


def test_run_lock_is_exclusive(tmp_path):
    assert not run_lock_held(tmp_path)
    assert not (tmp_path / RUN_LOCK_FILE).exists()  # the probe never creates the file
    fd = acquire_run_lock(tmp_path)
    try:
        assert not os.get_inheritable(fd)  # an exec'ed helper never holds it
        assert run_lock_held(tmp_path)
        assert run_lock_holder(tmp_path) == os.getpid()
        with pytest.raises(RunLocked, match="second trainer"):
            acquire_run_lock(tmp_path, wait_s=0.1)  # another open file, even in this process
        code = (
            "import sys; from jepa_mu.runner.run import acquire_run_lock;"
            "acquire_run_lock(sys.argv[1], wait_s=0.1)"
        )
        r = subprocess.run(
            [sys.executable, "-I", "-c", code, str(tmp_path)],
            capture_output=True, text=True, timeout=30, check=False,
        )  # fmt: skip
        assert r.returncode != 0 and "RunLocked" in r.stderr
    finally:
        os.close(fd)
    assert not run_lock_held(tmp_path)  # dropped with the fd (or with the process)
    os.close(acquire_run_lock(tmp_path))


def test_run_lock_rides_out_the_queue_probe(tmp_path):
    (tmp_path / RUN_LOCK_FILE).touch()
    probe = os.open(tmp_path / RUN_LOCK_FILE, os.O_RDONLY)
    fcntl.flock(probe, fcntl.LOCK_SH)  # a probe's shared lock, here lingering for 0.2 s
    t = threading.Timer(0.2, os.close, (probe,))
    t.start()
    try:
        os.close(acquire_run_lock(tmp_path, wait_s=5.0))  # waits it out instead of refusing
    finally:
        t.join()


def test_signals_are_held_then_delivered_and_never_reach_the_child():
    got: list[int] = []

    def record(signum, frame):
        got.append(signum)

    saved = {s: signal.signal(s, record) for s in (signal.SIGTERM, signal.SIGHUP)}
    show = "print(open('/proc/self/status').read())"
    try:
        with q.signals_deferred():
            os.kill(os.getpid(), signal.SIGTERM)
            os.kill(os.getpid(), signal.SIGHUP)
            time.sleep(0.05)
            assert got == []  # held while the block runs
            child = subprocess.Popen(
                [sys.executable, "-c", show], stdout=subprocess.PIPE, text=True
            )
            status = child.communicate(timeout=30)[0]
        assert sorted(got) == sorted([signal.SIGTERM, signal.SIGHUP])  # delivered right after
        assert signal.getsignal(signal.SIGTERM) is record  # handlers restored
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)
    blk = int(re.search(r"^SigBlk:\s*(\w+)$", status, re.MULTILINE).group(1), 16)
    ign = int(re.search(r"^SigIgn:\s*(\w+)$", status, re.MULTILINE).group(1), 16)
    assert blk & SIG_BITS == 0 and ign & SIG_BITS == 0  # a blocked mask would be inherited


def test_interrupt_inside_write_record_never_starts_a_second_trainer(h, monkeypatch):
    """The reviewer's window probe: Ctrl-C lands while the queue is writing its launch record.
    The signal waits until the record is on disk, so the restarted queue adopts the child."""
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"delay_start": 0.5, "sleep": 0.5}]
    orig = q._Queue.write_record

    def interrupted(self, rec):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.05)  # an unheld SIGINT would raise KeyboardInterrupt here
        orig(self, rec)

    monkeypatch.setattr(q._Queue, "write_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        h.run(qf)
    assert (h.runs / q.RECORD_NAME).exists()  # the record made it to disk first
    (first,) = h.procs
    assert first.poll() is None  # the child lives on, unsupervised
    assert _sig_mask(first.pid, "SigBlk") & SIG_BITS == 0
    monkeypatch.setattr(q._Queue, "write_record", orig)
    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == [A]  # adopted: no second launch while the first child lived
    assert [(r["attempt"], r["outcome"]) for r in h.ledger()] == [("1", "done")]


def test_unrecorded_child_holding_the_run_lock_is_adopted(h):
    """The queue was SIGKILLed between launch and record (nothing can hold SIGKILL): no record,
    the launch write's preflight status, and a child that holds the run lock but has not
    written status yet."""
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    run_dir.mkdir(parents=True)
    write_status(
        run_dir, run_id=A, state="preflight", attempts=1, pid=None, launch_mono=time.monotonic(),
        launch_utc="2026-11-19T00:00:00.000Z", boot_id=current_boot_id(),
        susp_offset_start=suspend_offset(),
    )  # fmt: skip
    h.plans[A] = [{"lock": True, "delay_start": 0.5}]
    child = h.spawn(A)
    assert _wait_for(lambda: run_lock_held(run_dir))
    assert h.status(A)["state"] == "preflight"  # only the lock says it is alive
    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == []
    assert child.wait(timeout=10) == 0
    (entry,) = _history(h, A)
    assert (entry["attempt"], entry["cause"], entry["state"]) == (1, "ok", "done")
    assert [(r["attempt"], r["outcome"]) for r in h.ledger()] == [("1", "done")]


@pytest.mark.parametrize("state", [None, "interrupted", "queued", "blocked", "preflight"])
def test_foreign_run_lock_halts_and_writes_nothing(h, state):
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    run_dir.mkdir(parents=True)
    if state is not None:  # preflight: an attempt the queue already finished
        write_status(run_dir, run_id=A, state=state, attempts=1, history=[{"attempt": 1}])
    before = (run_dir / "status.json").read_bytes() if state else None
    h.hold_lock(run_dir)
    assert h.run(qf) == q.QUEUE_HALT
    assert h.launched == []
    after = (run_dir / "status.json").read_bytes() if (run_dir / "status.json").exists() else None
    assert after == before  # the lock holder is the run's writer: not a byte from the queue
    assert any("did not launch" in ln for ln in h.lines)


def test_run_lock_taken_during_preflight_halts_before_launch(h):
    qf = h.queue_file([_row(0, A)])

    def preflight(row):
        h.hold_lock(h.runs / row.run_id)  # a run started by hand meanwhile
        return []

    assert h.run(qf, preflight_fn=preflight) == q.QUEUE_HALT
    assert h.launched == []
    assert "attempts" not in h.status(A)  # stopped before the launch write


@pytest.mark.parametrize(
    ("status", "locked", "free"),
    [
        (_status("running", mono_s=900.0), q.ADOPT, q.RESTART),  # pid gone, lock still held
        (_status("running", mono_s=100.0), q.HANG_KILL, q.RESTART),
        (_status("preflight", attempts=2, history=[{"attempt": 1}], mono_s=900.0), q.ADOPT, q.PREFLIGHT),
        (_status("preflight", attempts=2, history=[{"attempt": 1}], mono_s=100.0), q.HANG_KILL, q.PREFLIGHT),
        (_status("preflight", attempts=1, history=[{"attempt": 1}]), q.LOCKED, q.PREFLIGHT),
        (_status("interrupted"), q.LOCKED, q.ATTEMPT_RULE),
        (_status("queued"), q.LOCKED, q.PREFLIGHT),
        (_status("blocked"), q.LOCKED, q.PREFLIGHT),
        (_status("done"), q.GC, q.GC),
        (_status("failed"), q.SKIP, q.SKIP),
    ],
)  # fmt: skip
def test_reconcile_treats_a_held_run_lock_as_alive(tmp_path, status, locked, free):
    run_dir = tmp_path / A
    run_dir.mkdir()
    write_status(run_dir, **status)
    kw = {"pid_alive": lambda p, s: False, "now_mono": NOW, "boot_id": BOOT}
    assert q.reconcile(run_dir, lock_held=lambda d: True, **kw) == locked
    assert q.reconcile(run_dir, lock_held=lambda d: False, **kw) == free
    empty = tmp_path / B
    empty.mkdir()
    assert q.reconcile(empty, lock_held=lambda d: True, **kw) == q.LOCKED  # no status.json


# --------------------------------------------------------------------------- recorded exits


def test_recorded_rc():
    assert q.recorded_rc({"state": "done", "exit_code": 1}) == 0
    assert q.recorded_rc({"state": "running", "exit_code": EXIT_IDENTITY}) == EXIT_IDENTITY
    assert q.recorded_rc({"state": "running", "exit_code": None}) is None
    assert q.recorded_rc({"state": "running", "exit_code": True}) is None
    assert q.recorded_rc({"state": "running"}) is None


@pytest.mark.parametrize("via", ["status", "record"])
def test_adopted_child_recorded_refusal_halts(h, via):
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    run_dir.mkdir(parents=True)
    mono = time.monotonic()
    write_status(
        run_dir, run_id=A, state="preflight", attempts=1, launch_mono=mono,
        launch_utc="2026-11-19T00:00:00.000Z", boot_id=current_boot_id(),
        susp_offset_start=suspend_offset(),
    )  # fmt: skip
    h.plans[A] = [
        {"sleep": 0.5, "rc": EXIT_PREFLIGHT, "exit_code": EXIT_PREFLIGHT,
         "exit_cause": "PREFLIGHT-FAIL PF02 HEAD moved"},
    ]  # fmt: skip
    p = h.spawn(A)
    if via == "record":
        record = {
            "run_id": A, "attempt": 1, "pgid": p.pid, "pgid_starttime": pid_starttime(p.pid),
            "boot_id": current_boot_id(), "launch_mono": mono,
            "launch_utc": "2026-11-19T00:00:00.000Z", "susp_offset_start": suspend_offset(),
        }  # fmt: skip
        (h.runs / q.RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    else:
        assert _wait_for(lambda: h.status(A)["state"] == "running")
    assert h.run(qf) == q.QUEUE_HALT
    assert h.launched == []  # a refusal never falls through to a relaunch
    st = h.status(A)
    assert (st["state"], st["cause"]) == ("blocked", "preflight")
    assert "PF02 HEAD moved" in st["blocked_reason"]
    assert [(r["attempt"], r["outcome"]) for r in h.ledger()] == [("1", "lost")]
    # No process rc was ever available, so the child's record is not a discrepancy to log.
    assert [e for e in h.events(A) if e["kind"] == "note"] == []


def test_child_recorded_done_wins_over_a_nonzero_exit(h):
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"process_rc": 1}]  # wrote done, then crashed in teardown
    assert h.run(qf) == q.QUEUE_OK
    (entry,) = _history(h, A)
    assert (entry["state"], entry["cause"], entry["rc"]) == ("done", "ok", 0)
    assert [(r["attempt"], r["outcome"]) for r in h.ledger()] == [("1", "done")]
    (note,) = [e for e in h.events(A) if e["kind"] == "note"]
    assert (note["what"], note["process_rc"], note["recorded_rc"]) == ("exit_discrepancy", 1, 0)
    assert h.launched == [A]


def test_launch_clears_the_previous_attempts_exit_record(h):
    qf = h.queue_file([_row(0, A)])
    run_dir = h.runs / A
    run_dir.mkdir(parents=True)
    h.budget.parent.mkdir(parents=True)
    budget.charge(
        h.budget, run_id=A, attempt=1, category="reserve/lost", wall_s=1.0, cuda_gpu_s=0.0,
        start_utc="s", end_utc="e", outcome="lost", code_commit=COMMIT,
    )  # fmt: skip
    # Attempt 1 was refused and recorded it; a human fixed the cause, so the row runs again.
    write_status(
        run_dir, run_id=A, state="blocked", attempts=1, history=[{"attempt": 1}],
        exit_code=EXIT_PREFLIGHT, exit_cause="PREFLIGHT-FAIL PF02 old",
    )  # fmt: skip
    h.plans[A] = [{"rc": 1}, {}]  # a crash that records nothing, then success
    assert h.run(qf) == q.QUEUE_OK
    second, third = _history(h, A)[1:]
    assert (second["attempt"], second["cause"], second["exit_cause"]) == (2, "crash", None)
    assert (third["attempt"], third["state"]) == (3, "done")


# --------------------------------------------------------------------------- minors


def test_group_is_emptied_before_the_queue_writes(h):
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"straggler": True}]
    assert h.run(qf) == q.QUEUE_OK
    grandchild = int((h.runs / A / "grandchild.pid").read_text())
    assert not pid_alive(grandchild, pid_starttime(grandchild) or -1)  # no waiting needed


def test_unreadable_status_does_not_stop_the_hang_clock(h):
    qf = h.queue_file([_row(0, A)])
    h.plans[A] = [{"garble": True, "sleep": 30}]
    t0 = time.monotonic()
    assert h.run(qf, hang_s=1.0) == q.QUEUE_HALT  # killed as hung; the bad file is a human's
    assert time.monotonic() - t0 < 10
    assert [e["kind"] for e in h.events(A)].count("hang_kill") == 1
    assert h.procs[0].wait(timeout=10) == -signal.SIGTERM
    assert any("last good beat" in ln for ln in h.lines)


def test_write_status_stamps_every_write(tmp_path):
    t0 = time.monotonic()
    st = write_status(tmp_path, run_id=A, state="running")
    assert t0 <= st["mono_s"] <= time.monotonic() and st["last_beat_utc"].endswith("Z")
    assert write_status(tmp_path, mono_s=5.0)["mono_s"] == 5.0  # an explicit value wins


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "[1, 2]",
        json.dumps({"run_id": A}),
        json.dumps({"run_id": A, "attempt": "x", "pgid": 1, "launch_mono": 1.0,
                    "susp_offset_start": 0.0}),
        json.dumps({"run_id": C, "attempt": 1, "pgid": 1, "launch_mono": 1.0,
                    "susp_offset_start": 0.0}),
    ],
)  # fmt: skip
def test_malformed_launch_record_halts(h, text):
    qf = h.queue_file([_row(0, A)])
    h.runs.mkdir(parents=True)
    (h.runs / q.RECORD_NAME).write_text(text, encoding="utf-8")
    assert h.run(qf) == q.QUEUE_HALT  # a message, not a traceback
    assert h.launched == []
    assert any("launch record" in ln and "halting" in ln for ln in h.lines)
    assert (h.runs / q.RECORD_NAME).read_text(encoding="utf-8") == text  # kept for the human


def test_relative_paths_resolve_against_the_repo_root(h, tmp_path, monkeypatch, capsys):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert q.repo_path(None, h.repo) is None
    assert q.repo_path(Path("/abs/x"), h.repo) == Path("/abs/x")
    assert q.repo_path("rr", h.repo) == h.repo / "rr"
    qf = h.queue_file([_row(0, A)])
    h.runs = h.repo / "rr"  # where the harness's launcher and readers look
    rc = q.run_queue(
        qf, launch=h.launch, repo_root=h.repo, runs_root=Path("rr"),
        budget_path=Path("ledger.csv"), poll_s=0.02, preflight_fn=lambda row: [],
        head=lambda root: COMMIT, sleep=h.sleeps.append, out=h.lines.append,
    )  # fmt: skip
    assert rc == q.QUEUE_OK
    assert h.status(A)["state"] == "done"
    assert (h.repo / "ledger.csv").is_file()
    assert not (elsewhere / "rr").exists() and not (elsewhere / "ledger.csv").exists()
    tool = _load_tool("status")
    monkeypatch.setattr(tool, "REPO_ROOT", h.repo)
    assert tool.main(["--queue", str(qf), "--runs-root", "rr"]) == 0
    assert capsys.readouterr().out.splitlines()[1].split()[:3] == ["0", A, "done"]


def test_run_default_reads_head_once_and_resolves_paths(tmp_path, monkeypatch):
    heads, got = [], {}
    monkeypatch.setattr(q, "git_head", lambda root: heads.append(root) or "e" * 40)

    def launcher(repo_root, commit, **kw):
        got["launcher"] = (commit, kw)
        return "LAUNCH"

    def run_queue(queue_csv, **kw):
        got["queue"] = kw
        return 0

    monkeypatch.setattr(q, "default_launcher", launcher)
    monkeypatch.setattr(q, "run_queue", run_queue)
    rc = q.run_default(
        Path("q.csv"), repo_root=tmp_path, device="cpu", runs_root=Path("rr"),
        data_root=Path("dd"), budget_path=Path("b.csv"), results_root=Path("root"),
    )  # fmt: skip
    assert rc == 0
    assert heads == [tmp_path]  # one read: env, PF02 and the HEAD-moved check share it
    assert got["launcher"] == (
        "e" * 40,
        {"device": "cpu", "data_root": tmp_path / "dd", "runs_root": tmp_path / "rr",
         "budget_path": tmp_path / "b.csv", "results_root": tmp_path / "root"},
    )  # fmt: skip
    assert got["queue"] == {
        "launch": "LAUNCH", "repo_root": tmp_path, "runs_root": tmp_path / "rr",
        "budget_path": tmp_path / "b.csv", "commit": "e" * 40, "results_root": tmp_path / "root",
    }  # fmt: skip
    q.run_default(Path("q.csv"), repo_root=tmp_path)  # no root: R21's None, forwarded as None
    assert got["launcher"][1]["results_root"] is None and got["queue"]["results_root"] is None


def test_given_start_commit_is_the_one_checked(h):
    qf = h.queue_file([_row(0, A)])
    assert h.run(qf, commit="e" * 40) == q.QUEUE_HALT  # head() says c..., the start was e...
    assert h.launched == []
    assert any("!= queue start commit" in ln for ln in h.lines)


# --------------------------------------------------------------------------- Phase 3 (Task 22)
# Evaluation actions, uncharged CPU rows, bench patterns, --root, the throughput halt.

T = "p2-forda-b1-jepa-s1"  # an Arm P grid final, seed 1: 17 rows (linear, kNN, retrieval)
T2 = "p2-forda-b1-jepa-s2"
SW = "p2-forda-b1-jepa-s0-lrA"  # an Arm P sweep point: a point record, never rows
LRSEL, CAP, P7 = "p2-lrsel-forda-b1-jepa", "p2-cap-forda-b1", "p7-reeval"
TIMEOUT_S = 900  # the guard on every wait for another process (the resume tests' convention)
NEVER = "never-created"  # the file a fake stage waits for until the test kills it


def _test_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The results_io tests' row builders: one source of valid rows for any grid run.
_RIO = _test_module("_queue_rio_rows", "tests/analysis/test_analysis_results_io.py")


def jepa_rows(run_id: str) -> list[dict[str, str]]:
    """Arm P seed >= 1 (a grid final or an anchor): linear, kNN, retrieval = 17 rows."""
    return _RIO.primary_set(run_id) + _RIO.retrieval_rows(run_id)


def plain_rows(run_id: str) -> list[dict[str, str]]:
    """Arm S or Arm R: linear and kNN = 15 rows."""
    return _RIO.primary_set(run_id)


def diverged_seed0_rows(run_id: str) -> list[dict[str, str]]:
    """The P seed-0 final whose continuation diverged (RD-C2, R15): 29 primary + 6 hfix rows."""
    attentive = _RIO.probe_rows(run_id, _RIO.VAL_A, _RIO.TEST, endpoint="attentive")
    return jepa_rows(run_id) + attentive + _RIO.diverged_hfix_rows(run_id)


def _cpu_row(order, run_id, depends_on=()):
    return _row(order, run_id, kind="bench", depends_on=depends_on, max_resumes=1,
                category=budget.UNCHARGED)  # fmt: skip


def _grid_row(order, run_id, depends_on=(), category="row4/ts-p"):
    return _row(order, run_id, depends_on=depends_on, category=category)


def _notes(h: Harness, run_id: str, what: str) -> list[dict]:
    return [e for e in h.events(run_id) if e["kind"] == "note" and e.get("what") == what]


def _dead(pid: int) -> bool:
    return not pid_alive(pid, pid_starttime(pid) or -1)


# ----------------------------------------------------------------- the queue file


def test_read_queue_p1a_unchanged():
    """X0.4, I3: the committed p1a.csv reads as committed. The max_resumes rule (bench 1, train
    3) is Task 23's queue_rows to write, not read_queue's to enforce: p1-rebench has 0 and 49
    train rows have 1."""
    rows = q.read_queue(P1A)
    assert len(rows) == 53
    assert {r.run_id: r.max_resumes for r in rows}["p1-rebench"] == 0
    assert sum(1 for r in rows if r.kind == "train" and r.max_resumes == 1) == 49
    assert all(q.bench_command(r.run_id).charged for r in rows if r.kind == "bench")
    assert budget.UNCHARGED not in {r.budget_category for r in rows}


@pytest.mark.parametrize(
    ("line", "match"),
    [
        (f"0,{LRSEL},bench,,1,uncharged", None),
        (f"0,{CAP},bench,,1,uncharged", None),
        (f"0,{P7},bench,,1,uncharged", None),
        ("0,p1-rebench,bench,,0,uncharged", "uncharged"),  # a GPU bench row is charged
        ("0,p1-evaltiming,bench,,1,uncharged", "uncharged"),
        (f"0,{T},train,,3,uncharged", "uncharged"),  # a train row holds the GPU slot
        (f"0,{LRSEL},bench,,1,reserve/tuning", None),  # any ledger category reads (it is unused)
        (f"0,{LRSEL},bench,,1,row99/bogus", "row99/bogus"),
        ("0,p2-audit,bench,,1,row13/eval", "no command"),  # R4: no per-phase audit row
        ("0,p6-lrsel-cifar100-b1-jepa,bench,,1,uncharged", "no command"),  # p[2-5] only
    ],
)
def test_read_queue_uncharged_only_for_cpu_bench(tmp_path, line, match):
    """R10, as the brief pins it: ``uncharged`` is accepted only on a bench row whose command is
    ``charged=False``; any other category must be a ledger category. A CPU-only row is never
    charged whatever it says (``test_uncharged_row_attempts_and_notes``); the grid writer gives
    it ``uncharged``. An unknown bench id is refused when the file is read."""
    path = tmp_path / "q.csv"
    path.write_text(GOOD_HEADER + line + "\n", encoding="utf-8")
    if match is None:
        (row,) = q.read_queue(path)
        assert row.budget_category == line.rsplit(",", 1)[1]
        assert q.bench_command(row.run_id).charged is False and q.is_uncharged(row)
    else:
        with pytest.raises(ValueError, match=match):
            q.read_queue(path)


@pytest.mark.parametrize(
    "variant",
    [
        {"swaps": {"sc35": "sc35b"}},
        {"swaps": {"sc35": "sc35b"}, "dropped": "adult", "sweep_points": 3},
    ],
    ids=["l0", "l1_3pt"],
)
def test_generated_queues_valid(tmp_path, variant):
    """I5 (moved from Task 23): every P2-P7 queue that ``write_grid`` writes (a synthetic G3
    record, ``fixtures.grid_g3``) reads back with read_queue, row for row as ``queue_rows`` made
    it. Its CPU rows, exactly, are uncharged with max_resumes 1 (X1, R10; 06 section 8.1); every
    train row has its frozen config on disk."""
    g3 = synthetic_g3(**variant)
    out, results = tmp_path / "configs", tmp_path / "results"
    write_grid(g3, out_root=out, results_root=results)
    runs = grid_runs(g3)
    written = sorted(p.name for p in (out / "queues").iterdir())
    assert written == [f"{phase}a.csv" for phase in ("p2", "p3", "p4", "p5", "p6", "p7")]
    for name in written:
        phase = name[:2]
        rows = q.read_queue(out / "queues" / name)
        assert rows, name
        assert [(r.run_id, r.kind, ";".join(r.depends_on), str(r.max_resumes), r.budget_category)
                for r in rows] == [
            (r["run_id"], r["kind"], r["depends_on"], r["max_resumes"], r["budget_category"])
            for r in queue_rows(phase, runs.get(phase, {}))
        ], name  # fmt: skip
        for row in rows:
            assert (row.budget_category == budget.UNCHARGED) == q.is_uncharged(row), row
            assert row.max_resumes == (1 if row.kind == "bench" else 3), row
            if row.kind == "train":
                assert (out / "runs" / f"{row.run_id}.yaml").is_file(), row
    p7 = q.read_queue(out / "queues" / "p7a.csv")
    assert p7 == [q.QueueRow(0, P7, "bench", (), 1, budget.UNCHARGED)]


# ----------------------------------------------------------------- bench commands and argv


def test_bench_regex_lookup():
    """R11, D G-12: the CPU rows are found by pattern (flags --root and --runs-root, never
    charged); the P1 dictionary is looked up first and is Phase 2's, byte for byte. Each pattern
    builds its BenchCommand from the match (the brief's interface). R-T22b: p7-reeval's timeout
    is 1.5 x the plan's 7 h upper CPU-stage total; every other bench row keeps BENCH_TIMEOUT_S."""
    sweep = ("python", "-I", "-m", "jepa_mu.runner.sweep")
    ops = frozenset({"--root", "--runs-root"})
    want = {
        LRSEL: (*sweep, "lrsel", LRSEL),
        "p5-lrsel-helena-b3-sup": (*sweep, "lrsel", "p5-lrsel-helena-b3-sup"),
        "p3-cap-audiomnist-b2": (*sweep, "cap", "p3-cap-audiomnist-b2"),
        P7: ("python", "-I", "-m", "jepa_mu.eval.stage", "reeval", "--phase", "p7"),
    }
    assert q.P7_REEVAL_TIMEOUT_S == 37800.0 == 1.5 * 7 * 3600
    for rid, argv in want.items():
        timeout = q.P7_REEVAL_TIMEOUT_S if rid == P7 else q.BENCH_TIMEOUT_S
        cmd = q.BenchCommand(argv, ops, charged=False, timeout_s=timeout)
        assert q.bench_command(rid) == cmd, rid
        assert [make(m) for p, make in q.BENCH_PATTERNS if (m := p.fullmatch(rid))] == [cmd]
        assert q._BENCH_ID_RE.fullmatch(rid)
    unknown = (
        "p6-lrsel-cifar100-b1-jepa", "p1-lrsel-forda-b1-jepa", "p2-lrsel-forda-b4-jepa",
        "p2-lrsel-forda-b1-rand", "p2-cap-forda-b1-jepa", "p7-reeval-x", "p6-reeval",
        "p2-audit", "p1-otherbench",
    )  # fmt: skip
    for rid in unknown:
        assert q.bench_command(rid) is None, rid
        with pytest.raises(ValueError, match="no command"):
            q.child_command(_row(0, rid, kind="bench"))
    assert [p.pattern for p, _ in q.BENCH_PATTERNS] == [
        r"^p[2-5]-lrsel-([a-z0-9]+)-(b[123])-(jepa|sup)$",
        r"^p[2-5]-cap-([a-z0-9]+)-(b[123])$",
        r"^p7-reeval$",
    ]
    assert q.BENCH_COMMANDS == {
        "p1-rebench": q.BenchCommand(
            ("python", "-I", "tools/thermal_rebench.py", "--i-confirm-gpu"), frozenset({"--budget"})
        ),
        "p1-evaltiming": q.BenchCommand(
            ("python", "-I", "tools/eval_timing.py", "--i-confirm-gpu"),
            frozenset({"--device", "--data-root", "--runs-root"}),
        ),
    }
    assert all(q.bench_command(k) is v and v.charged for k, v in q.BENCH_COMMANDS.items())
    assert all(v.timeout_s == q.BENCH_TIMEOUT_S for v in q.BENCH_COMMANDS.values())


def test_bench_row_hangs_on_its_commands_timeout(h, monkeypatch):
    """R-T22b: a bench row writes no heartbeat, so it is hung once it outlives its own command's
    timeout_s. Here p7-reeval's is cut to 1 s: its first attempt is killed as hung and retried;
    the lrsel row beside it, at BENCH_TIMEOUT_S, outlives that 1 s untouched."""
    pattern, make = q.BENCH_PATTERNS[2]
    assert pattern.fullmatch(P7)
    short = (pattern, lambda m: dataclasses.replace(make(m), timeout_s=1.0))
    monkeypatch.setattr(q, "BENCH_PATTERNS", (*q.BENCH_PATTERNS[:2], short))
    h.plans[P7] = [{"silent": True, "sleep": 60}, {"silent": True}]
    h.plans[LRSEL] = [{"silent": True, "sleep": 1.5}]
    assert h.run(h.queue_file([_cpu_row(0, P7), _cpu_row(1, LRSEL)])) == q.QUEUE_OK
    first, second = _history(h, P7)
    assert (first["cause"], second["state"]) == ("hang", "done")
    (entry,) = _history(h, LRSEL)
    assert (entry["state"], entry["cause"]) == ("done", "ok") and entry["wall_s"] > 1.0
    assert h.launched == [P7, P7, LRSEL]


def _phase2_argv(row, *, device=None, data_root=None, runs_root=None, budget_path=None):
    """Phase 2's child_command (08dcc0b), restated: the argv every P1 row keeps (X0.4, R21)."""
    bench = {
        "p1-rebench": (("python", "-I", "tools/thermal_rebench.py", "--i-confirm-gpu"),
                       {"--budget"}),
        "p1-evaltiming": (("python", "-I", "tools/eval_timing.py", "--i-confirm-gpu"),
                          {"--device", "--data-root", "--runs-root"}),
    }  # fmt: skip
    if row.kind == "bench":
        tail, accepted = bench[row.run_id]
    else:
        tail = ("python", "-I", "-m", "jepa_mu.runner.run", row.run_id)
        accepted = {"--device", "--data-root", "--runs-root"}
    argv = ["uv", "run", "--frozen", "--offline", "--no-sync", *tail]
    for flag, v in (("--device", device), ("--data-root", data_root),
                    ("--runs-root", runs_root), ("--budget", budget_path)):  # fmt: skip
        if flag in accepted and v is not None:
            argv += [flag, str(v)]
    return argv


def test_child_command_root():
    """R21: with a root, a train row and every charged=False pattern get --root (and --runs-root);
    a P1 bench row gets exactly the flags it gets today. With none, every committed P1 row's argv
    is Phase 2's, byte for byte."""
    ops = {"device": "cpu", "data_root": Path("/d"), "runs_root": Path("/r"),
           "budget_path": Path("/b")}  # fmt: skip
    root = Path("/scratch/root")
    train = q.child_command(_grid_row(5, T), **ops, results_root=root)
    assert train[5:] == ["python", "-I", "-m", "jepa_mu.runner.run", T, "--device", "cpu",
                         "--data-root", "/d", "--runs-root", "/r", "--root", "/scratch/root"]  # fmt: skip
    lrsel = q.child_command(_cpu_row(4, LRSEL), **ops, results_root=root)
    assert lrsel[5:] == ["python", "-I", "-m", "jepa_mu.runner.sweep", "lrsel", LRSEL,
                         "--runs-root", "/r", "--root", "/scratch/root"]  # fmt: skip
    p7 = q.child_command(_cpu_row(9, P7), **ops, results_root=root)
    assert p7[5:] == ["python", "-I", "-m", "jepa_mu.eval.stage", "reeval", "--phase", "p7",
                      "--runs-root", "/r", "--root", "/scratch/root"]  # fmt: skip
    rebench = q.child_command(_row(0, "p1-rebench", kind="bench"), **ops, results_root=root)
    assert rebench[5:] == ["python", "-I", "tools/thermal_rebench.py", "--i-confirm-gpu",
                           "--budget", "/b"]  # fmt: skip
    evaltiming = _row(3, "p1-evaltiming", kind="bench")
    assert q.child_command(evaltiming, **ops, results_root=root) == _phase2_argv(evaltiming, **ops)
    assert q.child_command(_cpu_row(4, LRSEL))[5:] == lrsel[5:11]  # nothing set, nothing passed
    combos = itertools.product((None, "cpu", "cuda"), (None, Path("/d")), (None, Path("/r")),
                               (None, Path("/b")))  # fmt: skip
    combos = list(combos)
    for row in q.read_queue(P1A):
        for device, data_root, runs_root, budget_path in combos:
            kw = {"device": device, "data_root": data_root, "runs_root": runs_root,
                  "budget_path": budget_path}  # fmt: skip
            assert q.child_command(row, **kw) == _phase2_argv(row, **kw), (row.run_id, kw)
            assert q.child_command(row, **kw, results_root=None) == _phase2_argv(row, **kw)


class _FakePopen:
    """Records ``subprocess.Popen``'s argv and keyword arguments; starts nothing. The tests
    monkeypatch a fresh ``calls`` list in."""

    calls: list = None

    def __init__(self, argv, **kw):
        type(self).calls.append((list(argv), kw))
        self.pid = 0


def test_uncharged_env_hides_gpu(tmp_path, monkeypatch):
    """X1: a CPU-only row runs under child_env(device="cpu") whatever the queue's device, so it
    never sees the GPU; a train row and a P1 bench row keep the queue's environment."""
    monkeypatch.setattr(_FakePopen, "calls", [])
    monkeypatch.setattr(q.subprocess, "Popen", _FakePopen)
    runs, root = tmp_path / "runs", tmp_path / "root"
    rows = [_cpu_row(0, LRSEL), _cpu_row(1, CAP), _cpu_row(2, P7), _grid_row(3, T),
            _row(4, "p1-rebench", kind="bench", category="row3/rebench")]  # fmt: skip
    for row in rows:
        (runs / row.run_id).mkdir(parents=True)
    launch = q.default_launcher(tmp_path, COMMIT, device="cuda", runs_root=runs, results_root=root)
    for row in rows:
        launch(row)
    envs = [kw["env"] for _, kw in _FakePopen.calls]
    assert [e.get("CUDA_VISIBLE_DEVICES") for e in envs] == ["", "", "", None, None]
    assert envs[0] == q.child_env(COMMIT, device="cpu")
    assert envs[3] == q.child_env(COMMIT, device="cuda")
    assert all(kw["start_new_session"] for _, kw in _FakePopen.calls)  # rows: their own group
    lrsel_argv, _ = _FakePopen.calls[0]
    assert lrsel_argv[-4:] == ["--runs-root", str(runs), "--root", str(root)]
    train_argv, _ = _FakePopen.calls[3]
    assert train_argv[-6:] == ["--device", "cuda", "--runs-root", str(runs), "--root", str(root)]


def test_cpu_stage_env(tmp_path, monkeypatch):
    """RE_EVAL: ``nice -n 10`` + ``eval.stage cpu RUN_DIR [--root ROOT]`` (R6) under
    cpu_stage_env: the GPU hidden and the probe threads pinned to CPU_PROBE_THREADS = 4. The
    default launcher starts it in the queue's own process group, never a new session."""
    assert CPU_PROBE_THREADS == 4
    environ = {"HOME": "/h", "PATH": "/p", "SECRET": "x"}
    env = q.cpu_stage_env(COMMIT, environ=environ)
    threads = {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
    assert env == {**q.child_env(COMMIT, device="cpu", environ=environ), **threads}
    assert env["CUDA_VISIBLE_DEVICES"] == "" and "SECRET" not in env
    run_dir = tmp_path / "runs" / T
    assert q.stage_command(run_dir) == ["nice", "-n", "10", sys.executable, "-I", "-m",
                                        "jepa_mu.eval.stage", "cpu", str(run_dir)]  # fmt: skip
    root = tmp_path / "root"
    with_root = q.stage_command(run_dir, results_root=root)
    assert with_root == [*q.stage_command(run_dir), "--root", str(root)]
    monkeypatch.setattr(_FakePopen, "calls", [])
    monkeypatch.setattr(q.subprocess, "Popen", _FakePopen)
    run_dir.mkdir(parents=True)
    q.default_stage_launcher(tmp_path, COMMIT, results_root=root)(run_dir)
    ((argv, kw),) = _FakePopen.calls
    assert argv == with_root
    assert kw["env"] == q.cpu_stage_env(COMMIT) and kw["cwd"] == tmp_path
    assert not kw.get("start_new_session", False)  # it dies with a SIGKILLed queue group
    assert kw["stdin"] == subprocess.DEVNULL and (run_dir / q.STAGE_LOG).is_file()


def test_stop_stage_sigterm_reaches_the_python_stage(tmp_path):
    """Review M8 (parked item b): the CPU stage is ``nice -n 10`` + the queue's own interpreter,
    with no ``uv run`` between (``nice`` execs it), so ``stop_stage``'s SIGTERM to the stage's pid
    reaches Python itself, whatever uv version is installed. A scratch stage started with the
    real command's prefix catches it and writes a marker."""
    argv = q.stage_command(tmp_path / "run")
    prefix = argv[: argv.index("-m")]
    assert prefix == ["nice", "-n", str(q.STAGE_NICE), sys.executable, "-I"]
    marker, ready = tmp_path / "term", tmp_path / "ready"
    script = tmp_path / "stage.py"
    script.write_text(
        "import pathlib, signal, sys, time\n"
        "def term(signum, frame):\n"
        f"    pathlib.Path({str(marker)!r}).write_text('SIGTERM')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, term)\n"
        f"pathlib.Path({str(ready)!r}).write_text('ready')\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen([*prefix, str(script)])
    try:
        deadline = time.monotonic() + 30.0
        while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert ready.exists(), "the scratch stage never started"
        said = []
        queue = dataclasses.make_dataclass("Q", ["stage_timeout_s", "term_grace_s", "say"])(
            1.0, 20.0, lambda run_id, msg: said.append(msg)
        )
        assert q._Queue.stop_stage(queue, _row(0, T), proc) == 0  # its handler's exit, no SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert marker.read_text() == "SIGTERM"
    assert said and f"SIGTERM to pid {proc.pid}" in said[0] and "SIGKILL sent" not in said


def test_runqueue_cpu_needs_scratch_root(tmp_path, capsys):
    """R21: ``--device cpu`` with the default root (or any spelling of the repository) exits 2,
    as with the real ledger: a CPU queue must not write results/ or configs/derived/. With a
    scratch --root and --budget it proceeds, and the root reaches run_queue as results_root."""
    tool = _load_tool("runqueue")

    def no_exec(*a):
        raise AssertionError("must not re-exec a refused queue")

    def no_run(*a, **kw):
        raise AssertionError("must not run a refused queue")

    base = ["--queue", str(P1A), "--lid", "allow", "--device", "cpu",
            "--budget", str(tmp_path / "budget.csv")]  # fmt: skip
    for extra in ([], ["--root", str(REPO)], ["--root", "."], ["--root", "results/.."]):
        capsys.readouterr()
        rc = tool.main([*base, *extra], environ={}, which=lambda n: "/x", execvpe=no_exec,
                       run=no_run)  # fmt: skip
        err = capsys.readouterr().err
        assert rc == 2, extra
        assert "--root" in err and "results" in err and "scratch" in err
    calls = []

    def fake_run(queue_csv, **kw):
        calls.append(kw)
        return 0

    env = {"JEPA_MU_INHIBITED": "1"}
    assert tool.main([*base, "--root", str(tmp_path / "root")], environ=env, run=fake_run) == 0
    cuda = ["--queue", str(P1A), "--lid", "allow", "--device", "cuda"]
    assert tool.main(cuda, environ=env, run=fake_run) == 0
    assert [kw["results_root"] for kw in calls] == [tmp_path / "root", None]


def test_runqueue_cuda_refuses_any_root(tmp_path, capsys):
    """T21 review (b): runner.run refuses --root on CUDA (exit 2), so a CUDA queue with any
    --root, the repository's own spelling included, would block every train row. The tool
    refuses it up front, before the inhibitor re-exec and before any queue runs."""
    tool = _load_tool("runqueue")

    def no_exec(*a):
        raise AssertionError("must not re-exec a refused queue")

    def no_run(*a, **kw):
        raise AssertionError("must not run a refused queue")

    cuda = ["--queue", str(P1A), "--lid", "allow", "--device", "cuda"]
    for root in (str(tmp_path / "root"), str(REPO), "."):
        capsys.readouterr()
        rc = tool.main([*cuda, "--root", root], environ={}, which=lambda n: "/x",
                       execvpe=no_exec, run=no_run)  # fmt: skip
        assert rc == 2, root
        assert "refusing --root with --device cuda" in capsys.readouterr().err


def test_runqueue_refuses_a_foreign_interpreter(capsys):
    """Final re-review N1: since M8 the CPU stage runs the queue's own interpreter, and PF06
    checks only the preflight's and the train child's, so a queue started outside the repo
    venv would evaluate with other packages. The tool refuses it before anything runs; the
    repo venv itself (this test's interpreter) is not refused."""
    tool = _load_tool("runqueue")

    def no_exec(*a):
        raise AssertionError("must not re-exec a refused queue")

    def no_run(*a, **kw):
        raise AssertionError("must not run a refused queue")

    cuda = ["--queue", str(P1A), "--lid", "allow", "--device", "cuda"]
    rc = tool.main(cuda, environ={}, which=lambda n: "/x", execvpe=no_exec, run=no_run,
                   prefix="/usr")  # fmt: skip
    assert rc == 2
    assert "refusing to run the queue under /usr" in capsys.readouterr().err
    assert Path(sys.prefix).resolve() == (REPO / ".venv").resolve()  # the default passes


# ----------------------------------------------------------------- rows_state and reconcile


def test_rows_state_reads_a_dropped_attentive_bit(tmp_path):
    """Minor 1 (RD-C6): a P seed-0 final that ladder item 2 re-emitted expects no attentive rows,
    so its 17 rows and the 6 empty hfix rows of a diverged continuation complete it. Read with
    the bit the grid froze (true), the same rows leave its 12 attentive slots missing."""
    root, runs = make_root(tmp_path / "root"), tmp_path / "runs"
    p0 = "p2-forda-b1-jepa-s0"
    grid_config(root, p0, amendment=2, attentive=False)
    (runs / p0).mkdir(parents=True)
    (runs / p0 / "train_summary.json").write_text(summary(hfix_path=None), encoding="utf-8")
    rio.stage_rows(runs / p0, jepa_rows(p0) + _RIO.diverged_hfix_rows(p0))
    rio.commit_staged(runs / p0, root / "results" / "results.csv")
    row = _grid_row(0, p0)
    assert q.rows_state(runs / p0, row, root=root) == "committed"
    grid_config(root, p0)  # the run as the grid froze it
    assert q.rows_state(runs / p0, row, root=root) == "missing"


def test_rows_state_contract(tmp_path):
    """R9, I2: one case per kind and state, through make_rows_state (the reconcile seam)."""
    root, runs = make_root(tmp_path / "root"), tmp_path / "runs"
    p0, s3, r0 = "p2-forda-b1-jepa-s0", "p2-forda-b1-sup-s3", "p2-forda-b1-rand-s0"
    a6 = "p6-cifar100-b1-jepa-s1"
    grid = (T, p0, s3, r0, a6, SW)
    for rid in grid:
        grid_config(root, rid)
        (runs / rid).mkdir(parents=True)
    rows = [_grid_row(i, rid) for i, rid in enumerate(grid)] + [
        _row(10, A), _cpu_row(11, LRSEL), _cpu_row(12, CAP), _cpu_row(13, P7),
        _row(14, "p1-rebench", kind="bench", max_resumes=0, category="row3/rebench"),
    ]  # fmt: skip
    rs = q.make_rows_state({r.run_id: r for r in rows}, root=root)
    results = root / "results" / "results.csv"

    def commit(rid, batch):
        rio.stage_rows(runs / rid, batch)
        rio.commit_staged(runs / rid, results)

    # A final: nothing yet -> missing; staged -> staged; partly committed -> missing; all in ->
    # committed (rows.csv stays on disk, but every row of it is in results.csv).
    assert rs(runs / T) == "missing"
    rio.stage_rows(runs / T, _RIO.primary_set(T))
    assert rs(runs / T) == "staged"
    rio.commit_staged(runs / T, results)
    assert rs(runs / T) == "missing"  # linear + kNN in; the 2 retrieval rows still expected
    rio.stage_rows(runs / T, jepa_rows(T))
    assert rs(runs / T) == "staged"  # 2 of its rows are not in results.csv yet
    rio.commit_staged(runs / T, results)
    assert rs(runs / T) == "committed"
    assert q.rows_state(runs / T, rows[0], root=root) == "committed"
    # Arm S, Arm R and an anchor, each against its own expected set.
    for rid, batch in ((s3, plain_rows(s3)), (r0, plain_rows(r0)), (a6, jepa_rows(a6))):
        assert rs(runs / rid) == "missing", rid
        commit(rid, batch)
        assert rs(runs / rid) == "committed", rid
    # I2, RD-C2: seed 0 diverged with no hfix.pt, as its summary says; 6 empty hfix rows complete
    # it. Read as a finished continuation instead, its 9 val + 3 test hfix rows are missing.
    (runs / p0 / "train_summary.json").write_text(summary(hfix_path=None), encoding="utf-8")
    commit(p0, diverged_seed0_rows(p0))
    assert rs(runs / p0) == "committed"
    (runs / p0 / "train_summary.json").write_text(summary(hfix_path="hfix.pt"), encoding="utf-8")
    assert rs(runs / p0) == "missing"
    # A sweep point: its point record, never rows.
    assert rs(runs / SW) == "missing"
    (runs / SW / "eval").mkdir()
    (runs / SW / "eval" / "sweep_point.json").write_text("{}", encoding="utf-8")
    assert rs(runs / SW) == "committed"
    # P1 and bench rows: none, and nothing is read (this root holds no P1 config).
    for rid in (A, LRSEL, CAP, P7, "p1-rebench"):
        assert rs(runs / rid) == "none", rid


def test_reconcile_evaluating_dead_staged_reruns(h, tmp_path):
    """The table edit: evaluating + dead + staged is RE_EVAL (re-run the stage: the dead child
    may have staged before its GPU work finished), not COMMIT_STAGED; done + staged still is. A
    row blocked after its exit 0 (throughput, a failed stage) reconciles as done.

    Through the queue: the dead attempt is finished (a crash), the stale rows.csv is set aside
    (renamed, never committed, never deleted), the run is relaunched to finish its GPU stage, and
    after its exit 0 the CPU stage runs again."""
    run_dir = tmp_path / A
    run_dir.mkdir()
    write_status(run_dir, **_status("evaluating", mono_s=900.0))
    kw = {"pid_alive": lambda p, s: False, "now_mono": NOW, "boot_id": BOOT}
    assert q.reconcile(run_dir, rows_state=lambda d: "staged", **kw) == q.RE_EVAL
    for rs in ("missing", "committed", "none"):
        assert q.reconcile(run_dir, rows_state=lambda d, rs=rs: rs, **kw) == q.RESTART
    for st in ({"state": "done"}, {"state": "blocked", "cause": "re_eval"}):
        write_status(run_dir, **st)
        assert q.reconcile(run_dir, rows_state=lambda d: "staged", **kw) == q.COMMIT_STAGED
        assert q.reconcile(run_dir, rows_state=lambda d: "missing", **kw) == q.RE_EVAL
        assert q.reconcile(run_dir, rows_state=lambda d: "committed", **kw) == q.GC
    write_status(run_dir, state="blocked", cause="usage")  # a refusal: still a human's
    assert q.reconcile(run_dir, rows_state=lambda d: "missing", **kw) == q.PREFLIGHT

    grid_config(h.grid_root(), T)
    tdir = h.runs / T
    (tdir / "ckpt").mkdir(parents=True)
    (tdir / "ckpt" / "last.pt").write_bytes(b"x")
    rio.stage_rows(tdir, jepa_rows(T))
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    now = time.monotonic()
    write_status(
        tdir, run_id=T, state="evaluating", pid=dead.pid, pid_starttime=1,
        boot_id=current_boot_id(), attempts=1, launch_mono=now - 50.0,
        launch_utc="2026-11-19T00:00:00.000Z", mono_s=now - 20.0,
        susp_offset_start=suspend_offset(), ckpt_step=10, ckpt_step_max=10,
    )  # fmt: skip
    h.plans[T] = [{"files": {"train_summary.json": summary()}}]
    h.stage_plans[T] = [{"rows": h.rows_file(T, jepa_rows(T))}]
    assert h.run(h.queue_file([_grid_row(0, T)])) == q.QUEUE_OK
    first, second = _history(h, T)
    assert (first["attempt"], first["cause"], first["state"]) == (1, "crash", "interrupted")
    assert (second["attempt"], second["state"]) == (2, "done")
    assert h.launched == [T] and h.staged == [T]  # relaunched once; the stage re-run once
    assert (tdir / "rows.stale-a1.csv").is_file()
    assert _notes(h, T, "stale_rows_set_aside")
    assert h.status(T)["state"] == "gc" and len(h.results()) == 17


def test_stale_rows_set_aside_on_every_relaunch(h):
    """Minor 4: a grid run relaunched with uncommitted rows.csv has it set aside first, whatever
    finished its attempt. Here: the launch record of a SIGKILLed queue (T's child died after
    staging), and a crash the queue watched (T2's child staged, then exited 1). The rows are
    renamed, never committed or deleted, and the stage re-makes them after the exit 0."""
    root = h.grid_root()
    for rid in (T, T2):
        grid_config(root, rid)
        h.stage_plans[rid] = [{"rows": h.rows_file(rid, jepa_rows(rid))}]
    tdir = h.runs / T
    tdir.mkdir(parents=True)
    rio.stage_rows(tdir, jepa_rows(T))
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    now, boot, susp = time.monotonic(), current_boot_id(), suspend_offset()
    when = "2026-11-19T00:00:00.000Z"
    write_status(
        tdir, run_id=T, state="evaluating", pid=dead.pid, pid_starttime=1, boot_id=boot,
        attempts=1, launch_mono=now - 50.0, launch_utc=when, mono_s=now - 20.0,
        susp_offset_start=susp,
    )  # fmt: skip
    record = {
        "run_id": T, "attempt": 1, "pgid": dead.pid, "pgid_starttime": 1, "boot_id": boot,
        "launch_mono": now - 50.0, "launch_utc": when, "susp_offset_start": susp,
    }  # fmt: skip
    (h.runs / q.RECORD_NAME).write_text(json.dumps(record), encoding="utf-8")
    scratch = h.tmp / "elsewhere" / T2  # stage_rows wants a directory named for the run
    scratch.mkdir(parents=True)
    rio.stage_rows(scratch, jepa_rows(T2))
    t2_rows = (scratch / rio.STAGED).read_text(encoding="utf-8")
    h.plans[T] = [{"files": {"train_summary.json": summary()}}]
    h.plans[T2] = [{"files": {rio.STAGED: t2_rows}, "rc": 1}, {"files": h.plans[T][0]["files"]}]
    assert h.run(h.queue_file([_grid_row(0, T), _grid_row(1, T2)])) == q.QUEUE_OK
    assert h.launched == [T, T2, T2] and h.staged == [T, T2]
    for rid in (T, T2):
        first, second = _history(h, rid)
        assert (first["attempt"], first["state"], second["state"]) == (1, "interrupted", "done")
        (note,) = _notes(h, rid, "stale_rows_set_aside")
        assert (note["path"], note["attempt"]) == ("rows.stale-a1.csv", 1)
        assert h.status(rid)["state"] == "gc"
    assert (h.runs / T2 / "rows.stale-a1.csv").read_text(encoding="utf-8") == t2_rows
    assert len(h.results()) == 34


# ----------------------------------------------------------------- the evaluation actions


def test_reeval_commit_gc_order_and_restart(h):
    """RE_EVAL -> COMMIT_STAGED -> GC. A queue SIGKILLed after its stage staged the rows commits
    them and then collects the run on restart, without a second stage; a sweep point gets its
    record and is never collected. Collecting the final also drops its training checkpoints
    (user decision §9.6); the sweep point keeps its ``ckpt/last.pt``."""
    grid_config(h.grid_root(), SW)
    grid_config(h.root, T)
    cache = {"features/primary/train.npy": "x", "features/primary/meta.json": "{}"}
    weights = {"init.pt": "i", "primary.pt": "p", "ckpt/last.pt": "last", "ckpt/prev.pt": "prev"}
    qf = h.queue_file([_grid_row(0, SW, category="reserve/tuning"), _grid_row(1, T)])
    h.plans[SW] = [{"files": {"train_summary.json": summary(), **cache, **weights}}]
    h.plans[T] = [
        {"files": {"train_summary.json": summary(), **cache, **weights, "ckpt/best.pt": "best"}}
    ]
    h.stage_plans[SW] = [{"point": True}]
    h.stage_plans[T] = [{"rows": h.rows_file(T, jepa_rows(T)), "wait_for": str(h.tmp / NEVER)}]
    queue = h.driver(qf)
    staged = h.runs / T / rio.STAGED
    assert _wait_for(lambda: staged.exists() or queue.poll() is not None, TIMEOUT_S), h.driver_log()
    assert queue.poll() is None, h.driver_log()
    stage = json.loads((h.runs / T / "fake_stage.json").read_text())
    os.killpg(queue.pid, signal.SIGKILL)  # after staging, before COMMIT_STAGED
    assert queue.wait(timeout=60) == -signal.SIGKILL
    assert _wait_for(lambda: _dead(stage["pid"]), 60)
    assert h.status(T)["state"] == "done" and h.results() == []

    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == [] and h.staged == []  # done; the staged rows committed, no new stage
    assert (h.runs / T / "fake_stage_launches").read_text() == "1"
    kinds = [(e["kind"], e.get("what")) for e in h.events(T)]
    assert kinds.index(("note", "commit_staged")) < kinds.index(("gc", None))
    assert h.status(T)["state"] == "gc" and len(h.results()) == 17
    assert not (h.runs / T / "features/primary/train.npy").exists()
    assert (h.runs / T / "features/primary/meta.json").exists()  # gc keeps the meta
    assert sorted(p.name for p in (h.runs / T / "ckpt").iterdir()) == []  # §9.6
    assert (h.runs / T / "init.pt").exists() and (h.runs / T / "primary.pt").exists()
    (gc,) = [e for e in h.events(T) if e["kind"] == "gc"]
    assert gc["paths"][-3:] == ["ckpt/last.pt", "ckpt/best.pt", "ckpt/prev.pt"]
    assert gc["bytes"] == len("last") + len("best") + len("prev")
    assert h.status(SW)["state"] == "done"  # a sweep is never collected
    assert (h.runs / SW / "eval" / "sweep_point.json").exists()
    assert (h.runs / SW / "features/primary/train.npy").exists()
    assert (h.runs / SW / "ckpt" / "last.pt").exists()  # §9.6 does not reach sweep points
    assert "gc" not in [e["kind"] for e in h.events(SW)]


def test_gc_refusal_blocks_and_halts(h):
    """A checkpoint the collection rule refuses (here ``ckpt/last.pt``, a symlink out of the run)
    blocks the row with cause ``gc`` and halts, as a failed ``GC`` does. Nothing is deleted: the
    link's target, the arrays and the other checkpoints survive, and the row stays uncollected."""
    grid_config(h.grid_root(), T)
    run_dir = h.done_run(T)
    rio.stage_rows(run_dir, jepa_rows(T))
    rio.commit_staged(run_dir, h.root / "results" / "results.csv")
    (run_dir / "features" / "primary").mkdir(parents=True)
    (run_dir / "features" / "primary" / "train.npy").write_text("x")
    (run_dir / "ckpt").mkdir()
    (run_dir / "ckpt" / "best.pt").write_text("best")
    target = h.tmp / "elsewhere.pt"
    target.write_text("precious")
    (run_dir / "ckpt" / "last.pt").symlink_to(target)
    assert h.run(h.queue_file([_grid_row(0, T), _row(1, B)])) == q.QUEUE_HALT
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "gc")
    assert st["blocked_reason"].startswith("gc refused: ") and "last.pt" in st["blocked_reason"]
    assert h.launched == []
    assert target.read_text() == "precious" and (run_dir / "ckpt" / "best.pt").exists()
    assert (run_dir / "features" / "primary" / "train.npy").exists()
    assert "gc" not in [e["kind"] for e in h.events(T)]


def test_reeval_failure_blocks_and_halts(h):
    """A non-zero stage exit blocks the row (cause re_eval) and halts; no later row launches.
    The restart is the human's go-ahead: the run's training is done, so it is never relaunched;
    its stage is retried."""
    grid_config(h.grid_root(), T)
    qf = h.queue_file([_grid_row(0, T), _row(1, B)])
    h.plans[T] = [{"files": {"train_summary.json": summary()}}]
    h.stage_plans[T] = [{"rc": 1}, {"rows": h.rows_file(T, jepa_rows(T))}]
    assert h.run(qf) == q.QUEUE_HALT
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "re_eval")
    assert "exited 1" in st["blocked_reason"] and q.STAGE_LOG in st["blocked_reason"]
    assert h.launched == [T] and h.staged == [T]
    assert _history(h, T)[-1]["state"] == "done"  # the attempt itself stays done

    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == [T, B] and h.staged == [T, T]
    assert h.status(T)["state"] == "gc" and len(h.results()) == 17
    assert [(r["run_id"], r["attempt"]) for r in h.ledger()] == [(T, "1"), (B, "1")]
    assert _notes(h, T, "unblocked")


def test_stage_in_its_own_session_is_refused(h):
    """The stage must stay in the queue's process group, or a SIGKILLed queue would leave it
    running beside the next one: a launcher that starts a session is refused, its child killed."""
    grid_config(h.grid_root(), T)
    h.done_run(T)
    procs = []

    def own_session(run_dir):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                             start_new_session=True)  # fmt: skip
        procs.append(p)
        return p

    assert h.run(h.queue_file([_grid_row(0, T)]), stage_launch=own_session) == q.QUEUE_HALT
    assert procs[0].wait(timeout=10) == -signal.SIGKILL
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "re_eval")
    assert "session" in st["blocked_reason"]


def test_reeval_lock_held_skips(h):
    """An orphan stage (only the queue pid died) still holds the run lock. RE_EVAL then starts
    no stage, leaves the row done (neither blocked nor halting) and writes a note; each later
    pass retries it before the next launch. Once the lock is released the next pass commits the
    orphan's staged rows, or, with none staged, re-runs the stage. With nothing else to launch,
    the queue waits (re-checking every 300 s) instead of ending."""
    grid_config(h.grid_root(), T)
    run_dir = h.done_run(T)
    holder = h.hold_lock(run_dir)
    seen = {}

    def launch(row):
        seen.update(state=h.status(T)["state"], staged=list(h.staged))
        holder.kill()  # the orphan finishes: its rows are staged, its lock is gone
        holder.wait()
        rio.stage_rows(run_dir, jepa_rows(T))
        return h.launch(row)

    assert h.run(h.queue_file([_grid_row(0, T), _row(1, B)]), launch=launch) == q.QUEUE_OK
    assert seen == {"state": "done", "staged": []}
    (note,) = _notes(h, T, "re_eval_lock_held")  # once, though it was skipped on two passes
    assert note["action"] == q.RE_EVAL
    assert h.staged == []  # the orphan's rows were committed, not made again
    assert h.status(T)["state"] == "gc" and len(h.results()) == 17

    grid_config(h.root, T2)
    holder2 = h.hold_lock(h.done_run(T2))
    h.stage_plans[T2] = [{"rows": h.rows_file(T2, jepa_rows(T2))}]
    h.sleeps.clear()

    def sleep(s):
        h.sleeps.append(s)
        holder2.kill()
        holder2.wait()

    assert h.run(h.queue_file([_grid_row(0, T2)]), sleep=sleep) == q.QUEUE_OK
    assert h.sleeps == [q.REPREFLIGHT_S] and h.staged == [T2]
    assert h.status(T2)["state"] == "gc"


def test_stage_wait_is_bounded(h):
    """R-T22a (i): a stage past stage_timeout_s gets SIGTERM, then SIGKILL after term_grace_s,
    both to its pid (it is in the queue's own group). The row is blocked (cause re_eval, the
    reason naming stage.log) and the queue halts before the next row. The restart re-runs it."""
    grid_config(h.grid_root(), T)
    qf = h.queue_file([_grid_row(0, T), _row(1, B)])
    h.plans[T] = [{"files": {"train_summary.json": summary()}}]
    h.stage_plans[T] = [
        {"ignore_term": True, "wait_for": str(h.tmp / NEVER)},
        {"rows": h.rows_file(T, jepa_rows(T))},
    ]
    t0 = time.monotonic()
    assert h.run(qf, stage_timeout_s=3.0) == q.QUEUE_HALT
    assert time.monotonic() - t0 < TIMEOUT_S
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "re_eval")
    assert "3 s" in st["blocked_reason"] and q.STAGE_LOG in st["blocked_reason"]
    assert (h.runs / T / "fake_stage_term").exists()  # SIGTERM first ...
    assert h.stage_procs[0].returncode == -signal.SIGKILL  # ... then SIGKILL
    (note,) = _notes(h, T, "re_eval")
    assert (note["rc"], note["timed_out"]) == (-signal.SIGKILL, True) and note["wall_s"] >= 3.0
    assert h.launched == [T]

    assert h.run(qf) == q.QUEUE_OK
    assert h.launched == [T, B] and h.staged == [T, T]
    assert h.status(T)["state"] == "gc" and len(h.results()) == 17
    assert [n["timed_out"] for n in _notes(h, T, "re_eval")] == [True, False]


def test_held_lock_halts_once_nothing_else_can_launch(h):
    """R-T22a (ii): a held run lock's deferral is timed from the row's first one (an injected
    clock). While another row can launch the queue never halts over it. Once nothing else can and
    the oldest deferral is STAGE_TIMEOUT_S old, that row is blocked (cause re_eval, naming the
    holder's pid) and the queue halts. A restart waits that long again; with the holder gone, it
    goes on."""
    grid_config(h.grid_root(), T)
    holder = h.hold_lock(h.done_run(T))
    h.stage_plans[T] = [{"rows": h.rows_file(T, jepa_rows(T))}]
    qf = h.queue_file([_grid_row(0, T), _row(1, B)])
    ticks = itertools.count(0.0, 6000.0)  # each reading is 6000 s after the one before
    assert h.run(qf, clock=lambda: next(ticks)) == q.QUEUE_HALT
    assert h.launched == [B] and h.sleeps == []  # B launched first, though T was overdue
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "re_eval")
    assert st["blocked_reason"].startswith(
        f"run lock held by pid {holder.pid} for > 5400 s with nothing else to launch: "
        f"kill {holder.pid} or let it finish, then restart"
    )

    now = [0.0]

    def sleep(s):
        h.sleeps.append(s)
        now[0] += s

    assert h.run(qf, clock=lambda: now[0], sleep=sleep) == q.QUEUE_HALT
    assert h.sleeps == [q.REPREFLIGHT_S] * 18 and h.launched == [B] and h.staged == []
    assert h.status(T)["cause"] == "re_eval"

    holder.kill()
    holder.wait()
    assert h.run(qf) == q.QUEUE_OK
    assert h.staged == [T] and h.status(T)["state"] == "gc"


def test_reeval_dies_with_queue(h):
    """The stage runs in the queue's own process group (no start_new_session), so a SIGKILL of
    that group leaves no stage behind to race a restarted queue on the same run directory."""
    grid_config(h.grid_root(), T)
    h.plans[T] = [{"files": {"train_summary.json": summary()}}]
    h.stage_plans[T] = [{"wait_for": str(h.tmp / NEVER)}]
    queue = h.driver(h.queue_file([_grid_row(0, T)]))
    marker = h.runs / T / "fake_stage.json"
    assert _wait_for(lambda: marker.exists() or queue.poll() is not None, TIMEOUT_S), h.driver_log()
    assert queue.poll() is None, h.driver_log()
    stage = json.loads(marker.read_text())
    assert stage["pgid"] == os.getpgid(queue.pid) == queue.pid
    assert stage["env"] == {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4",
                            "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}  # fmt: skip
    os.killpg(queue.pid, signal.SIGKILL)
    assert queue.wait(timeout=60) == -signal.SIGKILL
    assert _wait_for(lambda: not q.group_alive(queue.pid), 60)
    assert _dead(stage["pid"])


def test_dependents_need_committed_rows(tmp_path):
    """A dependency on a final (anchor, rand) row is ready when it is done AND its rows are
    committed; on a sweep point, when its point record exists; a P1 dependency keeps Phase 2's
    rule (done)."""
    root, runs = make_root(tmp_path / "root"), tmp_path / "runs"
    s_pt, s_sel = "p2-forda-b1-sup-s0-lrA", "p2-lrsel-forda-b1-sup"
    for rid in (T, s_pt):
        grid_config(root, rid)
        (runs / rid).mkdir(parents=True)
    rows = [_grid_row(0, T), _cpu_row(1, CAP, depends_on=[T]),
            _grid_row(2, s_pt, category="reserve/tuning"), _cpu_row(3, s_sel, depends_on=[s_pt]),
            _row(4, A), _row(5, B, depends_on=[A])]  # fmt: skip
    rs = q.make_rows_state({r.run_id: r for r in rows}, root=root)

    def of(rid):
        return rs(runs / rid)

    def first(subset, states, **kw):
        row = q.next_runnable(subset, states, **kw)
        return None if row is None else row.run_id

    p_rows = rows[:2]
    assert first(p_rows, {T: "done"}, rows_state_of=of) is None
    rio.stage_rows(runs / T, jepa_rows(T))
    assert first(p_rows, {T: "done"}, rows_state_of=of) is None  # staged is not committed
    assert first(p_rows, {T: "done"}) == CAP  # Phase 2's rule alone would have released it
    rio.commit_staged(runs / T, root / "results" / "results.csv")
    assert first(p_rows, {T: "done"}, rows_state_of=of) == CAP
    assert first(p_rows, {T: "gc"}, rows_state_of=of) == CAP
    assert first(p_rows, {T: "running"}, rows_state_of=of) is None  # rows alone are not done
    s_rows = rows[2:4]
    assert first(s_rows, {s_pt: "done"}, rows_state_of=of) is None
    (runs / s_pt / "eval").mkdir()
    (runs / s_pt / "eval" / "sweep_point.json").write_text("{}", encoding="utf-8")
    assert first(s_rows, {s_pt: "done"}, rows_state_of=of) == s_sel
    assert first(rows[4:], {A: "done"}, rows_state_of=of) == B


# ----------------------------------------------------------------- the throughput halt


def test_throughput_halt(h):
    """C §6 item 12: 2 epochs x 12 x 256 / (4.0 + 5.0) s = 682.67 img/s against a 1000 img/s
    reference is a ratio of 0.6827 < 0.75, so the queue halts before the next launch with cause
    throughput. The verdict is recorded on the attempt, so the restart (the human's go-ahead)
    acts on it once and never retrains. A CPU run is unchecked; a table that cannot answer
    (R-T19a) blocks the row the same way, never a queue crash."""
    root = h.grid_root()
    s0, r0 = "p2-forda-b1-sup-s0", "p2-forda-b1-rand-s0"
    for rid in (T, T2, s0, r0):
        grid_config(root, rid)
    (root / tp.THROUGHPUT_REF_REL).write_text(
        ",".join(tp.REF_COLUMNS) + "\nforda,b1,jepa,256,1000.0,25,timing\n", encoding="utf-8"
    )
    log = "epoch,step,t_train_s\n1,12,4.0\n2,24,5.0\n"
    cuda = {"train_log.csv": log, "train_summary.json": summary(device="cuda", spe=12)}
    h.plans[T] = [{"files": cuda}]
    h.stage_plans[T] = [{"rows": h.rows_file(T, jepa_rows(T))}]
    qf = h.queue_file([_grid_row(0, T), _row(1, B)])
    assert h.run(qf) == q.QUEUE_HALT
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "throughput")
    verdict = st["history"][-1]["throughput"]
    assert verdict["ratio"] == pytest.approx(0.6827, abs=5e-5)
    assert (verdict["halt"], verdict["ref"], verdict["spe"]) == (True, 1000.0, 12)
    assert h.launched == [T] and h.staged == []  # stopped before anything else ran
    (note,) = _notes(h, T, "throughput")
    assert note["halt"] is True
    assert h.run(qf) == q.QUEUE_OK  # the go-ahead: no second halt on the same verdict
    assert h.launched == [T, B] and h.staged == [T]
    assert h.status(T)["state"] == "gc" and len(_notes(h, T, "throughput")) == 1

    cpu = {**cuda, "train_summary.json": summary(device="cpu", spe=12)}  # the same slow log
    h.plans[T2] = [{"files": cpu}]
    h.stage_plans[T2] = [{"rows": h.rows_file(T2, jepa_rows(T2))}]
    assert h.run(h.queue_file([_grid_row(0, T2)])) == q.QUEUE_OK
    assert "throughput" not in _history(h, T2)[-1] and _notes(h, T2, "throughput") == []

    h.stage_plans[r0] = [{"rows": h.rows_file(r0, plain_rows(r0))}]  # Arm R: no summary, no log
    assert h.run(h.queue_file([_grid_row(0, r0, category="row13/eval")])) == q.QUEUE_OK
    assert "throughput" not in _history(h, r0)[-1] and h.status(r0)["state"] == "gc"

    h.plans[s0] = [{"files": cuda}]  # the table has no (forda, b1, sup, 256) row
    h.stage_plans[s0] = [{"rows": h.rows_file(s0, plain_rows(s0))}]
    qf = h.queue_file([_grid_row(0, s0, category="row5/ts-s"), _row(1, C)])
    assert h.run(qf) == q.QUEUE_HALT
    st = h.status(s0)
    assert (st["state"], st["cause"]) == ("blocked", "throughput")
    assert "no row" in st["history"][-1]["throughput"]["error"]
    assert h.run(qf) == q.QUEUE_OK
    assert h.status(s0)["state"] == "gc" and h.launched[-1] == C


def test_throughput_nan_ratio_never_halts(h):
    """Minor 2: a CUDA run that diverged inside epoch 1 logged no epoch, so its ratio is NaN. It
    is recorded as null with nonfinite ["ratio"] and never halts. The restart after its failed
    stage does not ask again: the null verdict is a verdict."""
    root = h.grid_root()
    grid_config(root, T)
    (root / tp.THROUGHPUT_REF_REL).write_text(
        ",".join(tp.REF_COLUMNS) + "\nforda,b1,jepa,256,1000.0,25,timing\n", encoding="utf-8"
    )
    diverged = summary(device="cuda", spe=12, stopped_by="diverged")
    h.plans[T] = [
        {"files": {"train_log.csv": "epoch,step,t_train_s\n", "train_summary.json": diverged}}
    ]
    h.stage_plans[T] = [{"rc": 1}, {"rows": h.rows_file(T, jepa_rows(T))}]
    qf = h.queue_file([_grid_row(0, T)])
    assert h.run(qf) == q.QUEUE_HALT  # the failed stage halts it, not the throughput check
    st = h.status(T)
    assert (st["state"], st["cause"]) == ("blocked", "re_eval")
    want = {"ratio": None, "ref": 1000.0, "spe": 12, "halt": False, "nonfinite": ["ratio"]}
    assert st["history"][-1]["throughput"] == want
    (note,) = _notes(h, T, "throughput")
    assert {k: note[k] for k in want} == want
    assert h.run(qf) == q.QUEUE_OK
    assert len(_notes(h, T, "throughput")) == 1 and h.staged == [T, T]
    assert h.status(T)["state"] == "gc"


# ----------------------------------------------------------------- uncharged rows and R5


def test_uncharged_row_attempts_and_notes(h):
    """R10: an uncharged row never reaches budget.csv, so its attempt numbers come from its own
    history (the ledger has none to count): a retry is attempt 2, never a second attempt 1. A
    CPU-only row that carries a ledger category is not charged either."""
    h.plans[LRSEL] = [{"silent": True, "rc": 1}, {"silent": True}]
    h.plans[CAP] = [{"silent": True}]
    cap = _row(1, CAP, kind="bench", max_resumes=1, category="reserve/tuning")
    assert h.run(h.queue_file([_cpu_row(0, LRSEL), cap])) == q.QUEUE_OK
    first, second = _history(h, LRSEL)
    assert [(e["attempt"], e["state"]) for e in (first, second)] == [
        (1, "interrupted"), (2, "done"),
    ]  # fmt: skip
    assert h.ledger() == []
    notes = [(n["attempt"], n["wall_s"]) for n in _notes(h, LRSEL, "uncharged_row")]
    assert notes == [(1, first["wall_s"]), (2, second["wall_s"])]
    assert [e["state"] for e in _history(h, CAP)] == ["done"] and _notes(h, CAP, "uncharged_row")


def test_cpu_rows_never_charged_gpu_stage_in_wall(h):
    """Review Focus 3 (R5, R10, X1): one budget.csv row per train attempt. Its wall_s covers the
    child's whole life, its GPU stage included (a 1 s sleep standing in for the 30 s the stage
    records), and its cuda_gpu_s is the trainer's 100 with nothing added. Zero rows for lrsel,
    cap, p7-reeval and every RE_EVAL / COMMIT_STAGED / GC, even across a queue SIGKILLed
    mid-RE_EVAL and restarted."""
    grid_config(h.grid_root(), T)
    qf = h.queue_file([_cpu_row(0, LRSEL), _grid_row(1, T, depends_on=[LRSEL]),
                       _cpu_row(2, CAP, depends_on=[T]), _cpu_row(3, P7)])  # fmt: skip
    for rid in (LRSEL, CAP, P7):
        h.plans[rid] = [{"silent": True}]
    h.plans[T] = [{"gpu_s": 100.0, "gpu_stage_s": 30.0, "gpu_stage_sleep": 1.0, "life": True,
                   "files": {"train_summary.json": summary()}}]  # fmt: skip
    h.stage_plans[T] = [{"wait_for": str(h.tmp / NEVER)}, {"rows": h.rows_file(T, jepa_rows(T))}]
    t0 = time.monotonic()
    queue = h.driver(qf)
    marker = h.runs / T / "fake_stage.json"
    assert _wait_for(lambda: marker.exists() or queue.poll() is not None, TIMEOUT_S), h.driver_log()
    assert queue.poll() is None, h.driver_log()
    stage = json.loads(marker.read_text())
    os.killpg(queue.pid, signal.SIGKILL)  # mid-RE_EVAL; the stage is in the group and dies too
    assert queue.wait(timeout=60) == -signal.SIGKILL
    assert _wait_for(lambda: _dead(stage["pid"]), 60)
    assert [(r["run_id"], r["attempt"]) for r in h.ledger()] == [(T, "1")]  # charged first
    assert h.status(T)["state"] == "done"

    assert h.run(qf) == q.QUEUE_OK  # the restart re-runs the stage, commits, collects, goes on
    assert h.launched == [CAP, P7] and h.staged == [T]
    (row,) = h.ledger()
    assert (row["run_id"], row["attempt"], row["category"], row["outcome"]) == (
        T, "1", "row4/ts-p", "done",
    )  # fmt: skip
    assert float(row["cuda_gpu_s"]) == 100.0  # the trainer's cap clock, nothing added (R5)
    life = json.loads((h.runs / T / "fake_life.json").read_text())
    gpu_stage = json.loads((h.runs / T / "eval" / "gpu_stage.json").read_text())
    assert gpu_stage["wall_s"] == 30.0
    assert time.monotonic() - t0 > float(row["wall_s"]) >= life["t1"] - life["t0"] >= 1.0
    for rid in (LRSEL, CAP, P7):  # wall time in status/history and a note, never the ledger
        (entry,) = _history(h, rid)
        (note,) = _notes(h, rid, "uncharged_row")
        assert entry["state"] == "done"
        assert (note["attempt"], note["wall_s"]) == (1, entry["wall_s"])
    assert (h.runs / T / "fake_stage_launches").read_text() == "2"
    assert h.status(T)["state"] == "gc" and len(h.results()) == 17
