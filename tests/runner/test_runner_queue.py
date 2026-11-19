"""The supervising queue and the ``status.json`` contract (plan Task 14a; digest 06 §1.6-§1.7, D07,
D08, D10, D20; rulings R17, R18).

Every child here is a fake: a tiny python script (``FAKE_CHILD``) run with ``sys.executable`` that
writes ``status.json`` through the real ``runner.run`` helpers, then exits with a chosen code,
stops beating, ignores SIGTERM or sleeps, as its per-attempt plan says. Nothing trains, nothing
touches the GPU, and no real queue, inhibitor or preflight is started. Waits that would last
minutes in production (backoff, cooldown, re-preflight) go through an injected ``sleep`` that only
records the delay, and supervision uses short ``hang_s`` / ``poll_s`` values.
"""

import fcntl
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner import budget
from jepa_mu.runner import queue as q
from jepa_mu.runner.run import (
    BEAT_FIELDS,
    CHILD_STATES,
    EXIT_CKPT,
    EXIT_IDENTITY,
    EXIT_OK,
    EXIT_OOM,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    STATUS_FIELDS,
    StatusError,
    beat_writer,
    current_boot_id,
    pid_alive,
    pid_starttime,
    read_status,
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
import json, os, signal, subprocess, sys, time
from pathlib import Path
from jepa_mu.runner.run import beat_writer, child_identity, write_status

run_dir, plan_path = Path(sys.argv[1]), Path(sys.argv[2])
plan = json.loads(plan_path.read_text())
counter = run_dir / "fake_launches"
n = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(n + 1))
b = plan[min(n, len(plan) - 1)]
if b.get("ignore_term"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
time.sleep(b.get("delay_start", 0))
if not b.get("silent"):
    write_status(run_dir, state="running", **child_identity())
    beat = beat_writer(run_dir, 0.0)
    beat({"epoch": 1, "step": 4, "img_per_s": 123.0, "cuda_gpu_s": 1.5})
    if "ckpt_step" in b:
        beat({"ckpt_step": b["ckpt_step"]})
    if b.get("cooldown"):
        beat({"cooldown_requested": True})
    if b.get("stale"):
        write_status(run_dir, mono_s=time.monotonic() - 1000.0)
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
    beat({"state": "done"})
sys.exit(b.get("rc", 0))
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
        self.plans: dict[str, list[dict]] = {}
        self.launched: list[str] = []
        self.procs: list[subprocess.Popen] = []
        self.sleeps: list[float] = []
        self.lines: list[str] = []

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

    def run(self, queue_csv: Path, **kw) -> int:
        kw.setdefault("hang_s", 30.0)
        kw.setdefault("poll_s", 0.02)
        kw.setdefault("term_grace_s", 1.0)
        kw.setdefault("preflight_fn", lambda row: [])
        kw.setdefault("head", lambda root: COMMIT)
        kw.setdefault("sleep", self.sleeps.append)
        kw.setdefault("out", self.lines.append)
        launch = kw.pop("launch", self.launch)
        return q.run_queue(
            queue_csv, launch=launch, repo_root=self.repo, budget_path=self.budget, **kw
        )

    def status(self, run_id: str) -> dict | None:
        return read_status(self.runs / run_id)

    def events(self, run_id: str) -> list[dict]:
        path = self.runs / run_id / "events.jsonl"
        if not path.exists():
            return []
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()]

    def ledger(self) -> list[dict[str, str]]:
        return LockedCsv(self.budget, budget.BUDGET_COLUMNS, key=("run_id", "attempt")).read()

    def cleanup(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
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


# --------------------------------------------------------------------------- queue file


def test_read_queue_parses_p1a():
    rows = q.read_queue(P1A)
    assert len(rows) == 52
    assert rows[0] == q.QueueRow(0, "p1-rebench", "bench", (), 0, "row3/rebench")
    assert rows[1] == q.QueueRow(
        1, "p1-cifar100-b1-jepa-s0-mulo", "train", (), 3, "row2/smoke-pair"
    )
    assert [r.order for r in rows] == list(range(52))
    assert {r.kind for r in rows[1:]} == {"train"}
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
        (_status("evaluating", mono_s=900.0), False, ("rows.csv", "ckpt/last.pt"), q.COMMIT_STAGED),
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
    import threading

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
    assert write_status(tmp_path, attempts=2) == {"run_id": A, "state": "queued", "attempts": 2}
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
        "bad = [m for m in ('torch', 'numpy', 'jepa_mu.train.loop') if m in sys.modules];"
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
    env = {"JEPA_MU_INHIBITED": "1"}
    assert tool.main(argv, environ=env, which=lambda n: None, execvpe=no_exec, run=fake_run) == 0
    ((queue_csv, kw),) = calls
    assert queue_csv == P1A
    assert (kw["device"], kw["runs_root"], kw["repo_root"]) == ("cpu", Path("/tmp/r"), REPO)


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
    assert len(out) == 53
    assert out[1].split()[:3] == ["0", "p1-rebench", "queued"]
