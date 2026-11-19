"""The supervising, crash-tolerant run queue (06 §8.1-§8.2; digest 06 §1.6-§1.7, D07, D08, D10,
D20, D22; rulings R17, R18).

What it does
------------
:func:`run_queue` consumes a queue file (``configs/queues/*.csv``) strictly in its frozen order,
one run at a time. For each row it runs the launch preflight, starts the child in its own process
group, watches its heartbeat, and when the child ends decides what the exit means: done, retry
after a backoff, give up (``failed``), or stop the whole queue for a human (``blocked``). Every
attempt is charged to the GPU-hour budget ledger (``results/budget.csv``).

All state lives in files (06:600-602): each run's ``status.json`` (schema and single-writer
handoff in :mod:`jepa_mu.runner.run`) and the queue's launch record ``runs/.queue-current.json``.
So the queue process itself may crash, be killed, or the laptop may reboot: a restarted queue
*reconciles* (:func:`reconcile`, the D10 table) and carries on exactly.

The rules, and why
------------------
* **One queue** (``flock`` on ``runs/.queue.lock``): two supervisors would launch two trainers.
* **Strict order** (06:654-655): the next run is the first row in file order that is runnable and
  whose ``depends_on`` rows are all done (D11). A failed row blocks only its dependents (05:882).
* **Process groups.** The launcher must start each child with ``start_new_session=True``: the
  child is then the leader of its own group, ``uv run`` and the python under it and the GPU
  sidecar all share it, and ``killpg`` hits exactly them (never the queue). The queue checks this
  after every launch.
* **Hangs** (06:605-609): heartbeat age is measured on ``CLOCK_MONOTONIC``, which stops during a
  suspend, so only a real hang ages it. Age > ``hang_s`` (300 s) -> ``SIGTERM`` to the group, 30 s
  grace, ``SIGKILL``; cause ``hang``, counted.
* **Suspends** (D07): ``BOOTTIME - MONOTONIC`` grows by the time spent suspended. Growth > 5 s
  during the child's life -> cause ``suspend``, not an attempt, even when the wake killed the
  child or hung its CUDA call.
* **Attempts** (D20): ``counted_attempts`` counts consecutive counted interruptions *without
  checkpoint progress*; a new checkpoint resets it to 0. When it exceeds the row's
  ``max_resumes`` the run is ``failed`` (with the default 3: the 4th no-progress failure).
  Backoff before relaunch k: ``min(30 * 2**(k-1), 600)`` s.
* **Exit codes** (R17): 0 done; 2/3/4/6 blocked and the queue exits nonzero (a refusal is a fact
  about the code, the data or the environment, and retrying cannot fix it); 5 OOM, counted; any
  other code or signal a crash, counted.
* **Preflight** before every launch, in the queue process. Integrity failures (PF01-PF07, PF11)
  block the row and stop the queue. Transient ones (PF08 disk halt, PF09 off AC, PF10 GPU busy)
  block the row and re-check every 300 s: "the GPU should never be idle while the queue is
  non-empty" (06:648-651), and nothing a human must judge has changed.
* **Between runs**: a ``cooldown_requested`` run (the sidecar saw 10 min of hardware thermal
  slowdown) is followed by 900 s of idle; the queue refuses to launch if ``HEAD`` moved since it
  started (the code would change mid-queue).
* **Budget** (D22): ``wall_s`` is the attempt's ``CLOCK_MONOTONIC`` lifetime (suspend excluded,
  lost work included), ``cuda_gpu_s`` the child's CUDA-event seconds. An attempt that ended
  without a new checkpoint lost its work and is charged to ``reserve/lost``. A child that charges
  itself (the thermal re-bench tool) is not charged twice.

Not here (Phase 3 or later): ``results.csv`` rows (``commit_staged`` / ``re_eval`` are names
only), the A10 throughput stop, ``depends_on`` tokens such as ``lr:{cell}:{arm}``.
"""

from __future__ import annotations

import csv
import fcntl
import json
import math
import os
import re
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from jepa_mu.monitor import disk
from jepa_mu.monitor.disk import DiskState
from jepa_mu.runner import budget
from jepa_mu.runner import run as status_contract
from jepa_mu.runner.plan import RUN_ID_RE
from jepa_mu.runner.preflight import PreflightContext, preflight
from jepa_mu.runner.run import (
    EXIT_CKPT,
    EXIT_IDENTITY,
    EXIT_OOM,
    EXIT_PREFLIGHT,
    EXIT_USAGE,
    F_ATTEMPTS,
    F_BOOT_ID,
    F_CAUSE,
    F_CKPT_STEP,
    F_CKPT_STEP_MAX,
    F_COOLDOWN,
    F_COUNTED,
    F_CUDA_GPU_S,
    F_EPOCH,
    F_HISTORY,
    F_IMG_PER_S,
    F_LAUNCH_MONO,
    F_LAUNCH_UTC,
    F_MONO,
    F_PGID,
    F_PID,
    F_PID_STARTTIME,
    F_STATE,
    F_SUSP_OFFSET_START,
    StatusError,
    current_boot_id,
    pid_alive,
    pid_starttime,
    read_status,
    suspend_offset,
    write_status,
)
from jepa_mu.utils.log import (
    atomic_write_json,
    decode_csv_lines,
    event,
    fsync_dir,
    rows_as_dicts,
    utc_now,
)
from jepa_mu.utils.store import LockedCsv

# The lifecycle enum belongs to the status.json contract (runner.run); the queue re-exports it.
STATES = status_contract.STATES

QUEUE_COLUMNS = ("order", "run_id", "kind", "depends_on", "max_resumes", "budget_category")
KINDS = ("train", "bench")

RUNNABLE_STATES = frozenset({"queued", "preflight", "blocked", "interrupted"})
DONE_STATES = frozenset({"done", "gc"})

# Pinned and PROPOSED values of 06 §8.1 / digest 06 §1.6 (seconds).
HANG_S = 300.0
POLL_S = 10.0
TERM_GRACE_S = 30.0
REPREFLIGHT_S = 300.0
COOLDOWN_S = 900.0
SUSPEND_THRESHOLD_S = 5.0
BACKOFF_BASE_S = 30.0
BACKOFF_MAX_S = 600.0
DISK_CHECK_S = 600.0  # monitor.disk: "the queue's main loop calls check every 600 s"
# A bench child writes no heartbeat (tools/thermal_rebench.py runs a frozen 3600 s); it is
# supervised by a wall-clock ceiling of 1.5x that duration instead.
BENCH_TIMEOUT_S = 5400.0

# run_queue return codes
QUEUE_OK = 0  # every row done
QUEUE_HALT = 1  # stopped for a human: a refusal, an integrity preflight failure, HEAD moved, ...
QUEUE_USAGE = 2  # the queue file is unreadable or invalid
QUEUE_LOCKED = 3  # another queue holds runs/.queue.lock
QUEUE_INCOMPLETE = 4  # nothing runnable is left, but some rows failed (or depend on a failed row)

# reconcile() actions (the D10 table)
ADOPT = "adopt"
HANG_KILL = "hang_kill"
RESUME = "resume"
RESTART = "restart"
ATTEMPT_RULE = "attempt_rule"
PREFLIGHT = "preflight"
COMMIT_STAGED = "commit_staged"
RE_EVAL = "re_eval"
GC = "gc"
ORPHAN = "orphan"
SKIP = "skip"

LOCK_NAME = ".queue.lock"
RECORD_NAME = ".queue-current.json"
CHILD_LOG = "child.log"
LOST_CATEGORY = "reserve/lost"
TRANSIENT_PREFLIGHT = frozenset({"PF08", "PF09", "PF10"})
QUEUE_COMMIT_ENV = "JEPA_MU_QUEUE_COMMIT"  # the start commit, for the child's PF02

# R17 refusals: exit code -> cause. Never counted as attempts; the row is blocked for a human.
_REFUSALS = {
    EXIT_USAGE: "usage",
    EXIT_PREFLIGHT: "preflight",
    EXIT_IDENTITY: "identity",
    EXIT_CKPT: "ckpt_corrupt",
}
BLOCKING_CAUSES = frozenset(_REFUSALS.values())

UV_RUN = ("uv", "run", "--frozen", "--offline", "--no-sync")
# bench rows: run_id -> command after UV_RUN (the tool charges its own attempt, row3/rebench)
BENCH_COMMANDS = {"p1-rebench": ("python", "-I", "tools/thermal_rebench.py", "--i-confirm-gpu")}

_INT_RE = re.compile(r"\d+")
_BENCH_ID_RE = re.compile(r"p[0-7](?:-[a-z0-9]+)+")


# --------------------------------------------------------------------------- the queue file


@dataclass(frozen=True)
class QueueRow:
    order: int
    run_id: str
    kind: Literal["train", "bench"]
    depends_on: tuple[str, ...]
    max_resumes: int
    budget_category: str


def read_queue(path: Path) -> list[QueueRow]:
    """Parse and validate a queue file; ``ValueError`` names the first bad line.

    Checked before anything runs, so a typo fails now and not after hours on the GPU: the header
    is exactly :data:`QUEUE_COLUMNS`; ``order`` strictly increases down the file; run ids are
    unique (train rows: the 05 §2.3 grammar; bench rows: a ``p{phase}-...`` slug); ``kind`` is
    ``train`` or ``bench``; ``max_resumes`` is an integer >= 0; ``budget_category`` is a ledger
    category; ``depends_on`` is a ``;``-separated list of run ids of *earlier* rows (a dependency
    on a later row could never run under the strict order)."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as f:
        table = list(csv.reader(f))
    if not table or tuple(table[0]) != QUEUE_COLUMNS:
        found = tuple(table[0]) if table else None
        raise ValueError(f"{path}: header {found} != {QUEUE_COLUMNS}")
    rows: list[QueueRow] = []
    seen: set[str] = set()
    for lineno, cells in enumerate(table[1:], start=2):
        where = f"{path}:{lineno}"
        if len(cells) != len(QUEUE_COLUMNS):
            raise ValueError(f"{where}: {len(cells)} cells, expected {len(QUEUE_COLUMNS)}")
        d = dict(zip(QUEUE_COLUMNS, cells, strict=True))
        for name in ("order", "max_resumes"):
            if not _INT_RE.fullmatch(d[name]):
                raise ValueError(f"{where}: {name} {d[name]!r} is not an integer >= 0")
        order, run_id, kind = int(d["order"]), d["run_id"], d["kind"]
        if rows and order <= rows[-1].order:
            raise ValueError(
                f"{where}: order {order} does not increase (previous {rows[-1].order})"
            )
        if kind not in KINDS:
            raise ValueError(f"{where}: kind {kind!r} is not one of {KINDS}")
        id_re = RUN_ID_RE if kind == "train" else _BENCH_ID_RE
        if not id_re.fullmatch(run_id):
            raise ValueError(f"{where}: {run_id!r} is not a valid {kind} run id")
        if run_id in seen:
            raise ValueError(f"{where}: duplicate run_id {run_id}")
        if d["budget_category"] not in budget.CATEGORIES:
            raise ValueError(
                f"{where}: budget category {d['budget_category']!r} is not one of "
                f"{sorted(budget.CATEGORIES)}"
            )
        deps = tuple(s.strip() for s in d["depends_on"].split(";")) if d["depends_on"] else ()
        for dep in deps:
            if ":" in dep:
                raise ValueError(f"{where}: dependency token {dep!r}: lr:/cap: tokens are Phase 3")
            if dep not in seen:
                raise ValueError(f"{where}: depends on {dep!r}, which is not an earlier row")
        max_resumes, category = int(d["max_resumes"]), d["budget_category"]
        rows.append(QueueRow(order, run_id, kind, deps, max_resumes, category))
        seen.add(run_id)
    return rows


def next_runnable(rows: Sequence[QueueRow], states: Mapping[str, str]) -> QueueRow | None:
    """The first row in frozen order that is runnable (``queued``, ``preflight``, ``blocked``,
    ``interrupted``; a run with no status is ``queued``) and whose dependencies are all done.

    A row whose dependency failed is skipped, never reordered: it simply never becomes runnable,
    while rows that do not depend on the failure keep their places."""
    for row in sorted(rows, key=lambda r: r.order):
        if states.get(row.run_id, "queued") not in RUNNABLE_STATES:
            continue
        if all(states.get(dep, "queued") in DONE_STATES for dep in row.depends_on):
            return row
    return None


# --------------------------------------------------------------------------- exit semantics


def classify_exit(
    rc: int | None, *, susp_delta_s: float, boot_changed: bool, hung: bool = False
) -> tuple[str, bool]:
    """``(cause, counted)`` for one ended attempt. ``rc`` is the exit code (negative: killed by
    that signal; ``None``: unknown, the child died while no queue watched it); ``susp_delta_s``
    is the growth of ``BOOTTIME - MONOTONIC`` over the child's life; ``hung``: the queue killed it
    for a stale heartbeat.

    In priority order: a suspend (> 5 s) explains a hang, so a hung-and-suspended child is
    ``suspend`` (a wake can hang a CUDA call instead of raising); ``0`` is ``ok``; the R17 refusals
    are never counted; a reboot is counted (digest 06 §1.6); then ``suspend``; ``5`` is ``oom``;
    anything else a ``crash``."""
    suspended = susp_delta_s > SUSPEND_THRESHOLD_S
    if hung:
        return ("suspend", False) if suspended else ("hang", True)
    if rc == 0:
        return "ok", False
    if rc in _REFUSALS:
        return _REFUSALS[rc], False
    if boot_changed:
        return "reboot", True
    if suspended:
        return "suspend", False
    if rc == EXIT_OOM:
        return "oom", True
    return "crash", True


def backoff_s(k: int) -> float:
    """Seconds to wait before relaunch ``k`` (1-based): ``min(30 * 2**(k-1), 600)``."""
    if k < 1:
        raise ValueError(f"relaunch number must be >= 1, got {k}")
    return float(min(BACKOFF_BASE_S * 2 ** (k - 1), BACKOFF_MAX_S))


# --------------------------------------------------------------------------- reconciliation


def _rows_state_phase2(run_dir: Path) -> str:
    """Phase-2 reading of a run's evaluation rows: P1 expects none (D24), so only a staged
    ``rows.csv`` (which nothing writes yet) says anything."""
    return "staged" if (Path(run_dir) / "rows.csv").is_file() else "none"


def reconcile(
    run_dir: Path,
    *,
    pid_alive: Callable[[int, int], bool],
    now_mono: float,
    boot_id: str | None = None,
    hang_s: float = HANG_S,
    rows_state: Callable[[Path], str] = _rows_state_phase2,
) -> str:
    """The startup action for one run directory: digest 06 §1.6's D10 table, one action per row,
    with 05 D10's checkpoint split. Pure: it reads ``status.json``, asks ``pid_alive`` and looks
    at which checkpoint files exist, and changes nothing (``ckpt/.tmp.pt`` is never deleted).

    ======================  ====================================  ==========================
    state                   process / files                       action
    ======================  ====================================  ==========================
    running / evaluating    alive, same boot, beat age <= hang_s  :data:`ADOPT`
    running / evaluating    alive, beat age > hang_s              :data:`HANG_KILL`
    evaluating              dead, staged ``rows.csv``             :data:`COMMIT_STAGED`
    running / evaluating    dead (or boot changed), ``last.pt``   :data:`RESUME`
                            or ``prev.pt`` present
    running / evaluating    dead, neither (``.tmp.pt`` is never   :data:`RESTART` (step 0,
                            loaded)                               same seed)
    interrupted             -                                     :data:`ATTEMPT_RULE`
    queued/preflight/       -                                     :data:`PREFLIGHT`
    blocked
    done                    staged rows not all committed         :data:`COMMIT_STAGED`
    done                    expected rows missing                 :data:`RE_EVAL`
    done                    rows committed, or none expected      :data:`GC` (eligible)
    failed / gc             -                                     :data:`SKIP`
    (no status.json)        run directory exists                  :data:`ORPHAN` (human)
    (no status.json)        no run directory                      :data:`PREFLIGHT`
    ======================  ====================================  ==========================

    ``rows_state(run_dir)`` returns ``"staged" | "missing" | "committed" | "none"``. The rows are
    Phase-3 evaluation outputs: in Phase 2 only the action *names* exist; the queue performs no
    ``commit_staged`` / ``re_eval`` / ``gc`` effect (``tools/gc.py`` collects ``prev.pt``).
    A ``StatusError`` (an unreadable ``status.json``) propagates: a human must look.
    """
    run_dir = Path(run_dir)
    st = read_status(run_dir)
    if st is None:
        return ORPHAN if run_dir.is_dir() else PREFLIGHT
    state = st[F_STATE]
    if state in ("running", "evaluating"):
        boot = current_boot_id() if boot_id is None else boot_id
        pid, start = st.get(F_PID), st.get(F_PID_STARTTIME)
        alive = (
            st.get(F_BOOT_ID) == boot
            and isinstance(pid, int)
            and isinstance(start, int)
            and pid_alive(pid, start)
        )
        if alive:
            mono = st.get(F_MONO)
            age = now_mono - float(mono) if isinstance(mono, int | float) else math.inf
            return ADOPT if age <= hang_s else HANG_KILL
        if state == "evaluating" and rows_state(run_dir) == "staged":
            return COMMIT_STAGED
        ckpt = run_dir / "ckpt"
        has_ckpt = (ckpt / "last.pt").is_file() or (ckpt / "prev.pt").is_file()
        return RESUME if has_ckpt else RESTART
    if state == "interrupted":
        return ATTEMPT_RULE
    if state in ("queued", "preflight", "blocked"):
        return PREFLIGHT
    if state == "done":
        return {"staged": COMMIT_STAGED, "missing": RE_EVAL}.get(rows_state(run_dir), GC)
    return SKIP  # failed (a human decides), gc (finished and collected)


# --------------------------------------------------------------------------- process groups


def group_alive(pgid: int) -> bool:
    """Some process (a zombie included) is still in process group ``pgid``."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def kill_group(pgid: int, *, grace_s: float, alive: Callable[[], bool]) -> bool:
    """``SIGTERM`` the group, wait up to ``grace_s`` for ``alive()`` to turn false, then
    ``SIGKILL`` the group (also sweeping stragglers once the leader is gone). Returns True when
    the child was still alive at the end of the grace period."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return False
    t_end = time.monotonic() + grace_s
    while alive() and time.monotonic() < t_end:
        time.sleep(0.05)
    still = alive()
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    return still


# --------------------------------------------------------------------------- defaults


def git_head(repo_root: Path) -> str:
    """``git rev-parse HEAD`` (40 hex)."""
    r = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"git rev-parse HEAD rc={r.returncode}: {r.stderr.strip()}")
    return r.stdout.strip()


def default_preflight(repo_root: Path, commit: str) -> Callable[[QueueRow], list[str]]:
    """The real PF01-PF11 for a row: PF02 against the queue's start commit, PF07 against the
    phase's config manifest ``configs/runs/MANIFEST-{phase}.sha256`` (P1: ruling R19). A bench
    row has no run config, so PF07 is skipped for it."""

    def check(row: QueueRow) -> list[str]:
        phase = row.run_id.split("-", 1)[0]
        ctx = PreflightContext(
            repo_root=Path(repo_root),
            run_id=row.run_id if row.kind == "train" else None,
            expected_commit=commit,
            config_manifest=Path(f"configs/runs/MANIFEST-{phase}.sha256"),
        )
        return preflight(ctx)

    return check


def child_command(
    row: QueueRow,
    *,
    device: str | None = None,
    data_root: Path | None = None,
    runs_root: Path | None = None,
    budget_path: Path | None = None,
) -> list[str]:
    """The child argv. Train rows: ``uv run --frozen --offline --no-sync python -I -m
    jepa_mu.runner.run <run_id>`` (digest 06 §1.5) plus the operational flags given. ``--no-sync``
    because a plain ``uv run`` would first repair the venv, and the child's own preflight (PF06)
    must see the venv as it is (the Task 12 ruling for verify). Bench rows: their tool."""
    if row.kind == "bench":
        if row.run_id not in BENCH_COMMANDS:
            raise ValueError(f"no command known for bench row {row.run_id}")
        argv = [*UV_RUN, *BENCH_COMMANDS[row.run_id]]
        return argv + (["--budget", str(budget_path)] if budget_path is not None else [])
    argv = [*UV_RUN, "python", "-I", "-m", "jepa_mu.runner.run", row.run_id]
    if device is not None:
        argv += ["--device", device]
    if data_root is not None:
        argv += ["--data-root", str(data_root)]
    if runs_root is not None:
        argv += ["--runs-root", str(runs_root)]
    return argv


def child_env(
    commit: str, *, device: str | None = None, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """A minimal child environment (digest 06 §1.5): ``HOME`` and ``PATH`` for ``uv``, ``TZ=UTC``,
    ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` (deterministic cuBLAS; runner.run also sets and asserts
    it), and the queue's start commit. A CPU run hides the GPU (``CUDA_VISIBLE_DEVICES=""``):
    on this machine even a CPU optimizer step would otherwise create a CUDA context."""
    environ = os.environ if environ is None else environ
    env = {
        "HOME": environ.get("HOME", str(Path.home())),
        "PATH": environ.get("PATH", os.defpath),
        "TZ": "UTC",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        QUEUE_COMMIT_ENV: commit,
    }
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def default_launcher(
    repo_root: Path,
    commit: str,
    *,
    device: str | None = None,
    data_root: Path | None = None,
    runs_root: Path | None = None,
    budget_path: Path | None = None,
) -> Callable[[QueueRow], subprocess.Popen]:
    """Start a row's child with cwd = repo root, the minimal env, stdin closed, stdout+stderr
    appended to ``runs/{run_id}/child.log`` (a file, not the queue's terminal, so the child
    survives the terminal closing), in a new session (its own process group)."""
    runs = Path(runs_root) if runs_root is not None else Path(repo_root) / "runs"
    env = child_env(commit, device=device)

    def launch(row: QueueRow) -> subprocess.Popen:
        argv = child_command(
            row, device=device, data_root=data_root, runs_root=runs_root, budget_path=budget_path
        )
        with open(runs / row.run_id / CHILD_LOG, "ab") as log:
            return subprocess.Popen(
                argv,
                cwd=repo_root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    return launch


# --------------------------------------------------------------------------- the supervisor


@dataclass(frozen=True)
class _Outcome:
    state: str
    delay_s: float = 0.0
    cooldown: bool = False


def _pf_id(line: str) -> str:
    parts = line.split()
    return parts[1] if len(parts) > 1 and parts[0] == "PREFLIGHT-FAIL" else "?"


def _ledger(path: Path) -> LockedCsv:
    return LockedCsv(path, budget.BUDGET_COLUMNS, key=("run_id", "attempt"))


def _charged(path: Path, run_id: str, attempt: int) -> dict[str, str] | None:
    for r in _ledger(path).read():
        if r["run_id"] == run_id and r["attempt"] == str(attempt):
            return r
    return None


@dataclass
class _Queue:
    rows: list[QueueRow]
    launch: Callable[[QueueRow], subprocess.Popen]
    repo_root: Path
    runs_root: Path
    budget_path: Path
    preflight_fn: Callable[[QueueRow], list[str]]
    head: Callable[[Path], str]
    sleep: Callable[[float], None]
    susp_offset: Callable[[], float]
    disk_check: Callable[[Path], DiskState]
    out: Callable[[str], None]
    hang_s: float
    poll_s: float
    term_grace_s: float
    repreflight_s: float
    cooldown_s: float
    disk_every_s: float
    bench_timeout_s: float
    commit: str
    boot: str
    cooldown_from: Path | None = None
    _disk_level: str = "ok"
    _disk_t: float = field(default_factory=time.monotonic)

    # ----------------------------------------------------------------- small helpers

    def say(self, run_id: str, msg: str) -> None:
        self.out(f"QUEUE {utc_now()} {run_id} {msg}")

    def run_dir(self, row: QueueRow) -> Path:
        return self.runs_root / row.run_id

    def state_of(self, row: QueueRow) -> str:
        st = read_status(self.run_dir(row))
        return "queued" if st is None else st[F_STATE]

    def states(self) -> dict[str, str]:
        return {r.run_id: self.state_of(r) for r in self.rows}

    def record_path(self) -> Path:
        return self.runs_root / RECORD_NAME

    def write_record(self, rec: Mapping[str, Any]) -> None:
        atomic_write_json(self.record_path(), rec)

    def clear_record(self) -> None:
        self.record_path().unlink(missing_ok=True)
        fsync_dir(self.runs_root)

    def read_record(self) -> dict | None:
        try:
            return json.loads(self.record_path().read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    # ----------------------------------------------------------------- one attempt

    def preflight_gate(self, row: QueueRow, run_dir: Path) -> bool:
        """True when clear to launch; False when an integrity failure stops the queue. Transient
        failures block the row and re-check every ``repreflight_s``."""
        last: list[str] | None = None
        while lines := self.preflight_fn(row):
            integrity = sorted({_pf_id(ln) for ln in lines} - TRANSIENT_PREFLIGHT)
            write_status(run_dir, state="blocked", blocked_reason=" | ".join(lines))
            if lines != last:
                event(run_dir, "preflight_fail", "queue", lines=lines, transient=not integrity)
                for ln in lines:
                    self.say(row.run_id, ln)
            if integrity:
                self.say(row.run_id, f"blocked: integrity preflight failure {integrity}; halting")
                return False
            if lines != last:
                self.say(
                    row.run_id, f"blocked (transient); re-preflight every {self.repreflight_s:g} s"
                )
            last = lines
            self.sleep(self.repreflight_s)
        return True

    def attempt(self, row: QueueRow) -> _Outcome | int:
        run_dir = self.run_dir(row)
        run_dir.mkdir(parents=True, exist_ok=True)
        write_status(run_dir, run_id=row.run_id, state="preflight")
        if not self.preflight_gate(row, run_dir):
            return QUEUE_HALT
        attempt = budget.next_attempt(self.budget_path, row.run_id)
        susp0, mono0, start_utc = self.susp_offset(), time.monotonic(), utc_now()
        write_status(
            run_dir,
            run_id=row.run_id,
            state="preflight",
            attempts=attempt,
            cause=None,
            blocked_reason=None,
            pid=None,
            pid_starttime=None,
            pgid=None,
            boot_id=self.boot,
            susp_offset_start=susp0,
            launch_mono=mono0,
            launch_utc=start_utc,
            mono_s=mono0,
            cuda_gpu_s=0.0,
            cooldown_requested=False,
        )
        event(run_dir, "attempt_start", "queue", attempt=attempt, commit=self.commit)
        self.say(row.run_id, f"launch attempt {attempt}")
        try:
            proc = self.launch(row)
        except (OSError, ValueError) as e:  # uv missing; a bench row with no known command
            write_status(run_dir, state="blocked", blocked_reason=f"launch failed: {e}")
            self.say(row.run_id, f"blocked: launch failed: {e}; halting")
            return QUEUE_HALT
        if not self._own_group(proc):
            proc.kill()
            proc.wait()
            reason = "the launcher must start the child with start_new_session=True"
            write_status(run_dir, state="blocked", blocked_reason=reason)
            self.say(row.run_id, f"blocked: {reason}; halting")
            return QUEUE_HALT
        self.write_record(
            {
                "run_id": row.run_id,
                "attempt": attempt,
                "pgid": proc.pid,
                "pgid_starttime": pid_starttime(proc.pid),
                "boot_id": self.boot,
                "launch_mono": mono0,
                "launch_utc": start_utc,
                "susp_offset_start": susp0,
            }
        )
        rc, hung = self.supervise(row, run_dir, proc, mono0)
        out = self.finish(
            row,
            run_dir,
            attempt=attempt,
            rc=rc,
            hung=hung,
            susp_delta_s=self.susp_offset() - susp0,
            boot_changed=False,
            wall_s=time.monotonic() - mono0,
            start_utc=start_utc,
        )
        self.clear_record()
        return out

    @staticmethod
    def _own_group(proc: subprocess.Popen) -> bool:
        try:
            return os.getpgid(proc.pid) == proc.pid
        except ProcessLookupError:
            return True  # already gone and reaped: nothing left to kill wrongly

    def hung(self, row: QueueRow, run_dir: Path, launch_mono: float) -> bool:
        now = time.monotonic()
        if row.kind == "bench":
            return now - launch_mono > self.bench_timeout_s
        try:
            st = read_status(run_dir) or {}
        except StatusError as e:
            self.say(row.run_id, f"warning: {e}; the hang clock runs from the last good beat")
            return False
        mono = st.get(F_MONO)
        beat = float(mono) if isinstance(mono, int | float) else launch_mono
        return now - beat > self.hang_s

    def watch_disk(self, row: QueueRow, run_dir: Path) -> None:
        now = time.monotonic()
        if now - self._disk_t < self.disk_every_s:
            return
        self._disk_t = now
        state = self.disk_check(self.repo_root)
        if state.level != self._disk_level and state.level in ("warn", "halt"):
            event(run_dir, f"disk_{state.level}", "queue", detail=state.detail)
            self.say(row.run_id, f"disk {state.level}: {state.detail} (the current run continues)")
        self._disk_level = state.level

    def hang_kill(self, row: QueueRow, run_dir: Path, pgid: int, alive: Callable[[], bool]) -> None:
        event(run_dir, "hang_kill", "queue", pgid=pgid, hang_s=self.hang_s)
        self.say(
            row.run_id,
            f"no heartbeat: SIGTERM to group {pgid}, SIGKILL after {self.term_grace_s:g} s",
        )
        if kill_group(pgid, grace_s=self.term_grace_s, alive=alive):
            self.say(row.run_id, "SIGKILL sent")

    def supervise(
        self, row: QueueRow, run_dir: Path, proc: subprocess.Popen, launch_mono: float
    ) -> tuple[int, bool]:
        """Wait for our own child: ``(returncode, hung)``."""
        while True:
            try:
                return proc.wait(timeout=self.poll_s), False
            except subprocess.TimeoutExpired:
                pass
            if self.hung(row, run_dir, launch_mono):
                self.hang_kill(row, run_dir, proc.pid, lambda: proc.poll() is None)
                return proc.wait(), True
            self.watch_disk(row, run_dir)

    def watch_adopted(
        self,
        row: QueueRow,
        run_dir: Path,
        *,
        alive: Callable[[], bool],
        pgid: int,
        launch_mono: float,
        kill_now: bool,
    ) -> bool:
        """Watch a child some earlier queue launched (no exit code available); True if hung."""
        while alive():
            if kill_now or self.hung(row, run_dir, launch_mono):
                self.hang_kill(row, run_dir, pgid, alive)
                t_end = time.monotonic() + 5.0
                while alive() and time.monotonic() < t_end:
                    time.sleep(0.05)
                return True
            self.watch_disk(row, run_dir)
            time.sleep(self.poll_s)
        return False

    def infer_rc(self, row: QueueRow, run_dir: Path, attempt: int) -> int | None:
        """Exit code of a child that died unwatched: 0 if it recorded itself done (status, or its
        own ledger charge), else unknown."""
        st = read_status(run_dir) or {}
        if st.get(F_STATE) == "done":
            return 0
        own = _charged(self.budget_path, row.run_id, attempt)
        return 0 if own is not None and own["outcome"] == "done" else None

    def finish(
        self,
        row: QueueRow,
        run_dir: Path,
        *,
        attempt: int,
        rc: int | None,
        hung: bool,
        susp_delta_s: float,
        boot_changed: bool,
        wall_s: float,
        start_utc: str,
        note: str = "",
    ) -> _Outcome:
        """Turn one ended attempt into the run's next state; charge it; record it.

        Idempotent per attempt (a queue that crashed between the charge and the status write
        reaches here again at its next start): the ledger and the history are each written once.
        The charge goes first, so a crash can never lose it."""
        st = read_status(run_dir) or {}
        history = list(st.get(F_HISTORY) or [])
        if any(h.get("attempt") == attempt for h in history):
            return _Outcome(st[F_STATE])
        cause, counted = classify_exit(
            rc, susp_delta_s=susp_delta_s, boot_changed=boot_changed, hung=hung
        )
        end_ckpt, prior = st.get(F_CKPT_STEP), st.get(F_CKPT_STEP_MAX)
        progress = isinstance(end_ckpt, int) and (not isinstance(prior, int) or end_ckpt > prior)
        streak = 0 if progress else int(st.get(F_COUNTED) or 0) + (1 if counted else 0)
        if cause == "ok":
            state = "done"
        elif cause in BLOCKING_CAUSES:
            state = "blocked"
        elif streak > row.max_resumes:
            state = "failed"
        else:
            state = "interrupted"
        useful = state == "done" or progress
        category = row.budget_category if useful else LOST_CATEGORY
        if state in ("done", "failed"):
            outcome = state
        else:
            outcome = "interrupted" if progress else "lost"
        wall_s = max(0.0, wall_s)
        end_utc = utc_now()
        if _charged(self.budget_path, row.run_id, attempt) is None:
            budget.charge(
                self.budget_path,
                run_id=row.run_id,
                attempt=attempt,
                category=category,
                wall_s=wall_s,
                cuda_gpu_s=max(0.0, float(st.get(F_CUDA_GPU_S) or 0.0)),
                start_utc=start_utc,
                end_utc=end_utc,
                outcome=outcome,
                code_commit=self.commit,
                note=f"cause={cause} rc={rc} counted={counted}{note}",
            )
        entry = {
            "attempt": attempt,
            "start_utc": start_utc,
            "end_utc": end_utc,
            "rc": rc,
            "cause": cause,
            "counted": counted,
            "progress": progress,
            "wall_s": wall_s,
            "outcome": outcome,
            "state": state,
        }
        steps = [s for s in (end_ckpt, prior) if isinstance(s, int)]
        new_max = max(steps) if steps else None
        write_status(
            run_dir,
            state=state,
            cause=cause,
            counted_attempts=streak,
            ckpt_step_max=new_max,
            history=[*history, entry],
            blocked_reason=f"exit {rc}: {cause} (human)" if state == "blocked" else None,
        )
        event(
            run_dir, "attempt_end", "queue", **{k: v for k, v in entry.items() if k != "start_utc"}
        )
        if cause == "suspend":
            event(run_dir, "suspend_detected", "queue", attempt=attempt, susp_delta_s=susp_delta_s)
        self.say(
            row.run_id,
            f"attempt {attempt} ended rc={rc} cause={cause} counted={counted} -> {state} "
            f"(no-progress streak {streak}/{row.max_resumes}, {wall_s:.0f} s, {outcome})",
        )
        delay = backoff_s(max(streak, 1)) if state == "interrupted" and counted else 0.0
        return _Outcome(state, delay, bool(st.get(F_COOLDOWN)))

    # ----------------------------------------------------------------- startup

    def after(self, row: QueueRow, out: _Outcome) -> None:
        if out.cooldown:
            self.cooldown_from = self.run_dir(row)
        if out.delay_s:
            self.say(row.run_id, f"backoff {out.delay_s:g} s before relaunch")
            self.sleep(out.delay_s)

    def reconcile_record(self, by_id: Mapping[str, QueueRow]) -> int | None:
        """Finish the attempt named by the launch record, if any: adopt its child when it still
        runs (it may be in its own preflight, before it wrote any status), else account for it."""
        rec = self.read_record()
        if rec is None:
            return None
        row = by_id.get(rec.get("run_id"))
        if row is None:
            self.say(
                "-",
                f"launch record {self.record_path()} names {rec.get('run_id')!r}, not in this queue; halting",
            )
            return QUEUE_HALT
        run_dir = self.run_dir(row)
        attempt, pgid, start = int(rec["attempt"]), int(rec["pgid"]), rec.get("pgid_starttime")
        same_boot = rec.get("boot_id") == self.boot

        def alive() -> bool:  # the group leader (uv), or the python child inside that group
            if not same_boot:
                return False
            if isinstance(start, int) and pid_alive(pgid, start):
                return True
            st = read_status(run_dir) or {}
            pid, pstart = st.get(F_PID), st.get(F_PID_STARTTIME)
            if not (isinstance(pid, int) and isinstance(pstart, int) and pid_alive(pid, pstart)):
                return False
            try:
                return os.getpgid(pid) == pgid
            except ProcessLookupError:
                return False

        hung = False
        launch_mono = float(rec["launch_mono"])
        if alive():
            self.say(row.run_id, f"adopting live child of attempt {attempt} (group {pgid})")
            hung = self.watch_adopted(
                row, run_dir, alive=alive, pgid=pgid, launch_mono=launch_mono, kill_now=False
            )
            wall = time.monotonic() - launch_mono
            delta = self.susp_offset() - float(rec["susp_offset_start"])
            note = " adopted"
        else:
            st = read_status(run_dir) or {}
            mono = st.get(F_MONO)
            wall = (float(mono) if isinstance(mono, int | float) else launch_mono) - launch_mono
            delta = self.susp_offset() - float(rec["susp_offset_start"]) if same_boot else 0.0
            note = " found dead at queue start; wall_s up to its last beat"
        out = self.finish(
            row,
            run_dir,
            attempt=attempt,
            rc=self.infer_rc(row, run_dir, attempt),
            hung=hung,
            susp_delta_s=delta,
            boot_changed=not same_boot,
            wall_s=wall,
            start_utc=str(rec.get("launch_utc") or utc_now()),
            note=note,
        )
        self.clear_record()
        self.after(row, out)
        return None

    def reconcile_status(self, row: QueueRow, run_dir: Path, action: str) -> None:
        """The table path for a running/evaluating status with no launch record."""
        st = read_status(run_dir) or {}
        attempt = st.get(F_ATTEMPTS)
        attempt = (
            attempt
            if isinstance(attempt, int)
            else budget.next_attempt(self.budget_path, row.run_id)
        )
        launch_mono = st.get(F_LAUNCH_MONO)
        start_utc = str(st.get(F_LAUNCH_UTC) or utc_now())
        same_boot = st.get(F_BOOT_ID) == self.boot
        s0 = st.get(F_SUSP_OFFSET_START)
        delta = self.susp_offset() - float(s0) if same_boot and isinstance(s0, int | float) else 0.0
        if action in (ADOPT, HANG_KILL):
            pid, pstart = int(st[F_PID]), int(st[F_PID_STARTTIME])
            pgid = int(st.get(F_PGID) or pid)

            def alive() -> bool:
                return pid_alive(pid, pstart)

            base = float(launch_mono) if isinstance(launch_mono, int | float) else time.monotonic()
            self.say(row.run_id, f"{action}: live child pid {pid} (group {pgid})")
            hung = self.watch_adopted(
                row,
                run_dir,
                alive=alive,
                pgid=pgid,
                launch_mono=base,
                kill_now=action == HANG_KILL,
            )
            wall, rc = time.monotonic() - base, self.infer_rc(row, run_dir, attempt)
            note = " adopted"
        else:  # RESUME / RESTART: the child is gone
            hung, rc = False, self.infer_rc(row, run_dir, attempt)
            mono = st.get(F_MONO)
            if isinstance(launch_mono, int | float) and isinstance(mono, int | float):
                wall = float(mono) - float(launch_mono)
            else:
                wall = 0.0
            note = f" found dead at queue start ({action}); wall_s up to its last beat"
        out = self.finish(
            row,
            run_dir,
            attempt=attempt,
            rc=rc,
            hung=hung,
            susp_delta_s=delta,
            boot_changed=not same_boot,
            wall_s=wall,
            start_utc=start_utc,
            note=note,
        )
        self.after(row, out)

    def startup(self) -> int | None:
        code = self.reconcile_record({r.run_id: r for r in self.rows})
        if code is not None:
            return code
        for row in self.rows:
            run_dir = self.run_dir(row)
            action = reconcile(
                run_dir,
                pid_alive=pid_alive,
                now_mono=time.monotonic(),
                boot_id=self.boot,
                hang_s=self.hang_s,
            )
            if action == ORPHAN:
                reason = "orphan run dir: it exists but has no status.json (human)"
                write_status(run_dir, run_id=row.run_id, state="blocked", blocked_reason=reason)
                self.say(row.run_id, f"blocked: {reason}; halting")
                return QUEUE_HALT
            if action in (COMMIT_STAGED, RE_EVAL):
                self.say(row.run_id, f"{action}: a Phase-3 evaluation action; nothing done here")
            elif action in (ADOPT, HANG_KILL, RESUME, RESTART):
                self.reconcile_status(row, run_dir, action)
        return None

    # ----------------------------------------------------------------- main loop

    def loop(self) -> int:
        while (row := next_runnable(self.rows, self.states())) is not None:
            if (head := self.head(self.repo_root)) != self.commit:
                self.say(row.run_id, f"HEAD {head} != queue start commit {self.commit}; halting")
                return QUEUE_HALT
            if self.cooldown_from is not None:
                event(self.cooldown_from, "cooldown", "queue", seconds=self.cooldown_s)
                self.say(
                    row.run_id,
                    f"cooldown requested by {self.cooldown_from.name}: idle {self.cooldown_s:g} s",
                )
                self.sleep(self.cooldown_s)
                self.cooldown_from = None
            st = read_status(self.run_dir(row)) or {}
            if int(st.get(F_COUNTED) or 0) > row.max_resumes:  # defensive: finish() sets failed
                write_status(self.run_dir(row), state="failed")
                continue
            out = self.attempt(row)
            if isinstance(out, int):
                return out
            if out.state == "blocked":
                self.say(
                    row.run_id, "blocked: a human must look (status.json blocked_reason); halting"
                )
                return QUEUE_HALT
            self.after(row, out)
        states = self.states()
        left = {rid: s for rid, s in states.items() if s not in DONE_STATES}
        if left:
            self.say("-", f"nothing runnable left; not done: {left}")
            return QUEUE_INCOMPLETE
        self.say("-", "every row done")
        return QUEUE_OK


def _try_lock(path: Path) -> int | None:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode("ascii"))  # for humans: which process holds it
    return fd


def _print(line: str) -> None:
    print(line, flush=True)


def run_queue(
    queue_csv: Path,
    *,
    launch: Callable[[QueueRow], subprocess.Popen],
    repo_root: Path,
    hang_s: float = HANG_S,
    poll_s: float = POLL_S,
    budget_path: Path = Path("results/budget.csv"),
    runs_root: Path | None = None,
    preflight_fn: Callable[[QueueRow], list[str]] | None = None,
    head: Callable[[Path], str] = git_head,
    sleep: Callable[[float], None] = time.sleep,
    susp_offset: Callable[[], float] = suspend_offset,
    disk_check: Callable[[Path], DiskState] = disk.check,
    term_grace_s: float = TERM_GRACE_S,
    repreflight_s: float = REPREFLIGHT_S,
    cooldown_s: float = COOLDOWN_S,
    disk_every_s: float = DISK_CHECK_S,
    bench_timeout_s: float = BENCH_TIMEOUT_S,
    out: Callable[[str], None] | None = None,
) -> int:
    """Run the queue to the end; return a ``QUEUE_*`` code (see the module docstring).

    ``launch(row)`` must return a ``Popen`` started with ``start_new_session=True``.
    ``preflight_fn(row)`` returns ``PREFLIGHT-FAIL`` lines (default: :func:`default_preflight`).
    ``sleep`` is used for the long waits only (backoff, cooldown, re-preflight); supervision polls
    with real time. Relative ``budget_path`` and the default ``runs_root`` resolve against
    ``repo_root``."""
    repo_root = Path(repo_root)
    runs_root = Path(runs_root) if runs_root is not None else repo_root / "runs"
    budget_path = budget_path if budget_path.is_absolute() else repo_root / budget_path
    say = out or _print
    runs_root.mkdir(parents=True, exist_ok=True)
    lock_fd = _try_lock(runs_root / LOCK_NAME)
    if lock_fd is None:
        say(f"QUEUE {utc_now()} - another queue holds {runs_root / LOCK_NAME}; not starting")
        return QUEUE_LOCKED
    try:
        try:
            rows = read_queue(queue_csv)
        except (OSError, ValueError) as e:
            say(f"QUEUE {utc_now()} - cannot use queue file: {e}")
            return QUEUE_USAGE
        budget_path.parent.mkdir(parents=True, exist_ok=True)
        commit = head(repo_root)
        q = _Queue(
            rows=rows,
            launch=launch,
            repo_root=repo_root,
            runs_root=runs_root,
            budget_path=budget_path,
            preflight_fn=preflight_fn or default_preflight(repo_root, commit),
            head=head,
            sleep=sleep,
            susp_offset=susp_offset,
            disk_check=disk_check,
            out=say,
            hang_s=hang_s,
            poll_s=poll_s,
            term_grace_s=term_grace_s,
            repreflight_s=repreflight_s,
            cooldown_s=cooldown_s,
            disk_every_s=disk_every_s,
            bench_timeout_s=bench_timeout_s,
            commit=commit,
            boot=current_boot_id(),
        )
        q.say("-", f"start: {len(rows)} rows from {queue_csv}, commit {commit}, pid {os.getpid()}")
        try:
            code = q.startup()
            return code if code is not None else q.loop()
        except StatusError as e:
            q.say("-", f"unreadable status ({e}); halting for a human")
            return QUEUE_HALT
    finally:
        os.close(lock_fd)  # closing the fd releases the flock


def run_default(
    queue_csv: Path,
    *,
    repo_root: Path,
    device: str | None = None,
    runs_root: Path | None = None,
    data_root: Path | None = None,
    budget_path: Path = Path("results/budget.csv"),
) -> int:
    """The production entry (``tools/runqueue.py``): real launcher, preflight and clocks."""
    repo_root = Path(repo_root)
    budget_abs = budget_path if budget_path.is_absolute() else repo_root / budget_path
    launch = default_launcher(
        repo_root,
        git_head(repo_root),
        device=device,
        data_root=data_root,
        runs_root=runs_root,
        budget_path=budget_abs,
    )
    return run_queue(
        queue_csv, launch=launch, repo_root=repo_root, runs_root=runs_root, budget_path=budget_abs
    )


# --------------------------------------------------------------------------- status table


def _train_log_tail(path: Path) -> dict[str, str]:
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    try:
        rows = rows_as_dicts(decode_csv_lines(data), path)
    except (ValueError, UnicodeDecodeError):
        return {}
    return rows[-1] if rows else {}


def _num(v: Any, fmt: str = "{:.0f}") -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "-"
    return fmt.format(x) if math.isfinite(x) else "-"


def status_lines(
    rows: Sequence[QueueRow],
    runs_root: Path,
    *,
    now_mono: float | None = None,
    boot_id: str | None = None,
) -> list[str]:
    """The human window (ruling R2): one line per row with state, attempts (ledger number) and
    the no-progress streak, live epoch, last-beat age (seconds; only while a child may be alive
    and in this boot), img/s of the last finished epoch (``train_log.csv`` tail, else the last
    beat) and the last cause."""
    now = time.monotonic() if now_mono is None else now_mono
    boot = current_boot_id() if boot_id is None else boot_id
    lines = [
        f"{'#':>3} {'run_id':<36} {'state':<11} {'att':>3} {'cnt':>3} {'epoch':>5} {'beat_s':>7} {'img/s':>8} cause"
    ]
    for row in rows:
        run_dir = Path(runs_root) / row.run_id
        try:
            st = read_status(run_dir) or {F_STATE: "queued"}
        except StatusError:
            st = {F_STATE: "UNREADABLE"}
        tail = _train_log_tail(run_dir / "train_log.csv")
        epoch = st.get(F_EPOCH) if st.get(F_EPOCH) is not None else tail.get("epoch")
        img = tail.get("img_per_s") or st.get(F_IMG_PER_S)
        live = st.get(F_STATE) in ("preflight", "running", "evaluating")
        mono = st.get(F_MONO)
        age = (
            _num(now - mono)
            if live and st.get(F_BOOT_ID) == boot and isinstance(mono, int | float)
            else "-"
        )
        lines.append(
            f"{row.order:>3} {row.run_id:<36} {st[F_STATE]:<11} {st.get(F_ATTEMPTS, 0) or 0:>3} "
            f"{st.get(F_COUNTED, 0) or 0:>3} {_num(epoch, '{:.0f}'):>5} {age:>7} {_num(img):>8} "
            f"{st.get(F_CAUSE) or '-'}"
        )
    return lines
