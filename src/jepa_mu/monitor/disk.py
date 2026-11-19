"""Disk watchdog and the Phase-2 garbage-collection plan (06 §8.3; digest 06 §1.4, D12).

Two different limits, and why both exist
----------------------------------------
* **Free space on the filesystem** (06:686-687): below 20 GB the queue warns, below 10 GB it
  stops launching new runs (the current run finishes). "GB" is read as 10^9 bytes. On this
  laptop the rule is inert today: about 450 GB are free (digest 06 §0).
* **The project's own footprint** against "everything ≤ 60 GB" (constraints.md:16, 06:684).
  This is the limit that binds here: ``data/`` alone is about 11.4 GB, and unpruned
  checkpoints would reach about 57 GB (D12). So ``data/``, ``runs/`` and ``results/`` are summed
  like ``du`` does (allocated blocks, hard links once, symlinks never followed): warn above
  50 GB, halt above 58 GB, leaving 2 GB of headroom under the cap.

``check`` returns the worse of the two verdicts. The preflight (PF08) refuses a launch on
``halt``; the queue's main loop calls ``check`` every 600 s and emits ``disk_warn`` /
``disk_halt`` events (Task 14).

GC in Phase 2
-------------
Only one thing is collected: ``ckpt/prev.pt`` of a run whose ``status.json`` says ``done``
(02:696-697 "after completion, ``prev.pt`` is pruned"). It is the previous rotation of
``last.pt``, so a finished run loses nothing it can still need. Never collected: weights files
(``best.pt`` and the later ``primary.pt``/``hfix.pt``/``init.pt``), and anything inside a
``runs/{run_id}.failed.{n}`` directory, which is kept as evidence (05:134-136). ``features/``
caches and pilot checkpoints are Phase 3 (they depend on verified ``results.csv`` rows).

GC in Phase 3
-------------
The queue's ``GC`` action collects a grid run's pooled feature arrays once its rows are committed
(``eval.cache_gc.gc_run``); a sweep point keeps its cache (06 §8.3). Here, :func:`pilot_plan`
prunes the pilot checkpoints after gate 3 (06 §8.3): ``ckpt/last.pt`` of a done P1 run, once
``results/g3/g3.json`` exists. ``tools/gc.py`` applies both of this module's rules, as a dry run
unless given ``--apply``. Deleting a finished grid run's ``ckpt/last.pt`` and ``best.pt`` is the
user's decision (user page §9.6), not a rule here.

Stdlib only (plus ``utils.log`` for the ``gc`` event), so the queue can import it cheaply.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from jepa_mu.utils.log import event

FREE_WARN_B = 20 * 10**9
FREE_HALT_B = 10 * 10**9
USAGE_WARN_B = 50 * 10**9
USAGE_HALT_B = 58 * 10**9
USAGE_CAP_B = 60 * 10**9  # "everything ≤ 60 GB" (constraints.md:16); the gates' disk projection
USAGE_DIRS = ("data", "runs", "results")

WEIGHTS_FILES = frozenset({"best.pt", "primary.pt", "hfix.pt", "init.pt"})
FAILED_MARK = ".failed."
PILOT_PREFIX = "p1-"  # P1's pilot runs: phase p1 of the run-id grammar (05 §2.3)
G3_RECORD = Path("results/g3/g3.json")  # ``analysis.g3.write_g3``'s record: gate 3 has run


@dataclass(frozen=True)
class DiskState:
    level: Literal["ok", "warn", "halt"]
    free_b: int
    usage_b: int
    detail: str


def free_bytes(path: Path) -> int:
    """Bytes an unprivileged process can still write on ``path``'s filesystem
    (``f_bavail``, not ``f_bfree``: the root-reserved blocks are not ours)."""
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def usage_bytes(repo_root: Path, dirs: Sequence[str] = USAGE_DIRS) -> int:
    """Allocated bytes under ``repo_root/<dir>`` for each dir, like ``du -s``: ``st_blocks *
    512`` of every entry (directories included), each inode once.

    * A top-level dir that is itself a symlink (``data`` moved to another disk) is followed, and
      its target tree is counted once: the 60 GB cap is the project's footprint, wherever it
      lives. Symlinks *inside* the trees are counted as links and never followed.
    * A missing top-level dir counts 0 (``runs/`` does not exist before the first run).
    * An entry that vanishes mid-walk (a checkpoint rotated, a tmp file renamed) is skipped,
      as ``du`` does: the watchdog runs while training writes.
    """
    seen: set[tuple[int, int]] = set()
    total = 0
    stack: list[Path] = []

    def count(st: os.stat_result) -> bool:
        nonlocal total
        key = (st.st_dev, st.st_ino)
        if key in seen:
            return False
        seen.add(key)
        total += st.st_blocks * 512
        return stat.S_ISDIR(st.st_mode)

    for d in dirs:
        top = Path(repo_root) / d
        try:
            st = os.stat(top)  # follows a top-level symlink
        except FileNotFoundError:
            continue
        if count(st):
            stack.append(top)
    while stack:
        try:
            entries = list(os.scandir(stack.pop()))
        except FileNotFoundError:
            continue
        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if count(st):
                stack.append(Path(entry.path))
    return total


def _gb(b: int) -> str:
    return f"{b / 10**9:.1f} GB"


def check(
    repo_root: Path,
    *,
    free: Callable[[Path], int] = free_bytes,
    usage: Callable[[Path], int] = usage_bytes,
) -> DiskState:
    """The watchdog verdict. Thresholds are strict: free *below* a free threshold, usage
    *above* a usage threshold; the worse of the two verdicts wins."""
    free_b, usage_b = int(free(repo_root)), int(usage(repo_root))
    halt: list[str] = []
    warn: list[str] = []
    where = "+".join(USAGE_DIRS)
    if free_b < FREE_HALT_B:
        halt.append(f"free {_gb(free_b)} < {_gb(FREE_HALT_B)}")
    elif free_b < FREE_WARN_B:
        warn.append(f"free {_gb(free_b)} < {_gb(FREE_WARN_B)}")
    if usage_b > USAGE_HALT_B:
        halt.append(f"usage {_gb(usage_b)} of {where} > {_gb(USAGE_HALT_B)}")
    elif usage_b > USAGE_WARN_B:
        warn.append(f"usage {_gb(usage_b)} of {where} > {_gb(USAGE_WARN_B)}")
    level: Literal["ok", "warn", "halt"] = "halt" if halt else "warn" if warn else "ok"
    detail = "; ".join(halt + warn) or f"free {_gb(free_b)}, usage {_gb(usage_b)} of {where}"
    return DiskState(level, free_b, usage_b, detail)


def _done(run_dir: Path) -> bool:
    """The run's ``status.json`` says ``done``, and it is not a failed attempt's directory. A
    missing ``status.json`` means "not finished"; a corrupt one raises ``ValueError``, because a
    run whose state cannot be read is a problem to look at, not something to collect."""
    if FAILED_MARK in run_dir.name:
        return False
    status = run_dir / "status.json"
    if not status.is_file():
        return False
    try:
        state = json.loads(status.read_text(encoding="utf-8")).get("state")
    except (json.JSONDecodeError, AttributeError) as e:
        raise ValueError(f"{status}: unreadable status ({e})") from e
    return state == "done"


def gc_plan(run_dir: Path) -> list[Path]:
    """Files GC may delete from one run directory (Phase 2: ``ckpt/prev.pt`` of a ``done`` run).

    Pure: reads ``status.json`` and lists files, deletes nothing (:func:`_done` reads the state).
    """
    run_dir = Path(run_dir)
    prev = run_dir / "ckpt" / "prev.pt"
    return [prev] if _done(run_dir) and prev.is_file() else []


def pilot_plan(run_dir: Path) -> list[Path]:
    """06 §8.3's "pilot checkpoints pruned after gate 3" (review I2, F2c): ``ckpt/last.pt`` of a
    P1 run (``p1-…``) whose status is ``done``.

    The caller applies it only once gate 3 has run (``G3_RECORD`` exists under the root). A done
    run never resumes, and ``last.pt`` is resume state only: nothing reads it after the run
    (the queue looks at ``ckpt/`` only for a dead running or evaluating run). The weights files
    stay, ``ckpt/best.pt`` included, as every GC rule here keeps them (``gc_apply`` refuses
    them); a ``.failed.{n}`` directory is evidence. Pure: deletes nothing."""
    run_dir = Path(run_dir)
    last = run_dir / "ckpt" / "last.pt"
    if not run_dir.name.startswith(PILOT_PREFIX) or not _done(run_dir):
        return []
    return [last] if last.is_file() else []


def gc_apply(plan: Sequence[Path], run_dir: Path) -> None:
    """Delete ``plan`` (from :func:`gc_plan`) and record one ``gc`` event in the run's
    ``events.jsonl``. Every path is validated before anything is deleted: it must be a regular
    file inside ``run_dir``, not a weights file, not inside a ``.failed.`` directory."""
    run_dir = Path(run_dir)
    root = run_dir.resolve()
    rels: list[str] = []
    for p in plan:
        rp = Path(p).resolve()
        if not rp.is_relative_to(root):
            raise ValueError(f"gc: {p} is not inside {run_dir}")
        rel = rp.relative_to(root)
        if rp.name in WEIGHTS_FILES or any(FAILED_MARK in s for s in (root.name, *rel.parts)):
            raise ValueError(f"gc: refusing to delete {p} (weights or failed-attempt evidence)")
        if Path(p).is_symlink() or not rp.is_file():
            raise ValueError(f"gc: {p} is not a regular file")
        rels.append(rel.as_posix())
    if not rels:
        return
    freed = 0
    for p in plan:
        freed += Path(p).stat().st_size
        Path(p).unlink()
    event(run_dir, "gc", "gc", paths=rels, bytes=freed)
