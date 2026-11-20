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
(02:844 "after completion, ``prev.pt`` is pruned"). It is the previous rotation of
``last.pt``, so a finished run loses nothing it can still need. Never collected: weights files
(``best.pt`` and the later ``primary.pt``/``hfix.pt``/``init.pt``), and anything inside a
``runs/{run_id}.failed.{n}`` directory, which is kept as evidence (05:134-136). ``features/``
caches and pilot checkpoints are Phase 3 (they depend on verified ``results.csv`` rows).

GC in Phase 3
-------------
The queue's ``GC`` action collects a grid run once its rows are committed
(``eval.cache_gc.gc_run``; P7 does the same): its pooled feature arrays go, and so do its
training checkpoints, :func:`collected_plan`. A sweep point is never collected and keeps both
(06 §8.3). :func:`pilot_plan` prunes the pilot checkpoints after gate 3 (06 §8.3):
``ckpt/last.pt`` of a done P1 run, once ``results/g3/g3.json`` exists. ``tools/gc.py`` applies
:func:`gc_plan` and :func:`pilot_plan`, as a dry run unless given ``--apply``.

**A collected run drops its checkpoints** (user decision 2026-11-20, user page §9.6, gate
ledger Entry 9; it replaces 06 §8.3's "finished runs keep ``last.pt`` + ``best.pt``"). The
files are ``ckpt/last.pt``, ``ckpt/best.pt`` and ``ckpt/prev.pt``. *Why it is safe:* nothing
reads ``ckpt/`` after ``gc``. ``last.pt`` and ``prev.pt`` are resume state, and a collected run
never resumes, since ``gc`` is a done state. ``best.pt`` holds the same best weights as
``primary.pt``, and no code reads it. Re-evaluation extracts from ``primary.pt`` / ``hfix.pt``
only (``eval.stage``, G-A14). *The price:* a collected run's training cannot be continued past
its stop. It keeps ``init.pt``, ``primary.pt`` and ``hfix.pt``. The decision does not reach
P1's ``ckpt/best.pt``, which no rule deletes, or a sweep point's ``ckpt/last.pt``.

**One validated deleter.** Every rule in this module, each a checkpoint rule, deletes through
:func:`delete_plan`, which validates the whole plan before it deletes anything
(:func:`check_plan`). The feature arrays are not one of these rules: ``eval.cache_gc.gc_cache``
deletes them. Each path must be a regular file
(never a symlink) inside the run directory, outside any ``.failed.`` directory, and never a
weights file. The one exception is ``collected=True``: there, ``ckpt/best.pt`` is allowed, and
the plan may hold nothing but the three files above. So ``best.pt`` can be deleted only by
collection, and :func:`gc_apply` (the other rules) refuses it as before.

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
# User decision §9.6 (gate ledger Entry 9): what a collected grid run drops, and what it keeps.
COLLECTED_CKPTS = ("ckpt/last.pt", "ckpt/best.pt", "ckpt/prev.pt")
COLLECTED_KEEPS = WEIGHTS_FILES - {"best.pt"}  # init.pt, primary.pt, hfix.pt
FAILED_MARK = ".failed."
PILOT_PREFIX = "p1-"  # P1's pilot runs: phase p1 of the run-id grammar (05 §2.3)
G3_RECORD = Path("results/g3/g3.json")  # ``analysis.g3.write_g3``'s record: gate 3 has run


class GcRefused(ValueError):
    """:func:`check_plan` refused a path of a deletion plan, so nothing was deleted."""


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
    stay, ``ckpt/best.pt`` included (``gc_apply`` refuses them). Only collection
    (:func:`collected_plan`) deletes a ``best.pt``, and a P1 run is never collected. A
    ``.failed.{n}`` directory is evidence. Pure: deletes nothing."""
    run_dir = Path(run_dir)
    last = run_dir / "ckpt" / "last.pt"
    if not run_dir.name.startswith(PILOT_PREFIX) or not _done(run_dir):
        return []
    return [last] if last.is_file() else []


def collected_plan(run_dir: Path) -> list[Path]:
    """User decision §9.6 (module docstring): the checkpoints a grid run drops when it is
    collected. These are ``ckpt/last.pt``, ``ckpt/best.pt`` and ``ckpt/prev.pt``, those that
    exist, in that order. Delete them with :func:`delete_plan` and ``collected=True``.

    It reads no status: its one caller, ``eval.cache_gc.gc_run``, collects only a run whose rows
    are committed (the queue's ``GC``, P7). ``is_file`` follows a symlink. So a link to a regular
    file is listed, and the deleter then refuses it. A dangling link, or a link to a directory, is
    not listed and stays, untouched. Pure: deletes nothing."""
    run_dir = Path(run_dir)
    return [run_dir / rel for rel in COLLECTED_CKPTS if (run_dir / rel).is_file()]


def check_plan(plan: Sequence[Path], run_dir: Path, *, collected: bool = False) -> list[str]:
    """Validate a whole deletion plan, and return its paths relative to ``run_dir`` (posix), or
    raise :class:`GcRefused` (a ``ValueError``) at the first path refused. Each path must be:

    * inside ``run_dir`` once resolved, so a symlinked parent (``ckpt/`` linked elsewhere) is
      caught;
    * outside any ``.failed.`` directory (evidence, 05:134-136), whether the name is
      ``run_dir``'s own or its resolved one;
    * not a weights file;
    * a regular file, not a symlink.

    ``collected`` selects the §9.6 rule (:func:`collected_plan`). Its weights exception is
    ``ckpt/best.pt``, and its plan may name nothing but :data:`COLLECTED_CKPTS`, so
    ``init.pt``, ``primary.pt`` and ``hfix.pt`` stay refused. Pure: deletes nothing."""
    run_dir = Path(run_dir)
    root = run_dir.resolve()
    refused = COLLECTED_KEEPS if collected else WEIGHTS_FILES
    rels: list[str] = []
    for p in plan:
        rp = Path(p).resolve()
        if not rp.is_relative_to(root):
            raise GcRefused(f"gc: {p} is not inside {run_dir}")
        rel = rp.relative_to(root)
        # the run dir's own name too: a link named "….failed.n" may resolve to a plain name
        names = (run_dir.name, root.name, *rel.parts)
        if rp.name in refused or any(FAILED_MARK in s for s in names):
            raise GcRefused(f"gc: refusing to delete {p} (weights or failed-attempt evidence)")
        if collected and rel.as_posix() not in COLLECTED_CKPTS:
            raise GcRefused(f"gc: {p} is not one of {', '.join(COLLECTED_CKPTS)}")
        if Path(p).is_symlink() or not rp.is_file():
            raise GcRefused(f"gc: {p} is not a regular file")
        rels.append(rel.as_posix())
    return rels


def delete_plan(
    plan: Sequence[Path], run_dir: Path, *, collected: bool = False
) -> tuple[list[str], int]:
    """The one deleter. It runs :func:`check_plan` on the whole plan first, so a refused path
    deletes nothing, then deletes the files. It returns their relative paths and the bytes
    freed (``st_size``). It writes no event: :func:`gc_apply` and ``eval.cache_gc.gc_run`` write
    their own, one per run."""
    rels = check_plan(plan, run_dir, collected=collected)
    freed = 0
    for p in plan:
        freed += Path(p).stat().st_size
        Path(p).unlink()
    return rels, freed


def gc_apply(plan: Sequence[Path], run_dir: Path) -> None:
    """Delete ``plan`` (from :func:`gc_plan` / :func:`pilot_plan`) through :func:`delete_plan`,
    which refuses every weights file, ``ckpt/best.pt`` included, and record one ``gc`` event in
    the run's ``events.jsonl``. An empty plan writes no event."""
    rels, freed = delete_plan(plan, run_dir)
    if rels:
        event(run_dir, "gc", "gc", paths=rels, bytes=freed)
