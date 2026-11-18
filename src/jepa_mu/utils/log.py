"""Crash-safe log and write primitives: the only writers of ``train_log.csv``, ``events.jsonl``,
``mediators.jsonl`` and (via :func:`atomic_write_json`) ``status.json`` / ``meta.json`` (06 §4).

Why this shape (the *why*, since the project is also a learning exercise):

* A crash must lose at most one log line. So each line is a single ``os.write`` on an fd opened
  ``O_WRONLY|O_APPEND|O_CREAT`` and is ``fsync``-ed before we return. With ``O_APPEND`` the kernel
  picks the offset atomically, so several writers (trainer, sidecar, queue) can share one file
  without interleaving bytes inside a line.
* A crash *during* a write can still leave a torn last line (no trailing newline). Re-openers cut
  it with :func:`repair_tail`; every complete line stays.
* Whole-file replacements (``status.json``, a rewound CSV) are never edited in place: write a
  temp file in the same directory, ``fsync`` it, ``os.replace`` it over the target, ``fsync`` the
  directory so the rename itself survives power loss.

Stdlib only, and no numpy import (numpy values are recognised by duck typing), so this module is
safe to import before BLAS threads are pinned.
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jepa_mu.utils.hashing import canonical_json

EVENT_KINDS: frozenset[str] = frozenset(
    {
        "attempt_start",
        "attempt_end",
        "resume",
        "checkpoint",
        "oom",
        "nonfinite",
        "stop",
        "determinism_warning",
        "throttle_alert",
        "throughput_alert",
        "cooldown_requested",
        "cooldown",
        "ac_lost",
        "ac_restored",
        "disk_warn",
        "disk_halt",
        "hang_kill",
        "suspend_detected",
        "preflight_fail",
        "gc",
        "heartbeat_gap",
        "note",
    }
)

_NL = b"\n"


def utc_now() -> str:
    """UTC ISO-8601 with milliseconds and ``Z``: ``2026-11-19T01:02:03.456Z``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# --------------------------------------------------------------------------- low-level writes


def write_all(fd: int, data: bytes) -> None:
    """``os.write`` until everything is out (a short write on a regular file is rare, not
    impossible); the normal path is exactly one call."""
    view = memoryview(data)
    while view:
        n = os.write(fd, view)
        view = view[n:]


def fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_bytes(path: Path, data: bytes) -> None:
    """Append ``data`` with one ``os.write`` on an ``O_APPEND`` fd, then ``fsync``."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        write_all(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` atomically: tmp in the same dir, fsync, replace, fsync dir.

    A reader sees either the old file or the new one, never a mixture; after a crash the rename
    is durable because the directory entry was fsynced too.
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        try:
            write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    fsync_dir(path.parent)


def atomic_write_json(path: Path, obj: Mapping) -> None:
    """``atomic_write_bytes`` of ``canonical_json(jsonable(obj))`` (sorted keys, ``%.12g``)."""
    atomic_write_bytes(path, canonical_json(jsonable(obj)).encode("utf-8"))


def _cut_torn_tail(fd: int) -> int:
    """On an open fd: truncate to just after the last ``b"\\n"`` (0 if none); return bytes cut."""
    size = os.fstat(fd).st_size
    pos = size
    keep = 0  # bytes to keep: offset just after the last newline
    chunk = 1 << 16
    while pos > 0:
        start = max(0, pos - chunk)
        buf = os.pread(fd, pos - start, start)
        i = buf.rfind(_NL)
        if i >= 0:
            keep = start + i + 1
            break
        pos = start
    cut = size - keep
    if cut:
        os.ftruncate(fd, keep)
        os.fsync(fd)
    return cut


def repair_tail(path: Path) -> int:
    """Truncate the bytes after the last ``b"\\n"`` (a torn final line); return bytes cut.

    A file with no newline at all is cut to empty. A missing file is a no-op (returns 0).
    Not safe against concurrent appenders; multi-writer files use :func:`append_line_guarded`.
    """
    try:
        fd = os.open(Path(path), os.O_RDWR)
    except FileNotFoundError:
        return 0
    try:
        return _cut_torn_tail(fd)
    finally:
        os.close(fd)


def append_line_guarded(path: Path, line: bytes) -> None:
    """Append one whole line to a file that several processes write (``events.jsonl``).

    Under ``flock(LOCK_EX)`` on the ``O_APPEND`` fd: if the file does not end in a newline (a
    previous writer crashed mid-line) cut that torn tail first, then ``os.write`` the line once
    and ``fsync``. Doing the repair inside the same lock as the write means it can never cut a
    line another writer is still writing, and a torn line can never get glued to a good one.
    """
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        size = os.fstat(fd).st_size
        if size > 0 and os.pread(fd, 1, size - 1) != _NL:
            _cut_torn_tail(fd)
        write_all(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)  # closing releases the flock


# --------------------------------------------------------------------------- jsonable


def _is_numpy(obj: Any) -> bool:
    return type(obj).__module__.split(".")[0] == "numpy"


def _walk(obj: Any, path: str, bad: list[str]) -> Any:
    if _is_numpy(obj) and hasattr(obj, "tolist"):
        obj = obj.tolist()  # numpy scalar -> python scalar, ndarray -> nested lists
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        x = float(obj)
        if math.isfinite(x):
            return x
        bad.append(path)
        return None
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    if isinstance(obj, Mapping):
        return {k: _walk(v, f"{path}.{k}" if path else str(k), bad) for k, v in obj.items()}
    if isinstance(obj, (set, frozenset)):  # iteration order would depend on str-hash seeds
        obj = sorted(obj, key=repr)
    if isinstance(obj, (list, tuple)):
        return [_walk(v, f"{path}.{i}" if path else str(i), bad) for i, v in enumerate(obj)]
    return obj  # unsupported: canonical_json raises TypeError, loudly


def jsonable(obj: Any) -> Any:
    """Make ``obj`` safe for ``canonical_json``.

    Non-finite floats become ``None``; when ``obj`` is a mapping the sorted dotted key paths of
    those values (list items by index, e.g. ``"a.0"``) are added under ``"nonfinite"``, merged
    with a caller-supplied list. Numpy scalars/arrays become python scalars/lists, tuples and
    sets become lists, paths become ``str``. Dict keys are left alone, so a non-str key still
    raises in ``canonical_json``. A non-mapping top-level value cannot carry a ``nonfinite``
    field, so its non-finite floats are just ``None``.
    """
    bad: list[str] = []
    out = _walk(obj, "", bad)
    if bad and isinstance(out, dict):
        prior = out.get("nonfinite")
        if isinstance(prior, list):
            bad = [*bad, *prior]
        out["nonfinite"] = sorted(set(bad))
    return out


# --------------------------------------------------------------------------- CSV helpers


def format_cell(v: object) -> str:
    """One CSV cell: ``None``/NaN -> ``""``, floats via ``repr`` (round-trip exact), numpy
    scalars unwrapped first (``repr(np.float64(1.5))`` is not ``1.5`` in numpy 2)."""
    if _is_numpy(v) and hasattr(v, "item"):
        v = v.item()  # type: ignore[attr-defined]
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, int):
        return str(int(v))
    if isinstance(v, float):
        return "" if math.isnan(v) else repr(float(v))
    if isinstance(v, str):
        if "\n" in v or "\r" in v:
            raise ValueError("CSV value contains a newline; one line must be one row")
        return v
    raise TypeError(f"CSV cell: unsupported type {type(v).__name__}")


def encode_csv_line(cells: Sequence[str]) -> bytes:
    """One RFC-4180 line ending in ``\\n`` (csv quoting; never ``\\r\\n``)."""
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(cells)
    return buf.getvalue().encode("utf-8")


def complete_lines(data: bytes) -> list[bytes]:
    """The complete (newline-terminated) lines of ``data``, without their newlines; a torn
    tail after the last newline is ignored."""
    cut = data.rfind(_NL)
    return data[: cut + 1].split(_NL)[:-1]


def decode_csv_lines(data: bytes) -> list[list[str]]:
    """Parse the complete lines of ``data`` into cell lists."""
    return list(csv.reader(ln.decode("utf-8") for ln in complete_lines(data)))


def rows_as_dicts(table: list[list[str]], path: Path) -> list[dict[str, str]]:
    """Header-keyed dicts for ``table`` (first line is the header)."""
    if not table:
        return []
    header, body = table[0], table[1:]
    out = []
    for cells in body:
        if len(cells) != len(header):
            raise ValueError(f"{path}: row has {len(cells)} cells, header has {len(header)}")
        out.append(dict(zip(header, cells, strict=True)))
    return out


class CsvLog:
    """Append-only CSV with a header written once. One row = one line = one ``os.write``."""

    def __init__(self, path: Path, columns: Sequence[str]) -> None:
        self.path = Path(path)
        self.columns = tuple(columns)
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"duplicate column names: {self.columns}")
        repair_tail(self.path)
        if not self.path.exists() or self.path.stat().st_size == 0:
            append_bytes(self.path, encode_csv_line(self.columns))
            fsync_dir(self.path.parent)
            return
        table = decode_csv_lines(self.path.read_bytes())
        if not table or tuple(table[0]) != self.columns:
            found = tuple(table[0]) if table else None
            raise ValueError(f"{self.path}: header {found} != columns {self.columns}")

    def append(self, row: Mapping[str, object]) -> None:
        if set(row) != set(self.columns):
            missing = sorted(set(self.columns) - set(row))
            extra = sorted(set(row) - set(self.columns))
            raise ValueError(f"row keys != columns (missing {missing}, extra {extra})")
        cells = [format_cell(row[c]) for c in self.columns]
        append_bytes(self.path, encode_csv_line(cells))

    def rows(self) -> list[dict[str, str]]:
        return rows_as_dicts(decode_csv_lines(self.path.read_bytes()), self.path)

    def rewind(self, keep: Callable[[dict[str, str]], bool]) -> int:
        """Atomically rewrite the file keeping only rows with ``keep(row)``; header preserved.
        Returns the number of rows dropped (0 means the file was not touched).

        Assumes a single writer (the trainer, at resume, before any append): a concurrent append
        during the rewrite would be lost. Never use it on a multi-writer file."""
        lines = complete_lines(self.path.read_bytes())
        header, body = lines[0], lines[1:]
        kept = []
        for line in body:
            cells = decode_csv_lines(line + _NL)[0]
            if keep(dict(zip(self.columns, cells, strict=True))):
                kept.append(line)
        dropped = len(body) - len(kept)
        if dropped:
            atomic_write_bytes(self.path, b"".join(ln + _NL for ln in [header, *kept]))
        return dropped


class JsonlLog:
    """Append-only JSON Lines; each line is ``canonical_json(jsonable(obj))``.

    ``append`` is safe for several writers (see :func:`append_line_guarded`). ``rewind`` is not:
    it assumes a single writer and must never be used on ``events.jsonl``."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        repair_tail(self.path)

    def append(self, obj: Mapping) -> None:
        append_line_guarded(self.path, canonical_json(jsonable(obj)).encode("utf-8"))

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(ln) for ln in complete_lines(self.path.read_bytes())]

    def rewind(self, keep: Callable[[dict], bool]) -> int:
        """Atomically drop rows with ``not keep(row)``; returns rows dropped.

        Single-writer only (the trainer at resume, before any append); never for events.jsonl."""
        if not self.path.exists():
            return 0
        lines = complete_lines(self.path.read_bytes())
        kept = [ln for ln in lines if keep(json.loads(ln))]
        dropped = len(lines) - len(kept)
        if dropped:
            atomic_write_bytes(self.path, b"".join(ln + _NL for ln in kept))
        return dropped


def event(run_dir: Path, kind: str, source: str, **fields: Any) -> None:
    """Append one event to ``run_dir/events.jsonl`` (never rewound: it is the audit trail).

    The line is ``{"ts_utc", "kind", "source", **fields}``, written with one ``os.write`` under
    an exclusive ``flock`` (trainer, sidecar and queue all write this file). A torn tail left by
    a crashed writer is cut inside that same lock, just before the write.
    """
    if kind not in EVENT_KINDS:
        raise ValueError(f"unknown event kind {kind!r}; allowed: {sorted(EVENT_KINDS)}")
    if "ts_utc" in fields:
        raise ValueError("'ts_utc' is set by event()")
    rec = {"ts_utc": utc_now(), "kind": kind, "source": source, **fields}
    line = canonical_json(jsonable(rec)).encode("utf-8")
    append_line_guarded(Path(run_dir) / "events.jsonl", line)
