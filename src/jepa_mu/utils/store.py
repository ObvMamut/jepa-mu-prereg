"""Locked, append-only CSV shared by several processes (budget ledger now; ``results.csv`` in
Phase 3). Digest 06 D06: appends are idempotent, so a crashed writer can simply run again.

Protocol of :meth:`LockedCsv.append`, all under ``flock(LOCK_EX)`` on a side lock file:

1. cut a torn final line (``repair_tail``); 2. read the existing keys; 3. per new row: same key and
same bytes (ignoring the ``volatile`` columns, e.g. a retry's fresh timestamp) -> skip; same key
but different bytes -> :class:`DuplicateKeyError` (a real conflict is an error, never an
overwrite); otherwise append. The batch is all-or-nothing: conflicts are detected before any byte
is written, then every new row goes out in one ``os.write`` followed by ``fsync``.
"""

from __future__ import annotations

import fcntl
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from jepa_mu.utils.log import (
    decode_csv_lines,
    encode_csv_line,
    format_cell,
    fsync_dir,
    repair_tail,
    rows_as_dicts,
    write_all,
)


class DuplicateKeyError(RuntimeError):
    """Same key as an existing row, but the row's bytes differ (outside the volatile columns)."""


class LockedCsv:
    volatile: tuple[str, ...] = ("timestamp_utc",)

    def __init__(
        self,
        path: Path,
        columns: Sequence[str],
        key: Sequence[str],
        lock: Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.columns = tuple(columns)
        self.key = tuple(key)
        self.lock = (
            Path(lock) if lock is not None else self.path.with_name(self.path.name + ".lock")
        )
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"duplicate column names: {self.columns}")
        unknown = [k for k in self.key if k not in self.columns]
        if not self.key or unknown:
            raise ValueError(
                f"key {self.key} must be non-empty and within columns (bad: {unknown})"
            )

    def _locked(self, op: int) -> int:
        fd = os.open(self.lock, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, op)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _masked(self, cells: Sequence[str]) -> tuple[str, ...]:
        vol = {self.columns.index(c) for c in self.volatile if c in self.columns}
        return tuple("" if i in vol else c for i, c in enumerate(cells))

    def _key_of(self, cells: Sequence[str]) -> tuple[str, ...]:
        return tuple(cells[self.columns.index(k)] for k in self.key)

    def append(self, rows: Sequence[Mapping[str, object]]) -> int:
        """Append ``rows`` idempotently and all-or-nothing; returns how many were written."""
        new_cells = []
        for row in rows:
            if set(row) != set(self.columns):
                missing = sorted(set(self.columns) - set(row))
                extra = sorted(set(row) - set(self.columns))
                raise ValueError(f"row keys != columns (missing {missing}, extra {extra})")
            new_cells.append([format_cell(row[c]) for c in self.columns])

        lock_fd = self._locked(fcntl.LOCK_EX)
        try:
            repair_tail(self.path)
            fresh = not self.path.exists() or self.path.stat().st_size == 0
            seen: dict[tuple[str, ...], tuple[str, ...]] = {}
            if not fresh:
                table = decode_csv_lines(self.path.read_bytes())
                if not table or tuple(table[0]) != self.columns:
                    found = tuple(table[0]) if table else None
                    raise ValueError(f"{self.path}: header {found} != columns {self.columns}")
                for cells in table[1:]:
                    seen[self._key_of(cells)] = self._masked(cells)
            out = bytearray(encode_csv_line(self.columns) if fresh else b"")
            appended = 0
            for cells in new_cells:
                k, masked = self._key_of(cells), self._masked(cells)
                if k in seen:
                    if seen[k] != masked:
                        raise DuplicateKeyError(
                            f"{self.path}: key {k} exists with different values"
                        )
                    continue
                seen[k] = masked
                out += encode_csv_line(cells)
                appended += 1
            if out:
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
                try:
                    write_all(fd, bytes(out))
                    os.fsync(fd)
                finally:
                    os.close(fd)
                if fresh:
                    fsync_dir(self.path.parent)
            return appended
        finally:
            os.close(lock_fd)  # closing the fd releases the flock

    def read(self) -> list[dict[str, str]]:
        """All complete rows (a torn tail is ignored here, cut only by the next ``append``)."""
        if not self.path.exists():
            return []
        lock_fd = self._locked(fcntl.LOCK_SH)
        try:
            data = self.path.read_bytes()
        finally:
            os.close(lock_fd)
        return rows_as_dicts(decode_csv_lines(data), self.path)
