"""The refuse-and-manifest core of the config generators (Phase 3 Task 16; C G-14, D T-22).

A generator produces one *set*: run configs, one queue CSV and the manifest lines that pin the
configs. ``runner.p1`` builds the P1 sets (p1a, p1b, p1c, p1mb) and Task 23's grid generator the
later ones; this module is the part they share, moved out of ``p1._write_set`` without a change of
behaviour (a test regenerates p1a and p1b and byte-compares them with the committed files).

Files, relative to ``out_root`` (the ``configs`` directory), and what a set owns:

* ``runs/{run_id}.yaml``: one per entry of ``configs``;
* ``queues/{phase}.csv``: the set's queue;
* ``runs/{manifest}``: one ``sha256sum``-format line per pinned config, **shared** by every set
  whose configs carry the manifest's prefix (``MANIFEST-p1.sha256`` pins p1a, p1b, p1c and p1mb
  configs, which all start with ``p1-``). Paths in it are relative to ``out_root``'s parent.

The queue's columns are :data:`QUEUE_COLUMNS`. A caller gives rows *without* ``order``; this
module numbers them from 0 (or from where an appended queue stops).

Refusals, all before the first write (a refused call leaves every file as it was)
-------------------------------------------------------------------------------
* **A file whose bytes would change.** A config or queue that exists with other bytes is refused,
  never overwritten: changing a pinned file is a deliberate delete, never a side effect. An
  identical file is a no-op.
* **An id that another phase's queue holds** (C G-14: "all other phases"), whatever its kind.
  "Other phases" are the other ``queues/*.csv`` files.
* **A stale config:** a ``{prefix}-*.yaml`` on disk that no queue of the prefix lists.
* **A foreign manifest line:** a pin for a config that no queue of the prefix lists.
* **Other phases' pins are verified, never re-hashed.** For every config that an other phase's
  queue lists (and, when appending, this phase's own earlier rows), the file must exist, be pinned
  and still match its pin. Otherwise regenerating one phase after an edit to another's config
  would silently pin the edit. Their manifest lines are carried over verbatim.

``append=True`` is for a set that grows over several calls (``p1c``: timing and shape runs first,
the S pilots when their time-caps exist; ``p1mb``: one retry at a time). The queue file then keeps
its existing bytes and gains the rows it did not have: a row already there must match exactly
(an identical re-call is a no-op), and an existing manifest line is never changed.
"""

import csv
import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from jepa_mu.runner.resolve import dump_yaml, repo_path
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import atomic_write_bytes

QUEUE_COLUMNS = ("order", "run_id", "kind", "depends_on", "max_resumes", "budget_category")
ROW_FIELDS = QUEUE_COLUMNS[1:]  # what a caller gives per row; ``order`` is this module's
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_PHASE_RE = re.compile(r"[a-z0-9]+")
_MANIFEST_RE = re.compile(r"MANIFEST-(.+)\.sha256")


def read_manifest(path: Path) -> dict[str, str]:
    """``{relative path: sha256}`` from a ``sha256sum``-format manifest; ``{}`` if absent."""
    if not path.exists():
        return {}
    entries: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        digest, sep, rel = line.partition("  ")
        if not (sep and _SHA256_RE.fullmatch(digest) and rel) or rel in entries:
            raise ValueError(f"{path}:{n}: malformed or repeated manifest line {line!r}")
        entries[rel] = digest
    return entries


def queue_text(
    rows: Sequence[Mapping[str, str]], *, first_order: int = 0, header: bool = True
) -> str:
    """Queue CSV text for ``rows`` (``ROW_FIELDS`` keys), numbered from ``first_order``."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if header:
        w.writerow(QUEUE_COLUMNS)
    for i, row in enumerate(rows, first_order):
        w.writerow((i, *(row[k] for k in ROW_FIELDS)))
    return buf.getvalue()


def read_queue_rows(path: Path) -> list[dict[str, str]]:
    """The rows of a queue CSV as ``{column: text}`` dicts, ``order`` included. The header must be
    :data:`QUEUE_COLUMNS` and every row must have all its cells; nothing else is judged here
    (``queue.read_queue`` is the strict reader that a run uses)."""
    with path.open(newline="", encoding="utf-8") as f:
        table = list(csv.reader(f))
    if not table or tuple(table[0]) != QUEUE_COLUMNS:
        raise ValueError(f"{path}: header {table[0] if table else None} != {QUEUE_COLUMNS}")
    rows = []
    for n, cells in enumerate(table[1:], 2):
        if len(cells) != len(QUEUE_COLUMNS):
            raise ValueError(f"{path}:{n}: {len(cells)} cells, expected {len(QUEUE_COLUMNS)}")
        rows.append(dict(zip(QUEUE_COLUMNS, cells, strict=True)))
    return rows


def _rows(queue_rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    rows = []
    for i, row in enumerate(queue_rows):
        if set(row) != set(ROW_FIELDS) or not all(type(v) is str for v in row.values()):
            raise ValueError(f"queue row {i}: {dict(row)!r}, want str values for {ROW_FIELDS}")
        rows.append(dict(row))
    ids = [r["run_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(
            f"queue rows repeat a run id: {sorted({i for i in ids if ids.count(i) > 1})}"
        )
    return rows


def _train_ids(rows: Sequence[Mapping[str, str]]) -> set[str]:
    return {r["run_id"] for r in rows if r["kind"] == "train"}


def _rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def write_set(
    phase: str,
    configs: Mapping[str, dict],
    queue_rows: Sequence[Mapping[str, str]],
    *,
    out_root: Path,
    manifest: str,
    append: bool = False,
) -> list[Path]:
    """Write one set (module docstring); return the config and queue files written now.

    ``phase`` names the queue (``queues/{phase}.csv``); ``configs`` maps each run id to its fully
    resolved config dict (``resolve.to_dict`` output), dumped with ``resolve.dump_yaml``;
    ``queue_rows`` holds a ``ROW_FIELDS`` mapping per row, and its ``train`` rows must be exactly
    the ``configs``. ``manifest`` is the manifest's file name under ``runs/``. The manifest is
    rewritten (sorted, ``sha256sum`` format) only if its text changes, and is not in the result.
    Raises ``ValueError`` or ``FileExistsError``, having written nothing.
    """
    if not _PHASE_RE.fullmatch(phase):
        raise ValueError(f"phase {phase!r} is not a name [a-z0-9]+")
    named = _MANIFEST_RE.fullmatch(manifest)
    if named is None:
        raise ValueError(f"manifest {manifest!r}: want MANIFEST-<prefix>.sha256")
    prefix = named.group(1)
    out_root = repo_path(out_root)
    runs_dir, queues_dir, base = out_root / "runs", out_root / "queues", out_root.parent
    manifest_path, queue_path = runs_dir / manifest, queues_dir / f"{phase}.csv"
    rows = _rows(queue_rows)
    if _train_ids(rows) != set(configs):
        raise ValueError(
            f"{phase}: the queue's train rows {sorted(_train_ids(rows))} are not the configs "
            f"{sorted(configs)}"
        )
    for rid, cfg in configs.items():
        if cfg.get("run", {}).get("run_id") != rid:
            raise ValueError(f"{phase}: config {rid!r} says run.run_id {cfg.get('run')!r}")
    cfg_path = {rid: runs_dir / f"{rid}.yaml" for rid in configs}
    texts = {cfg_path[rid]: dump_yaml(cfg) for rid, cfg in configs.items()}

    # --- the queue file this call leaves behind ---
    old_bytes = queue_path.read_bytes() if queue_path.exists() else None
    prior: list[dict[str, str]] = []
    if append:
        prior = read_queue_rows(queue_path) if old_bytes is not None else []
        # renumbering from 0 must reproduce the file: orders 0, 1, ... and the generator's format
        if old_bytes is not None and old_bytes != queue_text(prior).encode():
            raise FileExistsError(
                f"{queue_path} is not in the generator's format; refusing to append to it"
            )
        known = {r["run_id"]: r for r in prior}
        new = []
        for row in rows:
            old = known.get(row["run_id"])
            if old is None:
                new.append(row)
            elif {k: old[k] for k in ROW_FIELDS} != row:
                raise FileExistsError(
                    f"{queue_path} has row {old} for {row['run_id']}, not {row}; refusing to "
                    "change an existing row"
                )
        if old_bytes is None:
            queue_bytes = queue_text(new).encode()
        else:
            queue_bytes = old_bytes + queue_text(new, first_order=len(prior), header=False).encode()
    else:
        queue_bytes = queue_text(rows).encode()  # a whole-file set carries no earlier rows
    mine = set(configs)
    prior_ids = _train_ids(prior) - mine

    # --- every other phase's queue ---
    others_all: set[str] = set()
    for path in sorted(queues_dir.glob("*.csv")) if queues_dir.is_dir() else []:
        if path != queue_path:
            others_all |= {r["run_id"] for r in read_queue_rows(path)}
    carried = {i for i in (others_all | prior_ids) if i.startswith(f"{prefix}-")} - mine
    in_other = sorted(mine & others_all)
    if in_other:
        raise ValueError(f"{phase}: {in_other} are already in another phase's queue")

    # --- refusals: nothing has been written yet ---
    known_ids = mine | carried
    if stale := sorted(
        p.name for p in runs_dir.glob(f"{prefix}-*.yaml") if p.stem not in known_ids
    ):
        raise ValueError(f"{runs_dir}: {stale} are in no {prefix} queue; remove them first")
    mine_rel = {_rel(p, base) for p in texts}
    carried_rel = {_rel(runs_dir / f"{i}.yaml", base) for i in carried}
    pinned = read_manifest(manifest_path)
    if foreign := sorted(set(pinned) - mine_rel - carried_rel):
        raise ValueError(f"{manifest_path}: {foreign} are not {prefix} configs of a queue")
    kept: dict[str, str] = {}  # the other phases' pins, carried over verbatim
    for r in sorted(carried_rel):
        path, listed = base / r, r in pinned
        if path.exists() and not listed:
            raise ValueError(
                f"{path} is not pinned in {manifest_path}: an interrupted generation? "
                "Re-run the phase it belongs to."
            )
        if listed and not path.exists():
            raise ValueError(f"{manifest_path} pins {r}, which is missing: regenerate its phase")
        if listed and sha256_file(path) != pinned[r]:
            raise ValueError(
                f"{path} no longer matches its digest in {manifest_path}. It belongs to "
                "another phase, whose pins this call never rewrites: restore "
                "it, or delete it and regenerate its phase."
            )
        if listed:
            kept[r] = pinned[r]
    digests = {_rel(p, base): hashlib.sha256(t.encode()).hexdigest() for p, t in texts.items()}
    if append and (moved := sorted(r for r in mine_rel & set(pinned) if pinned[r] != digests[r])):
        raise ValueError(f"{manifest_path}: refusing to change the existing pin of {moved}")
    for path, text in texts.items():
        if path.exists() and path.read_bytes() != text.encode():
            raise FileExistsError(
                f"{path} exists with different content; refusing to overwrite "
                "a generated file (delete it deliberately to regenerate)"
            )
    if old_bytes is not None and not append and old_bytes != queue_bytes:
        raise FileExistsError(
            f"{queue_path} exists with different content; refusing to overwrite "
            "a generated file (delete it deliberately to regenerate)"
        )

    # --- writes ---
    written: list[Path] = []
    for path, text in texts.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(path, text.encode())
            written.append(path)
    if old_bytes != queue_bytes:
        queue_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(queue_path, queue_bytes)
        written.append(queue_path)
    entries = kept | {r: pinned[r] for r in mine_rel & set(pinned) if append} | digests
    # sha256sum format sorted by path, as hashing.write_sha256_manifest writes it
    lines = "".join(f"{entries[r]}  {r}\n" for r in sorted(entries)).encode()
    if not manifest_path.exists() or manifest_path.read_bytes() != lines:
        atomic_write_bytes(manifest_path, lines)
    return written
