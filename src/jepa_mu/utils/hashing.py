"""Content hashing and canonical JSON: the basis of every "pinned" claim (03 §8, 06 §6).

No numpy import here, so this module is safe to import before BLAS threads are pinned.
"""

import hashlib
import json
import math
import numbers
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """Hex sha256 of the file's bytes (streamed, so audio-sized files are fine)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _encode(obj: Any) -> str:
    if obj is None:
        return "null"
    if obj is True:
        return "true"
    if obj is False:
        return "false"
    if isinstance(obj, str):
        return json.dumps(obj)  # ensure_ascii: bytes do not depend on the writer's locale
    if isinstance(obj, numbers.Integral):  # bool is handled above; numpy ints register here
        return str(int(obj))
    if isinstance(obj, numbers.Real):
        x = float(obj)
        if not math.isfinite(x):
            raise ValueError(f"canonical_json: non-finite float {x!r}")
        return f"{x:.12g}"
    if isinstance(obj, dict):
        for k in obj:
            if not isinstance(k, str):
                raise TypeError(f"canonical_json: dict keys must be str, got {type(k).__name__}")
        items = (f"{json.dumps(k)}:{_encode(obj[k])}" for k in sorted(obj))
        return "{" + ",".join(items) + "}"
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_encode(v) for v in obj) + "]"
    raise TypeError(f"canonical_json: unsupported type {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Byte-stable JSON: sorted keys, ``(",", ":")`` separators, floats via ``'%.12g'``.

    Ints stay ints, bools are JSON bools, ``None`` is ``null`` (07 pins ``null`` for excluded
    values), the text ends in ``"\\n"``. NaN and +-inf raise ``ValueError``: they have no JSON
    form and would silently differ between writers. Consequence of ``%.12g``: ``1.0`` and ``1``
    both print ``1``; floats are rounded to 12 significant digits by design.
    """
    return _encode(obj) + "\n"


def write_sha256_manifest(paths: Iterable[Path], root: Path, out: Path) -> str:
    """Write ``<sha256>  <relative posix path>`` lines (``sha256sum`` format), sorted by path.

    Paths must lie under ``root``; duplicates collapse; ``out`` itself is skipped (a file
    cannot list its own hash). Returns the sha256 of the written manifest, a single
    fingerprint for the whole set.
    """
    root = Path(root).resolve()
    out_resolved = Path(out).resolve()
    rel: dict[str, Path] = {}
    for p in paths:
        resolved = Path(p).resolve()
        if resolved == out_resolved:
            continue
        try:
            rel[resolved.relative_to(root).as_posix()] = resolved
        except ValueError:
            raise ValueError(f"{p} is not under root {root}") from None
    lines = [f"{sha256_file(rel[name])}  {name}\n" for name in sorted(rel)]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(lines)
    return sha256_file(Path(out))
