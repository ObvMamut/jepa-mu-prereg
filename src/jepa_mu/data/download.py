"""Resumable HTTP downloads for the dataset fetchers (03 §2, §7; 06 §2.1).

Why this exists: the raw archives are large (SpeechCommands 2.3 GB) and the link can be slow
(measured 50-650 KB/s), so a fetch takes hours on a laptop that may sleep or crash. A plain
``urlopen`` that restarts from byte 0 after every interruption can never finish. So:

* the bytes go to ``<dest>.part`` in a persistent cache directory (``<data_root>/downloads/``,
  see ``downloads_dir``). The cache is *outside* every raw dir, so it is never hashed into a
  manifest and the registry's ``.partial`` cleanup never touches it;
* a restart finds the ``.part`` and sends ``Range: bytes=<size>-``. A ``206`` is appended; a
  ``200`` (a server that ignores ``Range``) restarts the file from zero; a ``416`` whose
  ``Content-Range`` total equals the part size means the transfer had already finished;
* transient failures (connection errors, truncated bodies, HTTP 408/425/429/5xx) are retried
  with exponential backoff, up to ``retries`` consecutive failures without progress. Other HTTP
  errors (404, 403, ...) fail at once. An interruption (error, Ctrl-C, crash) leaves the
  ``.part`` for the next call;
* when a sha256 is pinned, the finished file is hashed before it is renamed to ``dest``. A
  mismatch deletes the ``.part`` (a resumed prefix may be the corrupt part, so resuming it
  again would loop) and raises ``IntegrityError``; the next call starts clean.

This module is fetch-only. No ``prep`` calls it, so it does not affect processed bytes and is
deliberately *not* in ``registry.HELPER_MODULES``. (A fetcher's own module, e.g. ``speech.py``,
is a prep module and does re-version its rows when edited.)
"""

import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from jepa_mu.data.registry import IntegrityError

CHUNK = 1 << 20
REPORT_EVERY = 32 << 20
_TRANSIENT_HTTP = frozenset({408, 425, 429})


class DownloadError(OSError):
    """The transfer failed for good (retries exhausted, or a non-retryable HTTP status)."""


def downloads_dir(raw_dir: Path) -> Path:
    """``<data_root>/downloads`` for a registry raw/partial dir ``<data_root>/raw/**``."""
    raw_dir = Path(raw_dir).absolute()
    for parent in raw_dir.parents:
        if parent.name == "raw":
            return parent.parent / "downloads"
    raise ValueError(f"{raw_dir} is not under a <data_root>/raw directory")


def _total_from_content_range(value: str | None) -> int | None:
    """``bytes 5-9/10`` -> 10; ``bytes */10`` -> 10; unknown (``*``) or malformed -> None."""
    if not value or "/" not in value:
        return None
    tail = value.rsplit("/", 1)[1].strip()
    return int(tail) if tail.isdigit() else None


def _start_from_content_range(value: str | None) -> int | None:
    if not value or not value.startswith("bytes "):
        return None
    first = value[6:].split("-", 1)[0].strip()
    return int(first) if first.isdigit() else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _attempt(url: str, part: Path, timeout: float, progress: bool) -> None:
    """One request, appending to (or restarting) ``part``. Raises on any failure or short read."""
    offset = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
    try:
        resp = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and offset:
            total = _total_from_content_range(e.headers.get("Content-Range"))
            if total == offset:
                return  # the previous run received every byte and died before the rename
            part.unlink()  # longer than the file (or unknown): it cannot be a valid prefix
            raise ConnectionError(f"416: part of {offset} bytes does not fit; restarting") from e
        raise
    with resp:
        status = getattr(resp, "status", None) or 200
        if status == 206:
            start = _start_from_content_range(resp.headers.get("Content-Range"))
            if start != offset:
                raise ConnectionError(f"206 starts at {start}, asked for {offset}")
            total = _total_from_content_range(resp.headers.get("Content-Range"))
            mode, have = "ab", offset
        else:  # 200: the server ignored Range (or this is the first request): start from zero
            length = resp.headers.get("Content-Length")
            total = int(length) if length and length.isdigit() else None
            mode, have = "wb", 0
        next_report = have + REPORT_EVERY
        with open(part, mode) as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                have += len(chunk)
                if progress and have >= next_report:
                    print(f"  {part.name}: {have >> 20} MiB", file=sys.stderr, flush=True)
                    next_report = have + REPORT_EVERY
            f.flush()
    # http.client returns a short body silently at EOF, so the length must be checked here.
    if total is not None and have != total:
        raise ConnectionError(f"short read: got {have} of {total} bytes")


def _finish(url: str, part: Path, dest: Path, sha256: str | None) -> None:
    if sha256 is not None:
        digest = _sha256(part)
        if digest != sha256:
            part.unlink()
            raise IntegrityError(f"download of {url} has sha256 {digest}, pinned {sha256}")
    os.replace(part, dest)


def fetch_url(
    url: str,
    dest: Path,
    sha256: str | None = None,
    *,
    retries: int = 8,
    backoff: float = 2.0,
    max_delay: float = 60.0,
    timeout: float = 60.0,
    progress: bool = True,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Download ``url`` to ``dest`` (resumable, verified); returns ``dest``.

    If ``dest`` already exists it is verified against ``sha256`` (when given) and returned
    without touching the network; a mismatch deletes it and raises ``IntegrityError``.
    ``retries`` is the number of consecutive failed attempts tolerated: a failure that still
    made progress counts as the first failure again, so a flaky link that keeps delivering
    bytes never gives up, while ``retries=0`` means a single attempt. The delay before retry
    ``k`` of a no-progress streak is ``min(backoff * 2**(k-1), max_delay)``.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256 is not None and (digest := _sha256(dest)) != sha256:
            dest.unlink()
            raise IntegrityError(f"cached {dest} has sha256 {digest}, pinned {sha256}; deleted")
        return dest
    part = dest.with_name(dest.name + ".part")
    failures = 0
    while True:
        before = part.stat().st_size if part.exists() else 0
        try:
            _attempt(url, part, timeout, progress)
            break
        except (OSError, http.client.HTTPException) as e:
            if isinstance(e, urllib.error.HTTPError) and not (
                e.code in _TRANSIENT_HTTP or e.code >= 500
            ):
                raise DownloadError(f"{url}: {e}") from e
            size = part.stat().st_size if part.exists() else 0
            failures = 1 if size > before else failures + 1
            if failures > retries:
                raise DownloadError(
                    f"{url}: {e} (gave up after {failures} failures; {size} bytes kept in "
                    f"{part}; rerun to resume)"
                ) from e
            delay = min(backoff * 2 ** (failures - 1), max_delay)
            print(f"  {url}: {e}; retry {failures}/{retries} in {delay:g}s", file=sys.stderr)
            sleep(delay)
    _finish(url, part, dest, sha256)
    return dest
