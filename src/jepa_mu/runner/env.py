"""The environment fingerprint and the installed-vs-lock check (06 §1.3, §7.3 check 1; digest
06 §1.2, D14, D16).

Why the environment is part of the measurement
----------------------------------------------
A training run's numbers depend on more than the code: the torch build, the CUDA and cuDNN
libraries it loaded, the GPU, the NVIDIA driver and every locked package. 06:140-146 pins an
``env_fingerprint``: a 12-hex sha256 over those values, written into each run's ``meta.json``.
Rows with different fingerprints are never silently pooled. This laptop runs a rolling-release
distro, and the driver and kernel already changed once after the bench (2026-11-12, digest 06
§0), so the fingerprint is how a silent upgrade mid-grid becomes a visible cohort boundary.

* :func:`fingerprint_fields` gathers the values; :func:`env_fingerprint` hashes them. 06:140
  says "concatenation" without a separator; the canonical JSON of the dict is the unambiguous
  form (sorted keys, so key order never matters).
* GPU name and driver come from ``nvidia-smi`` (NVML), which never creates a CUDA context.
  ``nvidia-smi`` runs with ``TZ=UTC`` (its timestamps are local time otherwise) and never with
  ``-c``, which is ``--compute-mode``, a setter, not a sample count.
* cuDNN is the installed version of the locked cuDNN wheel (``nvidia-cudnn-cu13``, 9.26.0.51),
  read from package metadata. ``torch.backends.cudnn.version()`` is avoided on purpose: on first
  use its compatibility check reads the device capability, which runs torch.cuda's lazy init and
  creates a CUDA context (measured 2026-11-19). In the queue process that context would hold
  VRAM and make the process's own GPU-idle check (PF10) see a busy GPU. Private torch APIs are
  out (controller ruling, Task 12 fix round 1).
* ``cpu_probe_threads`` (04:131) is ``eval.protocol.CPU_PROBE_THREADS`` = 4 (digest A G-A17: the
  fastest measured, and a bit-pin, since the probe fits' result bits depend on the thread count;
  the CPU evaluation stage fits with exactly this value). Pinning it changed the fingerprint, so
  the baseline is re-recorded with ``--replace`` before P2 (D schedules it).
* Kernel, hostname and boot id are context for ``meta.json``, deliberately **outside** the hash:
  they change without changing any number.

The baseline (``results/env_baseline.json``)
--------------------------------------------
Nothing was recorded at G1, so the P1 baseline is recorded once, before the first P1 GPU run,
by ``tools/env_baseline.py --record`` (ruling R19, D16). Preflight check PF11 compares every
launch against it. A mismatch blocks the queue until a dated ledger entry records the new cohort
and the baseline is re-recorded with ``--replace "<reason>"`` (D14): allowed, but never silent.

Check 1 (06:553-558): every package in :data:`LOCK_CHECKED` must be installed at exactly its
``uv.lock`` version, by string equality (``torch`` is ``2.15.0+cu132`` on both sides).

torch is imported lazily, inside the functions that need it, so importing this module stays
cheap for the queue and the tools.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from jepa_mu.eval.protocol import CPU_PROBE_THREADS
from jepa_mu.utils.hashing import canonical_json, sha256_file
from jepa_mu.utils.log import atomic_write_json, utc_now

LOCK_CHECKED = ("numpy", "scipy", "threadpoolctl", "pyyaml", "torch", "scikit-learn")
CUDNN_DIST = "nvidia-cudnn-cu13"
GPU_FIELDS = ("name", "driver_version")
BASELINE_REL = Path("results/env_baseline.json")
NVIDIA_SMI = "nvidia-smi"
NVIDIA_TIMEOUT_S = 30


class NvidiaSmiError(RuntimeError):
    """``nvidia-smi`` did not run, failed, or printed something we cannot parse."""


# --------------------------------------------------------------------------- lock vs installed


def lock_versions(lock: Path) -> dict[str, str]:
    """``{name: version}`` for every ``[[package]]`` in ``uv.lock`` (names as uv normalises them,
    e.g. ``pyyaml``, ``scikit-learn``). A name locked at two different versions raises
    ``ValueError``: "the locked version" would be ambiguous."""
    data = tomllib.loads(Path(lock).read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for pkg in data.get("package", []):
        name, version = pkg["name"], pkg.get("version")
        if version is None:
            continue
        if out.get(name, version) != version:
            raise ValueError(f"{lock}: {name} is locked at both {out[name]} and {version}")
        out[name] = version
    return out


def installed_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def check_installed(lock: Path, names: Sequence[str] = LOCK_CHECKED) -> list[str]:
    """One ``PKG-MISMATCH <name> installed=<a> lock=<b>`` line per package whose installed
    version is not string-equal to its locked one (``none`` for absent); ``[]`` when all match."""
    locked = lock_versions(lock)
    lines = []
    for n in names:
        have, want = installed_version(n), locked.get(n)
        if have is None or have != want:
            lines.append(f"PKG-MISMATCH {n} installed={have or 'none'} lock={want or 'none'}")
    return lines


# --------------------------------------------------------------------------- nvidia-smi


def nvidia_env() -> dict[str, str]:
    """The minimal environment every ``nvidia-smi`` call gets: ``PATH`` and ``TZ=UTC``."""
    return {"PATH": os.environ.get("PATH", os.defpath), "TZ": "UTC"}


def tail_text(text: str | None, n: int = 3) -> str:
    """The last ``n`` non-blank lines of a subprocess's output, joined with `` | `` (one line)."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return " | ".join(lines[-n:])


def nvidia_query(
    fields: Sequence[str], *, runner: Callable[..., subprocess.CompletedProcess] = subprocess.run
) -> dict[str, str]:
    """``nvidia-smi --query-gpu=<fields> --format=csv,noheader,nounits`` for the one GPU, as
    ``{field: value}``. NVML only: no CUDA context. Raises :class:`NvidiaSmiError` when the
    binary is missing, times out, exits nonzero, or does not print exactly one row of
    ``len(fields)`` values (this machine has exactly one GPU)."""
    argv = [NVIDIA_SMI, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    try:
        r = runner(
            argv, env=nvidia_env(), capture_output=True, text=True, timeout=NVIDIA_TIMEOUT_S,
            check=False,
        )  # fmt: skip
    except (OSError, subprocess.SubprocessError) as e:
        raise NvidiaSmiError(f"{NVIDIA_SMI} did not run: {e}") from e
    if r.returncode != 0:
        raise NvidiaSmiError(f"{NVIDIA_SMI} rc={r.returncode}: {tail_text(r.stderr or r.stdout)}")
    rows = [ln for ln in r.stdout.splitlines() if ln.strip()]
    if len(rows) != 1:
        raise NvidiaSmiError(f"{NVIDIA_SMI}: expected one GPU row, got {len(rows)}")
    values = [v.strip() for v in rows[0].split(",")]
    if len(values) != len(fields):
        raise NvidiaSmiError(f"{NVIDIA_SMI}: {len(values)} values for {len(fields)} fields")
    return dict(zip(fields, values, strict=True))


# --------------------------------------------------------------------------- fingerprint


def fingerprint_fields(
    repo_root: Path, *, nvidia: Callable[[Sequence[str]], dict[str, str]] = nvidia_query
) -> dict[str, Any]:
    """The values the fingerprint hashes (digest 06 §1.2: the union of 06:140-142, 06:557 and
    04:131)."""
    import torch

    gpu = nvidia(GPU_FIELDS)
    return {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": installed_version(CUDNN_DIST),
        "gpu_name": gpu["name"],
        "driver": gpu["driver_version"],
        "uv_lock_sha256": sha256_file(Path(repo_root) / "uv.lock"),
        "packages": {n: installed_version(n) for n in LOCK_CHECKED},
        "python": platform.python_version(),
        "cpu_probe_threads": CPU_PROBE_THREADS,  # the CPU stage's bit-pin (04:131, A G-A17)
    }


def env_fingerprint(fields: Mapping) -> str:
    """sha256-12 of the canonical JSON of ``fields`` (key order irrelevant)."""
    return hashlib.sha256(canonical_json(dict(fields)).encode("utf-8")).hexdigest()[:12]


def changed_fields(old: Mapping, new: Mapping) -> list[str]:
    """Sorted names of the fields whose values differ (a field present on one side only counts)."""
    return sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))


def record_baseline(
    path: Path, fields: Mapping, *, replace_reason: str | None = None
) -> dict[str, Any]:
    """Write ``{fields, fingerprint, recorded_utc}`` to ``path`` atomically and return it.

    An existing baseline is replaced only with a non-blank ``replace_reason`` (the new cohort's
    ledger reference); the new file then also carries ``replaces``: the old fingerprint, its
    ``recorded_utc`` and the reason, so the file itself shows that a cohort boundary happened.
    """
    path = Path(path)
    rec: dict[str, Any] = {
        "fields": dict(fields),
        "fingerprint": env_fingerprint(fields),
        "recorded_utc": utc_now(),
    }
    if path.exists():
        if replace_reason is None or not replace_reason.strip():
            raise FileExistsError(
                f"{path} exists; replacing a baseline starts a new cohort: pass a reason "
                '(tools/env_baseline.py --record --replace "<reason>") and ledger it'
            )
        old = json.loads(path.read_text(encoding="utf-8"))
        rec["replaces"] = {
            "fingerprint": old.get("fingerprint"),
            "recorded_utc": old.get("recorded_utc"),
            "reason": replace_reason,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, rec)
    return rec
