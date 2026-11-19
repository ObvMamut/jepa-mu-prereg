"""Rotating, identity-checked checkpoints, weights-only files, and the GPU-seconds meter.

Spec: 02 §8.2-§8.4 (contents, atomicity [PIN:G3], resume invariants); digest 02 §1.8, D09, D25
(audit K-items K1-K16); plan rulings R8 (best weights), R17 (exit codes).

Why the rotation looks like this (the *why*, since the project is also a learning exercise)
------------------------------------------------------------------------------------------
A run lasts days on a laptop that may sleep, lose power or be SIGKILLed at any instant, so the
checkpoint directory must hold a loadable state at *every* instant. ``save_checkpoint`` does::

    write ckpt/.tmp.pt completely, fsync it      # a crash here: last/prev untouched
    os.replace(last.pt, prev.pt)  (*)            # a crash here: no last.pt, prev.pt = old last
    os.replace(.tmp.pt, last.pt)                 # a crash here: last = new, prev = old last
    fsync(ckpt/)                                 # the renames themselves survive power loss

    (*) only if last.pt exists and passes the zip/CRC check; a damaged last.pt is overwritten
        instead, so it can never push the only good prev.pt out.

``os.replace`` is atomic on POSIX, so each state between two lines is one a reader can survive:
``load_checkpoint`` tries ``last.pt``, then ``prev.pt``. It never loads ``.tmp.pt``. A tmp file is
by definition possibly incomplete, and even a complete one may never have been promoted, so
resuming from it would make the outcome depend on *when* the crash happened. It never deletes
anything either: after a refusal the user decides (K15), and evidence must still be there.

Why an identity: a resumed run is the same experiment or it is no experiment (02 §8.4 inv. 1).
Every ``Identity`` field except ``code_commit`` must match, or the resume is refused. A code fix
between attempts is allowed; the caller logs the commit change.

Why the best weights travel *inside* ``last.pt`` (R8, D09): one atomic file cannot disagree with
itself, while ``last.pt`` + a separately written ``best.pt`` can after a crash. ``ckpt/best.pt``
is still written (``write_weights``) for readers, but resume restores best from ``last.pt``.

Why there is no ``scaler`` key: training is bf16 autocast, which needs no GradScaler (K14). A
scaler in a checkpoint means fp16 code ran somewhere, so both the writer and the reader refuse.
"""

from __future__ import annotations

import io
import os
import time
import warnings
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType

import torch
from torch import Tensor

from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import atomic_write_bytes, fsync_dir, write_all
from jepa_mu.utils.seeding import ROOT

SCHEMA_VERSION = 1

CKPT_DIR = "ckpt"
LAST, PREV, TMP = "last.pt", "prev.pt", ".tmp.pt"

PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        "identity",  # dataclasses.asdict(Identity)
        "weights",  # {name: state_dict}: online encoder, predictor or head, EMA teacher
        "best_weights",  # same structure, or None (the in-RAM best copy, R8)
        "optimizer",  # AdamW state_dict
        "counters",  # {step, epoch, peak_vram_bytes}; checkpoints land on epoch boundaries
        "lr_at_step",  # stored to validate the schedule position on resume
        "rng",  # utils.seeding.capture_rng, incl. stream-1 data and stream-2 mask generators
        "stopper",  # PlateauStopper.state_dict()
        "gpu_s",  # accumulated GPU-seconds (the 300 GPU-h ledger)
        "snapshot_cursor",  # last durably appended mediator snapshot step (K10)
        "flags",  # {pred_init_gain_applied, step0_mu_sha256} (K12)
        "sv_c0",  # step-0 centred singular values (list) or None
        "primary",  # {best_epoch, plateau_fired, stop_epoch} (K6)
    }
)
"""The exact top-level key set of a schema-1 checkpoint: no key may be missing or extra."""

LOADED_FROM = "loaded_from"
"""Reserved key that ``load_checkpoint`` adds to what it returns (``"last"``/``"prev"``). It is
not in ``PAYLOAD_KEYS``: it describes the read, not the run, so it is never written."""

_SUBKEYS: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        # peak_vram_bytes: the run-wide peak so far, over every process (0 on the CPU)
        "counters": frozenset({"step", "epoch", "peak_vram_bytes"}),
        "flags": frozenset({"pred_init_gain_applied", "step0_mu_sha256"}),
        "primary": frozenset({"best_epoch", "plateau_fired", "stop_epoch"}),
    }
)


class CheckpointCorrupt(RuntimeError):
    """No usable checkpoint: every present file is unreadable, or a readable one breaks the
    schema. The run is marked ``ckpt_corrupt`` and stops (exit 6, R17); never restart from step 0
    under the same ``run_id`` (K15)."""


class IdentityMismatch(RuntimeError):
    """The checkpoint belongs to another experiment (exit 4, R17)."""


@dataclass(frozen=True)
class Identity:
    """What makes a resumed run *the same* run. ``code_commit`` alone may differ on resume."""

    config_hash: str
    manifest_sha256: str
    seed_key: tuple[int, int, int, int]  # (20261118, cell_int, arm, seed)
    micro_batch: int
    val_masks_sha256: str | None
    schema_version: int = SCHEMA_VERSION
    code_commit: str = ""

    def __post_init__(self) -> None:
        # Normalize, so an identity that went through a list-producing path still compares equal.
        key = tuple(int(x) for x in self.seed_key)
        if len(key) != 4 or key[0] != ROOT:
            raise ValueError(
                f"seed_key must be ({ROOT}, cell_int, arm, seed), got {self.seed_key!r}"
            )
        object.__setattr__(self, "seed_key", key)

    def mismatches(self, other: Identity) -> list[str]:
        """Names of the fields, other than ``code_commit``, on which ``self`` and ``other`` differ."""
        return [
            f.name
            for f in fields(self)
            if f.name != "code_commit" and getattr(self, f.name) != getattr(other, f.name)
        ]


_IDENTITY_FIELDS = frozenset(f.name for f in fields(Identity))


def _schema_problems(payload: object) -> list[str]:
    """Everything that makes ``payload`` not a schema-1 checkpoint; empty when it is one."""
    if not isinstance(payload, Mapping):
        return [f"payload is a {type(payload).__name__}, not a mapping"]
    keys = set(payload)
    problems = []
    if "scaler" in keys:
        problems.append("has a 'scaler' key; bf16 training has no GradScaler (K14)")
    if LOADED_FROM in keys:
        problems.append(
            f"has the reserved key {LOADED_FROM!r}: drop {LOADED_FROM!r} from a loaded payload "
            "before saving"
        )
    if missing := PAYLOAD_KEYS - keys:
        problems.append(f"missing keys {sorted(missing)}")
    if extra := keys - PAYLOAD_KEYS - {"scaler", LOADED_FROM}:
        problems.append(f"unknown keys {sorted(extra)}")
    for name, want in _SUBKEYS.items():
        if name not in payload:
            continue
        sub = payload[name]
        if not isinstance(sub, Mapping):
            problems.append(f"{name} is a {type(sub).__name__}, not a mapping")
        elif set(sub) != want:
            problems.append(f"{name} keys {sorted(sub)} != {sorted(want)}")
    ident = payload.get("identity")
    if not isinstance(ident, Mapping):
        problems.append(f"identity is a {type(ident).__name__}, not a mapping")
    elif set(ident) != _IDENTITY_FIELDS:
        problems.append(f"identity keys {sorted(ident)} != {sorted(_IDENTITY_FIELDS)}")
    elif ident["schema_version"] != SCHEMA_VERSION:
        problems.append(f"identity schema_version {ident['schema_version']!r} != {SCHEMA_VERSION}")
    else:
        try:
            Identity(**ident)
        except (TypeError, ValueError) as exc:
            problems.append(f"identity: {exc}")
    return problems


def _serialize(obj: Mapping) -> memoryview:
    """``torch.save`` into memory; a view of the buffer, so the bytes are not copied a second time.

    Refuses when torch's CRC-32 writing is off: it is a process-global switch
    (``torch.serialization.set_crc32_options``), and files written without CRCs would fail the
    CRC check of every later resume.
    """
    if torch.serialization.get_crc32_options() is not True:
        raise RuntimeError(
            "torch.serialization CRC-32 writing is off in this process; every resume would "
            "reject the file. Call torch.serialization.set_crc32_options(True)."
        )
    buf = io.BytesIO()
    torch.save(dict(obj), buf)
    return buf.getbuffer()


def atomic_torch_save(obj: Mapping, path: Path) -> None:
    """``torch.save`` ``obj`` to ``path`` atomically (tmp in the same dir, fsync, os.replace,
    fsync dir; ``utils.log.atomic_write_bytes``). A reader sees the old file or the new one."""
    atomic_write_bytes(Path(path), _serialize(obj))


def _ckpt_dir(run_dir: Path) -> Path:
    ckpt = Path(run_dir) / CKPT_DIR
    if not ckpt.is_dir():
        ckpt.mkdir(parents=True, exist_ok=True)
        fsync_dir(ckpt.parent)  # the new directory entry must survive power loss too
    return ckpt


def _zip_problem(path: Path) -> str | None:
    """None iff ``path`` opens as a zip archive and every member passes its CRC-32 check;
    otherwise the reason, as text.

    ``torch.save`` writes a zip archive with a CRC per member, but ``torch.load`` never checks
    them: a flipped bit in tensor data loads silently as a different weight (and would break the
    bitwise-resume claim without a trace), and a flipped size field can make it allocate until
    the process is OOM-killed. ``zipfile.testzip`` reads the file once and catches both first.

    Shared by the loader (before ``torch.load``) and by ``save_checkpoint`` (before it rotates
    ``last`` over ``prev``).

    Damage is decided only by zipfile's own failures: an exception, or ``testzip()`` naming a
    bad member. Warnings never decide it. The recording window catches every warning in the
    process (a ``ResourceWarning`` from an unrelated object collected inside it, a
    ``DeprecationWarning`` from another thread), and calling a healthy ``last`` damaged would
    resume from an older ``prev`` or refuse the run. Once damage is established, the warnings
    zipfile itself issued are appended to the reason. Every other recorded warning is re-issued
    after the window, so the window never swallows anyone else's warning.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            with zipfile.ZipFile(path) as zf:
                bad = zf.testzip()
        except MemoryError:
            raise  # a property of the machine, not of the file
        # A damaged archive can raise almost any type (seen: BadZipFile, OSError, EOFError,
        # NotImplementedError, UnicodeDecodeError). All mean "damaged", and none is swallowed:
        # the text reaches the fallback warning or the CheckpointCorrupt message.
        except Exception as exc:  # noqa: BLE001
            problem = f"{type(exc).__name__}: {exc}"
        else:
            problem = None if bad is None else f"BadZipFile: CRC-32 mismatch in member {bad!r}"
    own = [w for w in caught if problem is not None and w.filename == zipfile.__file__]
    if own:
        problem += "; zipfile warned: " + "; ".join(
            f"{w.category.__name__}: {w.message}" for w in own
        )
    for w in caught:
        if not any(w is o for o in own):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)
    return problem


def save_checkpoint(run_dir: Path, payload: Mapping) -> None:
    """Write ``payload`` as ``ckpt/last.pt``, keeping the previous one as ``ckpt/prev.pt``.

    Order (R8): ``.tmp.pt`` written in full and fsynced; ``os.replace(last, prev)`` if ``last``
    exists; ``os.replace(tmp, last)``; fsync the directory. Raises ``ValueError`` (and writes
    nothing) if the payload is not a schema-1 checkpoint: a bad key found now costs a test run;
    found on resume it costs the run.

    A damaged ``last`` (fails the zip/CRC check) is *not* rotated: after a resume from ``prev``,
    ``prev`` may be the only good copy, and rotating the damaged file over it would leave
    nothing loadable if the process died before the second rename. The damaged ``last`` is
    overwritten by the new one instead, ``prev`` stays byte-identical, and a ``RuntimeWarning``
    says so. The check reads ``last`` once per checkpoint (one sequential read, every ~10 min).
    """
    if problems := _schema_problems(payload):
        raise ValueError(f"refusing to write a non-schema-{SCHEMA_VERSION} checkpoint: {problems}")
    data = _serialize(payload)
    ckpt = _ckpt_dir(run_dir)
    tmp, last, prev = ckpt / TMP, ckpt / LAST, ckpt / PREV
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        try:
            write_all(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        tmp.unlink(missing_ok=True)  # a partial tmp is useless, and disk-full is the likely cause
        raise
    if last.exists():
        if (problem := _zip_problem(last)) is None:
            os.replace(last, prev)
        else:
            warnings.warn(
                f"{last} is damaged ({problem}); overwriting it and keeping {prev} as is",
                RuntimeWarning,
                stacklevel=2,
            )
    os.replace(tmp, last)
    fsync_dir(ckpt)


def _accept(payload: object, path: Path, identity: Identity) -> dict:
    """Schema and identity checks on a readable file; raises rather than fall back, since a
    readable file that fails them was not torn by a crash and ``prev`` would be no better."""
    ident = payload.get("identity") if isinstance(payload, Mapping) else None
    # Another schema version is another experiment (exit 4); no version at all is a broken
    # file, left to the schema check below (CheckpointCorrupt, exit 6).
    if (
        isinstance(ident, Mapping)
        and "schema_version" in ident
        and ident["schema_version"] != SCHEMA_VERSION
    ):
        raise IdentityMismatch(
            f"{path}: schema_version {ident['schema_version']!r} != {SCHEMA_VERSION}"
        )
    if problems := _schema_problems(payload):
        raise CheckpointCorrupt(
            f"{path} is readable but not a schema-{SCHEMA_VERSION} checkpoint: {problems}"
        )
    saved = Identity(**payload["identity"])
    if diff := saved.mismatches(identity):
        detail = ", ".join(
            f"{n}: saved {getattr(saved, n)!r} != run {getattr(identity, n)!r}" for n in diff
        )
        raise IdentityMismatch(f"{path} belongs to another experiment: {detail}")
    return payload


def load_checkpoint(run_dir: Path, identity: Identity) -> dict | None:
    """The newest usable checkpoint of ``run_dir``, or None for a fresh start.

    * None iff neither ``ckpt/last.pt`` nor ``ckpt/prev.pt`` exists (``.tmp.pt`` never counts).
    * ``last.pt`` first, then ``prev.pt``. Only an *unreadable* file (truncated, bad CRC,
      ``torch.load`` fails) falls through to the next one.
    * A readable file is then checked, and a failure raises without trying ``prev``:
      schema violation (incl. a ``scaler`` key, or no ``schema_version``) → ``CheckpointCorrupt``;
      another schema version, or any identity field other than ``code_commit`` differing →
      ``IdentityMismatch``.
    * Every present file unreadable → ``CheckpointCorrupt``. Nothing is ever deleted.

    The returned payload carries one extra, reserved key: ``loaded_from`` = ``"last"`` or
    ``"prev"``, for the resume event. It is not part of the schema, so ``save_checkpoint``
    refuses a payload that still has it. A resume from ``prev`` also emits a ``RuntimeWarning``
    (after ``prev`` passed every check) with ``last``'s error: it replays an extra interval and
    loses that interval's GPU-seconds, which must not be silent.

    ``weights_only=False`` because the RNG state holds numpy arrays and python tuples. That is
    safe only because these files are our own; never point this at a downloaded file.
    """
    ckpt = Path(run_dir) / CKPT_DIR
    present = [p for p in (ckpt / LAST, ckpt / PREV) if p.exists()]
    if not present:
        return None
    errors = []
    for path in present:
        if (problem := _zip_problem(path)) is not None:
            errors.append(f"{path.name}: {problem}")
            continue
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except MemoryError:
            raise  # a property of the machine, not of the file
        # A CRC-clean archive can still hold damaged metadata or a damaged pickle, which raises
        # almost any type (seen: RuntimeError, UnpicklingError, OverflowError, EOFError). All
        # mean "unreadable", and the text reaches the warning or the CheckpointCorrupt message.
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
            continue
        accepted = _accept(payload, path, identity)
        source = "last" if path.name == LAST else "prev"
        if source == "prev":
            why = "; ".join(errors) if errors else f"{LAST} missing"
            warnings.warn(f"resuming from {path} ({why})", RuntimeWarning, stacklevel=2)
        accepted[LOADED_FROM] = source
        return accepted
    raise CheckpointCorrupt(f"no readable checkpoint in {ckpt}: {'; '.join(errors)}")


def state_to_cpu(sd: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Detached CPU *copies* of a state_dict's tensors, in order (the in-RAM best copy, R8).

    ``copy=True`` matters on CPU: ``state_dict()`` tensors share storage with the live
    parameters, so without a copy the "best" weights would keep training.
    """
    out = {}
    for name, value in sd.items():
        if not isinstance(value, Tensor):
            raise TypeError(f"state entry {name!r} is a {type(value).__name__}, not a Tensor")
        out[name] = value.detach().to(device="cpu", copy=True)
    return out


def write_weights(path: Path, weights: Mapping[str, Mapping[str, Tensor]]) -> str:
    """Atomically write a weights-only file ``{name: state_dict}`` (CPU tensors, so the file does
    not depend on the device and loads with ``weights_only=True``); return the file's sha256.

    Used for ``init.pt``, ``ckpt/best.pt`` and ``primary.pt``.
    """
    atomic_torch_save({name: state_to_cpu(sd) for name, sd in weights.items()}, path)
    return sha256_file(path)


class GpuSecondsMeter:
    """GPU-seconds spent inside ``start()``/``stop()`` brackets (02 §2.2; K11).

    On CUDA each bracket is a pair of ``torch.cuda.Event(enable_timing=True)`` recorded on the
    current stream: recording is asynchronous, so ``stop()`` never blocks the host. The GPU
    timestamps each event when the stream reaches it, so a pair measures the stream's elapsed
    time between the two points, *including* any time the GPU sits idle inside the bracket
    (waiting for the host to enqueue work, or for a batch). Data waits are excluded only if the
    caller places the bracket to exclude them: ``start()`` after the batch is ready, ``stop()``
    right after the optimizer step. ``epoch_total()`` synchronizes once, on the last end event
    (all earlier events on the stream are then complete too), sums the pairs and forgets them.
    The meter assumes the bracketed work runs on that one stream.

    On any other device the bracket is ``time.perf_counter`` (the CPU twin that tests run). The
    CUDA branch is only reached when ``device.type == "cuda"``.
    """

    def __init__(self, device: torch.device) -> None:
        self._cuda = torch.device(device).type == "cuda"
        self._open: object | None = None  # start Event (cuda) or perf_counter float (cpu)
        self._pairs: list[tuple[object, object]] = []
        self._cpu_s = 0.0

    def start(self) -> None:
        if self._open is not None:
            raise RuntimeError("GpuSecondsMeter.start() while a bracket is already open")
        if self._cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self._open = ev
        else:
            self._open = time.perf_counter()

    def stop(self) -> None:
        if self._open is None:
            raise RuntimeError("GpuSecondsMeter.stop() without start()")
        if self._cuda:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._pairs.append((self._open, end))
        else:
            self._cpu_s += time.perf_counter() - self._open
        self._open = None

    def epoch_total(self) -> float:
        """Seconds inside brackets since the previous call (0.0 if none)."""
        if self._open is not None:
            raise RuntimeError("GpuSecondsMeter.epoch_total() with a bracket still open")
        if self._cuda:
            if self._pairs:
                self._pairs[-1][1].synchronize()
            total = sum(s.elapsed_time(e) for s, e in self._pairs) / 1000.0  # ms -> s
            self._pairs = []
            return float(total)
        total, self._cpu_s = self._cpu_s, 0.0
        return total
