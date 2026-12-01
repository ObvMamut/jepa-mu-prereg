"""The arm-agnostic epoch loop: crash-safe resume, logs, snapshots, checkpoints and stopping.

Spec: 02 §1.4 (the step pseudo-code is this loop's authority), §8 (checkpoint and resume
invariants), §1.9-§1.10 (snapshots, precision); digest 02 D07, D09, D13, D21, D25 (K-items);
plan rulings R5, R7-R13; controller rulings for Wave 2 (schedule length, loader before CUDA).

What the loop owns, and what the arm owns
-----------------------------------------
An *arm* (``ArmSpec``: Arm P in ``train.jepa``, Arm S in ``train.supervised``) owns its modules,
its optimizer and everything inside one optimizer step: drawing masks, the forward and backward
passes over micro-batches, clipping, ``opt.step()`` and the EMA update. It also validates. The
loop owns everything that is the same for every arm: the data order (stream 1), the learning
rate per step, the GPU-seconds meter, mediator snapshots, the stopping rules, the logs and the
checkpoints. That split is what lets one tested loop serve both arms.

One run, in order::

    apply_process_flags()                          determinism switches (the arm did it too)
    ckpt = load_checkpoint(run_dir, identity)      None -> fresh start
    stream-1 generator (restored from ckpt), seed_library_globals -> worker base seed
    loader + first epoch's iterator                forks the workers, before any CUDA call
    arm.modules() -> device                        the run's first CUDA call
    fresh:  init.pt, arm.fresh_start (step0_mu.json), step-0 snapshot
    resume: weights, AdamW, RNG, stopper, counters; rewind train_log.csv / mediators.jsonl
    for each epoch e = 1, 2, ...:
        for each step k:  set_lr(lr_at(k)); meter.start(); arm.train_step; meter.stop();
                          beat; snapshot if k + 1 is a cadence step (outside the meter)
        gpu_s += meter.epoch_total(); validate (beat per val batch); stopper.update
        append the train_log.csv row; decide the stop; checkpoint if forced, due or stopping
    stop: final snapshot, primary snapshot, primary.pt, the stop event

The stop order is a controller ruling: validate, the row, the stopping checkpoint, then the
``final`` snapshot (step = the last step), ``primary.pt`` and the ``stop`` event, for every stop
reason, a mid-epoch ``max_steps`` stop included. ``mediators.jsonl`` is append-only (controller
ruling): a stop-time role whose step is already embedded (a cadence step; the primary of a best
epoch <= 5; a primary at the final step) is an appended *copy* of that step's first-logged
record with ``roles`` replaced, so the probe set is never embedded twice and no record is ever
rewritten. ``trajectory_summary`` keeps the first-logged record per step, so the copies change
no summary. Each stop record carries exactly one role, ``final``, ``primary`` or ``hfix``.

Why the loader comes before the device move (controller ruling). Loader workers use the fork
start method on purpose: they share the large token tensors copy-on-write. Forking a process
that already holds a CUDA context (and its driver threads) can deadlock the child, so the
workers must be forked before the first CUDA call. That is why arms build on the CPU and the
loop moves ``arm.modules()`` to the device itself, after the first ``iter(loader)``.
``nn.Module.to`` swaps each parameter's data in place, so the optimizer built on the CPU keeps
pointing at the same parameters, and AdamW has no state yet (a resume loads it after the move,
so the state lands on the device). On CUDA with workers the loop refuses to start if CUDA is
already initialized.

Crash safety (02 §8.4)
----------------------
* **Epoch boundaries only.** A checkpoint is written at the end of an epoch that is forced
  (``checkpoint.force_epochs``), due (``min_interval_s`` since the last one, the one wall-clock
  rule, best-effort by definition) or stopping. A ``max_steps`` run that dies before its end
  restarts from step 0; one that dies after its final checkpoint redoes only the stop.
* **Order inside a boundary**: train_log row, then ``ckpt/best.pt``, then ``ckpt/last.pt``. A
  checkpoint therefore implies its row is on disk; a crash between the two replays the epoch.
* **Data order** (R7): one stream-1 generator per run, captured after the epoch's last batch and
  before the next ``iter(loader)``, which (with workers) already draws the next permutation.
* **Logs** (R9, D21): on resume ``train_log.csv`` keeps the rows with ``epoch <= ckpt epoch``
  and ``mediators.jsonl`` the cadence rows with ``step <= snapshot_cursor``; the stop records
  (``final`` / ``primary``, written only after the last checkpoint) always go, so a replayed
  stop phase appends them exactly once. Then the run appends again. ``events.jsonl`` is never
  rewound; the ``resume`` event lists what was dropped.
* **A finished stop** is replayed, not re-trained: a checkpoint written when stopping carries
  ``primary.stop_epoch``, and a restart from it goes straight to the stop phase. Its reason is
  recomputed from the restored state, which is the state the decision was made on.
* **Divergence** (02:652-656, R10): a non-finite train loss or global grad norm (raised by the
  arm as ``Diverged`` before ``opt.step()``) or a non-finite validation metric stops the run at
  once. No checkpoint is written on divergence: the fixed checkpoint schema has no field for a
  stop reason, and the stop reason of a stopping checkpoint must be recomputable from its state,
  which a divergence is not. Primary = the best finite-validation weights, else ``init.pt``. A
  crash during that stop replays from the last checkpoint and diverges again, identically.

Grid horizons (Phase 3; digest C G-6 to G-8)
--------------------------------------------
* **A sweep** (``run.kind == "sweep"``) is read at its truncation (02:557). The stop is decided
  *before* validating and only the stopping epoch validates; every other row logs an empty
  ``val_metric``, which is never a divergence (a non-finite train loss still is, at every step).
  ``stopper.update`` is never called, so there is no best and ``primary.pt`` holds the
  truncation weights ("the value at truncation counts", pr:2039). Arm P stops as ``epoch_cap``
  at ``max_epochs = ceil(cap / 4)`` of the full-cap schedule; Arm S as ``compute_cap`` at the
  first boundary with ``cum >= cap_S / 4`` (plan R3), under the same ``3 x cap_P`` ceiling.
* **Seed 0's continuation** (``horizon.hfix``: it continues past the plateau to H_fix = the
  epoch cap). The plateau firing at e_p is not a stop. Role ``final`` marks the decision at
  e_p·spe (the primary's stop decision, as for every other P seed), then row e_p, then a forced
  ``["plateau"]`` checkpoint with ``plateau_fired`` set and ``stop_epoch`` None, which means
  "continuing" on a resume. The stopper is frozen from then on, so ``best_epoch`` and the best
  weights stay e*'s, and the run validates every epoch to the cap. There it writes ``hfix.pt``
  (the cap's weights) with role ``hfix``, and ``primary.pt`` = e*. No checkpoint field is added
  (C G-6: the ``_SUBKEYS`` sets are exact): e_p = ``plateau_decision_epoch(best_epoch, W_ep,
  p)``, and its GPU-s is row e_p's ``gpu_s_cum``. A kill before the plateau checkpoint lands
  replays from an earlier checkpoint, which drops the decision record with the rows, and decides
  again at the same e_p; once it lands, the record is kept. A divergence, before or after e_p,
  leaves no ``hfix.pt`` (RD-C2).

Throughput guard (Phase 3; digest C G-13)
-----------------------------------------
A grid run on CUDA is given ``throughput_ref``, the pilot's training img/s for its cell shape
(``runner.throughput.ref_for``). P1 and CPU runs get None, so they have no guard, and the loop
refuses a reference for any kind outside the grid. After each row is appended,
``ThroughputGuard`` reads that row's ``img_per_s`` and ``epoch_wall_s``. It logs a
``throughput_alert`` once the epochs have run below 0.6 x ref for more than 30 min (06:559-561).
It is an alert only, never a stop, and it is never checkpointed: it changes no row, weight or
checkpoint byte, and the time it takes to write its event falls in the next row's ``t_other_s``.
The queue's 75% run-mean stop is ``runner.throughput.throughput_verdict``.

Timing columns (P1 measures them; R13)
--------------------------------------
Each ``train_log.csv`` row covers the wall-clock window since the previous row was appended:
``epoch_wall_s = t_train_s + t_val_s + t_snap_s + t_ckpt_s + t_other_s``. ``t_train_s`` is the
step loop including data waits, ``t_snap_s`` the cadence snapshots (and, at e_p, seed 0's
decision record), ``t_val_s`` validation (0 on a sweep's non-stopping epochs), and
``t_ckpt_s`` the checkpoint I/O inside the window, which is the checkpoint written at the
*previous* boundary (a row must be on disk before its own checkpoint, see above; controller
ruling: B_e = the moment row e is appended, B_0 = the loop start after all fresh-start or resume
work, ``epoch_wall_s(e) = B_e - B_{e-1}``). Every ``checkpoint`` event carries its own
``duration_s``; the ``stop`` event carries the stopping checkpoint's duration as ``ckpt_s`` (0
if none) plus the stop phase's snapshot and weight-file time, so nothing is unaccounted, and R13's median
over epochs 6..N includes checkpoint I/O without a join. ``gpu_s_*`` are the meter's brackets
around ``train_step`` (CUDA events on the GPU, ``perf_counter`` on the CPU twin). Resume
equivalence compares every column outside ``TIMING_COLUMNS``.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import re
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch
from torch import Tensor, nn

from jepa_mu.mediators.snapshots import snapshot_steps as cadence_steps
from jepa_mu.mediators.snapshots import take_snapshot
from jepa_mu.runner.resolve import GRID_KINDS, config_hash, repo_path
from jepa_mu.train.checkpoint import (
    CKPT_DIR,
    LAST,
    LOADED_FROM,
    PREV,
    CheckpointCorrupt,
    GpuSecondsMeter,
    Identity,
    IdentityMismatch,
    load_checkpoint,
    save_checkpoint,
    state_to_cpu,
    write_weights,
)
from jepa_mu.train.data import BATCH, EpochBatches, TrainData, make_loader
from jepa_mu.train.optim import lr_at, set_lr, warmup_epochs
from jepa_mu.train.stopping import (
    PlateauStopper,
    StopReason,
    compute_cap_stop,
    patience_for,
    plateau_decision_epoch,
    s_sweep_truncated,
)
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.log import CsvLog, JsonlLog, event, fsync_dir, utc_now
from jepa_mu.utils.seeding import (
    ARM_BY_NAME,
    ROOT,
    Stream,
    apply_process_flags,
    capture_rng,
    generator,
    restore_rng,
    seed_library_globals,
)

if TYPE_CHECKING:
    from jepa_mu.runner.resolve import RunConfig

SOURCE = "trainer"  # the ``source`` of every event this module writes
TRAIN_LOG, EVENTS, MEDIATORS = "train_log.csv", "events.jsonl", "mediators.jsonl"
INIT_PT, PRIMARY_PT, BEST_PT = "init.pt", "primary.pt", "best.pt"  # best.pt lives in ckpt/
HFIX_FILE = "hfix.pt"  # seed 0's weights at the cap (C G-7); same format as primary.pt
STOP_ROLES = frozenset({"primary", "final", "hfix"})
BEAT_KEYS = frozenset(
    {"epoch", "step", "ckpt_step", "img_per_s", "cuda_gpu_s", "cooldown_requested"}
)  # what the queue's beat writer accepts (controller ruling); "state" is the queue's own
FLAG_KEYS = frozenset({"pred_init_gain_applied", "step0_mu_sha256"})
MANIFEST = Path("prereg/MANIFEST-v1.sha256")  # the gate-1 freeze manifest (Identity)

TRAIN_LOG_COLUMNS = (
    "epoch", "step", "lr", "train_loss", "val_metric", "improved", "best_epoch",
    "gpu_s_epoch", "gpu_s_cum", "epoch_wall_s", "img_per_s", "t_train_s", "t_val_s",
    "t_snap_s", "t_ckpt_s", "t_other_s", "ts_utc",
)  # fmt: skip
TIMING_COLUMNS = (
    "gpu_s_epoch", "gpu_s_cum", "epoch_wall_s", "img_per_s", "t_train_s", "t_val_s", "t_snap_s",
    "t_ckpt_s", "t_other_s", "ts_utc",
)  # fmt: skip
"""The columns that measure the machine, not the run; resume equivalence ignores them (D13)."""

# The warn-only determinism messages this loop records (02 §1.10, 06:523-527, 06 §7.2), by class.
# "generic": torch's message for an op that has no deterministic kernel at all.
_DETERMINISM = re.compile(r"does not have a deterministic implementation")
# "attention_kernel": the fused-attention backward's own message. It names no op and does not
# contain the generic phrase, so until Task X100 it was never recorded. These are the three
# strings of this torch build (2.15.0+cu132, libtorch_cuda.so); each is followed by "To
# explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False)."
# torch emits it whenever that backward runs under warn_only, so it says nothing about whether
# a given shape's gradients are reproducible: the smoke measures that (runner.sdpa_check).
_ATTENTION_KERNEL = re.compile(
    r"(?:Flash Attention|Memory Efficient attention|cuDNN Attention) "
    r"defaults to a non-deterministic algorithm\."
)
DETERMINISM_WARNING_KINDS = {"attention_kernel": _ATTENTION_KERNEL, "generic": _DETERMINISM}
"""``warning_kind`` of a ``determinism_warning`` event -> the message pattern of that class."""


def determinism_warning_kind(text: str) -> str | None:
    """The class of a warning message (a ``DETERMINISM_WARNING_KINDS`` key), or None when it is
    not a determinism warning."""
    return next((k for k, pat in DETERMINISM_WARNING_KINDS.items() if pat.search(text)), None)


# --------------------------------------------------------------------------- the arm contract


class Diverged(RuntimeError):
    """A non-finite training loss or global grad norm, raised by ``ArmSpec.train_step`` before
    ``opt.step()`` (02:652-656; R10: a NaN gradient must never reach the weights)."""

    def __init__(self, what: Literal["train_loss", "grad_norm"], step: int, value: float):
        super().__init__(f"non-finite {what} {value!r} at optimizer step {step}")
        self.what, self.step, self.value = what, step, value


@dataclass(frozen=True)
class StepOut:
    """One optimizer step: the batch loss (fp32 mean over its rows), the pre-clip global grad
    norm, and the number of rows."""

    loss: float
    grad_norm: float
    n_samples: int


class ArmSpec(Protocol):
    """What ``run_training`` needs from an arm.

    Construction rules (every arm): call ``apply_process_flags()`` before building any module,
    build everything **on the CPU** under ``torch.manual_seed(init_seed(...))``, then
    ``seed_library_globals``, and make no CUDA call: ``run_training`` moves ``modules()`` to the
    device after the loader workers are forked (module docstring). ``fresh`` says whether the
    run starts from scratch (no ``ckpt/last.pt`` or ``ckpt/prev.pt``: ``has_checkpoint``).

    * ``name``: ``"jepa"`` or ``"sup"`` (must equal ``cfg.arm.name``); ``metric_mode``: the
      plateau direction of ``validate`` (P: validation loss, ``"min"``; S: top-1, ``"max"``).
    * ``optimizer``: the AdamW the arm steps; the loop sets its LR before every step and
      checkpoints its state.
    * ``modules()``: every module whose weights the run saves (trainable and EMA), by a fixed
      name; the same dict on every call. ``online_encoder()``: the one mediator snapshots read.
    * ``train_step(values, y, k)``: one optimizer step ``k`` (0-based) on a CPU batch; moves it
      to the device, draws whatever it draws for all rows before any micro-batch split, and
      raises ``Diverged`` on a non-finite loss or grad norm before stepping.
    * ``validate(on_batch)``: the plateau metric over the full validation split (modes
      restored), calling ``on_batch()`` once per validation batch: the loop passes its
      throttled heartbeat, so a long validation keeps beating (06 §1.6, K17).
    * ``extra_state()`` / ``load_extra_state(d)``: arm-private resumable state (Arm P: its mask
      generator), saved in the checkpoint's ``rng`` group. ``load_extra_state`` is called only
      on a resume.
    * ``fresh_start(run_dir)``: called once on a fresh start after ``init.pt`` is written and
      before step 0; writes the arm's step-0 files and returns the checkpoint ``flags``
      ``{"pred_init_gain_applied": bool, "step0_mu_sha256": str | None}``.
    """

    name: str
    metric_mode: Literal["min", "max"]
    optimizer: torch.optim.Optimizer
    device: torch.device  # what it was built for; run_training refuses any other

    def modules(self) -> dict[str, nn.Module]: ...

    def online_encoder(self) -> nn.Module: ...

    def train_step(self, values: Tensor, y: Tensor, k: int) -> StepOut: ...

    def validate(self, on_batch: Callable[[], None]) -> float: ...

    def extra_state(self) -> dict: ...

    def load_extra_state(self, d: dict) -> None: ...

    def fresh_start(self, run_dir: Path) -> dict: ...


@dataclass(frozen=True)
class RunOutcome:
    """What a finished ``run_training`` reports (``train_summary.json`` is built from it).

    ``epochs_trained`` counts epoch boundaries reached (validated), so an epoch cut by
    divergence does not count; a ``max_steps`` run that stops mid-epoch counts that epoch.
    ``gpu_s`` is cumulative over every attempt of the run, and so is ``peak_vram_bytes``: the
    largest ``torch.cuda.max_memory_allocated`` of any process of the run, carried across
    resumes in the checkpoint's ``counters`` (ruling, Task 14b review). A replayed stop thus
    reports the training peak, not the replay's own. None on the CPU.

    The primary's own stop (digest C G-7; they reach ``train_summary.json`` through
    ``asdict``). ``stopped_by`` is how the run *ended*; seed 0's continuation (``horizon.hfix``)
    ends at the cap although its primary stopped at the plateau. So: ``primary_stopped_by`` is
    ``plateau`` once the plateau fired, else ``stopped_by``; ``plateau_epoch`` is the epoch at
    whose end the plateau rule fired (e_p), else None (plan R8: the meaning of
    ``sup_summary_fields``' key); ``primary_gpu_s`` is the GPU-seconds at the primary's stop
    decision (cap_S's input, RD-C3: ``gpu_s_cum`` of row e_p, else ``gpu_s``); ``hfix_path``
    is ``hfix.pt``, written only when the continuation reached the cap (None after a
    divergence, RD-C2, and for every other run). Defaulted, so an 8-field construction still
    works.
    """

    stopped_by: StopReason
    epochs_trained: int
    steps: int
    best_epoch: int | None
    gpu_s: float
    peak_vram_bytes: int | None
    primary_path: Path | None
    resumed: bool
    plateau_epoch: int | None = None
    primary_stopped_by: StopReason | None = None
    primary_gpu_s: float | None = None
    hfix_path: Path | None = None


def has_checkpoint(run_dir: Path) -> bool:
    """True iff ``ckpt/last.pt`` or ``ckpt/prev.pt`` exists: exactly when ``load_checkpoint``
    does not report a fresh start. Callers build the arm with ``fresh = not has_checkpoint``."""
    ckpt = Path(run_dir) / CKPT_DIR
    return (ckpt / LAST).exists() or (ckpt / PREV).exists()


def make_identity(
    cfg: RunConfig, config_path: Path, *, val_masks_sha256: str | None, code_commit: str = ""
) -> Identity:
    """The resume identity of a run (02 §8.2): the config file's hash (sha256-12), the gate-1
    manifest's sha256, the seed key, the micro-batch and the validation-mask digest."""
    return Identity(
        config_hash=config_hash(config_path),
        manifest_sha256=sha256_file(repo_path(MANIFEST)),
        seed_key=(ROOT, cfg.run.cell_int, int(ARM_BY_NAME[cfg.arm.name]), cfg.run.seed),
        micro_batch=cfg.trainer.micro_batch,
        val_masks_sha256=val_masks_sha256,
        code_commit=code_commit,
    )


# --------------------------------------------------------------------------- helpers


@contextlib.contextmanager
def _determinism_warnings_to_events(run_dir: Path) -> Iterator[None]:
    """Record each distinct warn-only determinism warning once, as a ``determinism_warning``
    event with its ``warning_kind`` (``DETERMINISM_WARNING_KINDS``; 06:523-527, 06 §7.2), so the
    smoke can tell the attention kernel's message from every other; every other warning goes
    on to whatever handled it before. Only warnings are routed: no torch flag or backend
    changes, so the run computes exactly what it computed before the capture knew a class."""
    seen: set[str] = set()
    with warnings.catch_warnings():
        for pat in DETERMINISM_WARNING_KINDS.values():
            warnings.filterwarnings("always", message=f".*{pat.pattern}", category=UserWarning)
        show = warnings.showwarning

        def route(message, category, filename, lineno, file=None, line=None):
            text = str(message)
            kind = determinism_warning_kind(text) if issubclass(category, UserWarning) else None
            if kind is not None:
                if text not in seen:
                    seen.add(text)
                    event(run_dir, "determinism_warning", SOURCE, message=text, warning_kind=kind,
                          filename=str(filename), lineno=int(lineno))  # fmt: skip
                return
            show(message, category, filename, lineno, file, line)

        warnings.showwarning = route
        yield


def process_peak_vram(device: torch.device) -> int | None:
    """This process's ``torch.cuda.max_memory_allocated`` on CUDA; None on the CPU. A module
    function, so a CPU test can stand in a per-process peak without touching CUDA."""
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


class _Beat:
    """``beat(fields)`` at most once per ``every_s`` seconds of ``time.monotonic()``; the first
    call always goes through, and ``force=True`` (the beat after a checkpoint) always does.
    Called from the main thread only: a beat thread would keep beating through a hung CUDA
    call (06 §8.1). Only ``BEAT_KEYS`` may be sent; the queue's beat writer refuses others."""

    def __init__(self, fn: Callable[[dict], None], every_s: float) -> None:
        self.fn, self.every_s, self.last = fn, float(every_s), None

    def __call__(self, *, force: bool = False, **fields: Any) -> None:
        if not set(fields) <= BEAT_KEYS:
            raise ValueError(
                f"beat keys {sorted(set(fields) - BEAT_KEYS)} not in {sorted(BEAT_KEYS)}"
            )
        now = time.monotonic()
        if force or self.last is None or now - self.last >= self.every_s:
            self.last = now
            self.fn(fields)


THROUGHPUT_ALERT_FRACTION = 0.6  # 06:559-561: "falls below 60% of the pilot-measured rate"
THROUGHPUT_WINDOW_S = 1800.0  # "... for > 30 min"


class ThroughputGuard:
    """The 60% throughput alert (06:559-561; digest C G-13), fed one logged epoch at a time.

    An epoch is *slow* when its ``img_per_s`` is below 0.6 x ``ref``. The trailing run of
    consecutive slow epochs is an *episode*, and its span is the sum of their ``epoch_wall_s``.
    That is wall-clock time, so validation, snapshots and checkpoints count toward the 30 min.
    ``observe`` returns ``{epoch, ratio, window_s, ref}`` at the first epoch whose span exceeds
    1800 s, and the loop logs it as a ``throughput_alert`` event. Here ``ratio`` is that epoch's
    ``img_per_s / ref`` and ``window_s`` is the span. Every other call returns None.

    One alert per episode. An epoch that is not slow ends the episode (a NaN rate is not below
    anything), and the next slow run is a new one.

    An alert only: it never stops the run (05:1156, "06's 60% alert is a logged alert only"). The
    stop is the queue's 75% run-mean rule, ``runner.throughput``. The guard's state is
    process-local and never checkpointed. A resumed process starts with no episode, so a run
    that crashed during a slow spell alerts again once the new process has been slow for 30 min.
    """

    def __init__(self, ref: float) -> None:
        ref = float(ref)
        if not (math.isfinite(ref) and ref > 0):
            raise ValueError(f"throughput ref {ref!r} must be a positive finite img/s")
        self.ref = ref
        self.slow_below = THROUGHPUT_ALERT_FRACTION * ref
        self.window_s = THROUGHPUT_WINDOW_S
        self.span_s = 0.0  # the current episode's summed epoch_wall_s (0: no episode)
        self.alerted = False  # the current episode has alerted

    def observe(self, epoch: int, img_per_s: float, epoch_wall_s: float) -> dict | None:
        if not img_per_s < self.slow_below:  # not slow, NaN included: the episode ends
            self.span_s, self.alerted = 0.0, False
            return None
        self.span_s += epoch_wall_s
        if self.alerted or not self.span_s > self.window_s:
            return None
        self.alerted = True
        return {"epoch": epoch, "ratio": img_per_s / self.ref, "window_s": self.span_s,
                "ref": self.ref}  # fmt: skip


def _cadence_roles(step: int, spe: int) -> tuple[str, ...]:
    """``init`` for step 0, ``quarter`` up to epoch 5, ``every5`` after (mediators.snapshots)."""
    if step == 0:
        return ("init",)
    return ("quarter",) if step <= 5 * spe else ("every5",)


def _weights_of(arm: ArmSpec) -> dict[str, dict[str, Tensor]]:
    return {name: state_to_cpu(m.state_dict()) for name, m in arm.modules().items()}


# --------------------------------------------------------------------------- the run


def run_training(
    cfg: RunConfig,
    run_dir: Path,
    arm: ArmSpec,
    data: TrainData,
    *,
    device: torch.device,
    identity: Identity,
    beat: Callable[[dict], None],
    throughput_ref: float | None = None,
) -> RunOutcome:
    """Train ``arm`` on ``data`` in ``run_dir`` until a stopping rule fires; fresh or resumed.

    Safe to kill at any instant and safe to restart unconditionally (02:741-747): restarted on
    the same ``run_dir`` with an arm built ``fresh=not has_checkpoint(run_dir)``, it resumes
    from the newest usable checkpoint and ends bitwise where an uninterrupted run would (on the
    same machine and thread count). Raises ``IdentityMismatch`` (exit 4) or
    ``CheckpointCorrupt`` (exit 6) from the checkpoint checks; any other exception is a crash.
    ``beat`` is the queue's beat writer (controller ruling): at most once per
    ``cfg.heartbeat_s`` it receives ``{epoch, step, cuda_gpu_s[, img_per_s]}``, and right after
    every checkpoint, unthrottled, ``{epoch, step, ckpt_step}``; never any key outside
    ``BEAT_KEYS``.

    ``throughput_ref`` (img/s, ``runner.throughput.ref_for``) turns on the ``ThroughputGuard``
    alert for a grid run on CUDA. None, the default, means no guard: P1 and CPU runs. A
    reference for a kind outside the grid is refused (C G-13: "no guard runs on P1").
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    with _determinism_warnings_to_events(run_dir):
        return _Training(cfg, run_dir, arm, data, device, identity, beat, throughput_ref).run()


class _Training:
    """One process's share of a run; ``run_training`` is its only caller."""

    def __init__(self, cfg, run_dir, arm, data, device, identity, beat, throughput_ref) -> None:
        self.cfg, self.run_dir, self.arm, self.data = cfg, run_dir, arm, data
        self.device, self.identity = torch.device(device), identity
        self.beat = _Beat(beat, cfg.heartbeat_s)
        h = cfg.horizon
        if throughput_ref is not None and cfg.run.kind not in GRID_KINDS:
            raise ValueError(f"throughput_ref is for grid runs only (C G-13: no guard runs on "
                             f"P1), but run.kind is {cfg.run.kind!r}")  # fmt: skip
        # C G-13: the 60% alert. Process-local, an alert only (ThroughputGuard).
        self.guard = ThroughputGuard(throughput_ref) if throughput_ref is not None else None
        if arm.name != cfg.arm.name:
            raise ValueError(f"arm {arm.name!r} does not run a {cfg.arm.name!r} config")
        if torch.device(arm.device) != self.device:
            raise ValueError(f"the arm was built for device {arm.device}, but run_training was "
                             f"given {self.device}; build both from the same device")  # fmt: skip
        if cfg.trainer.batch != BATCH:
            raise ValueError(f"trainer.batch {cfg.trainer.batch} != the pinned {BATCH}")
        # lr_at and warmup_epochs implement W = max(3·spe, rhu(0.05·S)) with these two pins.
        if (cfg.trainer.warmup_min_epochs, cfg.trainer.warmup_frac) != (3, 0.05):
            raise ValueError("trainer warmup pins must be (3, 0.05); train.optim fixes them")
        self.sweep = cfg.run.kind == "sweep"  # read at truncation (C G-8)
        self.hfix = h.hfix  # seed 0 continues past its plateau to the cap (C G-6)
        if self.sweep and (h.plateau_stop or h.hfix):
            raise ValueError("a sweep is read at truncation: horizon.plateau_stop and "
                             "horizon.hfix must be false (C G-8)")  # fmt: skip
        if h.hfix and (arm.name != "jepa" or not h.plateau_stop or h.max_steps is not None):
            raise ValueError("horizon.hfix continues an Arm P run past its plateau rule to "
                             "the epoch cap: it needs Arm P, plateau_stop and no max_steps "
                             "(C G-6)")  # fmt: skip
        if h.max_epochs is None and h.max_steps is None:
            raise ValueError("horizon needs max_epochs or max_steps")
        self.spe = spe = data.spe
        if spe < 1:
            raise ValueError(f"{data.data_slug}: fewer than {BATCH} training rows")
        self.sched = h.schedule_epochs
        self.max_steps = h.max_steps
        last = h.max_epochs if h.max_epochs is not None else -(-h.max_steps // spe)
        if h.max_steps is not None:
            last = min(last, -(-h.max_steps // spe))  # never start an epoch past max_steps
        self.last_epoch = last
        last_step = last * spe if h.max_steps is None else min(last * spe, h.max_steps)
        self.mediators = cfg.arm.mediators
        # R12: a max_steps (shape) run takes exactly one snapshot, the final one.
        cadence = self.mediators and h.max_steps is None
        self.cadence = frozenset(cadence_steps(spe, last_step)) if cadence else frozenset()
        self.stopper = PlateauStopper(
            mode=arm.metric_mode,
            patience=patience_for(self.sched),
            warmup_epochs=warmup_epochs(spe, self.sched),
        )
        self.is_sup = arm.name == "sup"
        self.log: CsvLog | None = None
        self.med = JsonlLog(run_dir / MEDIATORS) if self.mediators else None
        if self.mediators:
            self.probe_values = data.train.values[torch.from_numpy(data.medprobe_idx)]
            self.probe_hash = data.medprobe_sha256  # sha256 of medprobe.json (ruling)
        # Run state: exactly what a checkpoint carries.
        self.step = 0  # optimizer steps completed
        self.epoch = 0  # epoch boundaries reached
        self.gpu_s = 0.0
        self.peak_vram0 = 0  # the run-wide peak of the earlier processes (from the checkpoint)
        self.best_weights: dict | None = None
        # last durably appended cadence snapshot step (or seed 0's decision record, C G-6)
        self.cursor: int | None = None
        self.sv_c0: list[float] | None = None
        self.flags: dict | None = None
        self.stop_epoch: int | None = None
        self.plateau_fired = False
        self.resumed = False
        # Process-local bookkeeping.
        self.stop_ckpt_s = 0.0  # this process's stopping checkpoint (0 if none: diverged/replay)
        self.stop_replayed = False  # the stopping checkpoint came from an earlier process
        self.last_ckpt_mono = time.monotonic()
        self.t_ckpt_window = 0.0
        self.window_start = time.perf_counter()
        self.img_per_s: float | None = None  # the last epoch row's, for the heartbeat
        self.gpu_s0 = 0.0

    # ------------------------------------------------------------------ setup

    def run(self) -> RunOutcome:
        cfg, arm = self.cfg, self.arm
        apply_process_flags()
        if cfg.precision.tf32:
            raise ValueError("precision.tf32 must be false (prereg §10.7)")
        ckpt = load_checkpoint(self.run_dir, self.identity)
        loaded_from = ckpt.pop(LOADED_FROM) if ckpt is not None else None
        key = (cfg.run.cell_int, ARM_BY_NAME[cfg.arm.name], cfg.run.seed)
        self.rng_data = generator(*key, Stream.DATA)
        if ckpt is not None:
            gens = ckpt["rng"]["gens"]
            if set(gens) != {"data"}:
                raise CheckpointCorrupt(f"checkpoint rng generators {sorted(gens)} != ['data']")
            self.rng_data.bit_generator.state = gens["data"]
            self.epoch = int(ckpt["counters"]["epoch"])
        worker_base = seed_library_globals(*key)  # re-seeds to the point the arm left them
        stop_pending = ckpt is not None and ckpt["primary"]["stop_epoch"] is not None
        first_iter = None
        if not stop_pending and self.epoch < self.last_epoch:
            self._refuse_fork_after_cuda()
            sampler = EpochBatches(len(self.data.train), BATCH, self.rng_data)
            self.loader = make_loader(
                self.data.train, sampler, cfg.data, worker_base, device=self.device
            )
            first_iter = iter(self.loader)  # forks the workers, if any, before CUDA
        for module in arm.modules().values():
            module.to(self.device)  # the run's first CUDA call
        self.meter = GpuSecondsMeter(self.device)
        self.log = CsvLog(self.run_dir / TRAIN_LOG, TRAIN_LOG_COLUMNS)
        if ckpt is None:
            self._fresh_start()
        else:
            self._restore(ckpt, loaded_from)
        self.gpu_s0 = self.gpu_s  # this attempt's meter reading starts here
        self._heartbeat(self.epoch)
        if stop_pending:  # the stopping checkpoint landed; only the stop phase is left
            self.stop_replayed = True
            reason = self._stop_reason(self.epoch)
            if reason is None:
                raise CheckpointCorrupt(f"checkpoint says the run stopped at epoch "
                                        f"{self.stop_epoch}, but no stop rule holds there")  # fmt: skip
            return self._stop(reason)
        if first_iter is None:  # the last epoch always stops, so its checkpoint is a stop one
            raise CheckpointCorrupt(f"checkpoint at epoch {self.epoch} of {self.last_epoch} "
                                    f"is not marked as stopping")  # fmt: skip
        self.window_start = time.perf_counter()
        it = first_iter
        while True:
            reason = self._epoch(self.epoch + 1, it)
            if reason is not None:
                return self._stop(reason)
            it = iter(self.loader)

    def _refuse_fork_after_cuda(self) -> None:
        """Loader workers fork before the first CUDA call (controller ruling): a fork of a
        process holding a CUDA context can deadlock the child. Non-persistent workers would
        fork again at every epoch's ``iter()``, after the move, so CUDA needs persistent ones."""
        if self.device.type != "cuda" or self.cfg.data.num_workers == 0:
            return
        if not self.cfg.data.persistent_workers:
            raise RuntimeError("loader workers on CUDA must be persistent: non-persistent ones "
                               "fork again every epoch, after the first CUDA call")  # fmt: skip
        if torch.cuda.is_initialized():
            raise RuntimeError(
                "CUDA is already initialized, but loader workers must fork before the first "
                "CUDA call. Build the arm on the CPU and make no CUDA call before run_training."
            )

    def _fresh_start(self) -> None:
        arm, run_dir = self.arm, self.run_dir
        dropped = self._rewind(epoch=0, cursor=None)  # rows of an attempt that never checkpointed
        if any(dropped.values()):
            event(run_dir, "note", SOURCE, what="fresh start dropped rows of an earlier attempt",
                  **dropped)  # fmt: skip
        write_weights(run_dir / INIT_PT, {n: m.state_dict() for n, m in arm.modules().items()})
        flags = arm.fresh_start(run_dir)
        if set(flags) != FLAG_KEYS:
            raise ValueError(f"fresh_start returned {sorted(flags)}, want {sorted(FLAG_KEYS)}")
        self.flags = dict(flags)
        if 0 in self.cadence:
            snap = self._snapshot(0, _cadence_roles(0, self.spe))
            self.cursor, self.sv_c0 = 0, list(snap.sv_c)

    def _restore(self, ckpt: dict, loaded_from: str) -> None:
        cfg, arm = self.cfg, self.arm
        modules = arm.modules()
        if set(ckpt["weights"]) != set(modules):
            raise IdentityMismatch(f"checkpoint modules {sorted(ckpt['weights'])} != arm "
                                   f"modules {sorted(modules)}")  # fmt: skip
        for name, module in modules.items():
            module.load_state_dict(ckpt["weights"][name])
        arm.optimizer.load_state_dict(ckpt["optimizer"])  # after the move: state on the device
        rng = dict(ckpt["rng"], gens={})  # the data generator is already restored
        if self.device.type != "cuda":
            rng["torch_cuda"] = None  # never initialize CUDA in a CPU process
        restore_rng(rng)
        arm.load_extra_state(ckpt["rng"]["arm"])
        self.stopper.load_state_dict(ckpt["stopper"])
        self.step = int(ckpt["counters"]["step"])
        self.peak_vram0 = int(ckpt["counters"]["peak_vram_bytes"])
        self.gpu_s = float(ckpt["gpu_s"])
        self.cursor = ckpt["snapshot_cursor"]
        self.sv_c0 = ckpt["sv_c0"]
        self.best_weights = ckpt["best_weights"]
        self.flags = dict(ckpt["flags"])
        primary = ckpt["primary"]
        self.plateau_fired, self.stop_epoch = bool(primary["plateau_fired"]), primary["stop_epoch"]
        if primary["best_epoch"] != self.stopper.best_epoch:
            raise CheckpointCorrupt("checkpoint primary.best_epoch disagrees with its stopper")
        self.resumed = True
        want_lr = lr_at(self.step, cfg.lr, self.spe, self.sched, cfg.trainer.eta_min_ratio)
        if ckpt["lr_at_step"] != want_lr:
            raise IdentityMismatch(f"lr_at_step {ckpt['lr_at_step']!r} != the schedule's "
                                   f"{want_lr!r} at step {self.step}")  # fmt: skip
        gain = cfg.run.pred_init_gain != 1.0
        if self.flags["pred_init_gain_applied"] is not gain:
            raise IdentityMismatch(
                f"checkpoint flag pred_init_gain_applied={self.flags['pred_init_gain_applied']} "
                f"but run.pred_init_gain is {cfg.run.pred_init_gain}"
            )
        sha = self.flags["step0_mu_sha256"]
        step0 = self.run_dir / "step0_mu.json"
        if sha is not None and (not step0.exists() or sha256_file(step0) != sha):
            raise CheckpointCorrupt(f"{step0} is missing or differs from the checkpoint's sha256")
        dropped = self._rewind(epoch=self.epoch, cursor=self.cursor)
        saved_commit = ckpt["identity"]["code_commit"]
        event(self.run_dir, "resume", SOURCE, loaded_from=loaded_from, epoch=self.epoch,
              step=self.step, gpu_s=self.gpu_s, snapshot_cursor=self.cursor,
              code_commit_saved=saved_commit, code_commit=self.identity.code_commit,
              **dropped)  # fmt: skip

    def _rewind(self, *, epoch: int, cursor: int | None) -> dict[str, list[int]]:
        """Truncate the analysis logs to the checkpoint (R9, D21); return what was dropped."""

        def keep_row(row: dict) -> bool:
            return int(row["epoch"]) <= epoch

        rows = [int(r["epoch"]) for r in self.log.rows() if not keep_row(r)]
        self.log.rewind(keep_row)
        dropped = self._rewind_mediators(cursor)
        return {"dropped_train_log_epochs": rows, "dropped_mediator_steps": dropped}

    def _rewind_mediators(self, cursor: int | None) -> list[int]:
        """Keep the cadence records with ``step <= cursor``; drop every later record and every
        stop record (``final`` / ``primary`` / ``hfix`` only). The one exception is seed 0's
        decision record (role ``final`` at e_p, C G-6): once the checkpoint says the plateau
        fired, it is kept like a cadence record; before that it is dropped, and the replayed
        decision appends it again. Returns the dropped records' steps."""
        if self.med is None:
            return []

        def keep(row: dict) -> bool:
            roles = set(row["roles"])
            cadence = bool(roles - STOP_ROLES)
            decision = self.hfix and self.plateau_fired and roles == {"final"}
            return cursor is not None and row["step"] <= cursor and (cadence or decision)

        dropped = [r["step"] for r in self.med.rows() if not keep(r)]
        self.med.rewind(keep)
        return dropped

    def _copy_record(self, step: int, role: str) -> bool:
        """Append a copy of the first-logged mediator record at ``step`` with ``roles = (role,)``
        (append-only ruling; the same weights at the same step, so no second embedding). False
        if no record has that step."""
        for row in self.med.rows():
            if row["step"] == step:
                self.med.append({**row, "roles": [role]})
                return True
        return False

    def _stop_snapshot(self, role: str) -> float:
        """Role ``role`` at the current step: a copy of the step's record if one exists, else a
        new embedding. Returns the embedding's seconds (0.0 for a copy)."""
        t0 = time.perf_counter()
        if self._copy_record(self.step, role):
            return 0.0
        self._snapshot(self.step, (role,))
        return time.perf_counter() - t0

    # ------------------------------------------------------------------ one epoch

    def _epoch(self, e: int, it: Iterator) -> StopReason | None:
        cfg, arm, spe = self.cfg, self.arm, self.spe
        t_train = t_snap = 0.0
        losses: list[float] = []
        n_img, lr = 0, math.nan
        for j in range(spe):
            k = (e - 1) * spe + j
            t0 = time.perf_counter()
            values, y = next(it)
            lr = lr_at(k, cfg.lr, spe, self.sched, cfg.trainer.eta_min_ratio)
            set_lr(arm.optimizer, lr)
            self.meter.start()
            try:
                out = arm.train_step(values, y, k)
            except Diverged as exc:
                self.meter.stop()
                self.gpu_s += self.meter.epoch_total()
                self._nonfinite(exc.what, e, k, exc.value)
                return "diverged"
            self.meter.stop()
            t_train += time.perf_counter() - t0
            self.step = k + 1
            losses.append(out.loss)
            n_img += out.n_samples
            self._heartbeat(e)
            if self.step in self.cadence:
                t0 = time.perf_counter()
                self._snapshot(self.step, _cadence_roles(self.step, spe))
                self.cursor = self.step
                t_snap += time.perf_counter() - t0
            if self.max_steps is not None and self.step >= self.max_steps:
                break
        gpu_epoch = self.meter.epoch_total()
        self.gpu_s += gpu_epoch
        self._heartbeat(e)
        # C G-8: a sweep decides its stop before validating and validates only when it stops
        # (02:557); every other row logs an empty val_metric, which is never a divergence.
        reason: StopReason | None = self._stop_reason(e) if self.sweep else None
        value: float | None = None
        t0 = time.perf_counter()
        if not self.sweep or reason is not None:
            value = float(arm.validate(lambda: self._heartbeat(e)))  # beat per val batch (K17)
        t_val = time.perf_counter() - t0
        self.epoch = e
        diverged = value is not None and not math.isfinite(value)
        # A sweep never updates the stopper (no best: primary.pt = the truncation weights), and
        # the continuation freezes it at e_p, so best_epoch and best_weights stay e*'s (C G-6).
        frozen = self.sweep or (self.hfix and self.plateau_fired)
        improved = False if diverged or frozen else self.stopper.update(e, value)
        if improved:
            self.best_weights = _weights_of(arm)
        # C G-6: seed 0's plateau is the continuation decision, not a stop. Role final marks it
        # (before the row, so its time is in t_snap_s), and a forced checkpoint makes it durable.
        decided = (
            self.hfix and not self.plateau_fired and not diverged and self.stopper.should_stop(e)
        )
        if decided:
            self.plateau_fired = True
            if self.med is not None:
                t_snap += self._stop_snapshot("final")
                self.cursor = self.step  # the decision record survives a resume from here on
        if diverged:
            reason = "diverged"
        elif not self.sweep:
            reason = self._stop_reason(e)
        self.img_per_s = n_img / t_train if t_train > 0 else math.nan
        wall = time.perf_counter() - self.window_start
        t_ckpt, self.t_ckpt_window = self.t_ckpt_window, 0.0
        self.log.append({
            "epoch": e,
            "step": self.step,
            "lr": lr,
            "train_loss": math.fsum(losses) / len(losses),
            "val_metric": value,
            "improved": improved,
            "best_epoch": self.stopper.best_epoch,
            "gpu_s_epoch": gpu_epoch,
            "gpu_s_cum": self.gpu_s,
            "epoch_wall_s": wall,
            "img_per_s": self.img_per_s,
            "t_train_s": t_train,
            "t_val_s": t_val,
            "t_snap_s": t_snap,
            "t_ckpt_s": t_ckpt,
            "t_other_s": wall - (t_train + t_val + t_snap + t_ckpt),
            "ts_utc": utc_now(),
        })  # fmt: skip
        self.window_start = time.perf_counter()
        # C G-13: the guard reads the row just logged; writing its event falls in t_other_s.
        if self.guard is not None:
            alert = self.guard.observe(e, self.img_per_s, wall)
            if alert is not None:
                event(self.run_dir, "throughput_alert", SOURCE, **alert)
        if diverged:
            self._nonfinite("val_metric", e, self.step, value)
            return reason
        reasons = []
        if e in cfg.checkpoint.force_epochs:
            reasons.append("force")
        if time.monotonic() - self.last_ckpt_mono >= cfg.checkpoint.min_interval_s:
            reasons.append("interval")
        if decided:
            reasons.append("plateau")
        if reason is not None:
            reasons.append("stop")
            self.stop_epoch = e
            self.plateau_fired |= reason == "plateau"  # seed 0's was set at its decision
        if reasons:
            self._checkpoint(reasons)
        return reason

    def _stop_reason(self, e: int) -> StopReason | None:
        """The stop decided at the end of epoch ``e``, or None. Priority: plateau, then (Arm S)
        compute cap, then max_steps, then the epoch horizon (P: ``epoch_cap``, S:
        ``hard_ceiling``) (R11). A pure function of the restored state, so a resume from a
        stopping checkpoint recomputes the same reason.

        Grid horizons: seed 0's plateau is never a stop (``hfix``: the continuation ends at the
        cap, C G-6), and an S sweep truncates at the first boundary with ``cum >= cap / 4``
        (``s_sweep_truncated``, plan R3) instead of the finals' nearest boundary."""
        cfg = self.cfg
        if cfg.horizon.plateau_stop and not self.hfix and self.stopper.should_stop(e):
            return "plateau"
        cap = cfg.compute_cap_gpu_s
        if self.is_sup and cap is not None:
            if self.sweep:
                capped = s_sweep_truncated(self.gpu_s, cap)
            else:
                capped = compute_cap_stop(self.gpu_s, e, cap)
            if capped:
                return "compute_cap"
        if self.max_steps is not None and self.step >= self.max_steps:
            return "max_steps"
        if e >= self.last_epoch:
            return "hard_ceiling" if self.is_sup else "epoch_cap"
        return None

    def _heartbeat(self, epoch: int) -> None:
        """The throttled beat: ``epoch`` (in progress), ``step``, ``cuda_gpu_s`` (this
        attempt's metered seconds, as of the last epoch boundary: reading the meter mid-epoch
        would synchronize the GPU) and, once an epoch has finished, its ``img_per_s``."""
        fields: dict[str, Any] = {
            "epoch": epoch,
            "step": self.step,
            "cuda_gpu_s": self.gpu_s - self.gpu_s0,
        }
        if self.img_per_s is not None:
            fields["img_per_s"] = self.img_per_s
        self.beat(**fields)

    def _nonfinite(self, what: str, epoch: int, step: int, value: float) -> None:
        event(self.run_dir, "nonfinite", SOURCE, what=what, epoch=epoch, step=step, value=value)

    # ------------------------------------------------------------------ snapshots, checkpoints

    def _snapshot(self, step: int, roles: tuple[str, ...], encoder: nn.Module | None = None):
        snap = take_snapshot(
            encoder if encoder is not None else self.arm.online_encoder(),
            self.probe_values,
            step=step,
            spe=self.spe,
            roles=roles,
            probe_set_hash=self.probe_hash,
            device=self.device,
        )
        self.med.append({**dataclasses.asdict(snap), "encoder": "online"})
        return snap

    def _payload(self) -> dict:
        cfg, arm = self.cfg, self.arm
        return {
            "identity": dataclasses.asdict(self.identity),
            "weights": _weights_of(arm),
            "best_weights": self.best_weights,
            "optimizer": arm.optimizer.state_dict(),
            "counters": {
                "step": self.step,
                "epoch": self.epoch,
                "peak_vram_bytes": self._run_peak_vram() or 0,
            },
            "lr_at_step": lr_at(self.step, cfg.lr, self.spe, self.sched, cfg.trainer.eta_min_ratio),
            "rng": {**capture_rng(data=self.rng_data), "arm": arm.extra_state()},
            "stopper": self.stopper.state_dict(),
            "gpu_s": self.gpu_s,
            "snapshot_cursor": self.cursor,
            "flags": dict(self.flags),
            "sv_c0": self.sv_c0,
            "primary": {
                "best_epoch": self.stopper.best_epoch,
                "plateau_fired": self.plateau_fired,
                "stop_epoch": self.stop_epoch,
            },
        }

    def _run_peak_vram(self) -> int | None:
        """The run-wide peak: the earlier processes' (checkpointed) and this one's, whichever is
        larger; None when no process ever measured one (a CPU run)."""
        here = process_peak_vram(self.device)
        if here is None:
            return self.peak_vram0 or None
        return max(self.peak_vram0, int(here))

    def _ckpt_dir(self) -> Path:
        ckpt = self.run_dir / CKPT_DIR
        if not ckpt.is_dir():
            ckpt.mkdir(parents=True, exist_ok=True)
            fsync_dir(self.run_dir)
        return ckpt

    def _checkpoint(self, reasons: list[str]) -> None:
        """best.pt, then the rotating last.pt (R8). Snapshots are synchronous, so nothing is
        pending: the cursor already names the last durably appended row (K10)."""
        t0 = time.perf_counter()
        ckpt = self._ckpt_dir()
        if self.best_weights is not None:
            write_weights(ckpt / BEST_PT, self.best_weights)
        save_checkpoint(self.run_dir, self._payload())
        dt = time.perf_counter() - t0
        self.t_ckpt_window += dt
        self.last_ckpt_mono = time.monotonic()
        if "stop" in reasons:
            self.stop_ckpt_s = dt
        event(self.run_dir, "checkpoint", SOURCE, epoch=self.epoch, step=self.step,
              reasons=reasons, duration_s=dt, gpu_s=self.gpu_s)  # fmt: skip
        # The queue resets its retry counter when ckpt_step advances: tell it at once.
        self.beat(force=True, epoch=self.epoch, step=self.step, ckpt_step=self.step)

    # ------------------------------------------------------------------ stop

    def _stop(self, reason: StopReason) -> RunOutcome:
        """The stop phase, after the epoch's row and the stopping checkpoint (controller ruling:
        validate, row, checkpoint, then here): the ``final`` snapshot, the ``primary`` snapshot,
        ``primary.pt``, the ``stop`` event. A snapshot whose step already has a mediator record
        is an appended copy of that record with its own role (``final_snapshot_s`` /
        ``primary_snapshot_s`` 0.0), not a second embedding.

        Primary weights (02 §1.4, R8): the best-validation weights; with no improvement ever
        the final weights (a sweep's truncation weights, C G-8); after a divergence with no
        finite validation, ``init.pt``.

        Seed 0's continuation (C G-7): ``final`` marks the primary's stop decision, so once the
        plateau fired it is already logged (at e_p). Reaching the cap, the run also writes
        ``hfix.pt`` (the cap's weights, before ``primary.pt``) and role ``hfix`` at the cap's
        step. A divergence leaves no ``hfix.pt`` (RD-C2); the primary is still e*'s.
        """
        arm, run_dir = self.arm, self.run_dir
        t0 = time.perf_counter()
        self._heartbeat(self.epoch)
        if self.best_weights is not None:
            primary, source = self.best_weights, "best"
            # Best weights are captured at a validation; a max_steps run validates at its stop.
            p_step = min(self.stopper.best_epoch * self.spe, self.max_steps or math.inf)
        elif reason == "diverged":
            primary, source, p_step = torch.load(run_dir / INIT_PT, weights_only=True), "init", 0
        else:
            primary, source, p_step = _weights_of(arm), "final", self.step
        p_step = int(p_step)
        decided = self.hfix and self.plateau_fired  # the primary stopped at e_p
        hfix = self.hfix and reason == "epoch_cap"  # RD-C2: a divergence leaves no hfix.pt
        final_s = primary_s = 0.0
        if self.mediators:
            if not decided:
                final_s = self._stop_snapshot("final")
            if hfix:
                self._stop_snapshot("hfix")
            t1 = time.perf_counter()
            # Every record at a step holds the online encoder at that step, so a record at
            # p_step already embeds the primary weights.
            if not self._copy_record(p_step, "primary"):
                enc = copy.deepcopy(arm.online_encoder())
                name = next(n for n, m in arm.modules().items() if m is arm.online_encoder())
                enc.load_state_dict(primary[name])
                self._snapshot(p_step, ("primary",), enc)
                primary_s = time.perf_counter() - t1
        if hfix:
            write_weights(run_dir / HFIX_FILE, _weights_of(arm))
        write_weights(run_dir / PRIMARY_PT, primary)
        if reason == "diverged" and self.best_weights is not None:
            write_weights(self._ckpt_dir() / BEST_PT, self.best_weights)  # no stop checkpoint
        if decided:  # RD-C3: cap_S reads the GPU-s at e_p, which the log row keeps exactly
            st = self.stopper
            plateau_epoch = plateau_decision_epoch(st.best_epoch, st.warmup_epochs, st.patience)
            primary_by, primary_gpu_s = "plateau", self._logged_gpu_s(plateau_epoch)
        else:
            primary_by, primary_gpu_s = reason, self.gpu_s
            plateau_epoch = self.epoch if reason == "plateau" else None
        peak = self._run_peak_vram()
        event(run_dir, "stop", SOURCE, stopped_by=reason, epoch=self.epoch, step=self.step,
              ckpt_s=self.stop_ckpt_s, final_snapshot_s=final_s,
              primary_snapshot_s=primary_s, t_stop_s=time.perf_counter() - t0,
              best_epoch=self.stopper.best_epoch, primary=source, primary_step=p_step,
              gpu_s=self.gpu_s, replayed=self.stop_replayed,
              peak_vram_bytes=peak)  # fmt: skip
        return RunOutcome(
            stopped_by=reason,
            epochs_trained=self.epoch,
            steps=self.step,
            best_epoch=self.stopper.best_epoch,
            gpu_s=self.gpu_s,
            peak_vram_bytes=peak,
            primary_path=run_dir / PRIMARY_PT,
            resumed=self.resumed,
            plateau_epoch=plateau_epoch,
            primary_stopped_by=primary_by,
            primary_gpu_s=primary_gpu_s,
            hfix_path=run_dir / HFIX_FILE if hfix else None,
        )

    def _logged_gpu_s(self, epoch: int) -> float:
        """``gpu_s_cum`` of train_log row ``epoch``, exact (cells are written with ``repr``).
        Row e_p is always there at the stop: a resume keeps every row up to its checkpoint, and
        the forced ``["plateau"]`` one sits at e_p (C G-6)."""
        rows = [r for r in self.log.rows() if int(r["epoch"]) == epoch]
        if len(rows) != 1:
            raise CheckpointCorrupt(f"train_log.csv has {len(rows)} rows for epoch {epoch}, "
                                    f"want 1 (the plateau decision's GPU-s)")  # fmt: skip
        return float(rows[0]["gpu_s_cum"])
