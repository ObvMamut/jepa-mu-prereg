"""The one seed rule, the determinism switches, and RNG capture/restore for training runs.

Spec: 02 §7.2-§7.3 (A35, [PIN:G1] for the scheme), 06 §6.2, prereg pr:2064-2079; digest 02
§1.1; plan ruling R3 (the arm enum and the cell integers).

The rule
--------
Every random stream of a run comes from one key::

    np.random.SeedSequence([20261118, cell, arm, seed, stream, *extra])

* ``cell`` is an integer cell id. Grid phases use the cell's position in the pre-G3 26-row
  list; P1 uses ``1000 + its row in prereg/predictions-v1.csv``. Both are computed by
  ``runner.plan.seed_cell_int``, so this module never sees cell strings.
* ``arm`` is ``Arm`` (jepa 0, sup 1, rand 2; ruling R3, because the spec says "fixed enums" but
  lists none).
* ``seed`` is the run's seed index (P: 0..2, S: 0..4).
* ``stream`` is ``Stream``: 0 init, 1 data order, 2 masks, 3 probe (the probe-seed index goes in
  ``extra``), 4 library globals.

Why a rule rather than a seed table: P1 runs happen before gate 3 writes any table, and an
explicit key cannot collide by accident. Two runs share a stream only if their keys are
equal, and a key is equal only when that is intended. Arm R reuses Arm P's init stream
(``init_seed``); the two smoke runs share one P1 cell (ruling R3).

Why library globals get their own stream: python ``random``, numpy's legacy global RNG and
torch's global RNG feed only library-internal draws, because init, data order, masks and probes
each have a dedicated stream. They are still seeded, from spawned children of stream 4, so that
no library draw can depend on the state of stream 1 (data order) or anything else.

Two numpy APIs, on purpose. ``generator`` returns a ``np.random.Generator`` (PCG64). This is
the modern API, and its whole state is a small dict of Python ints, so it can be checkpointed
(``capture_rng`` / ``restore_rng``). ``np.random.seed`` (legacy MT19937, which takes a uint32
seed) is used only for the process-global RNG that third-party code may read.

Nothing here touches CUDA. ``torch.manual_seed`` seeds every CUDA device lazily, and the CUDA RNG
state is captured only if CUDA is already initialized (``capture_rng``).
"""

import functools
import os
import random
from collections.abc import Callable, Mapping
from enum import IntEnum
from types import MappingProxyType

import numpy as np
import torch

ROOT: int = 20261118  # the study's root entropy (02:554, pr:2064)
CUBLAS_WORKSPACE_CONFIG = ":4096:8"  # 02:537-541, 06 §6.2


class Arm(IntEnum):
    """The ``arm_id`` slot of the key (ruling R3; the order of 05 §2.2)."""

    JEPA = 0
    SUP = 1
    RAND = 2


class Stream(IntEnum):
    """The ``stream_id`` slot of the key (02:556-561, verbatim names)."""

    INIT = 0
    DATA = 1
    MASK = 2
    PROBE = 3
    LIBRARY = 4


ARM_BY_NAME: Mapping[str, Arm] = MappingProxyType(
    {"jepa": Arm.JEPA, "sup": Arm.SUP, "rand": Arm.RAND}
)


def seed_sequence(
    cell: int, arm: Arm, seed: int, stream: Stream, *extra: int
) -> np.random.SeedSequence:
    """``SeedSequence([ROOT, cell, arm, seed, stream, *extra])``, the one key of every stream.

    ``arm`` and ``stream`` must be the enums, not bare ints. Both are small ints that sit next to
    other small ints, so a swapped argument would otherwise give a valid but wrong key.
    """
    if not isinstance(arm, Arm):
        raise TypeError(f"arm must be an Arm, got {arm!r}")
    if not isinstance(stream, Stream):
        raise TypeError(f"stream must be a Stream, got {stream!r}")
    return np.random.SeedSequence([ROOT, cell, int(arm), seed, int(stream), *extra])


def generator(cell: int, arm: Arm, seed: int, stream: Stream, *extra: int) -> np.random.Generator:
    """A PCG64 ``Generator`` on the stream's key (stateful; checkpoint it with ``capture_rng``)."""
    return np.random.Generator(np.random.PCG64(seed_sequence(cell, arm, seed, stream, *extra)))


def to_torch_seed(ss: np.random.SeedSequence) -> int:
    """A 63-bit int from ``ss`` for ``torch.manual_seed`` / ``torch.Generator.manual_seed``.

    The top bit is dropped so the value is a non-negative int64, the one range every torch seed
    API accepts. ``generate_state`` does not advance ``ss``, so the same input gives the same
    seed every time.
    """
    return int(ss.generate_state(1, np.uint64)[0] >> 1)


def init_seed(cell: int, arm: Arm, seed: int) -> int:
    """The torch seed for building a run's weights (stream 0).

    Arm R (random-init floor) keys on Arm P's init, so its encoder is bitwise Arm P's step-0
    encoder (02:562 "Arm R reuses Arm P's init stream"). Arm S keys on its own arm id, so its
    inits are independent of P's.
    """
    key_arm = Arm.JEPA if arm is Arm.RAND else arm
    return to_torch_seed(seed_sequence(cell, key_arm, seed, Stream.INIT))


def seed_library_globals(cell: int, arm: Arm, seed: int) -> int:
    """Seed python ``random``, numpy's legacy global RNG and torch's global RNG from stream 4.

    Stream 4 spawns 4 children: 0 seeds python, 1 seeds numpy legacy (uint32, the range
    ``np.random.seed`` takes), 2 seeds torch (CPU, and every CUDA device lazily), and 3 is
    returned as the DataLoader worker base seed (``worker_init_fn``). Calling this again with the
    same key re-seeds all three to the same point.
    """
    children = seed_sequence(cell, arm, seed, Stream.LIBRARY).spawn(4)
    random.seed(int(children[0].generate_state(1, np.uint64)[0]))
    np.random.seed(int(children[1].generate_state(1, np.uint32)[0]))
    torch.manual_seed(to_torch_seed(children[2]))
    return to_torch_seed(children[3])


def _seed_worker(base: int, worker_id: int) -> None:
    seed = base + worker_id
    random.seed(seed)
    np.random.seed(seed % 2**32)  # legacy seeding takes uint32 only
    torch.manual_seed(seed)


def worker_init_fn(base: int) -> Callable[[int], None]:
    """A DataLoader ``worker_init_fn`` that seeds the worker's three global RNGs with
    ``base + worker_id``.

    Under ruling R6 the workers only gather rows by index; permutations and masks are drawn in
    the main process. So nothing in a worker consumes these RNGs today. The seeding is there so
    that a library draw added later would still be reproducible. A ``functools.partial`` of a
    module-level function (not a closure) stays picklable for spawn- or forkserver-started
    workers.
    """
    return functools.partial(_seed_worker, int(base))


def apply_process_flags() -> None:
    """The determinism switches, applied once per training process before any model is built
    (02 §7.2, 06 §6.2; digest 02 §1.0).

    * ``cudnn.benchmark = False``: benchmark mode picks kernels by timing, which is
      nondeterministic.
    * ``use_deterministic_algorithms(True, warn_only=True)``: deterministic kernels wherever
      they exist. ``warn_only`` lets the few ops without one run, and records a warning instead of
      crashing the run at hour 3.
    * ``matmul`` and ``cudnn`` ``allow_tf32 = False``: no silent TF32 rounding. In this torch
      ``cudnn.allow_tf32`` defaults to True.

    cuBLAS reads ``CUBLAS_WORKSPACE_CONFIG`` only when CUDA initializes, so it must already be
    in the environment; it cannot be set from here. This function refuses, before it changes
    anything, unless the variable is exactly ``:4096:8``.
    """
    value = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if value != CUBLAS_WORKSPACE_CONFIG:
        raise RuntimeError(
            f"CUBLAS_WORKSPACE_CONFIG must be {CUBLAS_WORKSPACE_CONFIG!r} in the environment "
            f"before the process starts (got {value!r}); deterministic cuBLAS needs it"
        )
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def capture_rng(**gens: np.random.Generator) -> dict:
    """Every RNG state a resumed run needs, plus the named stateful generators.

    ``torch_cuda`` is recorded only if CUDA is already initialized. Asking for it otherwise would
    initialize CUDA, and a CPU process has no CUDA RNG to save.
    """
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        "numpy_legacy": np.random.get_state(),
        "python": random.getstate(),
        "gens": {name: g.bit_generator.state for name, g in gens.items()},
    }


def restore_rng(state: dict, **gens: np.random.Generator) -> None:
    """Put back what ``capture_rng`` saved. Each generator gets its saved state in place.

    The generator names must equal the captured ones. A generator that was captured but not
    passed back would silently resume from a fresh state, which breaks resume equivalence
    without any error. So both missing and extra names raise ``ValueError``.
    """
    saved = state["gens"]
    if set(gens) != set(saved):
        raise ValueError(
            f"generators to restore {sorted(gens)} differ from the captured {sorted(saved)}: "
            f"missing {sorted(set(saved) - set(gens))}, unknown {sorted(set(gens) - set(saved))}"
        )
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    np.random.set_state(state["numpy_legacy"])
    random.setstate(state["python"])
    for name, g in gens.items():
        g.bit_generator.state = saved[name]
