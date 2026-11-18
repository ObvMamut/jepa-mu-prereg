"""The one seed rule (02 §7.3, A35), determinism flags and RNG capture/restore (utils/seeding.py).

Spec: digest 02 §1.1; prereg pr:2064-2079; ruling R3 (Arm jepa=0, sup=1, rand=2).
"""

import itertools
import pickle
import random

import numpy as np
import pytest
import torch

from jepa_mu.utils.seeding import (
    ARM_BY_NAME,
    ROOT,
    Arm,
    Stream,
    apply_process_flags,
    capture_rng,
    generator,
    init_seed,
    restore_rng,
    seed_library_globals,
    seed_sequence,
    to_torch_seed,
    worker_init_fn,
)


@pytest.fixture(autouse=True)
def keep_global_rngs():
    """These tests reseed the process-global RNGs; put them back so no other test sees it."""
    saved = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(saved[0])
    np.random.set_state(saved[1])
    torch.set_rng_state(saved[2])


@pytest.fixture
def keep_process_flags():
    """``apply_process_flags`` flips process-global torch switches; restore them afterwards."""
    b = torch.backends

    def snapshot():
        return (
            b.cudnn.benchmark,
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            b.cuda.matmul.allow_tf32,
            b.cudnn.allow_tf32,
            b.cuda.matmul.fp32_precision,
            b.cudnn.fp32_precision,
        )

    saved = snapshot()
    yield
    bench, det, warn_only, mm_tf32, cudnn_tf32, mm_prec, cudnn_prec = saved
    b.cudnn.benchmark = bench
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    b.cuda.matmul.allow_tf32 = mm_tf32
    b.cudnn.allow_tf32 = cudnn_tf32
    b.cuda.matmul.fp32_precision = mm_prec
    b.cudnn.fp32_precision = cudnn_prec
    assert snapshot() == saved


def _draw5(g: np.random.Generator) -> tuple:
    return (
        [random.random() for _ in range(5)],
        np.random.rand(5).tolist(),
        torch.rand(5).tolist(),
        g.random(5).tolist(),
    )


# --------------------------------------------------------------------------- the key


def test_seed_sequence_key():
    ss = seed_sequence(7, Arm.SUP, 3, Stream.MASK)
    assert ROOT == 20261118
    assert ss.entropy == [20261118, 7, 1, 3, 2]
    hand = np.random.SeedSequence([20261118, 7, 1, 3, 2])
    assert np.array_equal(ss.generate_state(8), hand.generate_state(8))
    # stream 3 appends the probe-seed index after the stream id
    assert seed_sequence(7, Arm.JEPA, 0, Stream.PROBE, 2).entropy == [20261118, 7, 0, 0, 3, 2]


def test_enum_values_and_names():
    assert [int(a) for a in (Arm.JEPA, Arm.SUP, Arm.RAND)] == [0, 1, 2]
    assert [int(s) for s in Stream] == [0, 1, 2, 3, 4]
    assert dict(ARM_BY_NAME) == {"jepa": Arm.JEPA, "sup": Arm.SUP, "rand": Arm.RAND}


def test_seed_sequence_rejects_untyped_arm_or_stream():
    # a bare int in the arm or stream slot is how two arguments get swapped silently
    with pytest.raises(TypeError):
        seed_sequence(7, 1, 3, Stream.MASK)
    with pytest.raises(TypeError):
        seed_sequence(7, Arm.SUP, 3, 2)


def test_streams_distinct():
    for cell in (0, 7, 25, 1009):
        firsts = [
            tuple(seed_sequence(cell, arm, seed, stream).generate_state(4))
            for arm, seed, stream in itertools.product(Arm, range(5), Stream)
        ]
        assert len(firsts) == 75
        assert len(set(firsts)) == 75


def test_generator_is_pcg64_on_the_key():
    g = generator(7, Arm.SUP, 3, Stream.DATA)
    assert isinstance(g.bit_generator, np.random.PCG64)
    hand = np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261118, 7, 1, 3, 1])))
    assert np.array_equal(g.integers(0, 2**31, size=16), hand.integers(0, 2**31, size=16))


def test_to_torch_seed_is_63_bit():
    ss = seed_sequence(7, Arm.JEPA, 0, Stream.INIT)
    raw = int(ss.generate_state(1, np.uint64)[0])
    assert to_torch_seed(ss) == raw >> 1
    assert isinstance(to_torch_seed(ss), int)
    for cell, seed in itertools.product(range(30), range(5)):
        assert 0 <= to_torch_seed(seed_sequence(cell, Arm.SUP, seed, Stream.INIT)) < 2**63


def test_rand_uses_jepa_init():
    for c, k in itertools.product((0, 6, 25, 1009), range(3)):
        assert init_seed(c, Arm.RAND, k) == init_seed(c, Arm.JEPA, k)
        assert init_seed(c, Arm.RAND, k) != init_seed(c, Arm.SUP, k)
    assert init_seed(6, Arm.JEPA, 0) == to_torch_seed(seed_sequence(6, Arm.JEPA, 0, Stream.INIT))
    assert init_seed(6, Arm.JEPA, 0) != init_seed(6, Arm.JEPA, 1)
    assert init_seed(6, Arm.JEPA, 0) != init_seed(7, Arm.JEPA, 0)


# --------------------------------------------------------------------------- library globals


def test_library_globals_reproducible():
    def seeded_draws(cell, arm, seed):
        base = seed_library_globals(cell, arm, seed)
        return base, random.random(), float(np.random.rand()), torch.rand(1).item()

    first = seeded_draws(1009, Arm.JEPA, 0)
    random.random(), np.random.rand(), torch.rand(1)  # disturb every global stream
    assert seeded_draws(1009, Arm.JEPA, 0) == first
    other = seeded_draws(1009, Arm.SUP, 0)
    assert all(a != b for a, b in zip(first, other, strict=True))


def test_library_globals_come_from_stream_4_children():
    children = seed_sequence(3, Arm.SUP, 2, Stream.LIBRARY).spawn(4)
    assert seed_library_globals(3, Arm.SUP, 2) == to_torch_seed(children[3])
    # the torch global seed is child 2's (python and numpy take children 0 and 1)
    assert torch.initial_seed() == to_torch_seed(children[2])


def test_worker_init_fn_seeds_base_plus_worker_id():
    base = seed_library_globals(3, Arm.JEPA, 1)
    fn = pickle.loads(pickle.dumps(worker_init_fn(base)))  # survives a spawn-started worker
    fn(2)
    got = (random.random(), float(np.random.rand()), torch.rand(1).item())
    random.seed(base + 2)
    np.random.seed((base + 2) % 2**32)
    torch.manual_seed(base + 2)
    assert got == (random.random(), float(np.random.rand()), torch.rand(1).item())
    fn(3)
    assert random.random() != got[0]


# --------------------------------------------------------------------------- capture / restore


def test_capture_restore_roundtrip():
    seed_library_globals(6, Arm.JEPA, 0)
    g = generator(6, Arm.JEPA, 0, Stream.DATA)
    _draw5(g)  # advance everything off its seed point
    state = capture_rng(data=g)
    assert set(state) == {"torch_cpu", "torch_cuda", "numpy_legacy", "python", "gens"}
    if not torch.cuda.is_initialized():
        assert state["torch_cuda"] is None
    first = _draw5(g)
    restore_rng(state, data=g)
    assert _draw5(g) == first
    # a resumed process builds a fresh generator, then loads the saved state into it
    fresh = generator(99, Arm.SUP, 4, Stream.MASK)
    restore_rng(state, data=fresh)
    assert _draw5(fresh) == first


def test_restore_rng_requires_the_captured_generators():
    g = generator(6, Arm.JEPA, 0, Stream.DATA)
    m = generator(6, Arm.JEPA, 0, Stream.MASK)
    state = capture_rng(data=g, mask=m)
    with pytest.raises(ValueError, match="mask"):
        restore_rng(state, data=g)  # a generator left un-restored would silently diverge
    with pytest.raises(ValueError, match="probe"):
        restore_rng(state, data=g, mask=m, probe=m)


# --------------------------------------------------------------------------- process flags


def test_process_flags(monkeypatch, keep_process_flags):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    apply_process_flags()
    assert torch.backends.cudnn.benchmark is False
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize("value", [None, ":16:8", ""])
def test_process_flags_refuse_without_cublas_config(monkeypatch, keep_process_flags, value):
    if value is None:
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    else:
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", value)
    before = torch.are_deterministic_algorithms_enabled()
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG"):
        apply_process_flags()
    assert torch.are_deterministic_algorithms_enabled() == before  # refused before any change
