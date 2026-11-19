"""Rotating checkpoints, identity refusal, weights files, GPU-seconds meter (02 §8.2-§8.4; digest 02
§1.8, D09, D25; plan rulings R8, R17). CPU only: the CUDA branch of the meter is exercised through
a fake ``torch.cuda.Event``, never a real one.
"""

import dataclasses
import os
import random
import struct
import time

import numpy as np
import pytest
import torch
from torch import nn

from jepa_mu.train.checkpoint import (
    PAYLOAD_KEYS,
    SCHEMA_VERSION,
    CheckpointCorrupt,
    GpuSecondsMeter,
    Identity,
    IdentityMismatch,
    atomic_torch_save,
    load_checkpoint,
    save_checkpoint,
    state_to_cpu,
    write_weights,
)
from jepa_mu.train.stopping import PlateauStopper
from jepa_mu.utils.hashing import sha256_file
from jepa_mu.utils.seeding import Arm, Stream, capture_rng, generator, restore_rng

IDENT = Identity(
    config_hash="c" * 64,
    manifest_sha256="m" * 64,
    seed_key=(20261118, 1009, int(Arm.JEPA), 0),
    micro_batch=128,
    val_masks_sha256="v" * 64,
    code_commit="abc1234",
)


def _payload(step: int = 4, seed: int = 0) -> dict:
    """A small but complete payload: real modules, a stepped AdamW, both stateful generators."""
    torch.manual_seed(seed)
    enc, pred = nn.Linear(4, 3), nn.Linear(3, 3)
    ema = nn.Linear(4, 3)
    ema.load_state_dict(enc.state_dict())
    opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=1e-3)
    pred(enc(torch.randn(2, 4))).sum().backward()
    opt.step()
    data_gen = generator(1009, Arm.JEPA, 0, Stream.DATA)
    mask_gen = generator(1009, Arm.JEPA, 0, Stream.MASK)
    data_gen.permutation(16)  # advance both streams so the state is not the seeded one
    mask_gen.random(3)
    stopper = PlateauStopper(mode="min", patience=8, warmup_epochs=1)
    stopper.update(1, 0.5)
    weights = {"encoder": enc.state_dict(), "predictor": pred.state_dict(), "ema": ema.state_dict()}
    return {
        "identity": dataclasses.asdict(IDENT),
        "weights": weights,
        "best_weights": {k: state_to_cpu(v) for k, v in weights.items()},
        "optimizer": opt.state_dict(),
        "counters": {"step": step, "epoch": 1},
        "lr_at_step": 1e-3,
        "rng": capture_rng(data=data_gen, mask=mask_gen),
        "stopper": stopper.state_dict(),
        "gpu_s": 12.5,
        "snapshot_cursor": step,
        "flags": {"pred_init_gain_applied": False, "step0_mu_sha256": "s" * 64},
        "sv_c0": [3.0, 2.0, 1.0],
        "primary": {"best_epoch": 1, "plateau_fired": False, "stop_epoch": None},
    }


def _assert_tensors_equal(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_payload_keys_match_the_brief():
    assert PAYLOAD_KEYS == {
        "identity", "weights", "best_weights", "optimizer", "counters", "lr_at_step", "rng",
        "stopper", "gpu_s", "snapshot_cursor", "flags", "sv_c0", "primary",
    }  # fmt: skip
    assert SCHEMA_VERSION == 1
    assert IDENT.schema_version == SCHEMA_VERSION


def test_save_load_roundtrip(tmp_path):
    p = _payload()
    save_checkpoint(tmp_path, p)
    got = load_checkpoint(tmp_path, IDENT)
    assert got is not None
    assert set(got) == PAYLOAD_KEYS
    for name in p["weights"]:
        _assert_tensors_equal(got["weights"][name], p["weights"][name])
        _assert_tensors_equal(got["best_weights"][name], p["best_weights"][name])
    for pid, st in p["optimizer"]["state"].items():
        _assert_tensors_equal(got["optimizer"]["state"][pid], st)
    assert got["optimizer"]["param_groups"] == p["optimizer"]["param_groups"]
    for key in ("counters", "lr_at_step", "stopper", "gpu_s", "snapshot_cursor", "flags"):
        assert got[key] == p[key], key
    assert got["sv_c0"] == p["sv_c0"] and got["primary"] == p["primary"]
    assert got["identity"] == dataclasses.asdict(IDENT)

    # RNG: restoring the loaded state reproduces exactly the draws the saved state would give.
    def draws(state):
        data, mask = np.random.default_rng(), np.random.default_rng()
        restore_rng(state, data=data, mask=mask)
        return (
            data.permutation(32),
            mask.random(5),
            torch.rand(4),
            np.random.rand(3),
            random.random(),
        )

    want, have = draws(p["rng"]), draws(got["rng"])
    np.testing.assert_array_equal(want[0], have[0])
    np.testing.assert_array_equal(want[1], have[1])
    assert torch.equal(want[2], have[2])
    np.testing.assert_array_equal(want[3], have[3])
    assert want[4] == have[4]


def test_rotation(tmp_path):
    save_checkpoint(tmp_path, _payload(step=4))
    save_checkpoint(tmp_path, _payload(step=8))
    ckpt = tmp_path / "ckpt"
    assert sorted(p.name for p in ckpt.iterdir()) == ["last.pt", "prev.pt"]
    last = torch.load(ckpt / "last.pt", map_location="cpu", weights_only=False)
    prev = torch.load(ckpt / "prev.pt", map_location="cpu", weights_only=False)
    assert last["counters"]["step"] == 8
    assert prev["counters"]["step"] == 4
    assert load_checkpoint(tmp_path, IDENT)["counters"]["step"] == 8


def test_crash_between_rotation_steps(tmp_path, monkeypatch):
    save_checkpoint(tmp_path, _payload(step=4))
    real_replace = os.replace
    calls = []

    def flaky_replace(src, dst):
        calls.append((os.fspath(src), os.fspath(dst)))
        if len(calls) == 2:
            raise OSError("simulated crash between the two renames")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated crash"):
        save_checkpoint(tmp_path, _payload(step=8))
    monkeypatch.setattr(os, "replace", real_replace)

    ckpt = tmp_path / "ckpt"
    assert calls[0] == (str(ckpt / "last.pt"), str(ckpt / "prev.pt"))
    assert calls[1] == (str(ckpt / ".tmp.pt"), str(ckpt / "last.pt"))
    assert not (ckpt / "last.pt").exists()
    with pytest.warns(RuntimeWarning, match="prev.pt.*last.pt missing"):
        got = load_checkpoint(tmp_path, IDENT)
    assert got["counters"]["step"] == 4  # prev = the previous last; the complete tmp is ignored
    assert (ckpt / ".tmp.pt").exists()


def test_corrupt_last_falls_back(tmp_path):
    save_checkpoint(tmp_path, _payload(step=4))
    save_checkpoint(tmp_path, _payload(step=8))
    last = tmp_path / "ckpt" / "last.pt"
    data = last.read_bytes()
    last.write_bytes(data[: len(data) // 2])
    with pytest.warns(RuntimeWarning, match="prev.pt .last.pt: "):
        got = load_checkpoint(tmp_path, IDENT)  # the fallback is never silent
    assert got["counters"]["step"] == 4
    assert last.stat().st_size == len(data) // 2  # never deletes or repairs


def test_bitflip_in_last_detected(tmp_path):
    save_checkpoint(tmp_path, _payload(step=4))
    p = _payload(step=8)
    p["best_weights"]["encoder"]["weight"] = torch.full((3, 4), 7.25)  # a findable byte pattern
    save_checkpoint(tmp_path, p)
    last = tmp_path / "ckpt" / "last.pt"
    data = bytearray(last.read_bytes())
    at = data.find(struct.pack("<f", 7.25) * 12)
    assert at >= 0 and data.find(struct.pack("<f", 7.25) * 12, at + 1) < 0
    data[at + 5] ^= 0x01
    last.write_bytes(bytes(data))
    # torch.load alone accepts the damaged file and returns a different weight, silently:
    raw = torch.load(last, map_location="cpu", weights_only=False)
    assert not torch.equal(raw["best_weights"]["encoder"]["weight"], torch.full((3, 4), 7.25))
    with pytest.warns(RuntimeWarning, match="CRC"):
        got = load_checkpoint(tmp_path, IDENT)
    assert got["counters"]["step"] == 4


def test_both_corrupt(tmp_path):
    save_checkpoint(tmp_path, _payload(step=4))
    save_checkpoint(tmp_path, _payload(step=8))
    ckpt = tmp_path / "ckpt"
    (ckpt / "last.pt").write_bytes(b"")
    data = (ckpt / "prev.pt").read_bytes()
    (ckpt / "prev.pt").write_bytes(data[:100])
    with pytest.raises(CheckpointCorrupt, match="last.pt.*prev.pt"):
        load_checkpoint(tmp_path, IDENT)
    assert {p.name for p in ckpt.iterdir()} == {"last.pt", "prev.pt"}


def test_tmp_never_loaded(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    atomic_torch_save(_payload(), ckpt / ".tmp.pt")  # a complete, valid file, but only a tmp
    assert load_checkpoint(tmp_path, IDENT) is None
    assert (ckpt / ".tmp.pt").exists()
    assert load_checkpoint(tmp_path / "no-such-run", IDENT) is None


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("config_hash", "d" * 64),
        ("manifest_sha256", "n" * 64),
        ("seed_key", (20261118, 1009, int(Arm.JEPA), 1)),
        ("micro_batch", 64),
        ("val_masks_sha256", None),
    ],
)
def test_identity_refusal(tmp_path, field, value):
    save_checkpoint(tmp_path, _payload())
    with pytest.raises(IdentityMismatch, match=field):
        load_checkpoint(tmp_path, dataclasses.replace(IDENT, **{field: value}))


def test_identity_code_commit_may_differ(tmp_path):
    save_checkpoint(tmp_path, _payload())
    got = load_checkpoint(tmp_path, dataclasses.replace(IDENT, code_commit="fffffff"))
    assert got["identity"]["code_commit"] == "abc1234"  # the caller logs the difference


def test_identity_schema_version_refused(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    p = _payload()
    p["identity"] = {**p["identity"], "schema_version": SCHEMA_VERSION + 1}
    atomic_torch_save(p, ckpt / "last.pt")
    with pytest.raises(IdentityMismatch, match="schema_version"):
        load_checkpoint(tmp_path, IDENT)


def test_identity_mismatch_does_not_fall_back(tmp_path):
    save_checkpoint(tmp_path, _payload(step=4))
    p = _payload(step=8)
    p["identity"] = dataclasses.asdict(dataclasses.replace(IDENT, config_hash="d" * 64))
    save_checkpoint(tmp_path, p)
    with pytest.raises(IdentityMismatch):
        load_checkpoint(tmp_path, IDENT)  # prev matches, but a foreign last is a refusal


def test_scaler_key_rejected(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    p = {**_payload(), "scaler": {"scale": 65536.0}}
    with pytest.raises(ValueError, match="scaler"):
        save_checkpoint(tmp_path, p)  # the writer refuses it ...
    assert not (ckpt / "last.pt").exists()
    atomic_torch_save(p, ckpt / "last.pt")
    with pytest.raises(CheckpointCorrupt, match="scaler"):
        load_checkpoint(tmp_path, IDENT)  # ... and the loader refuses a file that has one (K14)


def test_save_rejects_incomplete_payload(tmp_path):
    p = _payload()
    del p["sv_c0"]
    with pytest.raises(ValueError, match="sv_c0"):
        save_checkpoint(tmp_path, p)
    p = _payload()
    p["flags"] = {"pred_init_gain_applied": True}
    with pytest.raises(ValueError, match="step0_mu_sha256"):
        save_checkpoint(tmp_path, p)


def test_write_weights_sha(tmp_path):
    enc = nn.Linear(4, 3)
    weights = {"encoder": enc.state_dict(), "ema": state_to_cpu(enc.state_dict())}
    path = tmp_path / "ckpt" / "best.pt"
    path.parent.mkdir()
    sha = write_weights(path, weights)
    assert sha == sha256_file(path)
    assert [p.name for p in path.parent.iterdir()] == ["best.pt"]  # no tmp left behind
    got = torch.load(path, map_location="cpu", weights_only=True)
    assert set(got) == {"encoder", "ema"}
    _assert_tensors_equal(got["encoder"], enc.state_dict())


def test_state_to_cpu_detached_clone():
    enc = nn.Linear(4, 3)
    copy = state_to_cpu(enc.state_dict())
    assert list(copy) == list(enc.state_dict())
    with torch.no_grad():
        enc.weight.add_(1.0)
    assert not torch.equal(copy["weight"], enc.weight)  # a copy, not a view of the live weights
    assert all(t.device.type == "cpu" and not t.requires_grad for t in copy.values())


def test_meter_cpu():
    meter = GpuSecondsMeter(torch.device("cpu"))
    for _ in range(2):
        meter.start()
        time.sleep(0.01)
        meter.stop()
    assert meter.epoch_total() >= 0.02
    assert meter.epoch_total() == 0.0  # sums only the pairs since the last call


def test_meter_rejects_unbalanced_brackets():
    meter = GpuSecondsMeter(torch.device("cpu"))
    with pytest.raises(RuntimeError):
        meter.stop()
    meter.start()
    with pytest.raises(RuntimeError):
        meter.start()
    with pytest.raises(RuntimeError):
        meter.epoch_total()  # an open bracket would be silently dropped


class _FakeEvent:
    """Stands in for ``torch.cuda.Event`` (no CUDA runs in this phase): times are given in ms."""

    clock_ms = 0.0
    synced = 0

    def __init__(self, enable_timing=False):
        assert enable_timing
        self.t = None

    def record(self):
        self.t = _FakeEvent.clock_ms

    def synchronize(self):
        _FakeEvent.synced += 1

    def elapsed_time(self, end):
        return end.t - self.t


def test_meter_cuda_branch_bookkeeping(monkeypatch):
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(_FakeEvent, "synced", 0)
    meter = GpuSecondsMeter(torch.device("cuda"))
    for ms in (250.0, 750.0, 1000.0):
        meter.start()
        _FakeEvent.clock_ms += ms
        meter.stop()
        _FakeEvent.clock_ms += 5000.0  # time outside the bracket is not counted
    assert _FakeEvent.synced == 0  # stop() never blocks the host
    assert meter.epoch_total() == pytest.approx(2.0)  # ms -> s
    assert _FakeEvent.synced == 1  # one synchronize per epoch
    assert meter.epoch_total() == 0.0
