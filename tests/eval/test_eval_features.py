"""Pooled-feature tests (prereg §10.1; digest 04 §1.1): the pre-registered layer is the terminal
feature map mean-pooled over tokens, extracted in fp32 with autocast off, and the encoder hash.

All CPU: B1/B2/B3 built on the forda tokenizer geometry (ts, T = 31 tokens of width 16).
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from jepa_mu.data.tokenizers import TOKENIZER_SPECS
from jepa_mu.eval import protocol
from jepa_mu.eval.features import encode_pooled, encode_tokens, encoder_sha256
from jepa_mu.models.encoders import build_encoder
from jepa_mu.models.recipes import load_recipe

# encode_pooled refuses to run with TF32 on; the fixture (tests/conftest.py) turns it off.
pytestmark = pytest.mark.usefixtures("tf32_off")

BACKBONES = Path(__file__).resolve().parents[2] / "configs" / "backbones"
CPU = torch.device("cpu")
D_FAM = {"b1": 192, "b2": 128, "b3": 256}


def _encoder(name: str, seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return build_encoder(load_recipe(name, root=BACKBONES), TOKENIZER_SPECS["forda"])


def _values(n: int, seed: int = 1) -> torch.Tensor:
    return torch.randn(n, 31, 16, generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("name", ["b1", "b2", "b3"])
def test_encode_pooled_mean(name):
    enc = _encoder(name)
    values = _values(16)
    z = encode_pooled(enc, values, device=CPU)
    assert isinstance(z, np.ndarray) and z.dtype == np.float32 and z.flags.c_contiguous
    assert z.shape == (16, D_FAM[name])
    enc.eval()
    with torch.no_grad():
        ref = enc(values).mean(dim=1)
    np.testing.assert_array_equal(z, ref.numpy())
    # Batching only splits rows: the same features, in row order.
    np.testing.assert_allclose(
        encode_pooled(enc, values, device=CPU, batch_size=5), z, rtol=1e-6, atol=1e-6
    )


def test_encode_pooled_visible_idx_b1():
    enc = _encoder("b1")
    values = _values(6)
    gens = [torch.Generator().manual_seed(i) for i in range(6)]
    idx = torch.stack([torch.randperm(31, generator=g)[:10] for g in gens])
    z = encode_pooled(enc, values, device=CPU, visible_idx=idx, batch_size=4)
    enc.eval()
    with torch.no_grad():
        ref = enc(values, idx).mean(dim=1)  # B1 keeps the 10 visible tokens only
    np.testing.assert_allclose(z, ref.numpy(), rtol=1e-6, atol=1e-6)
    assert z.shape == (6, 192)


@pytest.mark.parametrize("name", ["b1", "b2", "b3"])
def test_encode_pooled_ignores_outer_autocast(name):
    enc = _encoder(name)
    values = _values(16)
    outside = encode_pooled(enc, values, device=CPU)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = encode_pooled(enc, values, device=CPU)
        # The guard matters: under this autocast a plain forward runs its matmuls in bf16.
        with torch.no_grad():
            leaked = enc(values).mean(dim=1).float().numpy()
    assert inside.dtype == np.float32
    np.testing.assert_array_equal(inside, outside)
    assert not np.array_equal(leaked, outside)


def test_encode_pooled_restores_mode():
    enc = _encoder("b3")
    enc.train()
    encode_pooled(enc, _values(4), device=CPU)
    assert all(m.training for m in enc.modules())
    enc.eval()
    encode_pooled(enc, _values(4), device=CPU)
    assert not any(m.training for m in enc.modules())


def test_encoder_sha256_stable():
    a, b = _encoder("b2", seed=0), _encoder("b2", seed=0)
    h = encoder_sha256(a)
    assert len(h) == 64 and int(h, 16) >= 0
    assert encoder_sha256(a) == h == encoder_sha256(b)  # same init -> same hash
    assert encoder_sha256(_encoder("b2", seed=1)) != h
    encode_pooled(a, _values(4), device=CPU)  # extraction never changes weights
    assert encoder_sha256(a) == h
    with torch.no_grad():
        next(b.parameters()).view(-1)[0] += 1e-6
    assert encoder_sha256(b) != h


def test_encoder_sha256_format():
    """The pinned byte format: sorted keys; per key ``key\\0``, ``repr(shape)\\0``, fp32 bytes."""
    m = nn.Linear(2, 1)
    with torch.no_grad():
        m.weight.copy_(torch.tensor([[1.5, -2.0]]))
        m.bias.copy_(torch.tensor([0.25]))
    h = hashlib.sha256()
    for key, arr in (("bias", [0.25]), ("weight", [[1.5, -2.0]])):
        a = np.asarray(arr, dtype=np.float32)
        h.update(key.encode() + b"\0" + repr(a.shape).encode() + b"\0" + a.tobytes())
    assert encoder_sha256(m) == h.hexdigest()


def test_protocol_constants_frozen():
    """Prereg §10.2 (probe) and §10.5 (realized count) values, quoted verbatim."""
    assert protocol.LAYER == "enc_final_meanpool"
    assert protocol.PROBE_LRS == (3e-4, 1e-3, 3e-3)
    assert (protocol.PROBE_EPOCHS, protocol.PROBE_BATCH) == (100, 1024)
    assert protocol.PROBE_SEEDS == (0, 1, 2)
    assert protocol.BN_MOMENTUM == 0.1
    assert (protocol.KAPPA, protocol.T_EPOCH) == (1.0, 5)
    assert (protocol.KAPPA_SEC, protocol.T_EPOCH_SEC) == (2.0, 2)


@pytest.mark.parametrize("flag", ["matmul", "cudnn"])
def test_encode_pooled_requires_tf32_off(flag):
    enc = build_encoder(load_recipe("b1", root=BACKBONES), TOKENIZER_SPECS["forda"])
    x = _values(2)
    if flag == "matmul":
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        torch.backends.cudnn.allow_tf32 = True
    with pytest.raises(RuntimeError, match="encode_pooled: TF32 must be off"):
        encode_pooled(enc, x, device=CPU)


@pytest.mark.parametrize("name", ["b1", "b2", "b3"])
def test_encode_tokens_pooled_bitwise(name):
    """A T15 / G-A5: one forward gives pooled and tokens, and the pooled half is bitwise
    ``encode_pooled``'s output at the same batch size (at 512 and at 5). Across batch sizes only
    ``allclose`` is claimed: a different chunking may change the last bit."""
    enc = _encoder(name)
    values = _values(16)
    pooled, tokens = encode_tokens(enc, values, device=CPU)
    assert pooled.dtype == np.float32 and pooled.flags.c_contiguous
    assert tokens.dtype == np.float32 and tokens.flags.c_contiguous
    assert pooled.shape == (16, D_FAM[name])
    assert tokens.shape[0] == 16 and tokens.shape[2] == D_FAM[name] and tokens.shape[1] >= 1
    assert pooled.tobytes() == encode_pooled(enc, values, device=CPU).tobytes()
    p5, t5 = encode_tokens(enc, values, device=CPU, batch_size=5)
    assert p5.tobytes() == encode_pooled(enc, values, device=CPU, batch_size=5).tobytes()
    np.testing.assert_allclose(t5, tokens, rtol=1e-5, atol=1e-5)


def test_encode_tokens_restores_modes_and_guards():
    enc = _encoder("b1")
    enc.train()
    encode_tokens(enc, _values(4), device=CPU)
    assert all(m.training for m in enc.modules())
    with pytest.raises(ValueError, match="encode_tokens: no rows"):
        encode_tokens(enc, _values(0), device=CPU)
    with pytest.raises(ValueError, match="batch_size"):
        encode_tokens(enc, _values(2), device=CPU, batch_size=0)
    torch.backends.cuda.matmul.allow_tf32 = True
    with pytest.raises(RuntimeError, match="encode_tokens: TF32 must be off"):
        encode_tokens(enc, _values(2), device=CPU)


def test_on_batch_once_per_chunk_changes_no_bit():
    """Task 27 (R-T27a): ``on_batch`` runs after every chunk (the stage's heartbeat inside a long
    extraction) and changes no output bit, for both extraction entry points."""
    enc = _encoder("b1")
    values = _values(12)
    calls = []
    pooled = encode_pooled(enc, values, device=CPU, batch_size=5, on_batch=lambda: calls.append(1))
    assert len(calls) == 3  # chunks of 5, 5, 2
    assert pooled.tobytes() == encode_pooled(enc, values, device=CPU, batch_size=5).tobytes()
    calls.clear()
    p, t = encode_tokens(enc, values, device=CPU, batch_size=5, on_batch=lambda: calls.append(1))
    assert len(calls) == 3
    p0, t0 = encode_tokens(enc, values, device=CPU, batch_size=5)
    assert p.tobytes() == p0.tobytes() and t.tobytes() == t0.tobytes()
