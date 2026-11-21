"""Negative control for sdpa_bitwise.py: inject tiny per-pass noise and check it reports DIFF.

Noise source: the global torch RNG, which advances every call, so each pass differs by ~1e-7.
(1) the model-level loss -> loss and every gradient must differ; (2) SDPA output -> the
isolated SDPA test must differ. A harness that cannot see these would make "bitwise_ok" vacuous.
"""

import os
import sys

sys.dont_write_bytecode = True
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import jepa_mu.train.jepa as jepa  # noqa: E402
import sdpa_bitwise as sb  # noqa: E402

shapes, _ = sb.enumerate_shapes(("jepa",))
shape = next(s for s in shapes if s["id"] == "forda__b1__jepa")
dev = torch.device("cpu")

orig_loss = jepa.jepa_per_sample_loss
jepa.jepa_per_sample_loss = lambda *a, **k: orig_loss(*a, **k) * (1 + 1e-6 * torch.rand(()))
r1 = sb.run_shape(shape, dev, 3, 8)
jepa.jepa_per_sample_loss = orig_loss
print("control 1 (noisy loss):    bitwise_ok =", r1["bitwise_ok"], "distinct =", r1["distinct_hashes"],
      "| repeat 1 differing tensors =", r1["differences"][0]["n_tensors_differ"] if r1["differences"] else 0,
      "| e.g.", r1["differences"][0]["first"][:2] if r1["differences"] else None)

orig_sdpa = F.scaled_dot_product_attention
F.scaled_dot_product_attention = lambda q, k, v, *a, **kw: orig_sdpa(q, k, v, *a, **kw) * (1 + 1e-6 * torch.rand(()))
iso = sb.isolated_sdpa({"group": "encoder", "q_shape": [8, 3, 15, 64], "dtype": "torch.float32"},
                       dev, lambda: torch.autocast("cpu", enabled=False), 3)
F.scaled_dot_product_attention = orig_sdpa
print("control 2 (noisy SDPA):    isolated bitwise_ok =", iso["bitwise_ok"], "distinct =", iso["distinct_hashes"])

r3 = sb.run_shape(shape, dev, 3, 8)
print("control 3 (no noise):      bitwise_ok =", r3["bitwise_ok"], "iso =", r3["isolated_sdpa_ok"])
ok = (not r1["bitwise_ok"]) and r1["distinct_hashes"] == 3 and (not iso["bitwise_ok"]) and r3["bitwise_ok"]
print("NEGATIVE CONTROL", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
