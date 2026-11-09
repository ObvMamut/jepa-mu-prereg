"""GPU smoke benchmark for the feasibility rubric (research/constraints.md).

Measures on this exact machine:
  1. Sustained bf16 matmul throughput (tensor-core ceiling).
  2. Training-step throughput and peak VRAM for a ViT-Tiny-class model at
     CIFAR-like resolution with AMP — the realistic workload shape for this project.

Run: .venv/bin/python tools/bench_gpu.py
"""

import time

import torch
import torch.nn as nn

assert torch.cuda.is_available()
dev = torch.device("cuda")
props = torch.cuda.get_device_properties(0)
print(f"device: {props.name}, {props.total_memory / 2**30:.2f} GiB VRAM")


def bench_matmul(dtype: torch.dtype, n: int = 4096, seconds: float = 10.0) -> float:
    a = torch.randn(n, n, device=dev, dtype=dtype)
    b = torch.randn(n, n, device=dev, dtype=dtype)
    for _ in range(3):  # warmup
        a @ b
    torch.cuda.synchronize()
    t0, flops, it = time.perf_counter(), 2 * n**3, 0
    while time.perf_counter() - t0 < seconds:
        a @ b
        it += 1
    torch.cuda.synchronize()
    return it * flops / (time.perf_counter() - t0) / 1e12


class TinyViT(nn.Module):
    """ViT-Tiny-class: 32x32 input, patch 4 -> 64 tokens, dim 192, depth 12, heads 3."""

    def __init__(self, dim: int = 192, depth: int = 12, heads: int = 3, n_cls: int = 10):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=4, stride=4)
        self.pos = nn.Parameter(torch.zeros(1, 64, dim))
        layer = nn.TransformerEncoderLayer(
            dim, heads, dim * 4, dropout=0.0, batch_first=True, norm_first=True
        )
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.head = nn.Linear(dim, n_cls)

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.blocks(x).mean(1))


def bench_vit(batch: int, steps: int = 40) -> tuple[float, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = TinyViT().to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch, 3, 32, 32, device=dev)
    y = torch.randint(0, 10, (batch,), device=dev)
    lossf = nn.CrossEntropyLoss()

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = lossf(model(x), y)
        loss.backward()
        opt.step()

    for _ in range(5):  # warmup
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"  params: {n_params / 1e6:.1f}M")
    return steps * batch / dt, peak


print("\n-- sustained matmul (10s each) --")
print(f"bf16 4096^3: {bench_matmul(torch.bfloat16):.2f} TFLOPS")
print(f"fp32 4096^3: {bench_matmul(torch.float32):.2f} TFLOPS")

print("\n-- ViT-Tiny training step, 32x32, AMP bf16 --")
for batch in (128, 256, 512):
    try:
        ips, peak = bench_vit(batch)
        print(f"batch {batch}: {ips:,.0f} img/s, peak VRAM {peak:.2f} GiB")
        print(
            f"  -> CIFAR-sized epoch (50k): {50_000 / ips:.1f}s; 1000 epochs: {50_000 / ips * 1000 / 3600:.1f}h"
        )
    except torch.cuda.OutOfMemoryError:
        print(f"batch {batch}: OOM")

print("\nNote: short bench = no thermal throttling captured; discount sustained rates ~20-30%.")
