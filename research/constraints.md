# Hard Constraints & Feasibility Rubric

Every research question, experiment design, and architecture decision in this project is
scored against this document. A candidate that fails any MUST criterion is dead on arrival,
no matter how interesting.

## Hardware (fixed — nothing will be bought or rented)

| Resource | Value | Planning assumption |
|---|---|---|
| GPU | NVIDIA RTX 3050 Laptop (GA107, Ampere) | bf16/fp16 tensor cores available |
| VRAM | 4 GB | **≤ 3.5 GB usable** after CUDA context overhead |
| Peak compute | ~5–7 TFLOPs FP32, ~20+ TFLOPS fp16 tensor (spec) | **Plan at 60–70% of peak** — laptop thermal throttling on multi-hour runs |
| System RAM | 31 GB | small datasets can live fully in RAM |
| CPU | 20 cores | dataloading, augmentation, CPU-side environment simulation are cheap |
| Disk free | ~95 GB | **datasets ≤ 30 GB** preferred; everything (data + checkpoints + logs) ≤ 60 GB |
| Uptime | laptop can run 24/7 for weeks | but assume crashes: all training must checkpoint/resume |

## Compute budget (MUST)

- **Total paper budget: ≤ 300 GPU-hours** — covers headline results + full ablation matrix + ≥ 3 seeds per reported number. Leave ≥ 20% margin for failed runs and debugging.
- **Single longest run: ≤ ~96 hours** (4 days). Prefer many short runs over one long one.
- Models: realistically **≤ ~30M parameters** trained from scratch; note that JEPA-style training holds ~2× encoder params in memory (online + EMA target), but the EMA copy needs no gradients or optimizer state.
- Mixed precision (AMP/bf16) and gradient checkpointing are assumed available tools, not novelties.

## What this hardware rules OUT (do not propose)

- ImageNet-1k-scale pretraining at full resolution; Kinetics/video pretraining at any serious scale.
- Any reproduction of I-JEPA/V-JEPA at published scale (ViT-B and up) — comparisons to them must be at *our* scale or via their published numbers, clearly framed.
- LLM-scale anything; diffusion models beyond toy resolution.

## What this hardware supports WELL (the feasible zone)

- CIFAR-10/100, STL-10 (its 100k unlabeled split is purpose-built for SSL), Tiny-ImageNet, downsampled ImageNet-32/64, small audio (SpeechCommands), time series (UCR/UEA), small/medium graphs.
- Latent world models on cheap environments: MiniGrid/gridworlds, simple 2D physics, classic control, Atari-scale frames, maze navigation — environment steps are CPU-side and nearly free with 20 cores.
- ViT-Tiny/Small at low resolution, small CNNs, transformers ≤ ~30M params.
- **Science over scale**: careful multi-seed empirical analysis, ablations, training-dynamics studies, metrics/diagnostics work — the classic small-compute route to a credible paper.

## Scientific rigor (MUST — arXiv has no gatekeeper, credibility is ours to earn)

- ≥ 3 seeds for every headline number; report mean ± std; no cherry-picking seeds.
- Baselines actually run at our scale, not just quoted from papers trained at 1000× our compute.
- Falsifiable hypotheses stated *before* experiments; negative results reported, not buried.
- Every citation verified against the arXiv API (or fetched DOI/URL) — no citations from memory.

## Tooling boundaries

- No paid or metered APIs, no new credentials, no cloud compute. Free endpoints only
  (arXiv Atom API, keyless Semantic Scholar, public datasets).
- Environment: `uv`-managed venv, PyTorch with CUDA. Experiment tracking stays local
  (CSV/JSON logs + TensorBoard); no hosted tracking services.
- Git commits under the user's identity only.
