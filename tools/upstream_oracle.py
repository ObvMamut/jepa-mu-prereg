"""Upstream oracle for the mu estimator (docs/architecture/07-mu-estimator.md, section 6).

What this is
------------
A *tool*, not part of the frozen mu core. It runs the released Drive-vs-Decay code
(jose-melo/drive-vs-decay @ 3176215b2d16, arXiv:2610.02344) on small synthetic fixtures and
writes the upstream outputs to ``tests/golden/upstream_oracle.json``. Task 11's
``test_upstream_oracle`` then checks that our numpy estimator reproduces exactly the upstream
quantities that 07 section 6 says must coincide on these fixtures, and nothing else.

It also runs upstream's ``MaskCollator`` on the anchor configurations and on the seven 07 D13
smoke-grid settings at batch 256, recording the realized mask statistics, their Monte-Carlo
error for a 1,024-draw estimate, and the exact block-size map (07 section 6.3, Appendix B).

Provenance and licensing (07 D14)
---------------------------------
* ``image/src/mu_utils.py::compute_mu_at_init`` and ``image/src/masks/multiblock.py::MaskCollator``
  are loaded **by explicit file path** from an unmodified extract of the pinned commit
  (``third_party/drive-vs-decay/``, gitignored). Both files are CC BY-NC 4.0; nothing from them
  is copied into this repository, they are only executed in place.
* No upstream script is run and nothing is installed from upstream. The ``src.*`` package
  imports in other upstream files are never triggered (the two files above import only
  stdlib + torch).
* This tool imports torch. The mu core never does (01 section 6.6).

Exactness of the fixtures (why a 1e-6 tolerance is honest)
----------------------------------------------------------
Upstream computes covariances and the predictor product in float32. The fixtures are built so
that every float32 operation upstream performs is exact: tokens are +-1 (n = 512 = 2**9),
predictor weights are small dyadic rationals, and every intermediate numerator stays below
2**24. Upstream's float32 path and our float64 path therefore see bit-identical matrices,
and only the float64 eigensolvers differ (~1e-15 relative). Each fixture asserts the
exactness it relies on and fails loudly otherwise.

Usage
-----
    uv run --frozen python -I tools/upstream_oracle.py \
        --upstream third_party/drive-vs-decay --out tests/golden/upstream_oracle.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

UPSTREAM_COMMIT = "3176215b2d16"
MU_UTILS = "image/src/mu_utils.py"
MULTIBLOCK = "image/src/masks/multiblock.py"

FIXTURE_SEED = 0  # numpy seed for the fixture's latent Gaussian (the +-1 tokens are stored)
N_SAMPLES = 512  # power of two: Sigma = X^T X / n is exact in float32
N_DIM = 16  # single token of width 16: pooling over positions == flattening (07 section 6)
P_CTX = 0.5  # Bernoulli keep probability; upstream target_ratio = 1 - p
PRED_DIM_F1 = 8  # rank-deficient predictor: 8 of 16 singular values are exactly zero
DYADIC_DEN = 16  # F1 weights are k / 16 with k in [-8, 8]; puts mu = 1 mid-spectrum

MASK_DRAW_SAMPLES = 10_240
MASK_CONFIGS = [
    # name, enc_mask_scale, batch size
    ("paper_runs_b128", (0.8, 0.9), 128),  # run.sh cifar_cell: --enc_mask_scale 0.8 0.9
    ("paper_runs_b256", (0.8, 0.9), 256),  # our training batch (02 section 1.2)
    ("yaml_b128", (0.85, 1.0), 128),  # cifar100_vits4_ep100.yaml as shipped
]
# The 07 D13 smoke grid at our batch (256): upstream context_ratio c -> enc_mask_scale
# (c - 0.05, c + 0.05), written as literals so no float subtraction enters; c = 0.85 is
# the anchor (0.8, 0.9). Same seeds as MASK_CONFIGS, so smoke_c085 must equal paper_runs_b256.
SMOKE_BATCH = 256
SMOKE_CONFIGS = [
    ("smoke_c020", (0.15, 0.25)),
    ("smoke_c030", (0.25, 0.35)),
    ("smoke_c040", (0.35, 0.45)),
    ("smoke_c050", (0.45, 0.55)),
    ("smoke_c060", (0.55, 0.65)),
    ("smoke_c070", (0.65, 0.75)),
    ("smoke_c085", (0.8, 0.9)),
]
MU_MASK_DRAWS = 1024  # the global "1,024 mask draws" pin (07 D3, D13)


# --------------------------------------------------------------------------- loading


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- fixtures


def fixture_tokens() -> np.ndarray:
    """(512, 16) int64 tokens in {-1, +1}; Sigma = X^T X / 512 has an exactly unit diagonal."""
    rng = np.random.default_rng(FIXTURE_SEED)
    mix = rng.standard_normal((N_DIM, N_DIM)) * 0.6 + np.eye(N_DIM)
    latent = rng.standard_normal((N_SAMPLES, N_DIM)) @ mix
    return np.where(latent >= 0, 1, -1).astype(np.int64)


def predictor_f1() -> tuple[np.ndarray, np.ndarray, int]:
    """Random dyadic predictor: integer numerators (W_embed (8,16), W_proj (16,8)), den 16."""
    rng = np.random.default_rng(FIXTURE_SEED + 1)
    w_embed = rng.integers(-8, 9, size=(PRED_DIM_F1, N_DIM))
    w_proj = rng.integers(-8, 9, size=(N_DIM, PRED_DIM_F1))
    return w_embed, w_proj, DYADIC_DEN


def predictor_f2() -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Equal-singular-value predictor from a Sylvester-Hadamard matrix H (16x16, entries +-1).

    W_embed = H[:8, :] / 4 and W_proj = H[:, :8] / 8, so W_p = W_proj W_embed has eight
    singular values equal to 16 / 32 = 0.5 and eight exact zeros. With p_tgt = 0.5 every
    valid predictor mode has t = p_tgt / s = 1, so mu_kl = r_k and upstream's independent
    sort and our eigenvector pairing produce the same multiset of mu (07 section 6).
    """
    h = np.array([[1]], dtype=np.int64)
    while h.shape[0] < N_DIM:
        h = np.block([[h, h], [h, -h]])
    return h[:PRED_DIM_F1, :], h[:, :PRED_DIM_F1], [4, 8]


# --------------------------------------------------------------------------- upstream mu


class _StubEncoder(nn.Module):
    """Identity patch embedding + zero positional embedding: embedded token == raw token."""

    def __init__(self, n_tok: int, dim: int):
        super().__init__()
        self.patch_embed = nn.Identity()
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tok, dim), requires_grad=False)


class _StubPredictor(nn.Module):
    def __init__(self, w_embed: torch.Tensor, w_proj: torch.Tensor):
        super().__init__()
        self.predictor_embed = nn.Linear(w_embed.shape[1], w_embed.shape[0], bias=False)
        self.predictor_proj = nn.Linear(w_proj.shape[1], w_proj.shape[0], bias=False)
        with torch.no_grad():
            self.predictor_embed.weight.copy_(w_embed)
            self.predictor_proj.weight.copy_(w_proj)


def _assert_float32_exact(name: str, f32: torch.Tensor, f64: np.ndarray) -> None:
    diff = np.max(np.abs(f32.double().numpy() - f64))
    if diff != 0.0:
        raise AssertionError(f"fixture not float32-exact at {name}: max |diff| = {diff!r}")


_CAPTURE = (
    "Sigma_XX",
    "Sigma_11",
    "Sigma_X1",
    "W_p",
    "WpTWp",
    "eig_Sigma_11",
    "eig_Sigma_X1",
    "eig_WpTWp",
    "eig_WpT_M2",
)


def _call_capturing_locals(fn, target_file: Path, **kwargs):
    """Call ``fn`` and capture the locals of upstream's ``compute_mu_at_init`` at return.

    The intermediate spectra are local variables upstream never returns. Reading them off
    the returning frame records exactly what upstream computed, with no re-implementation.
    """
    captured: dict = {}
    target = str(target_file.resolve())

    def profiler(frame, event, _arg):
        code = frame.f_code
        if (
            event == "return"
            and code.co_name == "compute_mu_at_init"
            and str(Path(code.co_filename).resolve()) == target
        ):
            captured.update({k: frame.f_locals[k] for k in _CAPTURE})

    sys.setprofile(profiler)
    try:
        result = fn(**kwargs)
    finally:
        sys.setprofile(None)
    if set(captured) != set(_CAPTURE):
        raise RuntimeError("failed to capture compute_mu_at_init locals")
    return result, captured


def run_upstream_mu(
    mu_utils, mu_path: Path, tokens: np.ndarray, w_embed: np.ndarray, w_proj: np.ndarray
):
    """Call upstream compute_mu_at_init on the fixture and return its raw outputs."""
    x = torch.tensor(tokens, dtype=torch.float32).unsqueeze(1)  # (n, 1 token, 16)
    batch = 64
    loader = [(x[i : i + batch], None, None) for i in range(0, x.shape[0], batch)]
    w_e = torch.tensor(w_embed, dtype=torch.float32)
    w_p = torch.tensor(w_proj, dtype=torch.float32)

    stats, loc = _call_capturing_locals(
        mu_utils.compute_mu_at_init,
        mu_path,
        encoder=_StubEncoder(1, N_DIM),
        predictor=_StubPredictor(w_e, w_p),
        data_loader=loader,
        device="cpu",
        context_ratio=P_CTX,
        patch_size=4,
        crop_size=4,  # only sets num_patches bookkeeping; unused by the estimator
        num_batches=len(loader),
    )

    # Exactness of every float32 matrix upstream formed (see module docstring).
    x64 = tokens.astype(np.float64)
    sigma = x64.T @ x64 / x64.shape[0]
    d = np.diag(np.diag(sigma))
    _assert_float32_exact("Sigma_XX", loc["Sigma_XX"], sigma)
    _assert_float32_exact("Sigma_11", loc["Sigma_11"], P_CTX * d + P_CTX**2 * (sigma - d))
    _assert_float32_exact("Sigma_X1", loc["Sigma_X1"], P_CTX * sigma)
    sx1 = loc["Sigma_X1"]
    _assert_float32_exact("Sigma_X1^T Sigma_X1", sx1.T @ sx1, (P_CTX * sigma).T @ (P_CTX * sigma))
    wp64 = w_proj.astype(np.float64) @ w_embed.astype(np.float64)
    _assert_float32_exact("W_p", loc["W_p"], wp64)
    _assert_float32_exact("W_p^T W_p", loc["WpTWp"], wp64.T @ wp64)

    mu = stats["mu_values"]
    return {
        "eig_Sigma_11": loc["eig_Sigma_11"].numpy().tolist(),
        "eig_Sigma_X1": loc["eig_Sigma_X1"].numpy().tolist(),
        "eig_WpTWp": loc["eig_WpTWp"].numpy().tolist(),
        "eig_WpT_M2": loc["eig_WpT_M2"].numpy().tolist(),
        "mu_values": [None if not math.isfinite(v) else float(v) for v in mu.tolist()],
        "n_learning": int(stats["n_learning"]),
        "n_modes": int(stats["n_modes"]),
        "n_total": int(stats["n_total"]),
        "frac_learning": float(stats["frac_learning"]),
        "mu_25": float(stats["mu_25"]),
        "mu_50": float(stats["mu_50"]),
        "mu_75": float(stats["mu_75"]),
        "mu_mean": float(stats["mu_mean"]),
    }


def paired_count_reference(tokens: np.ndarray, w_embed: np.ndarray, w_proj: np.ndarray) -> dict:
    """Documentary only (never asserted): 07's paired count on the fixture, float64.

    Shown next to upstream's n_learning so 07 Appendix B can state the size of the
    independent-sort deviation with a number. Task 11 does NOT test against this.
    """
    x = tokens.astype(np.float64)
    sigma = x.T @ x / x.shape[0]
    d = np.diag(np.diag(sigma))
    s11 = P_CTX * d + P_CTX**2 * (sigma - d)
    sx1 = P_CTX * sigma
    a, v = np.linalg.eigh((s11 + s11.T) / 2)
    a, v = a[::-1], v[:, ::-1]
    c = np.einsum("ik,ij,jk->k", v, sx1, v)
    r = np.abs(c) / a
    s = np.linalg.svd(w_proj.astype(np.float64) @ w_embed.astype(np.float64), compute_uv=False)
    s = s[s > 1e-12 * s.max()]
    t = (1.0 - P_CTX) / s
    mu = np.outer(r, t)
    return {
        "paired_unstable_count": int((mu > 1.0).sum()),
        "paired_n_modes": int(mu.size),
        "paired_min_abs_mu_minus_1": float(np.min(np.abs(mu - 1.0))),
    }


# --------------------------------------------------------------------------- upstream masks


class _CountWarnings(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.count = 0

    def emit(self, record):
        self.count += 1


def _block_shape(idx: np.ndarray, width: int) -> tuple[int, int]:
    rows, cols = idx // width, idx % width
    return int(rows.max() - rows.min() + 1), int(cols.max() - cols.min() + 1)


def _collator(multiblock, enc_scale):
    """MaskCollator with the cifar100_vits4_ep100.yaml mask block (enc scale per config)."""
    return multiblock.MaskCollator(
        input_size=(32, 32),
        patch_size=4,
        enc_mask_scale=enc_scale,
        pred_mask_scale=(0.15, 0.2),
        aspect_ratio=(0.75, 1.5),
        nenc=1,
        npred=4,
        min_keep=4,
        allow_overlap=False,
    )


def _size_histogram(collator, scale, aspect, n: int = 4096) -> dict[str, int]:
    """Block-size distribution from upstream's own _sample_block_size over n seeds."""
    hist: dict[str, int] = {}
    for seed in range(n):
        h, w = collator._sample_block_size(
            generator=torch.Generator().manual_seed(seed), scale=scale, aspect_ratio_scale=aspect
        )
        key = f"{h}x{w}"
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items()))


def _monte_carlo_error(ctx: np.ndarray, tgt: np.ndarray, batch_size: int) -> dict:
    """Monte-Carlo error of a MU_MASK_DRAWS-draw mask estimate (07 section 6.3).

    Block sizes and the context crop are drawn once per batch (multiblock.py:114-124, 156),
    so per-sample masks inside one batch are not independent. For the mean context fraction
    and the mean target coverage of MU_MASK_DRAWS draws this reports:

    * ``sd_mean_1024_consecutive``: draws = MU_MASK_DRAWS // batch_size whole consecutive
      batches (the round-0 rule), measured as the SD over the disjoint groups in this run;
    * ``sd_mean_1024_consecutive_from_batch_sd``: the same error predicted from the SD of the
      per-batch means divided by sqrt(batches per group) (batches are independent);
    * ``sd_mean_1024_iid``: draws = one sample from each of MU_MASK_DRAWS independently
      simulated batches, so the draws are i.i.d. and the error is per-sample SD / sqrt(draws).
    """
    k = MU_MASK_DRAWS // batch_size
    out = {}
    for name, x in (("context_fraction", ctx), ("target_coverage", tgt)):
        batch_means = x.reshape(-1, batch_size).mean(axis=1)
        n_groups = batch_means.size // k
        group_means = batch_means[: n_groups * k].reshape(n_groups, k).mean(axis=1)
        sd_batch = float(batch_means.std(ddof=1))
        out[f"mc_{name}"] = {
            "batch_means": batch_means.tolist(),
            "min_batch_mean": float(batch_means.min()),
            "max_batch_mean": float(batch_means.max()),
            "sd_batch_means": sd_batch,
            "batches_per_1024_draws": k,
            "n_groups_of_1024_draws": n_groups,
            "sd_mean_1024_consecutive": float(group_means.std(ddof=1)),
            "sd_mean_1024_consecutive_from_batch_sd": sd_batch / math.sqrt(k),
            "sd_mean_1024_iid": float(x.std(ddof=1)) / math.sqrt(MU_MASK_DRAWS),
        }
    return out


def run_upstream_masks(mu_utils, multiblock, enc_scale, batch_size: int) -> dict:
    grid = 8
    collator = _collator(multiblock, enc_scale)
    handler = _CountWarnings()
    logging.getLogger().addHandler(handler)
    torch.manual_seed(0)  # upstream draws block positions from the global torch RNG
    dummy = [(torch.zeros(1), 0)] * batch_size
    n_batches = MASK_DRAW_SAMPLES // batch_size
    tgt_cov = np.zeros(grid * grid)
    ctx_keep = np.zeros(grid * grid)
    tgt_frac, ctx_frac, overlap = [], [], 0
    pred_shapes: dict[str, int] = {}
    batch_blocks, batch_ctx_tokens, pre_crop = [], [], []
    probe = _collator(multiblock, enc_scale)
    # Record each accepted context block's size before the batch crop. The wrapper only
    # observes upstream's return value; it draws no randomness and changes nothing.
    sample_block_mask = collator._sample_block_mask

    def _observed(b_size, acceptable_regions=None):
        mask, mask_c = sample_block_mask(b_size, acceptable_regions=acceptable_regions)
        if acceptable_regions is not None:  # the enc call (allow_overlap is false)
            pre_crop.append(len(mask))
        return mask, mask_c

    collator._sample_block_mask = _observed
    for step in range(n_batches):
        # Re-derive this batch's two block sizes exactly as __call__ does (multiblock.py:114-124):
        # generator seeded by the step counter, pred size drawn first, then enc size at aspect 1.
        g = torch.Generator().manual_seed(step)
        p_hw = probe._sample_block_size(
            generator=g, scale=(0.15, 0.2), aspect_ratio_scale=(0.75, 1.5)
        )
        e_hw = probe._sample_block_size(generator=g, scale=enc_scale, aspect_ratio_scale=(1.0, 1.0))
        batch_blocks.append(f"pred{p_hw[0]}x{p_hw[1]}_enc{e_hw[0]}x{e_hw[1]}")
        _, masks_enc, masks_pred = collator(dummy)
        enc = masks_enc[0].numpy()
        batch_ctx_tokens.append(int(enc.shape[1]))  # the batch-minimum crop (multiblock.py:156)
        preds = [m.numpy() for m in masks_pred]
        for b in range(batch_size):
            tgt = np.zeros(grid * grid, dtype=bool)
            for m in preds:
                tgt[m[b]] = True
                bh, bw = _block_shape(m[b], grid)
                key = f"{bh}x{bw}"
                pred_shapes[key] = pred_shapes.get(key, 0) + 1
            ctx = np.zeros(grid * grid, dtype=bool)
            ctx[enc[b]] = True
            overlap += int(np.any(ctx & tgt))
            tgt_cov += tgt
            ctx_keep += ctx
            tgt_frac.append(tgt.mean())
            ctx_frac.append(ctx.mean())
    logging.getLogger().removeHandler(handler)

    # Upstream's own coverage helper on a fresh collator: an independent cross-check of the
    # union-of-target-blocks coverage computed above (mu_utils.py:10-31, unused upstream).
    torch.manual_seed(1)
    up_cov, _ = mu_utils.estimate_target_mask_coverage(
        _collator(multiblock, enc_scale), grid * grid, num_steps=80, batch_size=batch_size
    )
    enc_shapes = _size_histogram(probe, enc_scale, (1.0, 1.0))
    pred_size_dist = _size_histogram(probe, (0.15, 0.2), (0.75, 1.5))

    n = n_batches * batch_size
    tgt_frac_a, ctx_frac_a = np.array(tgt_frac), np.array(ctx_frac)
    never = [int(i) for i in np.flatnonzero((tgt_cov == 0) & (ctx_keep == 0))]
    pre = np.array(pre_crop)
    assert pre.size == n
    return {
        "mean_context_fraction_before_crop": float(pre.mean() / (grid * grid)),
        "min_context_tokens_before_crop": int(pre.min()),
        "max_context_tokens_before_crop": int(pre.max()),
        "tokens_never_context": [int(i) for i in np.flatnonzero(ctx_keep == 0)],
        **_monte_carlo_error(ctx_frac_a, tgt_frac_a, batch_size),
        "per_batch_block_sizes": batch_blocks,
        "per_batch_context_tokens": batch_ctx_tokens,
        "batch_size": batch_size,
        "enc_mask_scale": list(enc_scale),
        "n_samples": n,
        "mean_target_coverage": float(tgt_frac_a.mean()),
        "sd_target_coverage": float(tgt_frac_a.std()),
        "mean_context_fraction": float(ctx_frac_a.mean()),
        "sd_context_fraction": float(ctx_frac_a.std()),
        "min_context_tokens": round(ctx_frac_a.min() * grid * grid),
        "max_context_tokens": round(ctx_frac_a.max() * grid * grid),
        "target_coverage_per_token": (tgt_cov / n).tolist(),
        "context_keep_per_token": (ctx_keep / n).tolist(),
        "upstream_estimate_target_mask_coverage": float(up_cov),
        "pred_block_shapes_hxw_observed": dict(sorted(pred_shapes.items())),
        "pred_block_size_dist_hxw_4096_seeds": pred_size_dist,
        "enc_block_size_dist_hxw_4096_seeds": enc_shapes,
        "samples_with_context_target_overlap": overlap,
        "relaxation_warnings": handler.count,
        "tokens_never_context_nor_target": never,
    }


def block_size_map(multiblock, enc_scale, n_seeds: int = 256) -> list[list[float]]:
    """[u_pred, h, w, u_enc, h, w] per step seed, as MaskCollator.__call__ draws them.

    u_pred and u_enc are the two consecutive torch.rand(1) values of the step-seeded generator
    (multiblock.py:55, 114-124); (h, w) are upstream's own _sample_block_size outputs on the same
    stream. Task 5 feeds the recorded u values to its own size function and must reproduce every
    (h, w) exactly (07 section 6.3). Values are float32 draws written with 12 significant digits.
    """
    probe = _collator(multiblock, enc_scale)
    rows = []
    for seed in range(n_seeds):
        g = torch.Generator().manual_seed(seed)
        u_p = torch.rand(1, generator=g).item()
        u_e = torch.rand(1, generator=g).item()
        g = torch.Generator().manual_seed(seed)
        hp, wp = probe._sample_block_size(
            generator=g, scale=(0.15, 0.2), aspect_ratio_scale=(0.75, 1.5)
        )
        he, we = probe._sample_block_size(
            generator=g, scale=enc_scale, aspect_ratio_scale=(1.0, 1.0)
        )
        rows.append([u_p, hp, wp, u_e, he, we])
    return rows


# --------------------------------------------------------------------------- output


def _canon(obj) -> str:
    """Canonical JSON: sorted keys, no spaces, floats '%.12g', ints as ints (Task 6 format)."""
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "true" if obj else "false"
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError("non-finite float in canonical JSON")
        return f"{obj:.12g}"
    if isinstance(obj, str):
        return '"' + obj.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(obj, (list, tuple)):
        return "[" + ",".join(_canon(v) for v in obj) + "]"
    if isinstance(obj, dict):
        items = sorted(obj.items())
        return "{" + ",".join(_canon(str(k)) + ":" + _canon(v) for k, v in items) + "}"
    raise TypeError(type(obj))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--upstream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    torch.set_num_threads(1)
    mu_path, mb_path = args.upstream / MU_UTILS, args.upstream / MULTIBLOCK
    mu_utils = _load_by_path("dvd_image_mu_utils", mu_path)
    multiblock = _load_by_path("dvd_image_masks_multiblock", mb_path)

    tokens = fixture_tokens()
    e1, p1, den1 = predictor_f1()
    e2, p2, dens2 = predictor_f2()
    f1_embed, f1_proj = e1 / den1, p1 / den1
    f2_embed, f2_proj = e2 / dens2[0], p2 / dens2[1]

    out = {
        "provenance": {
            "upstream_repo": "jose-melo/drive-vs-decay",
            "upstream_commit": UPSTREAM_COMMIT,
            "files": {MU_UTILS: _sha256(mu_path), MULTIBLOCK: _sha256(mb_path)},
            "paper": "arXiv:2610.02344v1",
            "spec": "docs/architecture/07-mu-estimator.md section 6",
            "torch": torch.__version__,
        },
        "fixture": {
            "description": (
                "single token of width 16 per sample, identity embedding, zero pos-embed, "
                "Bernoulli(p_ctx) context mask closed form, p_tgt = 1 - p_ctx"
            ),
            "n_samples": N_SAMPLES,
            "n_dim": N_DIM,
            "p_ctx": P_CTX,
            "p_tgt": 1.0 - P_CTX,
            "tokens_pm1": tokens.tolist(),
            "F1": {
                "w_embed_numerators": e1.tolist(),
                "w_proj_numerators": p1.tolist(),
                "denominator_embed": den1,
                "denominator_proj": den1,
            },
            "F2": {
                "w_embed_numerators": e2.tolist(),
                "w_proj_numerators": p2.tolist(),
                "denominator_embed": dens2[0],
                "denominator_proj": dens2[1],
            },
        },
        "F1_upstream": run_upstream_mu(mu_utils, mu_path, tokens, f1_embed, f1_proj),
        "F2_upstream": run_upstream_mu(mu_utils, mu_path, tokens, f2_embed, f2_proj),
        "documentary_not_asserted": {
            "F1": paired_count_reference(tokens, f1_embed, f1_proj),
            "F2": paired_count_reference(tokens, f2_embed, f2_proj),
        },
        "masks_upstream": {
            name: run_upstream_masks(mu_utils, multiblock, scale, bs)
            for name, scale, bs in MASK_CONFIGS
        },
        "smoke_grid_upstream": {
            name: run_upstream_masks(mu_utils, multiblock, scale, SMOKE_BATCH)
            for name, scale in SMOKE_CONFIGS
        },
        "smoke_grid_block_size_map": {
            name: block_size_map(multiblock, scale) for name, scale in SMOKE_CONFIGS
        },
    }
    # Same seeds, same constants: the grid's anchor point must reproduce the anchor record.
    if out["smoke_grid_upstream"]["smoke_c085"] != out["masks_upstream"]["paper_runs_b256"]:
        raise AssertionError(
            "smoke_c085 differs from paper_runs_b256: the mask oracle is not deterministic"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(_canon(out) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
