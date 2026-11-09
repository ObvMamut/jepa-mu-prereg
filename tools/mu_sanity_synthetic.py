"""NON-FROZEN PROTOTYPE -- data-free sanity check of the mu estimator (07 Appendix A).

Status
------
This is **not** the frozen mu core (src/jepa_mu/mu/, Tasks 10-11) and is not covered by the
gate-1 hash. It is a numpy-only prototype written from the equations in
docs/architecture/07-mu-estimator.md, committed so the numbers in 07 Appendix A can be
regenerated exactly. If it ever disagrees with the frozen core, the core wins and this file is
wrong.

What it checks (plan Task 2 Step 5)
-----------------------------------
No dataset is loaded. It asks one question before any data is touched: on plausible
synthetic token spectra, is the primary statistic (the unstable-mode count, 07 D1/D8) either
always 0 or always saturated? If it were degenerate for every plausible spectrum, the
pipeline trigger (decision-memo section 5) would fire before any GPU run.

* Predictor side (07 D5-D7): 64 draws per backbone of W_in (d_pred x d_fam) then
  W_out (d_fam x d_pred), entries N(0, 0.02^2), one ``default_rng(0)`` per backbone;
  W_p = W_out W_in; s = singular values; modes with s <= 1e-12 s_max are excluded;
  t = p_tgt / s. Backbone dims (d_fam, d_pred) from 01-model.md sections 4.4-4.6:
  B1 (192, 96), B2 (128, 128), B3 (256, 256).
* Data side (07 D2-D4, Bernoulli closed form Eq. 10): Sigma = Q diag(lam) Q^T with
  lam_i = i^-alpha and Q Haar-random (seeded); optionally rescaled to unit diagonal.
  Sigma_11 = p^2 Sigma + p(1-p) diag(Sigma), Sigma_X1 = p Sigma; a, v = eigh(Sigma_11);
  c = v^T Sigma_X1 v; r = |c| / a, excluding a <= 1e-12 a_max.
* Count (07 D1): U = {(k, l) : r_k t_l > 1}, strict; per draw, then mean / SD / min / max
  over the 64 draws (07 D8). Also |pi_k U|, |pi_l U| and r_tight (Eq. 8), and, for
  comparison only, upstream's independent-sort count (07 section 5, deviation V1).

Usage
-----
    uv run --frozen python -I tools/mu_sanity_synthetic.py
"""

from __future__ import annotations

import time

import numpy as np

# 01-model.md sections 4.4-4.6: (d_fam, d_pred)
BACKBONES = {"b1": (192, 96), "b2": (128, 128), "b3": (256, 256)}
INIT_STD = 0.02  # 07 D6 (upstream vision_transformer.py init_std)
N_DRAWS = 64  # 07 D8
EXCL_REL = 1e-12  # 07 D7
ALPHAS = (0.5, 1.0, 2.0)
NS = (16, 496, 3072)
DATA_SEED = 7  # Haar rotations; prototype-only seed, not a pinned constant
SORTED_DRAWS = 8  # upstream-style sorted count is O(N d log(N d)); first 8 draws only

# (label, p_ctx, p_tgt). "grid" = every TS/audio/tabular cell (01 section 3.2, ratio 0.5).
# "anchor~" = Bernoulli surrogate of the anchor multiblock at the realized fractions in
# tests/golden/upstream_oracle.json (mean context 0.18, mean target union 0.43), 07 D5/D13.
MASKS = (("grid", 0.5, 0.5), ("anchor~", 0.18, 0.43))

# A.1 reference row only (not one of our backbones): the upstream CIFAR ViT-S/4 predictor's two
# linear maps (pred_emb_dim 384 -> W_p is 384 x 384) at upstream's own p_tgt = 1 - 0.85 = 0.15
# (mu_utils.py:185, train.py:340 with enc_mask_scale (0.8, 0.9)). Shows why upstream's image count
# at init is far from saturation while ours is near it (07 D9, Appendix A).
REFERENCE = ("dvd-vits4 (ref)", (384, 384), 0.15)


def predictor_singular_values(d_fam: int, d_pred: int) -> tuple[list[np.ndarray], int]:
    """Valid singular values of W_p for each of the 64 D6 draws, and n_excluded per draw."""
    rng = np.random.default_rng(0)
    out, n_excl = [], set()
    for _ in range(N_DRAWS):
        w_in = INIT_STD * rng.standard_normal((d_pred, d_fam))
        w_out = INIT_STD * rng.standard_normal((d_fam, d_pred))
        # upstream trunc_normal_(std=0.02) truncates at |w| <= 2 in absolute units: inactive
        assert max(np.abs(w_in).max(), np.abs(w_out).max()) < 2.0
        s = np.linalg.svd(w_out @ w_in, compute_uv=False)
        keep = s > EXCL_REL * s.max()
        n_excl.add(int((~keep).sum()))
        out.append(s[keep])
    assert len(n_excl) == 1, n_excl
    return out, n_excl.pop()


def haar(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def data_side(sigma: np.ndarray, p_ctx: float) -> dict:
    d = np.diag(np.diag(sigma))
    s11 = p_ctx**2 * sigma + (p_ctx - p_ctx**2) * d
    sx1 = p_ctx * sigma
    a, v = np.linalg.eigh(s11)
    a, v = a[::-1], v[:, ::-1]
    keep = a > EXCL_REL * a.max()
    a, v = a[keep], v[:, keep]
    m = v.T @ sx1 @ v
    c = np.diag(m)
    off = m - np.diag(c)
    return {
        "r": np.abs(c) / a,
        "n_excluded": int((~keep).sum()),
        "decoupling_residual": float(np.linalg.norm(off) / np.linalg.norm(m)),
        "a": a,
        "c": np.abs(c),
    }


def paired_count(r: np.ndarray, t_sorted: np.ndarray) -> tuple[int, int, int]:
    """|U|, |pi_k U|, |pi_l U| for mu_kl = r_k t_l > 1 (strict), t sorted ascending."""
    with np.errstate(divide="ignore"):
        thresh = 1.0 / r
    n_above = t_sorted.size - np.searchsorted(t_sorted, thresh, side="right")
    n_u = int(n_above.sum())
    pi_k = int((n_above > 0).sum())
    pi_l = int(t_sorted.size - np.searchsorted(t_sorted, 1.0 / r.max(), side="right"))
    return n_u, pi_k, pi_l


def sorted_count(a: np.ndarray, c: np.ndarray, s: np.ndarray, p_tgt: float) -> int:
    """Upstream-style count (mu_utils.py:199-200): gamma and sigma sorted independently."""
    gamma = np.sort(np.outer(c, p_tgt * s).ravel())[::-1]
    sig = np.sort(np.outer(a, s**2).ravel())[::-1]
    return int((gamma / sig > 1.0).sum())


def spectrum(alpha: float, n: int) -> np.ndarray:
    return np.arange(1, n + 1, dtype=np.float64) ** (-alpha)


def fmt(x: float) -> str:
    return f"{x:.3g}"


def main() -> int:
    t0 = time.time()
    pred = {name: predictor_singular_values(*dims) for name, dims in BACKBONES.items()}

    print("## A.1 Predictor side at init (64 D6 draws)\n")
    print(
        "| backbone | (d_fam, d_pred) | p_tgt | n_valid | n_excluded | s_max | t_min | t_median "
        "| t_max | geo-mean t (D11) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    rows = [(name, BACKBONES[name], 0.5, pred[name]) for name in BACKBONES]
    rows.append(
        (REFERENCE[0], REFERENCE[1], REFERENCE[2], predictor_singular_values(*REFERENCE[1]))
    )
    for name, dims, pt, (s_list, n_excl) in rows:
        s_all = np.concatenate(s_list)
        t_all = pt / s_all
        t_mins = [pt / s.max() for s in s_list]
        t_maxs = [pt / s.min() for s in s_list]
        print(
            f"| {name} | {dims} | {pt} | {s_list[0].size} | {n_excl} "
            f"| {fmt(np.mean([s.max() for s in s_list]))} "
            f"| {fmt(np.mean(t_mins))} [{fmt(min(t_mins))}, {fmt(max(t_mins))}] "
            f"| {fmt(np.median(t_all))} "
            f"| {fmt(np.median(t_maxs))} [{fmt(min(t_maxs))}, {fmt(max(t_maxs))}] "
            f"| {fmt(float(np.exp(np.mean(np.log(t_all)))))} |"
        )
    print("\nt_min / t_max: mean (resp. median) over draws, [min, max] over draws.\n")

    print("## A.2 Unstable-mode count on synthetic spectra\n")
    print(
        "| mask | spectrum | alpha | N | r range | resid | backbone | mean frac | "
        "count mean (SD) [min, max] | n_pairs | flag | pi_k | pi_l | r_tight | "
        "sorted frac |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rng = np.random.default_rng(DATA_SEED)
    rotations = {n: haar(n, rng) for n in NS}
    for mask_label, p_ctx, p_tgt in MASKS:
        for variant in ("rotated", "unit-diag"):
            for alpha in ALPHAS:
                for n in NS:
                    q = rotations[n]
                    sigma = (q * spectrum(alpha, n)) @ q.T
                    if variant == "unit-diag":
                        dinv = 1.0 / np.sqrt(np.diag(sigma))
                        sigma = sigma * dinv[:, None] * dinv[None, :]
                    ds = data_side((sigma + sigma.T) / 2, p_ctx)
                    r = ds["r"]
                    for name, (s_list, _) in pred.items():
                        counts, pis_k, pis_l, rts, sfr = [], [], [], [], []
                        d_fam = BACKBONES[name][0]
                        for i, s in enumerate(s_list):
                            t = np.sort(p_tgt / s)
                            n_u, pi_k, pi_l = paired_count(r, t)
                            counts.append(n_u)
                            pis_k.append(pi_k)
                            pis_l.append(pi_l)
                            rts.append(min(pi_k, pi_l, d_fam, n))
                            if i < SORTED_DRAWS:
                                sc = sorted_count(ds["a"], ds["c"], s, p_tgt)
                                sfr.append(sc / (r.size * s.size))
                        n_pairs = r.size * s_list[0].size
                        cm = np.array(counts)
                        flag = (
                            "ZERO"
                            if cm.max() == 0
                            else ("SATURATED" if cm.min() == n_pairs else "ok")
                        )
                        print(
                            f"| {mask_label} | {variant} | {alpha} | {n} "
                            f"| [{fmt(r.min())}, {fmt(r.max())}] "
                            f"| {fmt(ds['decoupling_residual'])} | {name} "
                            f"| {cm.mean() / n_pairs:.4f} "
                            f"| {cm.mean():.1f} ({cm.std():.1f}) [{cm.min()}, {cm.max()}] "
                            f"| {n_pairs} | {flag} "
                            f"| {np.mean(pis_k):.1f} | {np.mean(pis_l):.1f} "
                            f"| {np.mean(rts):.1f} | {np.mean(sfr):.4f} |"
                        )
    print(f"\n(runtime {time.time() - t0:.0f} s; numpy {np.__version__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
