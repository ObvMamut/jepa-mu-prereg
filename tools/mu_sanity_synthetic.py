"""NON-FROZEN PROTOTYPE -- data-free sanity check of the mu estimator (07 Appendix A).

Status
------
This is **not** the frozen mu core (src/jepa_mu/mu/, Tasks 10-11) and is not covered by the
gate-1 hash. It is a numpy-only prototype written from the equations in
docs/architecture/07-mu-estimator.md, committed so the numbers in 07 Appendix A can be
regenerated exactly. If it ever disagrees with the frozen core, the core wins and this file is
wrong. It uses numpy.linalg where the frozen core pins scipy.linalg (07 section 7); the two
agree to rounding, which is far below every number printed here.

What it checks (plan Task 2 Step 5)
-----------------------------------
No dataset is loaded. It asks one question before any data is touched: on plausible
synthetic token spectra, is the primary statistic (the unstable-mode count, 07 D1/D8) either
always 0 or always saturated? If it were degenerate for every plausible spectrum, the
pipeline trigger (decision-memo section 5) would fire before any GPU run.

* Predictor side (07 D5-D7): 64 draws per backbone of W_in (d_pred x d_fam) then
  W_out (d_fam x d_pred), entries N(0, 0.02^2), one ``default_rng(0)`` per backbone;
  W_p = W_out W_in = sum_l s_l u_l y_l^T; modes with s <= 1e-12 s_max are excluded;
  t = p_tgt / s. Backbone dims (d_fam, d_pred) from 01-model.md sections 4.4-4.6:
  B1 (192, 96), B2 (128, 128), B3 (256, 256).
  R5 diagnostics (07 D5): the spectral radius of W_p over s_max, the overlaps |<u_l, y_l>|,
  and the Rayleigh alternative t^R_l = t_l |<u_l, y_l>| (D4's own rule applied to the
  predictor side: q^R_l = y_l^T (p_tgt W_p^T) y_l = p_tgt s_l <u_l, y_l>). t^R is a
  sensitivity readout only; the estimator uses t.
* Data side (07 D2-D4, Bernoulli closed form Eq. 10): Sigma = Q diag(lam) Q^T with
  lam_i = i^-alpha and Q Haar-random (seeded) ("rotated"), or the correlation matrix of that
  Sigma ("rot-corr": unit diagonal; its spectrum is no longer i^-alpha).
  Sigma_11 = p^2 Sigma + p(1-p) diag(Sigma), Sigma_X1 = p Sigma; a, v = eigh(Sigma_11);
  c = v^T Sigma_X1 v; r = |c| / a, excluding a <= 1e-12 a_max.
* Count (07 D1, exact semantics of section 7): U = {(k, l) : fl(r_k * t_l) > thresh}, the
  float64 product compared strictly, per draw; then mean / SD / min / max over the 64 draws
  (07 D8). Computed by sort + searchsorted + a boundary fix-up and checked against the
  materialized product at start-up. Also |pi_k U|, |pi_l U| and r_tight (Eq. 52), and, for
  comparison only, a sorted count that isolates deviation V1 (07 section 5): products of |c|
  and of a sorted independently (upstream uses singular values of Sigma_X1 instead of |c|,
  so this column is V1 alone, not upstream's full estimator).
* Trace lemma (07 D13): max_k r_k >= 1 for any mask distribution independent of x. Checked
  on every synthetic cell and on random structured (block) masks over uncentred data.

Usage
-----
    uv run --frozen python -I tools/mu_sanity_synthetic.py

Runs single-threaded (threadpoolctl), about 8 minutes on CPU.
"""

from __future__ import annotations

import time

import numpy as np
from threadpoolctl import threadpool_limits

# 01-model.md sections 4.4-4.6: (d_fam, d_pred)
BACKBONES = {"b1": (192, 96), "b2": (128, 128), "b3": (256, 256)}
INIT_STD = 0.02  # 07 D6 (upstream vision_transformer.py init_std)
N_DRAWS = 64  # 07 D8
EXCL_REL = 1e-12  # 07 D7
EPS = 1e-6  # 07 D1 threshold audit
ALPHAS = (0.5, 1.0, 2.0)
NS = (16, 496, 3072)
DATA_SEED = 7  # Haar rotations; prototype-only seed, not a pinned constant
SORTED_DRAWS = 8  # the sorted count is O(N d log(N d)); first 8 draws only
LEMMA_CASES = 300  # random structured-mask cases for the trace-lemma check

# (label, p_ctx, p_tgt). "grid" = every TS/audio/tabular cell (01 section 3.2, ratio 0.5).
# "anchor~" = Bernoulli surrogate of the anchor multiblock at the realized batch-256 fractions
# in tests/golden/upstream_oracle.json (paper_runs_b256: mean context 0.1695, mean target
# union 0.4353), 07 D5/D13. A surrogate only: the real anchor P is block-structured.
MASKS = (("grid", 0.5, 0.5), ("anchor~", 0.1695, 0.4353))
VARIANTS = ("rotated", "rot-corr")

# A.1 reference row only (not one of our backbones): the upstream CIFAR ViT-S/4 predictor's two
# linear maps (pred_emb_dim 384 -> W_p is 384 x 384) at upstream's own p_tgt = 1 - 0.85 = 0.15
# (mu_utils.py:185, train.py:340 with enc_mask_scale (0.8, 0.9)). Shows why upstream's image count
# at init is far from saturation while ours is near it (07 D9, Appendix A).
REFERENCE = ("dvd-vits4 (ref)", (384, 384), 0.15)


# --------------------------------------------------------------------------- predictor side


def predictor_draws(d_fam: int, d_pred: int) -> dict:
    """Per D6 draw: valid s (desc), overlaps |<u_l, y_l>|, spectral radius / s_max."""
    rng = np.random.default_rng(0)
    s_list, ov_list, rho_ratio, n_excl = [], [], [], set()
    for _ in range(N_DRAWS):
        w_in = INIT_STD * rng.standard_normal((d_pred, d_fam))
        w_out = INIT_STD * rng.standard_normal((d_fam, d_pred))
        # upstream trunc_normal_(std=0.02) truncates at |w| <= 2 in absolute units: inactive
        assert max(np.abs(w_in).max(), np.abs(w_out).max()) < 2.0
        w_p = w_out @ w_in
        u, s, yt = np.linalg.svd(w_p)
        keep = s > EXCL_REL * s.max()
        n_excl.add(int((~keep).sum()))
        s_list.append(s[keep])
        ov_list.append(np.abs(np.einsum("il,li->l", u, yt))[keep])
        rho_ratio.append(float(np.abs(np.linalg.eigvals(w_p)).max() / s.max()))
    assert len(n_excl) == 1, n_excl
    return {"s": s_list, "overlap": ov_list, "rho_ratio": rho_ratio, "n_excl": n_excl.pop()}


# --------------------------------------------------------------------------- data side


def haar(n: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    return q * np.sign(np.diag(r))


def data_side_moments(sigma: np.ndarray, s11: np.ndarray, sx1: np.ndarray) -> dict:
    a, v = np.linalg.eigh((s11 + s11.T) / 2)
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
        "abs_c": np.abs(c),
    }


def data_side_bernoulli(sigma: np.ndarray, p_ctx: float) -> dict:
    d = np.diag(np.diag(sigma))
    s11 = p_ctx**2 * sigma + (p_ctx - p_ctx**2) * d
    return data_side_moments(sigma, s11, p_ctx * sigma)


# --------------------------------------------------------------------------- exact count


def n_above(r: np.ndarray, t_sorted: np.ndarray, thresh: float) -> np.ndarray:
    """Per k: #{l : fl(r_k * t_l) > thresh}, bit-identical to the materialized product.

    fl(r_k * t) is non-decreasing in t for r_k >= 0 (IEEE round-to-nearest is monotone), so
    the passing l form a suffix of the ascending t. searchsorted(thresh / r_k) gives a
    candidate start that can be off by a rounding step; the two loops move it to the exact
    boundary of the product comparison (07 section 7, M7).
    """
    size = t_sorted.size
    with np.errstate(divide="ignore"):
        j = np.searchsorted(t_sorted, thresh / r, side="right")
    while True:
        move = j > 0
        move[move] = r[move] * t_sorted[j[move] - 1] > thresh
        if not move.any():
            break
        j[move] -= 1
    while True:
        move = j < size
        move[move] = ~(r[move] * t_sorted[j[move]] > thresh)
        if not move.any():
            break
        j[move] += 1
    return size - j


def count_stats(r: np.ndarray, t_sorted: np.ndarray, thresh: float = 1.0) -> tuple[int, int, int]:
    """|U|, |pi_k U|, |pi_l U| under the exact product semantics."""
    per_k = n_above(r, t_sorted, thresh)
    pi_l = int(n_above(np.array([r.max()]), t_sorted, thresh)[0])
    return int(per_k.sum()), int((per_k > 0).sum()), pi_l


def self_check_exact_count() -> str:
    """Exact counter vs the materialized product, on random and nextafter-adversarial cases."""
    rng = np.random.default_rng(123)
    cases = naive_wrong = 0
    for thresh in (1.0, 1.0 - EPS, 1.0 + EPS):
        for _ in range(20):
            r = rng.lognormal(0.0, 1.0, size=200)
            t = np.sort(rng.lognormal(0.0, 1.0, size=300))
            brute = (r[:, None] * t[None, :] > thresh).sum(axis=1)
            assert np.array_equal(n_above(r, t, thresh), brute)
            cases += 1
        r = rng.lognormal(0.0, 1.0, size=64)
        base = thresh / r
        t = np.sort(
            np.concatenate([base, np.nextafter(base, 0.0), np.nextafter(base, np.inf), base])
        )
        brute = (r[:, None] * t[None, :] > thresh).sum(axis=1)
        assert np.array_equal(n_above(r, t, thresh), brute)
        naive = t.size - np.searchsorted(t, thresh / r, side="right")
        naive_wrong += int((naive != brute).sum())
        cases += 1
    return f"{cases} cases equal to brute force; naive searchsorted(thresh/r) wrong on {naive_wrong} adversarial rows"


def sorted_count(a: np.ndarray, abs_c: np.ndarray, s: np.ndarray, p_tgt: float) -> int:
    """V1 in isolation: products of |c| and of a sorted independently (mu_utils.py:199-200)."""
    gamma = np.sort(np.outer(abs_c, p_tgt * s).ravel())[::-1]
    sig = np.sort(np.outer(a, s**2).ravel())[::-1]
    return int((gamma / sig > 1.0).sum())


# --------------------------------------------------------------------------- trace lemma


def trace_lemma_structured(n_cases: int) -> tuple[float, float]:
    """min over random cases of max_k r_k, and of the a-weighted mean of r (both must be >= 1).

    Structured masks: tokens on a g x g grid, each token D_raw coordinates wide; the context is
    a random rectangle of tokens (block mask), so P has a non-unit, non-constant diagonal.
    Data: uncentred (non-zero mean), anisotropic, correlated.
    """
    rng = np.random.default_rng(321)
    worst_max, worst_wmean = np.inf, np.inf
    for _ in range(n_cases):
        g, d_raw = int(rng.integers(2, 5)), int(rng.integers(1, 4))
        n_tok, n = g * g, g * g * d_raw
        x = rng.standard_normal((400, n)) @ rng.standard_normal((n, n)) * rng.lognormal(0, 1, n)
        x += rng.normal(0.0, 2.0, n)
        sigma = x.T @ x / x.shape[0]
        masks = np.zeros((256, n_tok))
        for i in range(masks.shape[0]):
            h, w = int(rng.integers(1, g + 1)), int(rng.integers(1, g + 1))
            top, left = int(rng.integers(0, g - h + 1)), int(rng.integers(0, g - w + 1))
            block = np.zeros((g, g))
            block[top : top + h, left : left + w] = 1.0
            masks[i] = block.ravel()
        m = np.repeat(masks, d_raw, axis=1)
        rho, p = m.mean(axis=0), m.T @ m / m.shape[0]
        ds = data_side_moments(sigma, sigma * p, sigma * rho[None, :])
        worst_max = min(worst_max, float(ds["r"].max()))
        worst_wmean = min(worst_wmean, float((ds["a"] * ds["r"]).sum() / ds["a"].sum()))
    return worst_max, worst_wmean


# --------------------------------------------------------------------------- printing


def spectrum(alpha: float, n: int) -> np.ndarray:
    return np.arange(1, n + 1, dtype=np.float64) ** (-alpha)


def fmt(x: float) -> str:
    return f"{x:.3g}"


def frac_cell(counts: np.ndarray, n_pairs: int) -> str:
    """Condensed A.2 entry: S = saturated in every draw; 0.99999+; 5 decimals if the 3-decimal
    rounding would reach 0.999 (f >= 0.9985); else 3 decimals."""
    if counts.min() == n_pairs:
        return "S"
    f = counts.mean() / n_pairs
    if f >= 0.99999:
        return "0.99999+"
    return f"{f:.5f}" if f >= 0.9985 else f"{f:.3f}"


def print_a1(pred: dict) -> None:
    print("## A.1 Predictor side at init (64 D6 draws)\n")
    print(
        "| backbone | (d_fam, d_pred) | p_tgt | n_valid | n_excluded | s_max | t_min | t_median "
        "| t_max | geo-mean t (D11) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, dims, pt, pd in pred:
        s_list = pd["s"]
        t_all = pt / np.concatenate(s_list)
        t_mins = [pt / s.max() for s in s_list]
        t_maxs = [pt / s.min() for s in s_list]
        print(
            f"| {name} | {dims} | {pt} | {s_list[0].size} | {pd['n_excl']} "
            f"| {fmt(np.mean([s.max() for s in s_list]))} "
            f"| {fmt(np.mean(t_mins))} [{fmt(min(t_mins))}, {fmt(max(t_mins))}] "
            f"| {fmt(np.median(t_all))} "
            f"| {fmt(np.median(t_maxs))} [{fmt(min(t_maxs))}, {fmt(max(t_maxs))}] "
            f"| {fmt(float(np.exp(np.mean(np.log(t_all)))))} |"
        )
    print("\nt_min / t_max: mean (resp. median) over draws, [min, max] over draws.\n")
    print("### A.1b R5 diagnostics: how non-normal is W_p at init?\n")
    print(
        "| backbone | spectral radius / s_max: median [min, max] | median \\|<u_l, y_l>\\| "
        "| t median | t^R median | geo-mean t | geo-mean t^R | t^R / t (geo) |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for name, _dims, pt, pd in pred:
        rr = np.array(pd["rho_ratio"])
        ov = np.concatenate(pd["overlap"])
        t_all = pt / np.concatenate(pd["s"])
        tr_all = t_all * ov
        g_t = float(np.exp(np.mean(np.log(t_all))))
        g_tr = float(np.exp(np.mean(np.log(tr_all))))
        print(
            f"| {name} | {fmt(np.median(rr))} [{fmt(rr.min())}, {fmt(rr.max())}] "
            f"| {fmt(np.median(ov))} | {fmt(np.median(t_all))} | {fmt(np.median(tr_all))} "
            f"| {fmt(g_t)} | {fmt(g_tr)} | {fmt(g_tr / g_t)} |"
        )
    print(
        "\nA normal W_p has spectral radius = s_max and |<u_l, y_l>| = 1, so t^R = t. "
        "t^R is report-only (07 D5, R5).\n"
    )


def main() -> int:
    t0 = time.time()
    print(f"exact-count self-check: {self_check_exact_count()}\n")
    pred_main = {name: predictor_draws(*dims) for name, dims in BACKBONES.items()}
    ref = predictor_draws(*REFERENCE[1])
    rows_a1 = [(name, BACKBONES[name], 0.5, pred_main[name]) for name in BACKBONES]
    rows_a1.append((REFERENCE[0], REFERENCE[1], REFERENCE[2], ref))
    print_a1(rows_a1)

    rng = np.random.default_rng(DATA_SEED)
    rotations = {n: haar(n, rng) for n in NS}
    cells = []  # one record per (mask, variant, alpha, N, backbone)
    full_rows, condensed = [], []
    for mask_label, p_ctx, p_tgt in MASKS:
        for variant in VARIANTS:
            for alpha in ALPHAS:
                for n in NS:
                    q = rotations[n]
                    sigma = (q * spectrum(alpha, n)) @ q.T
                    if variant == "rot-corr":
                        dinv = 1.0 / np.sqrt(np.diag(sigma))
                        sigma = sigma * dinv[:, None] * dinv[None, :]
                    sigma = (sigma + sigma.T) / 2
                    lam = np.linalg.eigvalsh(sigma)[::-1]
                    ds = data_side_bernoulli(sigma, p_ctx)
                    r = ds["r"]
                    wmean_r = float((ds["a"] * r).sum() / ds["a"].sum())
                    entry, entry_r = [], []
                    for name, pd in pred_main.items():
                        d_fam = BACKBONES[name][0]
                        counts, counts_r, pis_k, pis_l, rts, sfr = [], [], [], [], [], []
                        for i, (s, ov) in enumerate(zip(pd["s"], pd["overlap"], strict=True)):
                            t = p_tgt / s
                            n_u, pi_k, pi_l = count_stats(r, np.sort(t))
                            counts.append(n_u)
                            counts_r.append(count_stats(r, np.sort(t * ov))[0])
                            pis_k.append(pi_k)
                            pis_l.append(pi_l)
                            rts.append(min(pi_k, pi_l, d_fam, n))
                            if i < SORTED_DRAWS:
                                sc = sorted_count(ds["a"], ds["abs_c"], s, p_tgt)
                                sfr.append(sc / (r.size * s.size))
                        l_valid = pd["s"][0].size
                        n_pairs = r.size * l_valid
                        cm, cr = np.array(counts), np.array(counts_r)
                        cells.append(
                            {
                                "mask": mask_label,
                                "variant": variant,
                                "alpha": alpha,
                                "n": n,
                                "bb": name,
                                "frac": cm.mean() / n_pairs,
                                "sat": bool(cm.min() == n_pairs),
                                "zero": bool(cm.min() == 0),
                                "sd_over_mean": cm.std() / cm.mean(),
                                "sd_over_pairs": cm.std() / n_pairs,
                                "rtight_short_draws": sum(x < min(n, l_valid) for x in rts),
                                "rtight_min_ratio": min(rts) / min(n, l_valid),
                                "sorted_frac": float(np.mean(sfr)),
                                "frac_r": cr.mean() / n_pairs,
                                "sat_r": bool(cr.min() == n_pairs),
                                "zero_r": bool(cr.max() == 0),
                                "max_r": float(r.max()),
                                "wmean_r": wmean_r,
                            }
                        )
                        entry.append(frac_cell(cm, n_pairs))
                        entry_r.append(frac_cell(cr, n_pairs))
                        full_rows.append(
                            f"| {mask_label} | {variant} | {alpha} | {n} "
                            f"| [{fmt(r.min())}, {fmt(r.max())}] | {fmt(lam[0] / lam[1])} "
                            f"| {fmt(ds['decoupling_residual'])} | {name} "
                            f"| {cm.mean() / n_pairs:.6f} "
                            f"| {cm.mean():.1f} ({cm.std():.1f}) [{cm.min()}, {cm.max()}] "
                            f"| {n_pairs} | {np.mean(pis_k):.1f} | {np.mean(pis_l):.1f} "
                            f"| {np.mean(rts):.1f} | {np.mean(sfr):.4f} | {cr.mean() / n_pairs:.6f} |"
                        )
                    condensed.append(
                        f"| {mask_label} | {variant} | {alpha} | {n:,} "
                        f"| [{fmt(r.min())}, {fmt(r.max())}] | {' | '.join(entry)} "
                        f"| {' | '.join(entry_r)} |"
                    )

    print("## A.2 Unstable-mode fraction on synthetic spectra (condensed; goes into 07)\n")
    print("| mask | spectrum | α | N | r range | B1 | B2 | B3 | B1 (t^R) | B2 (t^R) | B3 (t^R) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(condensed))
    print("\n## A.2 full (traceability)\n")
    print(
        "| mask | spectrum | alpha | N | r range | lam1/lam2 | resid | backbone | mean frac "
        "| count mean (SD) [min, max] | n_pairs | pi_k | pi_l | r_tight | sorted frac | frac t^R |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(full_rows))

    print("\n## A.3 summary statistics\n")
    print_summary(cells)
    worst_max, worst_wmean = trace_lemma_structured(LEMMA_CASES)
    print(
        f"- trace lemma, {LEMMA_CASES} random structured-mask cases (uncentred data): "
        f"min max_k r_k = {worst_max:.4f}; min a-weighted mean r = {worst_wmean:.4f}"
    )
    print(f"\n(runtime {time.time() - t0:.0f} s; numpy {np.__version__})")
    return 0


def print_summary(cells: list[dict]) -> None:
    def sel(**kw):
        return [c for c in cells if all(c[k] == v for k, v in kw.items())]

    print(f"- cells: {len(cells)}")
    print(
        f"- any draw with count 0: {sum(c['zero'] for c in cells)}; "
        f"min mean frac {min(c['frac'] for c in cells):.4f}"
    )
    a05 = sel(alpha=0.5)
    print(
        f"- alpha 0.5: saturated {sum(c['sat'] for c in a05)}/{len(a05)}; "
        f"min frac of the rest {min([c['frac'] for c in a05 if not c['sat']] or [1.0]):.5f}"
    )
    a1g = sel(alpha=1.0, mask="grid")
    a1a = sel(alpha=1.0, mask="anchor~")
    print(
        f"- alpha 1, grid: saturated or >= 0.99: {sum(c['sat'] or c['frac'] >= 0.99 for c in a1g)}"
        f"/{len(a1g)}; min {min(c['frac'] for c in a1g):.3f}; "
        f"anchor~ min {min(c['frac'] for c in a1a):.3f}"
    )
    a2 = sel(alpha=2.0)
    b2_top = 0
    for key in {(c["mask"], c["variant"], c["n"]) for c in a2}:
        row = [c for c in a2 if (c["mask"], c["variant"], c["n"]) == key]
        b2_top += max(row, key=lambda c: c["frac"])["bb"] == "b2"
    print(
        f"- alpha 2: frac range [{min(c['frac'] for c in a2):.3f}, {max(c['frac'] for c in a2):.3f}]; "
        f"B2 highest in {b2_top}/{len(a2) // 3} rows"
    )
    worst = max(cells, key=lambda c: c["sd_over_mean"])
    print(
        f"- max per-draw SD/mean {worst['sd_over_mean']:.4f} "
        f"({worst['mask']}, {worst['variant']}, alpha {worst['alpha']}, N {worst['n']}, {worst['bb']}); "
        f"max SD/n_pairs {max(c['sd_over_pairs'] for c in cells):.4f}"
    )
    print(
        f"- r_tight below min(N, L_valid): {sum(c['rtight_short_draws'] > 0 for c in cells)} cells, "
        f"{sum(c['rtight_short_draws'] for c in cells)} of {64 * len(cells)} draws; "
        f"lowest r_tight / min(N, L_valid) {min(c['rtight_min_ratio'] for c in cells):.4f}; "
        + ", ".join(
            f"{c['mask']} {c['variant']} a{c['alpha']} N{c['n']} {c['bb']}: {c['rtight_short_draws']}"
            for c in cells
            if c["rtight_short_draws"]
        )
    )
    ratios = [c["frac"] / c["sorted_frac"] for c in cells if c["sorted_frac"] > 0]
    sat_sorted = sum(c["sorted_frac"] == 1.0 and not c["sat"] for c in cells)
    print(
        f"- paired/sorted ratio [{min(ratios):.2f}, {max(ratios):.2f}]; "
        f"sorted saturated while paired not: {sat_sorted}"
    )
    print(
        f"- frac >= 0.99 (count within 1% of n_valid_data * L_valid): "
        f"{sum(c['frac'] >= 0.99 for c in cells)}/{len(cells)}"
    )
    print(
        f"- t^R (Rayleigh alternative): saturated {sum(c['sat_r'] for c in cells)}, "
        f"zero in every draw {sum(c['zero_r'] for c in cells)}, "
        f"frac range [{min(c['frac_r'] for c in cells):.4f}, {max(c['frac_r'] for c in cells):.4f}]; "
        f"alpha 0.5 range [{min(c['frac_r'] for c in a05):.4f}, {max(c['frac_r'] for c in a05):.4f}]"
    )
    print(
        f"- trace lemma on the synthetic cells: min max_k r_k = {min(c['max_r'] for c in cells):.4f}; "
        f"min a-weighted mean r = {min(c['wmean_r'] for c in cells):.6f}"
    )


if __name__ == "__main__":
    # Single-threaded BLAS, like the frozen core (01 section 6.6). It is also about 70x faster
    # here: multithreaded OpenBLAS on these small matrices oversubscribes the CPU.
    with threadpool_limits(limits=1):
        raise SystemExit(main())
